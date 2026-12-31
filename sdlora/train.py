"""Train a LoRA on Stable Diffusion 1.5's UNet. Fits in 4 GB of VRAM:
latents and text embeddings are computed once and cached, the UNet stays in fp16 with
gradient checkpointing, only the LoRA weights (~3 M parameters) are trained, with 8-bit Adam.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

BASE = "stable-diffusion-v1-5/stable-diffusion-v1-5"


@torch.no_grad()
def cache(data: str, device="cuda"):
    from diffusers import AutoencoderKL
    from PIL import Image, ImageOps
    from transformers import CLIPTextModel, CLIPTokenizer
    import numpy as np

    from .data import STYLE

    d = Path(data)
    meta = [m for m in json.loads((d / "meta.json").read_text()) if m["split"] == "train"]
    vae = AutoencoderKL.from_pretrained(BASE, subfolder="vae", variant="fp16", torch_dtype=torch.float16).to(device)
    tok = CLIPTokenizer.from_pretrained(BASE, subfolder="tokenizer")
    te = CLIPTextModel.from_pretrained(BASE, subfolder="text_encoder", variant="fp16", torch_dtype=torch.float16).to(device)
    lat, emb = [], []
    for m in meta:
        im = Image.open(d / "images" / f"{m['key']}.jpg").convert("RGB")
        for flip in (False, True):
            x = np.asarray(ImageOps.mirror(im) if flip else im, dtype=np.float32) / 127.5 - 1
            x = torch.from_numpy(x).permute(2, 0, 1)[None].to(device, torch.float16)
            lat.append(vae.encode(x).latent_dist.sample().cpu() * vae.config.scaling_factor)
        ids = tok(f"{m['caption']}, {STYLE}", padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids
        e = te(ids.to(device))[0].cpu()
        emb += [e, e]
    torch.save({"latents": torch.cat(lat), "emb": torch.cat(emb)}, d / "cache.pt")
    return len(lat)


def train(data: str, out: str, steps: int = 2000, rank: int = 16, lr: float = 1e-4, save_at=(500, 1000, 2000), seed=0):
    from diffusers import DDPMScheduler, UNet2DConditionModel
    from peft import LoraConfig, get_peft_model_state_dict

    torch.manual_seed(seed); random.seed(seed)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    c = torch.load(Path(data) / "cache.pt")
    lat, emb = c["latents"], c["emb"]
    unet = UNet2DConditionModel.from_pretrained(BASE, subfolder="unet", variant="fp16", torch_dtype=torch.float16).cuda()
    unet.requires_grad_(False)
    unet.enable_gradient_checkpointing()
    unet.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian",
                                target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    params = [p for p in unet.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    n_train = sum(p.numel() for p in params)
    import bitsandbytes as bnb
    opt = bnb.optim.AdamW8bit(params, lr=lr, weight_decay=1e-2)
    sched = DDPMScheduler.from_pretrained(BASE, subfolder="scheduler")
    log = []
    t0 = time.time()
    for step in range(1, steps + 1):
        i = random.randrange(len(lat))
        x0, e = lat[i:i + 1].cuda(), emb[i:i + 1].cuda()
        noise = torch.randn_like(x0)
        t = torch.randint(0, sched.config.num_train_timesteps, (1,), device="cuda")
        xt = sched.add_noise(x0, noise, t)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = unet(xt, t, encoder_hidden_states=e).sample
        loss = F.mse_loss(pred.float(), noise.float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, step / 100) * (0.5 * (1 + math.cos(math.pi * step / steps)) * 0.9 + 0.1)
        opt.step(); opt.zero_grad(set_to_none=True)
        log.append(loss.item())
        if step % 100 == 0:
            print(f"step {step} loss {sum(log[-100:]) / 100:.4f} {(time.time() - t0) / step:.2f}s/step "
                  f"vram {torch.cuda.max_memory_allocated() / 2**30:.2f}GB", flush=True)
        if step in save_at:
            from diffusers.utils import convert_state_dict_to_diffusers
            from diffusers import StableDiffusionPipeline
            sd = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
            StableDiffusionPipeline.save_lora_weights(out / f"step{step}", unet_lora_layers=sd, safe_serialization=True)
    (out / "train_log.json").write_text(json.dumps({"loss": log, "trainable_params": n_train,
                                                     "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30,
                                                     "seconds": time.time() - t0, "steps": steps, "rank": rank, "lr": lr}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cache", "train"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs/lora")
    ap.add_argument("--steps", type=int, default=2000)
    a = ap.parse_args()
    print(cache(a.data) if a.cmd == "cache" else train(a.data, a.out, a.steps))
