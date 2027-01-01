"""Does the LoRA learn the style, keep the prompt's content, and avoid copying training prints?

Arms: plain SD, SD with "ukiyo-e" in the prompt (prompting alone), and the LoRA at several
training steps and strengths. Every arm gets the same 20 held-out subjects and seeds.
Scores use CLIP ViT-B/32 (LAION-2B), which was not used in training.
  style     cosine similarity to the centroid of held-out real prints (never trained on)
  ukiyoe_p  zero-shot CLIP probability of "a ukiyo-e woodblock print" vs other media
  content   CLIP similarity between image and the subject text (without style words)
  copy      highest similarity to any training print (high = possible memorisation)
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .data import STYLE
from .train import BASE

SUBJECTS = [
    "a busy railway station in the rain", "a cat sleeping on a windowsill", "a street market in Mumbai",
    "an astronaut standing on the moon", "a lighthouse on a rocky coast at night", "two friends sharing tea",
    "a city skyline with skyscrapers", "a fisherman in a small boat", "a red sports car on a mountain road",
    "an elephant walking through a forest", "a child flying a kite", "a bicycle leaning against a wall",
    "a snowy village with smoke from chimneys", "a robot reading a book", "a temple on a hill at sunrise",
    "a woman playing the violin", "a crowded beach in summer", "a giant wave approaching a harbour",
    "a farmer ploughing a rice field", "a dragon flying over a river",
]
MEDIA = ["a ukiyo-e woodblock print", "a photograph", "an oil painting", "a digital illustration", "a watercolour painting", "a pencil sketch"]


def generate(arms: dict, out: Path, seeds=(0, 1), steps=25):
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(BASE, variant="fp16", torch_dtype=torch.float16, safety_checker=None)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to("cuda")
    pipe.enable_attention_slicing()
    pipe.set_progress_bar_config(disable=True)
    for arm, (lora, scale, style_words) in arms.items():
        d = out / arm
        d.mkdir(parents=True, exist_ok=True)
        pipe.unload_lora_weights()
        if lora:
            pipe.load_lora_weights(lora, weight_name="pytorch_lora_weights.safetensors")  # name needed offline
        for si, subj in enumerate(SUBJECTS):
            prompt = f"{subj}, {STYLE}" if style_words else subj
            for s in seeds:
                p = d / f"{si:02d}_{s}.jpg"
                if p.exists():
                    continue
                g = torch.Generator("cuda").manual_seed(1000 + s)
                kw = {"cross_attention_kwargs": {"scale": scale}} if lora else {}
                im = pipe(prompt, num_inference_steps=steps, guidance_scale=7.0, generator=g, **kw).images[0]
                im.save(p, quality=92)
        print("generated", arm, flush=True)
    del pipe
    torch.cuda.empty_cache()


@torch.no_grad()
def score(out: Path, data: Path, arms: list[str], device: str = "cuda"):
    """CLIP ViT-B/32 (LAION-2B weights, the same model open_clip calls laion2b_s34b_b79k) via transformers."""
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    name = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
    model = CLIPModel.from_pretrained(name).to(device).eval()
    proc = CLIPProcessor.from_pretrained(name)

    def img_emb(paths):
        es = []
        for i in range(0, len(paths), 32):
            x = proc(images=[Image.open(p).convert("RGB") for p in paths[i:i + 32]], return_tensors="pt")["pixel_values"].to(device)
            es.append(torch.nn.functional.normalize(model.get_image_features(pixel_values=x).float(), dim=-1))
        return torch.cat(es)

    def txt_emb(t):
        enc = proc(text=t, return_tensors="pt", padding=True).to(device)
        return torch.nn.functional.normalize(model.get_text_features(**enc).float(), dim=-1)

    meta = json.loads((data / "meta.json").read_text())
    held = img_emb([data / "images" / f"{m['key']}.jpg" for m in meta if m["split"] == "heldout"])
    train = img_emb([data / "images" / f"{m['key']}.jpg" for m in meta if m["split"] == "train"])
    centroid = torch.nn.functional.normalize(held.mean(0, keepdim=True), dim=-1)
    media = txt_emb([f"{m}" for m in MEDIA])
    subj = txt_emb(SUBJECTS)
    res = {}
    # reference: how "ukiyo-e" do the real held-out prints themselves score?
    res["real held-out prints"] = {
        # leave-one-out: each held-out print against the centroid of the others
        "style": float((held * torch.nn.functional.normalize(held.sum(0, keepdim=True) - held, dim=-1)).sum(-1).mean()),
        "ukiyoe_p": float(((100 * held @ media.T).softmax(-1)[:, 0]).mean()),
        "copy": float((held @ train.T).max(1).values.mean()),
    }
    for arm in arms:
        files = sorted((out / arm).glob("*.jpg"))
        e = img_emb(files)
        idx = torch.tensor([int(f.stem.split("_")[0]) for f in files]).to(device)
        nn = (e @ train.T).max(1).values
        res[arm] = {
            "style": float((e @ centroid.T).mean()),
            "ukiyoe_p": float(((100 * e @ media.T).softmax(-1)[:, 0]).mean()),
            "content": float((e * subj[idx]).sum(-1).mean()),
            "copy": float(nn.mean()),
            "copy_max": float(nn.max()),
            "n_over_0.9": int((nn > 0.9).sum()),
            "n": len(files),
            "per_image": {"file": [f.name for f in files], "style": (e @ centroid.T).squeeze(1).tolist(),
                          "content": (e * subj[idx]).sum(-1).tolist()},
        }
    return res
