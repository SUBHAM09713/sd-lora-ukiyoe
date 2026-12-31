"""Ukiyo-e prints from WikiArt: crop, caption, split into train / held-out.

The held-out prints are never trained on; they define what "the style" looks like when
we score generated images.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

from PIL import Image

SIZE = 512
STYLE = "in the style of a ukiyo-e woodblock print"


def center_square(im: Image.Image, size: int = SIZE) -> Image.Image:
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return im.resize((size, size), Image.LANCZOS)


def split_of(key: str) -> str:
    return "heldout" if int(hashlib.md5(key.encode()).hexdigest(), 16) % 100 < 12 else "train"


def prepare(parquet: str, out: str, min_side: int = 384):
    import pandas as pd

    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(parquet)
    meta, skipped, seen = [], 0, set()
    for i, r in enumerate(d.itertuples(index=False)):
        b = r.image["bytes"]
        im = Image.open(io.BytesIO(b)).convert("RGB")
        if min(im.size) < min_side:
            skipped += 1
            continue
        key = hashlib.md5(b).hexdigest()[:12]
        if key in seen:  # the dataset has a few exact duplicates
            skipped += 1
            continue
        seen.add(key)
        center_square(im).save(out / "images" / f"{key}.jpg", quality=95)
        meta.append({"key": key, "split": split_of(key), "w": im.size[0], "h": im.size[1]})
    (out / "meta.json").write_text(json.dumps(meta, indent=0))
    return len(meta), skipped


def caption_all(out: str, device: str = "cuda"):
    """Describe each print's content with Florence-2 (the style words are added at training time)."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    out = Path(out)
    meta = json.loads((out / "meta.json").read_text())
    name = "florence-community/Florence-2-base"   # native transformers (v5) port of microsoft/Florence-2-base
    proc = AutoProcessor.from_pretrained(name)
    model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.float16).to(device).eval()
    for i in range(0, len(meta), 8):
        chunk = meta[i:i + 8]
        ims = [Image.open(out / "images" / f"{m['key']}.jpg") for m in chunk]
        enc = proc(text=["<CAPTION>"] * len(ims), images=ims, return_tensors="pt").to(device, torch.float16)
        with torch.no_grad():
            g = model.generate(input_ids=enc["input_ids"], pixel_values=enc["pixel_values"], max_new_tokens=40, num_beams=3)
        for m, t in zip(chunk, proc.batch_decode(g, skip_special_tokens=True)):
            m["caption"] = clean_caption(t)
    (out / "meta.json").write_text(json.dumps(meta, indent=0))


def clean_caption(t: str) -> str:
    t = t.strip().rstrip(".")
    for p in ["The image is ", "The image shows ", "This image is ", "An image of "]:
        if t.startswith(p):
            t = t[len(p):]
    # the captioner often names the medium; drop it so the style is carried by our fixed phrase
    for w in ["a Japanese woodblock print of ", "a woodblock print of ", "a painting of ", "an illustration of ", "a drawing of "]:
        t = t.replace(w, "")
    return t[0].lower() + t[1:] if t else t
