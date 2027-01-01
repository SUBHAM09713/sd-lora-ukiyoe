"""Generate the comparison images, score them, and draw the figures."""
import json
from pathlib import Path

from sdlora.evaluate import SUBJECTS, generate, score

OUT = Path("runs/eval")
L = "runs/lora"
ARMS = {  # name: (lora folder, lora strength, put the style words in the prompt)
    "SD 1.5, subject only": (None, 0, False),
    "SD 1.5 + 'ukiyo-e' in prompt": (None, 0, True),
    "LoRA 500 steps": (f"{L}/step500", 1.0, True),
    "LoRA 1000 steps": (f"{L}/step1000", 1.0, True),
    "LoRA 2000 steps": (f"{L}/step2000", 1.0, True),
    "LoRA 2000 steps, strength 0.6": (f"{L}/step2000", 0.6, True),
    "LoRA 2000 steps, no style words": (f"{L}/step2000", 1.0, False),
}


def slug(s):
    return "".join(c if c.isalnum() else "_" for c in s).strip("_")


if __name__ == "__main__":
    import sys
    import torch
    arms = {slug(k): v for k, v in ARMS.items()}
    if "--score-only" not in sys.argv:
        generate(arms, OUT)
    res = score(OUT, Path("data"), list(arms), device="cuda" if "--cpu" not in sys.argv and torch.cuda.is_available() else "cpu")
    named = {"real held-out prints": res.pop("real held-out prints")}
    named.update({k: res[slug(k)] for k in ARMS})
    Path("results").mkdir(exist_ok=True)
    Path("results/metrics.json").write_text(json.dumps(named, indent=1))
    for k, v in named.items():
        print(k, {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items() if a != "per_image"})
