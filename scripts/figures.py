"""Figures for the README: sample grid and the style/content trade-off."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from scripts.evaluate import ARMS, slug
from sdlora.evaluate import SUBJECTS

OUT = Path("assets")
OUT.mkdir(exist_ok=True)
m = json.loads(Path("results/metrics.json").read_text())

# 1. grid: rows = subjects, columns = arms
show_arms = ["SD 1.5, subject only", "SD 1.5 + 'ukiyo-e' in prompt", "LoRA 500 steps", "LoRA 2000 steps", "LoRA 2000 steps, no style words"]
rows = [0, 3, 6, 13, 18]
S = 200
grid = Image.new("RGB", (S * len(show_arms), S * len(rows)), "white")
for r, si in enumerate(rows):
    for c, arm in enumerate(show_arms):
        p = Path("runs/eval") / slug(arm) / f"{si:02d}_0.jpg"
        grid.paste(Image.open(p).resize((S, S)), (c * S, r * S))
fig, ax = plt.subplots(figsize=(len(show_arms) * 2.2, len(rows) * 2.2 + 0.6))
ax.imshow(grid)
ax.set_xticks([S * (i + 0.5) for i in range(len(show_arms))], [a.replace(", ", ",\n").replace(" + ", "\n+ ") for a in show_arms], fontsize=8)
ax.set_yticks([S * (i + 0.5) for i in range(len(rows))], [SUBJECTS[i].replace(" ", "\n", 2) for i in rows], fontsize=7.5)
ax.tick_params(length=0)
ax.xaxis.tick_top()
for s in ax.spines.values():
    s.set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "samples.jpg", dpi=130)
plt.close(fig)

# 2. trade-off: style vs content
fig, ax = plt.subplots(figsize=(6.8, 4.6))
for name in ARMS:
    v = m[name]
    col = "#888" if name.startswith("SD") else "#c0392b"
    ax.scatter(v["content"], v["style"], s=55, color=col, zorder=3)
    ax.annotate(name, (v["content"], v["style"]), xytext=(6, 4), textcoords="offset points", fontsize=8)
ax.axhline(m["real held-out prints"]["style"], color="#2e7d32", ls="--", lw=1)
ax.text(ax.get_xlim()[0], m["real held-out prints"]["style"], " real prints (held out)", va="bottom", fontsize=8, color="#2e7d32")
ax.set_xlabel("content: CLIP match to the subject text  →  keeps the prompt")
ax.set_ylabel("style: CLIP similarity to real ukiyo-e  →")
ax.grid(alpha=.3)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "style_vs_content.png", dpi=150)
plt.close(fig)

# 3. training loss
log = json.loads(Path("runs/lora/train_log.json").read_text())
import numpy as np
l = np.array(log["loss"])
k = 100
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(np.arange(len(l)), l, color="#ccc", lw=.5)
ax.plot(np.arange(k - 1, len(l)), np.convolve(l, np.ones(k) / k, "valid"), color="#c0392b")
ax.set_xlabel("step"); ax.set_ylabel("noise-prediction loss")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "loss.png", dpi=150)
print("ok")
