"""Paired comparison of every LoRA setting against plain prompting, with bootstrap intervals.

Same 20 subjects and seeds in every arm, so each LoRA image is compared with the prompt-only
image of the same subject and seed; subjects are resampled (both seeds move together).
Writes results/vs_prompting_ci.json and assets/vs_prompting.png.
"""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

m = json.load(open("results/metrics.json"))
BASE = "SD 1.5 + 'ukiyo-e' in prompt"
rng = np.random.default_rng(0)
out = {}
for arm in m:
    if arm in ("real held-out prints", BASE):
        continue
    files = [f.split(".")[0] for f in m[arm]["per_image"]["file"]]
    assert files == [f.split(".")[0] for f in m[BASE]["per_image"]["file"]]
    subj = np.array([int(f.split("_")[0]) for f in files])
    for k in ("style", "content"):
        d = np.array(m[arm]["per_image"][k]) - np.array(m[BASE]["per_image"][k])
        boots = [np.concatenate([d[subj == u] for u in rng.choice(np.unique(subj), len(np.unique(subj)))]).mean()
                 for _ in range(5000)]
        out.setdefault(arm, {})[k] = [round(float(d.mean()), 4), *[round(float(x), 4) for x in np.percentile(boots, [2.5, 97.5])]]
json.dump(out, open("results/vs_prompting_ci.json", "w"), indent=1)

arms = ["LoRA 500 steps", "LoRA 1000 steps", "LoRA 2000 steps", "LoRA 2000 steps, strength 0.6"]
fig, axs = plt.subplots(1, 2, figsize=(9, 2.9), sharey=True)
for ax, k, title, col in [(axs[0], "style", "Style (closer to real prints) →", "#c0392b"),
                          (axs[1], "content", "Content (matches the subject) →", "#2f6fdd")]:
    for i, a in enumerate(arms):
        mu, lo, hi = out[a][k]
        ax.plot([lo, hi], [i, i], color=col, lw=2)
        ax.scatter([mu], [i], color=col, zorder=3, s=36)
    ax.axvline(0, color="grey", lw=1, ls="--")
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_xlabel("difference vs. SD 1.5 + 'ukiyo-e' in prompt (CLIP)", fontsize=8.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", alpha=.3)
axs[0].set_yticks(range(len(arms)), arms, fontsize=9)
axs[0].invert_yaxis()
fig.text(0.01, 0.01, "Dots: mean over 40 images (20 subjects × 2 seeds). Lines: 95% bootstrap interval, resampling subjects.",
         fontsize=7.5, color="#555")
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig("assets/vs_prompting.png", dpi=150)
