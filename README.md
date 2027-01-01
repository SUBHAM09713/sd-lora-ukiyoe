# Teaching Stable Diffusion the ukiyo-e style on a 4 GB laptop GPU: is a LoRA better than just asking?

[![tests](https://github.com/SUBHAM09713/sd-lora-ukiyoe/actions/workflows/tests.yml/badge.svg)](https://github.com/SUBHAM09713/sd-lora-ukiyoe/actions/workflows/tests.yml)

I fine-tuned Stable Diffusion 1.5 with a **LoRA** (3.2 M trainable parameters) on 1,009 Japanese **ukiyo-e woodblock prints**. It used a laptop RTX 3050 with 4 GB of memory: **18 minutes, 1.9 GB peak VRAM**.

Most LoRA write-ups stop at "look, it works". But Stable Diffusion already knows ukiyo-e, so the real question is whether the LoRA beats simply typing *"in the style of a ukiyo-e woodblock print"*. I measured that, plus what the extra style costs and whether the model copies its training prints.

![Samples: five subjects, five settings](assets/samples.jpg)

*Same subject, same seed, in every column. Subjects were never in the training captions: a railway station, an astronaut, a city skyline, a robot, a rice farmer.*

## Results

| Setting | Style ↑ | Looks like ukiyo-e (CLIP zero-shot) | Content ↑ | Closest training print (mean / max) |
|---|---|---|---|---|
| Real ukiyo-e prints, held out (reference) | 0.795 | 91% | n/a | 0.845 / n/a |
| SD 1.5, subject only | 0.350 | 0% | **0.343** | 0.470 / 0.628 |
| SD 1.5 + "ukiyo-e" in prompt | 0.725 | 94% | 0.278 | 0.764 / 0.892 |
| LoRA, 500 steps | 0.725 | 92% | 0.276 | 0.768 / 0.887 |
| LoRA, 1000 steps | 0.757 | **99%** | 0.262 | 0.789 / 0.871 |
| **LoRA, 2000 steps** | **0.774** | **99%** | 0.262 | 0.800 / 0.888 |
| LoRA, 2000 steps, strength 0.6 | 0.748 | 97% | 0.267 | 0.782 / 0.882 |
| LoRA, 2000 steps, prompt *without* the style words | 0.374 | 0% | 0.346 | 0.487 / 0.650 |

![LoRA vs prompting, with 95% intervals](assets/vs_prompting.png)

What the numbers say:

1. **Prompting alone does most of the work.** Adding the style words moves the style score from 0.35 to 0.73. The LoRA adds a further **+0.05** at 2,000 steps (95% interval +0.03 to +0.08). That's real, and it closes about 70% of the remaining gap to real prints (0.795).
2. **500 steps is not enough.** At 500 steps the LoRA is indistinguishable from prompting. The effect appears between 500 and 1,000 steps.
3. **Style costs content.** Every setting that is more ukiyo-e matches the subject text a little less (−0.017 at 2,000 steps, interval −0.027 to −0.008). You can see it in the samples. The "robot reading a book" turns into a woman in a kimono in *every* ukiyo-e setting, prompting included. The style words pull the model towards the people-in-kimono prints that dominate the training data. Strength 0.6 is a middle point on this trade-off.
4. **The LoRA only switches on with its phrase.** Without the style words, the LoRA model draws photos just like plain SD (style 0.37 vs 0.35). I trained every caption with the same style phrase, and that phrase is what the LoRA latched onto.
5. **No sign of copying.** No generated image is closer than 0.89 (CLIP cosine similarity) to any of the 1,009 training prints. For comparison, real held-out prints sit 0.85 from their closest training print on average. The LoRA does not raise the maximum above what prompting alone gives (0.888 vs 0.892). CLIP similarity is a coarse copy detector, so this rules out near-duplicates, not small borrowed details.

## How it works

| Step | What |
|---|---|
| Data | [WikiArt ukiyo-e subset](https://huggingface.co/datasets/adrianrm/wikiart-style-ukiyo-e): 1,167 prints, 4 exact duplicates removed, centre-cropped to 512 px. 12% held out by hash (154 prints) and used only to define "the style" for scoring. |
| Captions | Florence-2 describes each print's *content* ("two women in kimono sitting on a rock"). I append one fixed style phrase, so the LoRA learns style, not subjects. |
| Fitting in 4 GB | VAE latents and text embeddings are computed once and cached (both horizontal flips). During training only the fp16 UNet is on the GPU, with gradient checkpointing. LoRA rank 16 on the attention projections, trained in fp32, with 8-bit AdamW. |
| Training | 2,000 steps, batch 1, learning rate 1e-4 with warm-up and cosine decay. Checkpoints at 500, 1,000 and 2,000 steps. |
| Evaluation | 20 subjects × 2 seeds × 7 settings = 280 images (DPM-Solver, 25 steps, CFG 7). Scored with CLIP ViT-B/32 (LAION-2B), a model not used in training. **Style**: cosine similarity to the centroid of the held-out real prints (leave-one-out for the prints themselves). **Content**: similarity to the subject text *without* style words. Intervals come from a paired bootstrap over subjects. |

![Training loss](assets/loss.png)

The diffusion loss is noisy by nature (each step uses a random noise level), so the curve is flat. It says little about how strongly the style has been learned, which is why the evaluation above matters.

## Limitations

- **CLIP is the judge.** CLIP scores track "looks like ukiyo-e" but aren't human judgement. The samples grid is there so you can check them yourself.
- **One style, one run, one seed for training.** I did not tune the rank, learning rate or captions.
- **The data comes from WikiArt**, where images are for non-commercial research use. Some ukiyo-e-style prints from the 20th century may still be under copyright. For that reason I publish code, scores and figures, but not the training images or the LoRA weights. The weights take 18 minutes to rebuild with the commands below.

## Run it

```bash
pip install -r requirements.txt
python scripts/prepare.py path/to/wikiart-style-ukiyo-e.parquet   # crop + split
python scripts/caption.py                                          # Florence-2 captions (needs transformers >= 5)
python -m sdlora.train cache && python -m sdlora.train train --steps 2000
python scripts/evaluate.py         # 280 images + CLIP scores -> results/metrics.json
python scripts/compare.py          # intervals vs prompting
python scripts/figures.py
```

### Problems I hit

- **Offline mode.** `diffusers` can't guess the LoRA file name without internet, so it is now given explicitly.
- **Wrong files downloaded.** My first download silently skipped the UNet weights (an `--include` filter was ignored). Training failed instantly; I re-downloaded.
- **Scoring model format.** The open_clip weights weren't cached, but the same LAION CLIP was cached in transformers format, so scoring uses that.
- **Memory.** Keeping the VAE and text encoder off the GPU during training is what makes 4 GB enough.
