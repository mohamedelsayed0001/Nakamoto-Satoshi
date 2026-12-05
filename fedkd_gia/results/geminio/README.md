# Geminio (VLM-targeted malicious-server GIA) vs our FedKD ViT-S student

**Result: on our FedKD ViT-S, Geminio isolates the target sample as designed, but HFGradInv cannot
reconstruct it. Target PSNR is noise and indistinguishable from the random-head baseline (9.43 vs 9.25 dB).
No DP sweep was run: the undefended attack already yields noise, so there is nothing for DP to reduce.**

## Geminio vs baseline, same victim batch (CIFAR-100, B=16, no defense, 24k HFGradInv iterations)

| | Geminio (CLIP-crafted head) | Baseline (random head) |
|---|---|---|
| target share of batch loss (uniform = 0.0625) | **0.960** | 0.064 |
| cos(full-batch grad, target-only grad) | **0.999** | 0.268 |
| **target PSNR** | **9.43 dB** | 9.25 dB |
| mean best-match PSNR | 13.66 dB | 11.54 dB |
| final objective (iter 24k) | 100.08 | 100.12 |

Files: `{geminio,baseline}_cifar100_b16_s0.0.{json,png}` and `..._trajectory.txt`.

## Geminio result (CIFAR-100, B=16, no defense, 24k HFGradInv iterations)

`geminio_cifar100_b16_s0.0.{json,png}`, `..._trajectory.txt`. Target = a "boy" test image
(CLIP within-batch match p = 0.955 for "Any human faces?").

| | value |
|---|---|
| target share of batch loss (uniform = 0.0625) | **0.960** |
| cos(full-batch gradient, target-only gradient) | **0.999** |
| target PSNR (headline) | **9.43 dB** (noise) |
| mean best-match PSNR over the batch | 13.66 dB |

**Targeting works, inversion does not.** The crafted head does exactly what Geminio claims: the
shared update is essentially the target's gradient alone (cos 0.999), i.e. the 16-image batch is
reduced to a single-image problem. HFGradInv still cannot invert that single-image gradient through
our ViT-S: the objective drops 200 -> ~100 by iter 4k and then stays flat to 24k, and all
reconstructions are noise (one slot shows faint blotches in the target's colours, which PSNR does not
register). So on our student the bottleneck is inverting the ViT, not separating the batch.
Mean PSNR is higher than target PSNR because noise images match the flat, low-texture batch images
(sky, sunset) better than the target. Runtime ~3.5 h on a T4 (~0.5 s/iter at B=16, eager attention).

Geminio (ICCV 2025) is a malicious-server attack in two steps:
1. **Craft**: the server trains the classifier head so that, in any batch, samples matching a
   natural-language query (scored by CLIP) dominate the gradient
   (`main_geminio-imagenet.py`: CLIP ViT-L/14, loss = mean(normalised CE x (1 - softmax(sim x 100))),
   Adam, batch 16, 5 epochs).
2. **Invert**: HFGradInv (via the `breaching` framework) reconstructs the batch from the shared
   gradient; the query-matching sample is the one expected to come back.

Runner: `attacks/malicious/geminio_breaching.py` (our timm ViT-S backbone + Geminio's 3-layer head).

## Correction to the earlier write-up (commit 7a37a8a)

The first full run here was reported as "Geminio fails on ViT-S". **That was wrong:**

- **No malicious head was used.** The runner never crafted the head; the model had a random head and
  breaching ran with an honest-but-curious server. That is the paper's *baseline* (untargeted
  HFGradInv), not Geminio. Its files are now named `randomhead_pilot_b4_*`.
- **The batch had no query-matching sample** and was scored only by mean PSNR, so it could not have
  measured Geminio's targeted leakage anyway.
- **Task loss approx 4.6 = ln(100) is not evidence of anything.** It is just the cross-entropy of an
  untrained 100-class head on any input; it says nothing about whether the reconstruction objective has signal.

What that pilot does show (narrowly): **untargeted HFGradInv, batch 4, random head, no defense, 24k
iterations, does not reconstruct CIFAR-100 through our ViT-S** — mean best-match PSNR 11.90 dB (noise is
~10.5 dB), and the logged objective stops improving after iter ~4k (200 -> ~100.1, flat to 24k).

Caveat that also applies to the new runs: HFGradInv's objective (`dyna-layer-rand-cosine-similarity`,
start 100 -> min_start 25) was tuned for ResNets. Our model has 156 parameter tensors, so the first ~24
(patch embedding and early blocks, the most pixel-informative) are never matched. We keep the paper's
attack configuration unchanged for faithfulness and note it as a limitation.

## Corrected experiment (in progress)

Same victim batch for both arms, B = 16, CIFAR-100 test set: slot 1 = the person-class image
(baby/boy/girl/man/woman) that best matches the query "Any human faces?" under CLIP (one of the paper's
queries); slots 2-16 = non-person images.

| arm | head | what it measures |
|---|---|---|
| `geminio_*` | CLIP-crafted for "Any human faces?" | Geminio |
| `baseline_*` | random (paper's `--baseline`) | untargeted HFGradInv on the same batch |

Metrics per arm: **target PSNR** (best reconstruction vs the target image; the headline), mean
best-match PSNR over the batch, and a pre-inversion mechanism check: the target's share of the batch
loss and cos(full-batch gradient, target-only gradient). If crafting works these jump for the Geminio
arm (uniform share = 1/16 = 0.0625). A DP sweep follows only if the undefended Geminio arm reconstructs.
