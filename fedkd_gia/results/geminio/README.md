# Geminio (VLM-targeted malicious-server GIA) vs our FedKD ViT-S student

**Result: NEGATIVE — the attack does not reconstruct through our ViT-S student, even
undefended and at full attack strength.**

Geminio (ICCV 2025) is a malicious-server gradient-inversion attack: the server crafts a
CLIP-guided classifier head so that the shared gradient leaks images matching a natural-language
query, then runs an optimization-based inversion (the paper uses HFGradInv via the `breaching`
framework) to recover them.

We evaluated it against our real FedKD student — a timm `vit_small_patch16_224` backbone + a
Geminio-style 3-layer head (384->256->64->100) — on CIFAR-100, two independent ways:

1. **Self-contained runner** (`attacks/malicious/geminio_run.py`): gradient-matching inversion
   (cosine + TV) we wrote. It matched the crafted-head gradients to ~0.98 cosine but produced
   pure noise (~8 dB) through the ViT-S. Head-only gradient matching is under-determined for a
   ViT backbone.

2. **The paper's actual engine** (`attacks/malicious/geminio_breaching.py`): the vendored
   `breaching` optimization attacker configured as HFGradInv — dyna-layer cosine objective,
   TV + group regularization (priors engage at iter 3000), patterned init, soft-signed Adam,
   **24,000 iterations**, batch 4, no defense (sigma=0). timm fused attention disabled so the
   double-backward through ViT attention works.

Both fail. This file holds run (2).

## The data (`geminio_breaching_cifar100_s0.0.{json,png}`, `hfgradinv_trajectory.txt`)

`mean_psnr = 11.90 dB` — barely above the ~10.5 dB noise floor; a real reconstruction is
18-25+ dB. The grid PNG shows recognizable true images (top row) against pure colored confetti
(bottom row).

The optimization trajectory is the diagnostic: the reconstruction loss drops once (200 -> 100
by iter 4001) then **flatlines at ~100.1 for the remaining 20,000 iterations** — it never
descends below 100. Task loss stays at ~4.6 = ln(100), i.e. the output is uniform over the 100
classes: the gradient-matching objective has no usable signal to pull the image toward.

```
It:     1 | Rec. loss 200.89 | Task loss 4.62
It:  4001 | Rec. loss 100.26 | Task loss 4.61
It:  8001 | Rec. loss 100.17 | Task loss 4.61
It: 12001 | Rec. loss 100.21 | Task loss 4.62
It: 16001 | Rec. loss 100.17 | Task loss 4.60
It: 20001 | Rec. loss 100.14 | Task loss 4.61
It: 24000 | Rec. loss 100.12 | Task loss 4.61
```

(Runtime ~70 min on a Kaggle T4; eager attention + double-backward is the cost. The
"Optimal candidate solution with rec. loss 0.1350" line is breaching's internal per-candidate
cosine score on the selected seed, not the full reconstruction loss above.)

## Interpretation

Our FedKD ViT-S student resists Geminio-class optimization-based gradient inversion **even
with no defense applied and even at full 24k-iteration attack strength**. The attack is
effective in the paper against CNN/ViT-B backbones with simpler classifier structure; against
our deep ViT-S the head-gradient signal does not back-propagate into a recoverable image prior.

Because sigma=0 already yields noise, no DP sweep was run for Geminio — there is nothing for a
defense to protect against here. (For the malicious-server attack that *does* work on our
student, with a DP sweep, see `../scalemia/`.)

## No sigma-convention caveat needed

We had flagged that breaching's native client DP (`local_diff_privacy`: per-example clip +
Gaussian) uses a different convention from Scale-MIA's clip-whole-update-then-add. That caveat
is moot: with the attack failing at sigma=0, the DP axis was never exercised.
