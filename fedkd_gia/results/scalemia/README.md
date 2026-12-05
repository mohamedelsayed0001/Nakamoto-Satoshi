# Scale-MIA (malicious server) vs our FedKD ViT-S student

Canonical results: DP (clip + Gaussian noise) is applied over the WHOLE student update
(backbone + head) as one flat vector, exactly as the real client does in `fedkd.py`, so
sigma is directly comparable to the honest-but-curious GradInversion sweep.

(The earlier `scalemia_pilot/` run, now removed, clipped+noised only the head's first layer,
which overstated the attacker's signal. These numbers replace it.)

Per file: `scalemia_<dataset>_<mode>.{json,png}`; mode = fedsgd (single exact gradient) or
fedkd (multi-step update, full student trained locally). Metric = mean best-match PSNR (dB)
over trials; batch 16, 512 bins, clip 4.0 (SF) / 2.0 (CIFAR).

Headline: undefended reconstruction is strong on State Farm (~20 dB, driver clearly visible)
and coarse on CIFAR-100 (~15 dB, 32px). Client-side DP at sigma>=1e-4 drops State Farm to the
~9 dB noise floor (defense works); on CIFAR the already-weak 32px reconstruction barely moves,
so both attack and defense are muted there.

## Stage-1 check: is the latent extraction itself correct? (added after review)

The `distinct_bin_rate` above is computed from the clean latents before noise, so it only shows samples
*can* be separated; it does not show the recovered latents are right. `attacks/malicious/scalemia_extraction_check.py`
measures extraction directly (CIFAR-100, fedsgd, batch 16, 3 trials = 48 samples per sigma, clip 2.0,
noise over the whole student update as in the real client), with no decoder involved:

| sigma | oracle bins: mean cos(z_rec, z_true), frac > 0.9 | realistic bins (found from noisy bias grads) | fc1 share of squared update norm |
|---|---|---|---|
| 0 | 0.993, 98% | 0.979, 98% | 1.3% |
| 1e-4 | -0.005, 0% | 0.063, 0% | 1.8% |
| 1e-3 | 0.001, 0% | 0.071, 0% | 1.6% |
| 1e-2 | -0.004, 0% | 0.065, 0% | 1.8% |

- Undefended, extraction is near-exact, so on CIFAR the ~14.7 dB ceiling is the decoder's (384-d latent -> 32px image), not extraction.
- Any sigma >= 1e-4 makes the recovered latents uncorrelated with the truth, so **no decoder, however good, can recover the image** from them.
- Caveat: the malicious layer receives only ~1-2% of the clip budget because the backbone gradient dominates. An adaptive
  attacker who makes fc1 dominate the update would raise its signal-to-noise; this check does not cover that case.
- `scalemia_run.py` gives the attacker oracle bin assignment (from z_true); the realistic variant above shows this
  makes no difference undefended (0.979 vs 0.993) and none under noise.
