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

### Re-check (v2): sign flips, chance level, signal-to-noise (`scalemia_extraction_check_v2.py`)

The mean cosine above can hide sign flips (the recovery divides by a noisy bias difference). v2 adds a
sign-agnostic |cos|, a sign fixed without z_true (sign that aligns with the aux mean latent), the cosine of
the weight-row difference alone (no division), and the per-sample signal/noise of that row.
Reference levels: cos between latents of *different* images = 0.395; a random 384-d vector gives |cos| ~0.04.

| sigma | mean cos | \|cos\| | sign-fixed | numerator only | weight-row SNR |
|---|---|---|---|---|---|
| 0 | 0.993 | 0.993 | 0.993 | 0.993 | - |
| 1e-5 | 0.198 | 0.548 | 0.547 | 0.548 | 0.88 |
| 3e-5 | 0.047 | 0.255 | 0.247 | 0.255 | 0.28 |
| 1e-4 | -0.022 | 0.108 | 0.094 | 0.108 | 0.098 |
| 1e-3 | 0.007 | 0.041 | 0.026 | 0.041 | 0.008 |
| 1e-2 | 0.000 | 0.031 | 0.010 | 0.031 | 0.001 |

- Sign flips mattered only at very small noise (1e-5). From 1e-4 the information itself is drowned (numerator
  alone ~0.1, far below the 0.395 different-image level); from 1e-3 it is indistinguishable from random.
- The transition is between 1e-5 and 1e-4, not at 1e-4.
- The one-step update here (norm ~0.26) is far below the clip C=2, so the noise sigma*C is ~8x larger than the
  signal's own scale suggests. An adaptive malicious server could inflate gradients to fill C (~8x) and make
  fc1 dominate the update instead of ~1.5% of its squared norm (~8x more); our rough, unmeasured estimate is
  ~60x more signal, i.e. SNR ~6 at sigma=1e-4 (recoverable), partial at 1e-3, likely still protected at 1e-2.
  The sigma=1e-4 result therefore holds against Scale-MIA as implemented, not against an adaptive attacker.
