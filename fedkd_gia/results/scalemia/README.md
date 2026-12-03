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
