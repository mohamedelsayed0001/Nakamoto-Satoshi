# Why CA2FL degrades in exp3_alpha01_conc50

In `exp3_alpha01_conc50` (CIFAR-10, Dirichlet alpha 0.1, 100 clients, **50 training at once**), CA2FL K=5
ended at 29.9% while FedBuff K=5 reached 63.5%. Both received exactly the same client updates (same clients,
order and staleness), so the gap comes only from how the server aggregates them.

**Explanation:** CA2FL moves the model by `server_rate x (h + calibration)` at every global step, where `h` is the
average of the latest cached update of all 100 clients. A cached update keeps being re-applied for about 20 steps,
and nothing discounts stale updates. At 50 concurrent clients updates arrive 3.5x more often and are 9.7 versions
stale (3.8 at 20 concurrent), so the information CA2FL applies is about 20 steps old instead of 13. With
`server_rate = 0.5` (chosen at 20 concurrent) the step is then too large for that delay: the model overshoots and
oscillates. FedBuff scales each delta by `1 / sqrt(1 + staleness)`, which shrinks its step automatically.

**Check:** the unchanged CA2FL run again, and two CA2FL variants, on the same exp3 settings and seed.

![CA2FL check](ca2fl_check.png)

| Run | Final acc (%) | Mean acc, 2nd half (%) | Worst-10% clients (%) | Final test loss | Accuracy jitter, 2nd half (pts) |
|---|---|---|---|---|---|
| FedBuff K=5 (original) | 63.45 | 59.96 | 43.25 | 1.146 | 2.09 |
| CA2FL K=5, server_rate 0.5 (original) | 29.85 | 32.87 | 4.76 | 2.103 | 3.42 |
| CA2FL K=5, server_rate 0.5 (rerun) | 35.80 | 30.95 | 12.58 | 1.857 | 4.01 |
| CA2FL K=5, server_rate 0.2 | 63.35 | 62.69 | 54.70 | 1.119 | 1.13 |
| CA2FL K=5, staleness-scaled deltas (server_rate 0.5) | **65.65** | **62.75** | 52.85 | **1.012** | 1.15 |

**Result:**
- The collapse reproduces: the rerun of the unchanged CA2FL oscillates around 31-33% again. Its final value differs
  from the original (GPU training is not bit-for-bit deterministic, and an unstable run amplifies small differences),
  so the second-half mean describes these runs better than the last evaluation.
- Both changes fix it: a smaller step recovers CA2FL to FedBuff's level, and scaling the deltas by staleness (keeping
  server_rate 0.5) does slightly better. Both stable CA2FL runs serve the worst-10% of clients much better than
  FedBuff (53-55% vs 43%), the advantage CA2FL was designed for.
- So the drop is a step-size / staleness limitation of CA2FL at high concurrency, not an implementation error.

> **Caution:** one seed per configuration. The collapse and its recovery are far larger than run-to-run noise;
> the 2-point gap between the stable CA2FL variants and FedBuff is not.

## Files

| File | Content |
|---|---|
| `ca2fl_check.png` | accuracy and test loss over time, final accuracy |
| `summary.csv` | the table above, with more columns |
| `raw/` | metrics and updates CSVs of the two variants |
| `logs/` | one log per variant |
| `../exp3_ca2fl_rerun/raw/` | the unchanged CA2FL rerun |
| `../exp3_alpha01_conc50/raw/` | the original CA2FL and FedBuff runs |

Made with `../run_ca2fl_check.py` (on Colab, T4) and `../make_ca2fl_check_report.py`.
