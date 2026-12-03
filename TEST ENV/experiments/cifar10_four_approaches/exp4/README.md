# exp4: CA2FL with client-side caches

CA2FL with the cache moved from the server to the clients (`image.png`, implemented in
`../../../approaches/ca2fl_client_cache.ipynb`), run on the exp3 settings and compared with the four exp3 runs.

CIFAR-10, 100 clients, 50 training at once, Dirichlet alpha = 0.1,
1000 simulated seconds, seeds [1]. Approaches: Sync FedAvg, FedAsync, FedBuff K=5, CA2FL K=5, CA2FL client cache K=5.
All other settings are in `settings.yaml` (a copy of `settings_exp4.yaml`, same values and settings fingerprint as
`settings_exp3_alpha01_conc50.yaml`). The first four rows are the exp3 results, copied into `raw/`; only
`ca2fl_client_cache` was run here (Colab, T4, 2026-12-03).

![key metrics](key_metrics.png)

| approach | Final accuracy (%) | Worst-10% clients (%) | Time to 57.1% (s) | Updates | Mean staleness |
|---|---|---|---|---|---|
| Sync FedAvg | 29.05 | 6.34 | never (0/1) | 400 | 0.0 |
| FedAsync | 57.40 | 32.66 | 800 (1/1) | 7349 | 48.48 |
| FedBuff K=5 | 63.45 | 43.25 | 521 (1/1) | 7349 | 9.69 |
| CA2FL K=5 | 29.85 | 4.76 | never (0/1) | 7349 | 9.69 |
| CA2FL client cache K=5 | 32.30 | 13.85 | never (0/1) | 7349 | 9.69 |

## Is the algorithm correct?

Yes. Each client keeps its last update `h_i` and uploads `y_i = Delta_i - h_i`; the server keeps only the average
`h` and the running sum of the `y_i`. Then:

* `v = h + (sum of y_i) / |S|` is exactly CA2FL's calibrated step `h + mean over S of (Delta_i - h_i)`.
* `h += (sum of y_i) / N` keeps `h` equal to the average of all client caches, without the server storing them.

So as long as no client appears twice in one buffer, the global models are the same as server-side CA2FL. If a
client does appear twice, its two uploads telescope to `Delta_new - h_old` and `|S|` counts it once; `h` still stays
exactly the average of the client caches.

Points to fix in the pseudocode: `S_1 = {}` is missing from the initialisation, the first broadcast to `M_c` clients
is not shown, the client's `t` is the version it trained on (not the server's `t`), and `Delta` names both the
server's running sum and a client's update. The method assumes every upload arrives: a lost upload leaves the
client's cache out of step with `h`.

## Result

| Check | Server-side CA2FL | Client-side CA2FL |
|---|---|---|
| Client updates (who, when, how stale) | 7,349 | identical, update for update |
| Buffers with the same client twice | 0 of 1,469 | 0 of 1,469 |
| Final accuracy (%) | 29.85 (rerun: 35.80) | 32.30 |
| Mean accuracy, second half (%) | 32.87 (rerun: 30.95) | 28.58 |
| Server memory (models held) | 106 (80 MB) | 7 (5.3 MB) |
| Server time per update (ms) | 3.97 | 0.56 |

- **Accuracy: the same as CA2FL.** Same schedule, no repeated clients, so the two runs differ only through GPU
  nondeterminism, which an unstable run amplifies: 32.3% lies between the two server-side runs (29.9% and 35.8%).
  It inherits CA2FL's collapse at 50 concurrent clients with `server_rate = 0.5`
  (see `../exp3_ca2fl_check/`); moving the cache does not change the step, so it does not fix that.
- **Cost: much cheaper for the server.** It holds `h`, the running sum and the 5 buffered updates (7 models)
  instead of 100 client caches plus `h` and the buffer (106 models), and aggregates 7x faster. It only needs the
  sum of the uploads, so it is compatible with secure aggregation. Each client stores one extra model;
  communication is unchanged.

> **Caution:** one seed. The 2-6 point differences between the three CA2FL runs are run-to-run noise of an
> unstable configuration, not an effect of where the cache lives.

## Files

| File | Content |
|---|---|
| `key_metrics.png`, `key_metrics.csv` | the most important metrics in one figure, and the numbers behind it |
| `comparison_summary.csv` | final accuracy and loss, mean ± std over seeds |
| `comparison_additional_metrics.csv` | fairness, time and updates to reach a target, staleness, participation |
| `comparison_cost.csv` | server time, server memory, data sent |
| `comparison_*.png` | the standard comparison plots |
| `compare.ipynb` | the comparison notebook, executed on this experiment |
| `raw/` | every per-seed `_metrics.csv` and `_updates.csv`, for later cross-experiment comparisons |
| `logs/` | the log of the client-side CA2FL job |
| `image.png` | the algorithm |
| `ca2fl_client_cache.ipynb` | copy of the approach notebook (Colab copies it into the project) |
| `colab_run_exp4.ipynb` | runs the job and builds this report on Colab; CIFAR-10 is cached on Drive in `FL data/` |
| `run_exp4.py`, `make_report.py` | the job and the report (self-contained, so they also work with the older Drive copy) |
