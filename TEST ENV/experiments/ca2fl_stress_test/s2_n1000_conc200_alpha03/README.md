# s2_n1000_conc200_alpha03

CA2FL with a server-side cache against CA2FL with client-side caches, under stress. Part of the CA2FL stress test
(see `../README.md` for the method).

| Setting | Value |
|---|---|
| Dataset / model | CIFAR-10, `cifar_cnn` (0.755 MB of weights) |
| Clients | 1000 |
| Training at once (concurrency) | 200 |
| Dirichlet alpha | 0.3 |
| Simulated time budget | 600 s |
| Local training | 2 epochs, batch 50, lr 0.03, momentum 0.9 |
| Both approaches | buffer K = 5, server_rate 0.5 (as in `approaches/ca2fl*.ipynb`) |
| Server work in the clock | yes, scale 1.0 (simulated s per real s of server work) |
| Seed | [1] |

![stress dashboard](stress_dashboard.png)

## All metrics

The last column is the client-cache value divided by the server-cache value.

| Metric | CA2FL (server cache) | CA2FL client cache | client / server |
|---|---|---|---|
| Final test accuracy (%) | 11.2 | 18.1 | 1.62x |
| Best test accuracy (%) | 11.2 | 23.7 | 2.13x |
| Final worst-10% client accuracy (%) | 0 | 6.69 |  |
| Simulated time budget (s) | 600 | 600 | 1x |
| Client updates processed | 19,490 | 37,713 | 1.93x |
| Aggregations (global versions) | 3,898 | 7,542 | 1.93x |
| Aggregations per simulated second | 6.5 | 12.6 | 1.93x |
| Updates processed per simulated second | 32.5 | 62.9 | 1.93x |
| Server time per aggregation, mean (ms) | 154 | 2.35 | 0.0153x |
| Server time per aggregation, p95 (ms) | 189 | 3.11 | 0.0164x |
| Server time per aggregation, max (ms) | 249 | 10.6 | 0.0426x |
| Server time per received update, mean (ms) | 30.7 | 0.57 | 0.0186x |
| Server compute, total (s) | 599 | 21.5 | 0.0359x |
| Server busy share of the run (%) | 99.8 | 3.58 | 0.0359x |
| Max aggregations per second the server can sustain | 6.51 | 351 | 53.9x |
| Receive queue, peak length (updates) | 121 | 3 | 0.0248x |
| Queue wait per update, mean (s) | 2.83 | 3.72e-05 | 1.31e-05x |
| Queue wait per update, p95 (s) | 3.38 | 0 | 0x |
| Staleness, mean (versions) | 39.6 | 39.7 | 1x |
| Staleness, p95 (versions) | 65 | 86 | 1.32x |
| Staleness, max (versions) | 171 | 290 | 1.7x |
| Update age when applied, mean (s) | 6.12 | 3.17 | 0.518x |
| Update age when applied, p95 (s) | 10.1 | 6.84 | 0.68x |
| Model size (MB) | 0.755 | 0.755 | 1x |
| Server algorithm state, peak (MB) | 760 | 1.51 | 0.00199x |
| Server algorithm state, peak (models) | 1,006 | 2 | 0.00199x |
| Server memory incl. receive queue, peak (MB) | 833 | 1.51 | 0.00181x |
| Client cache per client, max (MB) | 0 | 0.755 |  |
| Client caches, all clients (MB) | 0 | 755 |  |
| Clients holding a cache at the end | 0 | 1,000 |  |
| Client upload preparation per update, mean (ms) | 0.285 | 0.579 | 2.03x |
| Client local training per update, mean (ms) | 10.5 | 9.3 | 0.888x |
| Client overhead vs local training (%) | 2.73 | 6.22 | 2.28x |
| Upload per update (MB) | 0.755 | 0.755 | 1x |
| Uploaded in total (MB) | 14,720 | 28,482 | 1.93x |
| Total wall-clock run time of the simulation (s) | 917 | 594 | 0.648x |
| Simulated time to process CA2FL's update count (s) | 600 | 312 | 0.52x |

## Files

| File | Content |
|---|---|
| `stress_dashboard.png` | the figure above |
| `stress_metrics.csv` | the table above |
| `settings.yaml` | the exact settings |
| `raw/` | per-run metrics (one row per evaluation) and updates (one row per client update) |
| `logs/` | one log per run |
