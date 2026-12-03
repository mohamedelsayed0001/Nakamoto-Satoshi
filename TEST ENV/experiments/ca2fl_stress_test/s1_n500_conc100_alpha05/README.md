# s1_n500_conc100_alpha05

CA2FL with a server-side cache against CA2FL with client-side caches, under stress. Part of the CA2FL stress test
(see `../README.md` for the method).

| Setting | Value |
|---|---|
| Dataset / model | CIFAR-10, `cifar_cnn` (0.755 MB of weights) |
| Clients | 500 |
| Training at once (concurrency) | 100 |
| Dirichlet alpha | 0.5 |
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
| Final test accuracy (%) | 10.3 | 14.4 | 1.4x |
| Best test accuracy (%) | 19.3 | 23.9 | 1.24x |
| Final worst-10% client accuracy (%) | 0.112 | 3.28 | 29.3x |
| Simulated time budget (s) | 600 | 600 | 1x |
| Client updates processed | 15,410 | 15,569 | 1.01x |
| Aggregations (global versions) | 3,082 | 3,113 | 1.01x |
| Aggregations per simulated second | 5.14 | 5.19 | 1.01x |
| Updates processed per simulated second | 25.7 | 25.9 | 1.01x |
| Server time per aggregation, mean (ms) | 78.5 | 2.11 | 0.0268x |
| Server time per aggregation, p95 (ms) | 97.9 | 2.72 | 0.0278x |
| Server time per aggregation, max (ms) | 120 | 5.73 | 0.0478x |
| Server time per received update, mean (ms) | 15.7 | 0.521 | 0.0332x |
| Server compute, total (s) | 242 | 8.1 | 0.0335x |
| Server busy share of the run (%) | 40.3 | 1.35 | 0.0335x |
| Max aggregations per second the server can sustain | 12.7 | 384 | 30.1x |
| Receive queue, peak length (updates) | 9 | 2 | 0.222x |
| Queue wait per update, mean (s) | 0.0162 | 1.17e-05 | 0.000721x |
| Queue wait per update, p95 (s) | 0.07 | 0 | 0x |
| Staleness, mean (versions) | 19.7 | 19.7 | 1x |
| Staleness, p95 (versions) | 43 | 43 | 1x |
| Staleness, max (versions) | 264 | 272 | 1.03x |
| Update age when applied, mean (s) | 3.87 | 3.84 | 0.991x |
| Update age when applied, p95 (s) | 8.48 | 8.39 | 0.99x |
| Model size (MB) | 0.755 | 0.755 | 1x |
| Server algorithm state, peak (MB) | 382 | 1.51 | 0.00395x |
| Server algorithm state, peak (models) | 506 | 2 | 0.00395x |
| Server memory incl. receive queue, peak (MB) | 383 | 1.51 | 0.00394x |
| Client cache per client, max (MB) | 0 | 0.755 |  |
| Client caches, all clients (MB) | 0 | 378 |  |
| Clients holding a cache at the end | 0 | 500 |  |
| Client upload preparation per update, mean (ms) | 0.277 | 0.533 | 1.92x |
| Client local training per update, mean (ms) | 16.2 | 14.3 | 0.883x |
| Client overhead vs local training (%) | 1.71 | 3.72 | 2.18x |
| Upload per update (MB) | 0.755 | 0.755 | 1x |
| Uploaded in total (MB) | 11,638 | 11,758 | 1.01x |
| Total wall-clock run time of the simulation (s) | 576 | 319 | 0.554x |
| Simulated time to process CA2FL's update count (s) | 600 | 594 | 0.991x |

## Files

| File | Content |
|---|---|
| `stress_dashboard.png` | the figure above |
| `stress_metrics.csv` | the table above |
| `settings.yaml` | the exact settings |
| `raw/` | per-run metrics (one row per evaluation) and updates (one row per client update) |
| `logs/` | one log per run |
