# s1_n500_conc100_alpha05

CA2FL with a server-side cache (recomputing `h` from all caches, and updating it incrementally) against CA2FL with
client-side caches, under stress. Part of the CA2FL stress test (see the stress test's `README.md` for the method).

| Setting | Value |
|---|---|
| Dataset / model | CIFAR-10, `cifar_cnn` (0.755 MB of weights) |
| Clients | 500 |
| Training at once (concurrency) | 100 |
| Dirichlet alpha | 0.5 |
| Simulated time budget | 600 s |
| Local training | 2 epochs, batch 50, lr 0.03, momentum 0.9 |
| All approaches | buffer K = 5, server_rate 0.5 (as in `approaches/ca2fl*.ipynb`) |
| Server work in the clock | yes, scale 1.0 (simulated s per real s of server work) |
| Seed | [1] |

![stress dashboard](stress_dashboard.png)

## All metrics

The ratio columns divide each variant's value by the original CA2FL's.

| Metric | CA2FL (server cache) | CA2FL incremental h (server cache) | CA2FL client cache | CA2FL incremental h (server cache) / CA2FL | CA2FL client cache / CA2FL |
|---|---|---|---|---|---|
| Final test accuracy (%) | 16.6 | 12.2 | 9.7 | 0.732x | 0.584x |
| Best test accuracy (%) | 19.1 | 20.5 | 20.2 | 1.08x | 1.06x |
| Final worst-10% client accuracy (%) | 4.78 | 2.33 | 0.308 | 0.488x | 0.0644x |
| Simulated time budget (s) | 600 | 600 | 600 | 1x | 1x |
| Client updates processed | 15,515 | 15,542 | 15,579 | 1x | 1x |
| Aggregations (global versions) | 3,103 | 3,108 | 3,115 | 1x | 1x |
| Aggregations per simulated second | 5.17 | 5.18 | 5.19 | 1x | 1x |
| Updates processed per simulated second | 25.9 | 25.9 | 26 | 1x | 1x |
| Server time per aggregation, mean (ms) | 47.6 | 3.71 | 1.61 | 0.078x | 0.0338x |
| Server time per aggregation, p95 (ms) | 52.4 | 4.36 | 1.91 | 0.0831x | 0.0364x |
| Server time per aggregation, max (ms) | 91.3 | 7.41 | 3.49 | 0.0812x | 0.0383x |
| Server time per received update, mean (ms) | 9.52 | 0.744 | 0.4 | 0.0782x | 0.042x |
| Server compute, total (s) | 148 | 11.6 | 6.23 | 0.0783x | 0.0422x |
| Server busy share of the run (%) | 24.6 | 1.93 | 1.04 | 0.0783x | 0.0422x |
| Max aggregations per second the server can sustain | 21 | 269 | 500 | 12.8x | 23.8x |
| Receive queue, peak length (updates) | 6 | 2 | 2 | 0.333x | 0.333x |
| Queue wait per update, mean (s) | 0.00581 | 3.16e-05 | 6.13e-06 | 0.00545x | 0.00106x |
| Queue wait per update, p95 (s) | 0.0377 | 0 | 0 | 0x | 0x |
| Staleness, mean (versions) | 19.7 | 19.7 | 19.7 | 1x | 1x |
| Staleness, p95 (versions) | 43 | 43 | 43 | 1x | 1x |
| Staleness, max (versions) | 255 | 268 | 268 | 1.05x | 1.05x |
| Update age when applied, mean (s) | 3.85 | 3.85 | 3.83 | 1x | 0.996x |
| Update age when applied, p95 (s) | 8.32 | 8.4 | 8.37 | 1.01x | 1.01x |
| Model size (MB) | 0.755 | 0.755 | 0.755 | 1x | 1x |
| Server algorithm state, peak (MB) | 382 | 382 | 1.51 | 1x | 0.00395x |
| Server algorithm state, peak (models) | 506 | 506 | 2 | 1x | 0.00395x |
| Server memory incl. receive queue, peak (MB) | 382 | 382 | 1.51 | 1x | 0.00395x |
| Client cache per client, max (MB) | 0 | 0 | 0.755 |  |  |
| Client caches, all clients (MB) | 0 | 0 | 378 |  |  |
| Clients holding a cache at the end | 0 | 0 | 500 |  |  |
| Client upload preparation per update, mean (ms) | 0.203 | 0.195 | 1.09 | 0.963x | 5.37x |
| Client local training per update, mean (ms) | 14 | 12.7 | 12.9 | 0.912x | 0.926x |
| Client overhead vs local training (%) | 1.45 | 1.53 | 8.43 | 1.05x | 5.8x |
| Upload per update (MB) | 0.755 | 0.755 | 0.755 | 1x | 1x |
| Uploaded in total (MB) | 11,718 | 11,738 | 11,766 | 1x | 1x |
| Total wall-clock run time of the simulation (s) | 447 | 289 | 303 | 0.648x | 0.679x |
| Simulated time to process CA2FL's update count (s) | 600 | 599 | 597 | 0.998x | 0.996x |

## Files

| File | Content |
|---|---|
| `stress_dashboard.png` | the figure above |
| `stress_metrics.csv` | the table above |
| `settings.yaml` | the exact settings |
| `raw/` | per-run metrics (one row per evaluation) and updates (one row per client update) |
| `logs/` | one log per run |
