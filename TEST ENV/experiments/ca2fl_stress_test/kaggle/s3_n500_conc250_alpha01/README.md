# s3_n500_conc250_alpha01

CA2FL with a server-side cache (recomputing `h` from all caches, and updating it incrementally) against CA2FL with
client-side caches, under stress. Part of the CA2FL stress test (see the stress test's `README.md` for the method).

| Setting | Value |
|---|---|
| Dataset / model | CIFAR-10, `cifar_cnn` (0.755 MB of weights) |
| Clients | 500 |
| Training at once (concurrency) | 250 |
| Dirichlet alpha | 0.1 |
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
| Final test accuracy (%) | 9.95 | 9.95 | 10.4 | 1x | 1.05x |
| Best test accuracy (%) | 11.2 | 11.2 | 11.2 | 1x | 1x |
| Final worst-10% client accuracy (%) | 0 | 0 | 0 |  |  |
| Simulated time budget (s) | 600 | 600 | 600 | 1x | 1x |
| Client updates processed | 41,065 | 44,633 | 44,716 | 1.09x | 1.09x |
| Aggregations (global versions) | 8,213 | 8,926 | 8,943 | 1.09x | 1.09x |
| Aggregations per simulated second | 13.7 | 14.9 | 14.9 | 1.09x | 1.09x |
| Updates processed per simulated second | 68.4 | 74.4 | 74.5 | 1.09x | 1.09x |
| Server time per aggregation, mean (ms) | 63.8 | 4.5 | 2.05 | 0.0705x | 0.0321x |
| Server time per aggregation, p95 (ms) | 95.7 | 6.06 | 2.66 | 0.0634x | 0.0278x |
| Server time per aggregation, max (ms) | 142 | 15.8 | 26.1 | 0.112x | 0.184x |
| Server time per received update, mean (ms) | 12.8 | 0.902 | 0.494 | 0.0707x | 0.0387x |
| Server compute, total (s) | 524 | 40.3 | 22.1 | 0.0768x | 0.0421x |
| Server busy share of the run (%) | 87.4 | 6.71 | 3.68 | 0.0768x | 0.0421x |
| Max aggregations per second the server can sustain | 15.7 | 222 | 405 | 14.2x | 25.9x |
| Receive queue, peak length (updates) | 82 | 4 | 4 | 0.0488x | 0.0488x |
| Queue wait per update, mean (s) | 0.247 | 1.56e-04 | 3.40e-05 | 0.00063x | 0.000137x |
| Queue wait per update, p95 (s) | 0.955 | 0.00106 | 0 | 0.00111x | 0x |
| Staleness, mean (versions) | 49.6 | 49.6 | 49.6 | 1x | 1x |
| Staleness, p95 (versions) | 109 | 113 | 113 | 1.04x | 1.04x |
| Staleness, max (versions) | 631 | 689 | 691 | 1.09x | 1.1x |
| Update age when applied, mean (s) | 3.64 | 3.35 | 3.34 | 0.92x | 0.919x |
| Update age when applied, p95 (s) | 8.03 | 7.59 | 7.57 | 0.946x | 0.943x |
| Model size (MB) | 0.755 | 0.755 | 0.755 | 1x | 1x |
| Server algorithm state, peak (MB) | 382 | 382 | 1.51 | 1x | 0.00395x |
| Server algorithm state, peak (models) | 506 | 506 | 2 | 1x | 0.00395x |
| Server memory incl. receive queue, peak (MB) | 384 | 382 | 1.51 | 0.994x | 0.00393x |
| Client cache per client, max (MB) | 0 | 0 | 0.755 |  |  |
| Client caches, all clients (MB) | 0 | 0 | 378 |  |  |
| Clients holding a cache at the end | 0 | 0 | 500 |  |  |
| Client upload preparation per update, mean (ms) | 0.245 | 0.238 | 1.3 | 0.971x | 5.31x |
| Client local training per update, mean (ms) | 15.1 | 12.4 | 12.6 | 0.82x | 0.838x |
| Client overhead vs local training (%) | 1.63 | 1.93 | 10.3 | 1.18x | 6.34x |
| Upload per update (MB) | 0.755 | 0.755 | 0.755 | 1x | 1x |
| Uploaded in total (MB) | 31,014 | 33,709 | 33,771 | 1.09x | 1.09x |
| Total wall-clock run time of the simulation (s) | 1,380 | 833 | 886 | 0.603x | 0.642x |
| Simulated time to process CA2FL's update count (s) | 600 | 552 | 551 | 0.921x | 0.919x |

## Files

| File | Content |
|---|---|
| `stress_dashboard.png` | the figure above |
| `stress_metrics.csv` | the table above |
| `settings.yaml` | the exact settings |
| `raw/` | per-run metrics (one row per evaluation) and updates (one row per client update) |
| `logs/` | one log per run |
