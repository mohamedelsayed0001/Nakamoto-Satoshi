# s3_n500_conc250_alpha01

CA2FL with a server-side cache against CA2FL with client-side caches, under stress. Part of the CA2FL stress test
(see `../README.md` for the method).

| Setting | Value |
|---|---|
| Dataset / model | CIFAR-10, `cifar_cnn` (0.755 MB of weights) |
| Clients | 500 |
| Training at once (concurrency) | 250 |
| Dirichlet alpha | 0.1 |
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
| Final test accuracy (%) | 10.3 | 11.2 | 1.08x |
| Best test accuracy (%) | 11.5 | 11.2 | 0.97x |
| Final worst-10% client accuracy (%) | 0 | 0 |  |
| Simulated time budget (s) | 600 | 600 | 1x |
| Client updates processed | 32,830 | 44,611 | 1.36x |
| Aggregations (global versions) | 6,566 | 8,922 | 1.36x |
| Aggregations per simulated second | 10.9 | 14.9 | 1.36x |
| Updates processed per simulated second | 54.7 | 74.4 | 1.36x |
| Server time per aggregation, mean (ms) | 91.1 | 2.55 | 0.028x |
| Server time per aggregation, p95 (ms) | 121 | 3.44 | 0.0283x |
| Server time per aggregation, max (ms) | 170 | 28.8 | 0.169x |
| Server time per received update, mean (ms) | 18.2 | 0.613 | 0.0336x |
| Server compute, total (s) | 598 | 27.3 | 0.0457x |
| Server busy share of the run (%) | 99.7 | 4.56 | 0.0457x |
| Max aggregations per second the server can sustain | 11 | 326 | 29.7x |
| Receive queue, peak length (updates) | 116 | 4 | 0.0345x |
| Queue wait per update, mean (s) | 1.05 | 5.48e-05 | 5.23e-05x |
| Queue wait per update, p95 (s) | 1.88 | 0 | 0x |
| Staleness, mean (versions) | 49.5 | 49.6 | 1x |
| Staleness, p95 (versions) | 100 | 113 | 1.13x |
| Staleness, max (versions) | 529 | 689 | 1.3x |
| Update age when applied, mean (s) | 4.55 | 3.35 | 0.736x |
| Update age when applied, p95 (s) | 9.26 | 7.59 | 0.82x |
| Model size (MB) | 0.755 | 0.755 | 1x |
| Server algorithm state, peak (MB) | 382 | 1.51 | 0.00395x |
| Server algorithm state, peak (models) | 506 | 2 | 0.00395x |
| Server memory incl. receive queue, peak (MB) | 414 | 1.51 | 0.00365x |
| Client cache per client, max (MB) | 0 | 0.755 |  |
| Client caches, all clients (MB) | 0 | 378 |  |
| Clients holding a cache at the end | 0 | 500 |  |
| Client upload preparation per update, mean (ms) | 0.306 | 0.605 | 1.97x |
| Client local training per update, mean (ms) | 16.3 | 14.1 | 0.863x |
| Client overhead vs local training (%) | 1.88 | 4.29 | 2.29x |
| Upload per update (MB) | 0.755 | 0.755 | 1x |
| Uploaded in total (MB) | 24,795 | 33,692 | 1.36x |
| Total wall-clock run time of the simulation (s) | 1,319 | 918 | 0.696x |
| Simulated time to process CA2FL's update count (s) | 600 | 442 | 0.737x |

## Files

| File | Content |
|---|---|
| `stress_dashboard.png` | the figure above |
| `stress_metrics.csv` | the table above |
| `settings.yaml` | the exact settings |
| `raw/` | per-run metrics (one row per evaluation) and updates (one row per client update) |
| `logs/` | one log per run |
