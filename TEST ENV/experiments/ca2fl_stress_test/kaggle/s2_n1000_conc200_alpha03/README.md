# s2_n1000_conc200_alpha03

CA2FL with a server-side cache (recomputing `h` from all caches, and updating it incrementally) against CA2FL with
client-side caches, under stress. Part of the CA2FL stress test (see the stress test's `README.md` for the method).

| Setting | Value |
|---|---|
| Dataset / model | CIFAR-10, `cifar_cnn` (0.755 MB of weights) |
| Clients | 1000 |
| Training at once (concurrency) | 200 |
| Dirichlet alpha | 0.3 |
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
| Final test accuracy (%) | 10.4 | 18.8 | 10.3 | 1.81x | 0.99x |
| Best test accuracy (%) | 19.1 | 18.8 | 18.6 | 0.982x | 0.974x |
| Final worst-10% client accuracy (%) | 0 | 4.82 | 0 |  |  |
| Simulated time budget (s) | 600 | 600 | 600 | 1x | 1x |
| Client updates processed | 31,020 | 37,804 | 37,820 | 1.22x | 1.22x |
| Aggregations (global versions) | 6,204 | 7,560 | 7,564 | 1.22x | 1.22x |
| Aggregations per simulated second | 10.3 | 12.6 | 12.6 | 1.22x | 1.22x |
| Updates processed per simulated second | 51.7 | 63 | 63 | 1.22x | 1.22x |
| Server time per aggregation, mean (ms) | 96.1 | 4.15 | 1.85 | 0.0432x | 0.0192x |
| Server time per aggregation, p95 (ms) | 115 | 5.08 | 2.32 | 0.0441x | 0.0202x |
| Server time per aggregation, max (ms) | 216 | 10.9 | 15.9 | 0.0505x | 0.0738x |
| Server time per received update, mean (ms) | 19.2 | 0.831 | 0.451 | 0.0432x | 0.0234x |
| Server compute, total (s) | 597 | 31.4 | 17 | 0.0527x | 0.0286x |
| Server busy share of the run (%) | 99.4 | 5.24 | 2.84 | 0.0527x | 0.0286x |
| Max aggregations per second the server can sustain | 10.4 | 241 | 444 | 23.1x | 42.7x |
| Receive queue, peak length (updates) | 74 | 4 | 2 | 0.0541x | 0.027x |
| Queue wait per update, mean (s) | 0.648 | 1.12e-04 | 2.22e-05 | 0.000173x | 3.42e-05x |
| Queue wait per update, p95 (s) | 1.15 | 2.19e-04 | 0 | 0.000189x | 0x |
| Staleness, mean (versions) | 39.6 | 39.6 | 39.7 | 1x | 1x |
| Staleness, p95 (versions) | 78 | 86 | 86 | 1.1x | 1.1x |
| Staleness, max (versions) | 245 | 296 | 291 | 1.21x | 1.19x |
| Update age when applied, mean (s) | 3.85 | 3.16 | 3.16 | 0.821x | 0.82x |
| Update age when applied, p95 (s) | 7.61 | 6.84 | 6.81 | 0.899x | 0.895x |
| Model size (MB) | 0.755 | 0.755 | 0.755 | 1x | 1x |
| Server algorithm state, peak (MB) | 760 | 760 | 1.51 | 1x | 0.00199x |
| Server algorithm state, peak (models) | 1,006 | 1,006 | 2 | 1x | 0.00199x |
| Server memory incl. receive queue, peak (MB) | 785 | 760 | 1.51 | 0.968x | 0.00192x |
| Client cache per client, max (MB) | 0 | 0 | 0.755 |  |  |
| Client caches, all clients (MB) | 0 | 0 | 755 |  |  |
| Clients holding a cache at the end | 0 | 0 | 1,000 |  |  |
| Client upload preparation per update, mean (ms) | 0.214 | 0.219 | 1.22 | 1.02x | 5.71x |
| Client local training per update, mean (ms) | 9.65 | 8.26 | 8.5 | 0.856x | 0.881x |
| Client overhead vs local training (%) | 2.22 | 2.65 | 14.4 | 1.19x | 6.48x |
| Upload per update (MB) | 0.755 | 0.755 | 0.755 | 1x | 1x |
| Uploaded in total (MB) | 23,428 | 28,551 | 28,563 | 1.22x | 1.22x |
| Total wall-clock run time of the simulation (s) | 1,058 | 546 | 587 | 0.516x | 0.555x |
| Simulated time to process CA2FL's update count (s) | 600 | 493 | 493 | 0.822x | 0.821x |

## Files

| File | Content |
|---|---|
| `stress_dashboard.png` | the figure above |
| `stress_metrics.csv` | the table above |
| `settings.yaml` | the exact settings |
| `raw/` | per-run metrics (one row per evaluation) and updates (one row per client update) |
| `logs/` | one log per run |
