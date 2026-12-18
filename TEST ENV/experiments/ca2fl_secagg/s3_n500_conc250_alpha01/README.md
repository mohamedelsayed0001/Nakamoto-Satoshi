# s3_n500_conc250_alpha01

CA2FL with a server-side cache and with client-side caches, each without secure aggregation (SA), with
LightSecAgg (buffered asynchronous form) and with Buffalo. Part of the CA2FL secure-aggregation experiment (see
`../README.md` for the method). The last two columns are the stress-test reference runs
(`../../ca2fl_stress_test/s3_n500_conc250_alpha01/`), copied, not rerun.

| Setting | Value |
|---|---|
| Clients / training at once / Dirichlet alpha | 500 / 250 / 0.1 |
| Simulated time budget | 600 s |
| CA2FL | buffer K = 5, server_rate 0.5 (as in `approaches/ca2fl*.ipynb`) |
| Server work in the clock | yes (one CPU thread, scale 1.0), plus the recovery network wait |
| Seed | [1] |

| Approach | SA parameters |
|---|---|
| client cache + LightSecAgg | N=500, privacy T=250, dropout D=100, answers awaited U=400, share length L=1259 (field elements, 24-bit prime field) |
| client cache + Buffalo | k=60 assistants, threshold t=41, RLWE ring m=2048, q=2^32, 93 ciphertext blocks, JL modulus 2048 bits, 13 JL ciphertexts per key |

![dashboard](secagg_dashboard.png)

## All metrics

| Metric | client cache + LightSecAgg | client cache + Buffalo | reference: ca2fl | reference: ca2fl_client_cache |
|---|---|---|---|---|
| Final test accuracy (%) | 10.4 | 10.2 | 10.3 | 11.2 |
| Best test accuracy (%) | 11.2 | 11.2 | 11.5 | 11.2 |
| Final worst-10% client accuracy (%) | 0 | 0 | 0 | 0 |
| Client updates processed | 19,430 | 6,885 | 32,830 | 44,611 |
| Aggregations (global versions) | 3,886 | 1,377 | 6,566 | 8,922 |
| Aggregations per simulated second | 6.48 | 2.3 | 10.9 | 14.9 |
| Updates processed per simulated second | 32.4 | 11.5 | 54.7 | 74.4 |
| Server compute per aggregation, mean (ms) | 58.7 | 418 | 91.1 | 2.55 |
| Server compute per aggregation, p95 (ms) | 80 | 626 | 121 | 3.44 |
|   of which SA decoding / decryption, mean (ms) | 51.6 | 411 | - | - |
| Server compute per received update, mean (ms) | 14.2 | 86.2 | 18.2 | 0.613 |
| Recovery network wait per aggregation, mean (ms) | 15.3 | 3.47 | - | - |
| Server handling per aggregation incl. wait, mean (ms) | 74.1 | 421 | - | - |
| Recoveries per aggregation | 1 | 1 | - | - |
| Server compute, total (s) | 276 | 593 | 598 | 27.3 |
| Server busy share of the run (%) | 55.9 | 99.7 | 99.7 | 4.56 |
| Max aggregations per second the server can sustain | 13.5 | 2.37 | 11 | 326 |
| Receive queue, peak length (updates) | 12 | 178 | 116 | 4 |
| Queue wait per update, mean (s) | 0.023 | 13.2 | 1.05 | 5.48e-05 |
| Staleness, mean (versions) | 49.4 | 48.8 | 49.5 | 49.6 |
| Staleness, p95 (versions) | 114 | 76 | 100 | 113 |
| Update age when applied, mean (s) | 7.65 | 21.3 | 4.55 | 3.35 |
| Update age when applied, p95 (s) | 17.5 | 33.5 | 9.26 | 7.59 |
| SA exactness failures / recoveries | 0 / 3886 | 0 / 1377 | - | - |
| Quantised values clipped (count) | 0 | 3,778 | - | - |
| h error vs true cache average (max abs) | 3.38e-05 | 0.00226 | - | - |
| Model size (MB) | 0.755 | 0.755 | 0.755 | 0.755 |
| Server algorithm state, peak (MB) | 2.27 | 2.29 | 382 | 1.51 |
| Server memory incl. receive queue, peak (MB) | 3.78 | 128 | 414 | 1.51 |
| Client cache per client, max (MB) | 0.755 | 0.755 | 0 | 0.755 |
| Client upload preparation per update, mean (ms) | 14 | 51.1 | 0.306 | 0.605 |
| Client SA crypto per update, measured on server CPU (ms) | 110 | 358 | - | - |
| Client SA delay per update in the clock, mean (s) | 4.12 | 4.29 | - | - |
| Client job length, download to arrival, mean (s) | 7.21 | 7.68 | - | - |
| Client SA delay vs job length (%) | 57.1 | 55.9 | - | - |
| Upload per update, model or masked model (MB) | 0.755 | 0.755 | 0.755 | 0.755 |
| Extra SA upload per update (MB) | 2.51 | 0.0376 | - | - |
| Upload per update incl. SA (MB) | 3.27 | 0.793 | - | - |
| SA share size (MB) | 0.00504 | 5.15e-04 | - | - |
| Per-user SA download over the run (MB) | 97.8 | 3.55 | - | - |
| Per-user SA storage (MB) | 1.28 | 0.131 | - | - |
| Recovery traffic per aggregation (MB) | 2.01 | 0.176 | - | - |
| Server relay traffic per update (MB) | 5.03 | 0.0685 | - | - |
| Total wall-clock run time of the simulation (s) | 8,064 | 3,621 | 1,319 | 918 |
