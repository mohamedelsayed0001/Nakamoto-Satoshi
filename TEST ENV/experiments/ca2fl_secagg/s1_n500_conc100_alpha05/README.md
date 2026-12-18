# s1_n500_conc100_alpha05

CA2FL with a server-side cache and with client-side caches, each without secure aggregation (SA), with
LightSecAgg (buffered asynchronous form) and with Buffalo. Part of the CA2FL secure-aggregation experiment (see
`../README.md` for the method). The last two columns are the stress-test reference runs
(`../../ca2fl_stress_test/s1_n500_conc100_alpha05/`), copied, not rerun.

| Setting | Value |
|---|---|
| Clients / training at once / Dirichlet alpha | 500 / 100 / 0.5 |
| Simulated time budget | 600 s |
| CA2FL | buffer K = 5, server_rate 0.5 (as in `approaches/ca2fl*.ipynb`) |
| Server work in the clock | yes (one CPU thread, scale 1.0), plus the recovery network wait |
| Seed | [1] |

| Approach | SA parameters |
|---|---|
| server cache + LightSecAgg | N=500, privacy T=250, dropout D=100, answers awaited U=400, share length L=1259 (field elements, 24-bit prime field) |
| client cache + LightSecAgg | N=500, privacy T=250, dropout D=100, answers awaited U=400, share length L=1259 (field elements, 24-bit prime field) |
| server cache + Buffalo | k=60 assistants, threshold t=41, RLWE ring m=2048, q=2^32, 93 ciphertext blocks, JL modulus 2048 bits, 13 JL ciphertexts per key |
| client cache + Buffalo | k=60 assistants, threshold t=41, RLWE ring m=2048, q=2^32, 93 ciphertext blocks, JL modulus 2048 bits, 13 JL ciphertexts per key |

![dashboard](secagg_dashboard.png)

## All metrics

| Metric | CA2FL server cache | CA2FL client cache | server cache + LightSecAgg | client cache + LightSecAgg | server cache + Buffalo | client cache + Buffalo | reference: ca2fl | reference: ca2fl_client_cache |
|---|---|---|---|---|---|---|---|---|
| Final test accuracy (%) | 26.2 | 20.8 | 15.3 | 21.1 | 18 | 14.9 | 10.3 | 14.4 |
| Best test accuracy (%) | 27 | 25.4 | 18.4 | 21.1 | 22.6 | 16.9 | 19.3 | 23.9 |
| Final worst-10% client accuracy (%) | 17.3 | 8.59 | 4.99 | 8.87 | 8.49 | 4.59 | 0.112 | 3.28 |
| Client updates processed | 15,358 | 15,594 | 7,462 | 7,339 | 7,285 | 7,275 | 15,410 | 15,569 |
| Aggregations (global versions) | 3,071 | 3,118 | 1,492 | 1,467 | 1,457 | 1,455 | 3,082 | 3,113 |
| Aggregations per simulated second | 5.12 | 5.2 | 2.49 | 2.45 | 2.43 | 2.43 | 5.14 | 5.19 |
| Updates processed per simulated second | 25.6 | 26 | 12.4 | 12.2 | 12.1 | 12.1 | 25.7 | 25.9 |
| Server compute per aggregation, mean (ms) | 78.9 | 2.12 | 49 | 42.2 | 380 | 371 | 78.5 | 2.11 |
| Server compute per aggregation, p95 (ms) | 97.8 | 2.73 | 63.9 | 56.1 | 583 | 576 | 97.9 | 2.72 |
|   of which SA decoding / decryption, mean (ms) | 0 | 0 | 37.2 | 36.8 | 366 | 366 | - | - |
| Server compute per received update, mean (ms) | 15.8 | 0.523 | 9.81 | 10.5 | 76 | 76.4 | 15.7 | 0.521 |
| Recovery network wait per aggregation, mean (ms) | 0 | 0 | 15.3 | 15.3 | 5.07 | 3.47 | - | - |
| Server handling per aggregation incl. wait, mean (ms) | 78.9 | 2.12 | 64.4 | 57.5 | 385 | 375 | - | - |
| Recoveries per aggregation | 0 | 0 | 1 | 1 | 1 | 1 | - | - |
| Server compute, total (s) | 242 | 8.16 | 73.2 | 76.7 | 553 | 556 | 242 | 8.1 |
| Server busy share of the run (%) | 40.4 | 1.36 | 16 | 16.5 | 93.5 | 93.5 | 40.3 | 1.35 |
| Max aggregations per second the server can sustain | 12.7 | 473 | 15.5 | 17.4 | 2.6 | 2.67 | 12.7 | 384 |
| Receive queue, peak length (updates) | 10 | 3 | 5 | 4 | 27 | 30 | 9 | 2 |
| Queue wait per update, mean (s) | 0.0164 | 1.19e-05 | 0.00513 | 0.0042 | 0.626 | 0.628 | 0.0162 | 1.17e-05 |
| Staleness, mean (versions) | 19.7 | 19.7 | 19.6 | 19.6 | 19.6 | 19.6 | 19.7 | 19.7 |
| Staleness, p95 (versions) | 43 | 43 | 49 | 48 | 44.8 | 44 | 43 | 43 |
| Update age when applied, mean (s) | 3.89 | 3.83 | 7.97 | 8.09 | 8.16 | 8.16 | 3.87 | 3.84 |
| Update age when applied, p95 (s) | 8.47 | 8.4 | 19.4 | 19.5 | 18.2 | 18.1 | 8.48 | 8.39 |
| SA exactness failures / recoveries | - | - | 0 / 1492 | 0 / 1467 | 0 / 1457 | 0 / 1455 | - | - |
| Quantised values clipped (count) | 0 | 0 | 0 | 0 | 0 | 0 | - | - |
| h error vs true cache average (max abs) | 0 | 1.18e-08 | 2.98e-08 | 5.52e-05 | 1.20e-08 | 5.29e-05 | - | - |
| Model size (MB) | 0.755 | 0.755 | 0.755 | 0.755 | 0.755 | 0.755 | 0.755 | 0.755 |
| Server algorithm state, peak (MB) | 382 | 1.51 | 378 | 2.27 | 385 | 2.29 | 382 | 1.51 |
| Server memory incl. receive queue, peak (MB) | 382 | 1.51 | 378 | 2.27 | 394 | 18.9 | 383 | 1.51 |
| Client cache per client, max (MB) | 0 | 0.755 | 0 | 0.755 | 0 | 0.755 | 0 | 0.755 |
| Client upload preparation per update, mean (ms) | 0.281 | 0.538 | 9.98 | 10.3 | 39.6 | 40.1 | 0.277 | 0.533 |
| Client SA crypto per update, measured on server CPU (ms) | 0 | 0 | 75.7 | 82.9 | 301 | 300 | - | - |
| Client SA delay per update in the clock, mean (s) | 0 | 0 | 4.08 | 4.18 | 3.64 | 3.62 | - | - |
| Client job length, download to arrival, mean (s) | 3.45 | 3.43 | 7.55 | 7.67 | 7.06 | 7.05 | - | - |
| Client SA delay vs job length (%) | 0 | 0 | 54 | 54.5 | 51.6 | 51.4 | - | - |
| Upload per update, model or masked model (MB) | 0.755 | 0.755 | 0.755 | 0.755 | 0.755 | 0.755 | 0.755 | 0.755 |
| Extra SA upload per update (MB) | 0 | 0 | 2.51 | 2.51 | 0.0376 | 0.0376 | - | - |
| Upload per update incl. SA (MB) | 0.755 | 0.755 | 3.27 | 3.27 | 0.793 | 0.793 | - | - |
| SA share size (MB) | 0 | 0 | 0.00504 | 0.00504 | 5.15e-04 | 5.15e-04 | - | - |
| Per-user SA download over the run (MB) | 0 | 0 | 37.6 | 37 | 3.75 | 3.75 | - | - |
| Per-user SA storage (MB) | 0 | 0 | 2.52 | 0.529 | 0.257 | 0.0541 | - | - |
| Recovery traffic per aggregation (MB) | 0 | 0 | 2.01 | 2.01 | 0.176 | 0.176 | - | - |
| Server relay traffic per update (MB) | 0 | 0 | 5.03 | 5.03 | 0.0685 | 0.0685 | - | - |
| Total wall-clock run time of the simulation (s) | 576 | 319 | 501 | 411 | 1,033 | 1,041 | 576 | 319 |
