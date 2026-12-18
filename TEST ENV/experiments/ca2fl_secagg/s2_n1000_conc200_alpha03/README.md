# s2_n1000_conc200_alpha03

CA2FL with a server-side cache and with client-side caches, each without secure aggregation (SA), with
LightSecAgg (buffered asynchronous form) and with Buffalo. Part of the CA2FL secure-aggregation experiment (see
`../README.md` for the method). The last two columns are the stress-test reference runs
(`../../ca2fl_stress_test/s2_n1000_conc200_alpha03/`), copied, not rerun.

| Setting | Value |
|---|---|
| Clients / training at once / Dirichlet alpha | 1000 / 200 / 0.3 |
| Simulated time budget | 600 s |
| CA2FL | buffer K = 5, server_rate 0.5 (as in `approaches/ca2fl*.ipynb`) |
| Server work in the clock | yes (one CPU thread, scale 1.0), plus the recovery network wait |
| Seed | [1] |

| Approach | SA parameters |
|---|---|
| server cache + LightSecAgg | N=1000, privacy T=500, dropout D=200, answers awaited U=800, share length L=630 (field elements, 24-bit prime field) |
| client cache + LightSecAgg | N=1000, privacy T=500, dropout D=200, answers awaited U=800, share length L=630 (field elements, 24-bit prime field) |
| server cache + Buffalo | k=60 assistants, threshold t=41, RLWE ring m=2048, q=2^32, 93 ciphertext blocks, JL modulus 2048 bits, 13 JL ciphertexts per key |
| client cache + Buffalo | k=60 assistants, threshold t=41, RLWE ring m=2048, q=2^32, 93 ciphertext blocks, JL modulus 2048 bits, 13 JL ciphertexts per key |

![dashboard](secagg_dashboard.png)

## All metrics

| Metric | CA2FL server cache | CA2FL client cache | server cache + LightSecAgg | client cache + LightSecAgg | server cache + Buffalo | client cache + Buffalo | reference: ca2fl | reference: ca2fl_client_cache |
|---|---|---|---|---|---|---|---|---|
| Final test accuracy (%) | 10.4 | 9.55 | 18.1 | 12.4 | 10.3 | 9.95 | 11.2 | 18.1 |
| Best test accuracy (%) | 12.7 | 16.2 | 18.1 | 17.5 | 15 | 11.2 | 11.2 | 23.7 |
| Final worst-10% client accuracy (%) | 0 | 0 | 3.32 | 1.16 | 0 | 0 | 0 | 6.69 |
| Client updates processed | 19,555 | 37,828 | 13,160 | 14,185 | 8,075 | 7,705 | 19,490 | 37,713 |
| Aggregations (global versions) | 3,911 | 7,565 | 2,632 | 2,837 | 1,615 | 1,541 | 3,898 | 7,542 |
| Aggregations per simulated second | 6.52 | 12.6 | 4.39 | 4.73 | 2.69 | 2.57 | 6.5 | 12.6 |
| Updates processed per simulated second | 32.6 | 63 | 21.9 | 23.6 | 13.5 | 12.8 | 32.5 | 62.9 |
| Server compute per aggregation, mean (ms) | 153 | 2.39 | 67.7 | 62.8 | 366 | 375 | 154 | 2.35 |
| Server compute per aggregation, p95 (ms) | 189 | 3.21 | 89.1 | 83.9 | 554 | 581 | 189 | 3.11 |
|   of which SA decoding / decryption, mean (ms) | 0 | 0 | 55.7 | 57 | 353 | 369 | - | - |
| Server compute per received update, mean (ms) | 30.6 | 0.579 | 13.5 | 14.6 | 73.3 | 77.1 | 30.7 | 0.57 |
| Recovery network wait per aggregation, mean (ms) | 0 | 0 | 8.13 | 8.13 | 4.05 | 2.84 | - | - |
| Server handling per aggregation incl. wait, mean (ms) | 153 | 2.39 | 75.8 | 70.9 | 370 | 377 | - | - |
| Recoveries per aggregation | 0 | 0 | 1 | 1 | 1 | 1 | - | - |
| Server compute, total (s) | 599 | 21.9 | 178 | 207 | 592 | 594 | 599 | 21.5 |
| Server busy share of the run (%) | 99.8 | 3.65 | 33.3 | 38.4 | 99.7 | 99.7 | 99.8 | 3.58 |
| Max aggregations per second the server can sustain | 6.53 | 418 | 13.2 | 14.1 | 2.7 | 2.65 | 6.51 | 351 |
| Receive queue, peak length (updates) | 122 | 3 | 7 | 9 | 127 | 129 | 121 | 3 |
| Queue wait per update, mean (s) | 2.78 | 3.89e-05 | 0.0132 | 0.0135 | 7.45 | 8.12 | 2.83 | 3.72e-05 |
| Staleness, mean (versions) | 39.6 | 39.7 | 39.3 | 39.4 | 39.3 | 39.2 | 39.6 | 39.7 |
| Staleness, p95 (versions) | 65 | 86 | 85 | 88 | 67 | 65 | 65 | 86 |
| Update age when applied, mean (s) | 6.1 | 3.16 | 9.01 | 8.38 | 14.7 | 15.3 | 6.12 | 3.17 |
| Update age when applied, p95 (s) | 10.1 | 6.8 | 19.5 | 18.4 | 24.8 | 25.3 | 10.1 | 6.84 |
| SA exactness failures / recoveries | - | - | 0 / 2632 | 0 / 2837 | 299 / 1615 | 355 / 1541 | - | - |
| Quantised values clipped (count) | 0 | 0 | 0 | 0 | 3,453,858 | 10,792,089 | - | - |
| h error vs true cache average (max abs) | 0 | 1.40e-08 | 4.48e-09 | 4.11e-05 | 1.01e-05 | - | - | - |
| Model size (MB) | 0.755 | 0.755 | 0.755 | 0.755 | 0.755 | 0.755 | 0.755 | 0.755 |
| Server algorithm state, peak (MB) | 760 | 1.51 | 756 | 2.27 | 769 | 2.29 | 760 | 1.51 |
| Server memory incl. receive queue, peak (MB) | 836 | 1.51 | 756 | 3.03 | 855 | 92.9 | 833 | 1.51 |
| Client cache per client, max (MB) | 0 | 0.755 | 0 | 0.755 | 0 | 0.755 | 0 | 0.755 |
| Client upload preparation per update, mean (ms) | 0.284 | 0.592 | 9.9 | 10.5 | 38.4 | 40.7 | 0.285 | 0.579 |
| Client SA crypto per update, measured on server CPU (ms) | 0 | 0 | 150 | 102 | 301 | 301 | - | - |
| Client SA delay per update in the clock, mean (s) | 0 | 0 | 5.83 | 5.17 | 3.87 | 3.85 | - | - |
| Client job length, download to arrival, mean (s) | 2.9 | 2.77 | 8.59 | 7.95 | 6.75 | 6.75 | - | - |
| Client SA delay vs job length (%) | 0 | 0 | 67.9 | 65 | 57.2 | 57.1 | - | - |
| Upload per update, model or masked model (MB) | 0.755 | 0.755 | 0.755 | 0.755 | 0.755 | 0.755 | 0.755 | 0.755 |
| Extra SA upload per update (MB) | 0 | 0 | 2.52 | 2.52 | 0.0376 | 0.0376 | - | - |
| Upload per update incl. SA (MB) | 0.755 | 0.755 | 3.27 | 3.27 | 0.793 | 0.793 | - | - |
| SA share size (MB) | 0 | 0 | 0.00252 | 0.00252 | 5.15e-04 | 5.15e-04 | - | - |
| Per-user SA download over the run (MB) | 0 | 0 | 33.2 | 35.7 | 4.16 | 3.97 | - | - |
| Per-user SA storage (MB) | 0 | 0 | 2.52 | 0.517 | 0.515 | 0.106 | - | - |
| Recovery traffic per aggregation (MB) | 0 | 0 | 2.02 | 2.02 | 0.176 | 0.176 | - | - |
| Server relay traffic per update (MB) | 0 | 0 | 5.03 | 5.03 | 0.0685 | 0.0685 | - | - |
| Total wall-clock run time of the simulation (s) | 915 | 598 | 873 | 806 | 1,055 | 1,061 | 917 | 594 |
