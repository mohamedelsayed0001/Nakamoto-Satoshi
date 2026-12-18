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
| server cache + LightSecAgg | N=500, privacy T=250, dropout D=100, answers awaited U=400, share length L=1259 (field elements, 24-bit prime field) |
| client cache + LightSecAgg | N=500, privacy T=250, dropout D=100, answers awaited U=400, share length L=1259 (field elements, 24-bit prime field) |
| server cache + Buffalo | k=60 assistants, threshold t=41, RLWE ring m=2048, q=2^32, 93 ciphertext blocks, JL modulus 2048 bits, 13 JL ciphertexts per key |
| client cache + Buffalo | k=60 assistants, threshold t=41, RLWE ring m=2048, q=2^32, 93 ciphertext blocks, JL modulus 2048 bits, 13 JL ciphertexts per key |

![dashboard](secagg_dashboard.png)

## All metrics

| Metric | server cache + LightSecAgg | client cache + LightSecAgg | server cache + Buffalo | client cache + Buffalo | reference: ca2fl | reference: ca2fl_client_cache |
|---|---|---|---|---|---|---|
| Final test accuracy (%) | 9.95 | 10.4 | 11.2 | 10.2 | 10.3 | 11.2 |
| Best test accuracy (%) | 11.2 | 11.2 | 11.2 | 11.2 | 11.5 | 11.2 |
| Final worst-10% client accuracy (%) | 0 | 0 | 0 | 0 | 0 | 0 |
| Client updates processed | 18,035 | 19,430 | 7,090 | 6,885 | 32,830 | 44,611 |
| Aggregations (global versions) | 3,607 | 3,886 | 1,418 | 1,377 | 6,566 | 8,922 |
| Aggregations per simulated second | 6.01 | 6.48 | 2.36 | 2.3 | 10.9 | 14.9 |
| Updates processed per simulated second | 30.1 | 32.4 | 11.8 | 11.5 | 54.7 | 74.4 |
| Server compute per aggregation, mean (ms) | 61.3 | 58.7 | 417 | 418 | 91.1 | 2.55 |
| Server compute per aggregation, p95 (ms) | 81.5 | 80 | 612 | 626 | 121 | 3.44 |
|   of which SA decoding / decryption, mean (ms) | 47.1 | 51.6 | 401 | 411 | - | - |
| Server compute per received update, mean (ms) | 12.3 | 14.2 | 83.3 | 86.2 | 18.2 | 0.613 |
| Recovery network wait per aggregation, mean (ms) | 15.3 | 15.3 | 5.07 | 3.47 | - | - |
| Server handling per aggregation incl. wait, mean (ms) | 76.6 | 74.1 | 422 | 421 | - | - |
| Recoveries per aggregation | 1 | 1 | 1 | 1 | - | - |
| Server compute, total (s) | 221 | 276 | 591 | 593 | 598 | 27.3 |
| Server busy share of the run (%) | 46.1 | 55.9 | 99.7 | 99.7 | 99.7 | 4.56 |
| Max aggregations per second the server can sustain | 13 | 13.5 | 2.37 | 2.37 | 11 | 326 |
| Receive queue, peak length (updates) | 10 | 12 | 172 | 178 | 116 | 4 |
| Queue wait per update, mean (s) | 0.0191 | 0.023 | 12.8 | 13.2 | 1.05 | 5.48e-05 |
| Staleness, mean (versions) | 49.3 | 49.4 | 48.9 | 48.8 | 49.5 | 49.6 |
| Staleness, p95 (versions) | 112 | 114 | 77 | 76 | 100 | 113 |
| Update age when applied, mean (s) | 8.23 | 7.65 | 20.8 | 21.3 | 4.55 | 3.35 |
| Update age when applied, p95 (s) | 18.9 | 17.5 | 32.7 | 33.5 | 9.26 | 7.59 |
| SA exactness failures / recoveries | 0 / 3607 | 0 / 3886 | 23 / 1418 | 0 / 1377 | - | - |
| Quantised values clipped (count) | 5 | 0 | 261,157 | 3,778 | - | - |
| h error vs true cache average (max abs) | 7.23e-08 | 3.38e-05 | 9.18e-06 | 0.00226 | - | - |
| Model size (MB) | 0.755 | 0.755 | 0.755 | 0.755 | 0.755 | 0.755 |
| Server algorithm state, peak (MB) | 378 | 2.27 | 385 | 2.29 | 382 | 1.51 |
| Server memory incl. receive queue, peak (MB) | 378 | 3.78 | 507 | 128 | 414 | 1.51 |
| Client cache per client, max (MB) | 0 | 0.755 | 0 | 0.755 | 0 | 0.755 |
| Client upload preparation per update, mean (ms) | 12.3 | 14 | 46.7 | 51.1 | 0.306 | 0.605 |
| Client SA crypto per update, measured on server CPU (ms) | 155 | 110 | 338 | 358 | - | - |
| Client SA delay per update in the clock, mean (s) | 4.69 | 4.12 | 4.1 | 4.29 | - | - |
| Client job length, download to arrival, mean (s) | 7.8 | 7.21 | 7.53 | 7.68 | - | - |
| Client SA delay vs job length (%) | 60.2 | 57.1 | 54.5 | 55.9 | - | - |
| Upload per update, model or masked model (MB) | 0.755 | 0.755 | 0.755 | 0.755 | 0.755 | 0.755 |
| Extra SA upload per update (MB) | 2.51 | 2.51 | 0.0376 | 0.0376 | - | - |
| Upload per update incl. SA (MB) | 3.27 | 3.27 | 0.793 | 0.793 | - | - |
| SA share size (MB) | 0.00504 | 0.00504 | 5.15e-04 | 5.15e-04 | - | - |
| Per-user SA download over the run (MB) | 90.8 | 97.8 | 3.65 | 3.55 | - | - |
| Per-user SA storage (MB) | 2.52 | 1.28 | 0.257 | 0.131 | - | - |
| Recovery traffic per aggregation (MB) | 2.01 | 2.01 | 0.176 | 0.176 | - | - |
| Server relay traffic per update (MB) | 5.03 | 5.03 | 0.0685 | 0.0685 | - | - |
| Total wall-clock run time of the simulation (s) | 6,920 | 8,064 | 3,417 | 3,621 | 1,319 | 918 |
