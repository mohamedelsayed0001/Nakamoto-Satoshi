# CA2FL where it converges: accuracy and cost over 3 seeds

The stress test (`../ca2fl_stress_test/`) and the secure-aggregation experiment (`../ca2fl_secagg/`) measure cost
at concurrency levels where CA2FL with its default step (buffer K = 5, `server_rate` 0.5) diverges, so they say
nothing about accuracy. This experiment finds settings where CA2FL converges at meaningful concurrency and compares
four arms on accuracy (mean +- std over seeds 1, 2, 3) and cost:

| Arm | Cache | `h` update | Secure aggregation |
|---|---|---|---|
| `ca2fl` | server, one model per client | recomputed from all N caches (Algorithm 2) | no |
| `ca2fl_incremental_h` | server, one model per client | incremental, `h += (delta_i - h_i) / N` | no |
| `ca2fl_client_cache` | each client keeps its own | server keeps `h` and a running sum | no |
| `ca2fl_client_cache_lsa` | each client keeps its own | as above, on the decoded sum | LightSecAgg |

The first three produce the same global steps (`../ca2fl_secagg/EQUIVALENCE.md`); the fourth adds SA's
quantisation and its client-side cost. As in the stress test, the server's real aggregation time is part of the
simulated clock (`server_time_scale: 1.0`, one CPU thread), and the SA arm's client-side protocol time and extra
upload are part of each client's job.

## C2: 500 clients, 100 training at once (the stress test's S1), tuned step

![c2](c2_n500_conc100_alpha05/converging.png)

**Tuning.** With the default K = 5, `server_rate` 0.5, CA2FL diverges here (14% validation accuracy). A sweep of
seven (K, `server_rate`) pairs on the client-cache arm, seed 1, scored on the validation split (never on the test
set), picked K = 5, `server_rate` 0.1 (`sweep/sweep_summary.csv`):

| K | `server_rate` | Validation accuracy, last 5 evaluations (%) | Final test accuracy (%) |
|---|---|---|---|
| 5 | 0.1 | **54.5** | 53.4 |
| 20 | 0.2 | 53.6 | 54.1 |
| 10 | 0.2 | 49.2 | 44.1 |
| 20 | 0.5 | 47.9 | 49.7 |
| 5 | 0.2 | 37.7 | 41.8 |
| 10 | 0.5 | 22.1 | 20.2 |
| 5 | 0.5 (default) | 13.9 | 18.8 |

The parameters are passed to the approaches as arguments (they appear in the run names, e.g.
`_buffer_size=5_server_rate=0.1`); `settings.yaml` and the approach notebooks are unchanged.

**Results** (600 simulated seconds, mean +- std over seeds 1, 2, 3; numbers in `converging_summary.csv`, one row
per run in `converging_metrics.csv`):

| Metric | CA2FL original (server cache) | CA2FL incremental h (server cache) | CA2FL client cache | CA2FL client cache + LightSecAgg |
|---|---|---|---|---|
| Final test accuracy (%) | 51.43 +- 1.99 | 51.87 +- 2.30 | 52.67 +- 2.60 | 44.12 +- 3.42 |
| Best test accuracy (%) | 54.67 +- 1.38 | 53.25 +- 1.11 | 54.98 +- 1.38 | 45.35 +- 2.28 |
| Validation accuracy, last 5 evaluations (%) | 51.54 +- 0.64 | 50.43 +- 3.58 | 51.81 +- 0.70 | 42.96 +- 2.35 |
| Final worst-10% client accuracy (%) | 41.05 +- 2.59 | 41.17 +- 1.71 | 42.58 +- 4.12 | 35.13 +- 6.26 |
| Client updates processed | 15,075 +- 346 | 15,250 +- 414 | 15,167 +- 347 | 7,215 +- 269 |
| Aggregations | 3,015 +- 69 | 3,049 +- 83 | 3,033 +- 70 | 1,443 +- 54 |
| Server time per aggregation, mean (ms) | 76.16 +- 0.20 | 5.13 +- 0.05 | 2.02 +- 0.01 | 40.23 +- 0.23 |
| Server busy share of the run (%) | 38.27 +- 0.86 | 2.61 +- 0.07 | 1.27 +- 0.03 | 15.80 +- 0.41 |
| Queue wait per update, mean (ms) | 15.004 +- 0.124 | 0.067 +- 0.006 | 0.010 +- 0.001 | 3.790 +- 0.318 |
| Server state, peak (MB) | 382.9 +- 1.3 | 382.2 +- 0.0 | 1.5 +- 0.0 | 2.3 +- 0.0 |
| Client upload preparation per update, mean (ms) | 0.27 +- 0.00 | 0.26 +- 0.00 | 1.50 +- 0.01 | 11.58 +- 0.04 |
| Buffers with a repeated client (%) | 0.00 | 0.00 | 0.00 | 0.00 |
| Wall-clock run time (s) | 554 +- 10 | 307 +- 6 | 321 +- 6 | 409 +- 17 |

What it shows:

1. **The three plaintext arms reach the same accuracy**: 51.4 +- 2.0, 51.9 +- 2.3 and 52.7 +- 2.6% final test
   accuracy, differences well inside one standard deviation. This is the equivalence of `EQUIVALENCE.md` seen in
   training (no buffer contained a repeated client, so the steps are the same up to float rounding and to the
   small timing differences the server's real time puts into the clock).
2. **Cost, at a converging setting**: the same picture as the stress test. The original server spends 76 ms per
   aggregation and is 38% busy; the incremental-h server 5.1 ms; the client-cache server 2.0 ms. Server memory is
   382 MB for both server-cache arms and 1.5 MB for the client cache.
3. **LightSecAgg costs accuracy per second, not per update.** The SA arm ends 8.6 points lower (44.1 +- 3.4%),
   but it processes half as many updates in the same 600 s: each client job takes 8.1 s instead of 3.9 s, because
   the client spends 1.1 s on the protocol and 3.1 s on the extra upload (coded mask shares) at the simulated
   bandwidth. Measured per update (right panel) it is not behind: at its final update count (about 7,200) the
   SA arm is at 43.4% (mean of the last three evaluations, averaged over seeds) and the client-cache arm, at the
   same number of updates, at 36.3%. With three seeds and overlapping bands we read this as "no accuracy loss
   from quantisation", not as a gain. The SA server's `h` stays within 8.2e-05 of the true mean of the client
   caches (quantisation, `c = 2^12`), no upload was non-finite and every recovery was exact.

> **Note:** the SA arm's lower final accuracy is a time-budget effect of the client-side protocol cost
> (`../ca2fl_secagg/NEXT_STEPS.md`, item on precomputing the offline phase), not of the client-side cache.

## C1: 100 clients, 20 training at once (the main experiment 1), default step

Pending: the Kaggle run had not finished when this README was written.

## Files

| Path | Content |
|---|---|
| `settings_c1_n100_conc20_alpha05.yaml` | the main experiment 1 settings with `server_time_scale` and seeds 1, 2, 3 |
| `settings_c2_n500_conc100_alpha05.yaml` | the stress test's S1 settings with seeds 1, 2, 3 |
| `run_converging.py` | `sweep` (tunes K and `server_rate` for C2 on validation accuracy), `run` (all arms x seeds), `--smoke` |
| `make_converging_report.py` | per experiment: `converging_metrics.csv`, `converging_summary.csv`, `converging.png` |
| `sweep/` | the seven tuning runs and `sweep_summary.csv` |
| `<experiment>/params.json` | the parameters used for that experiment (C2: chosen by the sweep) |
| `<experiment>/raw/`, `logs/` | the simulator's CSVs and the run logs |
| `smoke/` | 20 simulated seconds of every arm on C1 (local CPU) |

## How it was run

On Kaggle (T4 GPU, one job at a time) with `../kaggle_runner/make_kernel.py`:

```
python run_converging.py sweep && python run_converging.py run c2_n500_conc100_alpha05
python run_converging.py run c1_n100_conc20_alpha05
python make_converging_report.py
```
