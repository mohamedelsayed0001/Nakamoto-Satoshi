# CA2FL stress test: server-side cache vs client-side caches

Three harsh CIFAR-10 experiments that compare the **cost** of the original CA2FL (`ca2fl`, the server keeps one
cached update per client) with CA2FL with client-side caches (`ca2fl_client_cache`, every client keeps its own cache
and the server keeps only the running average `h` and a running sum). The two produce the same global steps (see
`../cifar10_four_approaches/ca2fl_client_cache/README.md`), so the difference is not in accuracy but in **where the
work and the memory are**. This test measures that. A third arm, the original CA2FL with an incremental `h`
(`ca2fl_incremental_h`), separates the cost of Algorithm 2's O(N) recomputation from the cost of keeping the caches
on the server: see [Third arm](#third-arm-ca2fl-with-an-incremental-h-kaggle-rerun).

![summary](summary.png)

## Headline results

![headline table](headline_table.png)

Values: CA2FL (server cache) / CA2FL client cache. All runs: 600 simulated seconds, seed 1.

| Metric | S1: 500 clients, 100 at once, alpha 0.5 | S2: 1000 clients, 200 at once, alpha 0.3 | S3: 500 clients, 250 at once, alpha 0.1 |
|---|---|---|---|
| Server time per aggregation, mean | 78.5 ms / 2.1 ms (**37x less**) | 153.6 ms / 2.3 ms (**65x less**) | 91.1 ms / 2.5 ms (**36x less**) |
| Aggregations the server could sustain per second | 12.7 / 384 | 6.5 / 351 | 11.0 / 326 |
| Server busy share of the run | 40.3% / 1.4% | **99.8%** (saturated) / 3.6% | **99.7%** (saturated) / 4.6% |
| Aggregations per simulated second | 5.14 / 5.19 | 6.50 / **12.57** (1.93x) | 10.94 / **14.87** (1.36x) |
| Client updates processed in 600 s | 15,410 / 15,569 | 19,490 / **37,713** | 32,830 / **44,611** |
| Simulated time to process CA2FL's update count | 600 s / 594 s | 600 s / **312 s** | 600 s / **442 s** |
| Receive queue: peak length / mean wait | 9 / 0.016 s vs 2 / 0.00001 s | **121 / 2.83 s** vs 3 / 0.00004 s | **116 / 1.05 s** vs 4 / 0.00005 s |
| Update age when applied (dispatch to applied), mean | 3.87 s / 3.84 s | **6.12 s / 3.17 s** | **4.55 s / 3.35 s** |
| Staleness in versions, mean | 19.7 / 19.7 | 39.6 / 39.7 | 49.5 / 49.6 |
| Server algorithm state, peak | 382 MB (506 models) / **1.5 MB (2 models)** | 760 MB (1006 models) / **1.5 MB** | 382 MB (506 models) / **1.5 MB** |
| Server memory incl. waiting uploads, peak | 383 MB / 1.5 MB | 833 MB / 1.5 MB | 414 MB / 1.5 MB |
| Extra memory per client | 0 / 0.76 MB (one model) | 0 / 0.76 MB | 0 / 0.76 MB |
| Client upload preparation per update | 0.28 ms / 0.53 ms | 0.29 ms / 0.58 ms | 0.31 ms / 0.60 ms |
| Upload per update | 0.76 MB / 0.76 MB | 0.76 MB / 0.76 MB | 0.76 MB / 0.76 MB |
| Wall-clock run time of the simulation | 576 s / 319 s | 917 s / 594 s | 1,319 s / 918 s |

The full tables (37 metrics each) are in each experiment's `README.md`, the numbers in `stress_metrics.csv` and
`summary.csv`.

## What the results show

1. **Server computation.** A CA2FL aggregation recomputes `h` as the average of all N cached updates, so its cost
   grows with the number of clients (78 ms at N = 500, 154 ms at N = 1000). The client-cache server only adds the
   uploads it received and does two model-sized updates, independent of N: 2.1 to 2.5 ms in all three experiments.
   That is 36x to 65x less server time per aggregation, and 22x to 30x less server compute over the whole run.
2. **Throughput and total run time.** In S1 the CA2FL server is busy 40% of the time and keeps up, so both variants
   process the same number of updates. In S2 and S3 it is busy more than 99.6% of the time: it becomes the bottleneck,
   updates queue up (peaks of 121 and 116 waiting uploads) and the whole system slows down. The client-cache server
   is never more than 5% busy, so it aggregates 1.93x (S2) and 1.36x (S3) as often, and does CA2FL's 600 seconds of
   work in 312 s and 442 s.
3. **Staleness.** Measured in global versions, staleness is the same for both (19.7, 39.6, 49.5). This is expected:
   with a fixed number of clients training at once, about `concurrency / K` versions pass while a client trains,
   whatever the speed of the server. What changes is **how old** an update is when it is applied: CA2FL's updates
   wait in the queue, so they are 1.9x older in S2 (6.1 s vs 3.2 s) and 1.4x older in S3. The client-cache variant's
   p95 and max version staleness are higher in S2 and S3 because it produces more versions per second.
4. **Server memory.** CA2FL holds one model per client that has ever reported, plus its buffer: 506 models
   (382 MB) with 500 clients and 1006 models (760 MB) with 1000 clients, plus up to 73 MB of uploads waiting in the
   queue. The client-cache server holds 2 models (1.5 MB) whatever the number of clients: 250x to 500x less.
5. **Client cost (the price of the idea).** Every client stores one extra model (0.76 MB) and does one extra
   subtraction per upload: preparing the upload takes 0.53 to 0.60 ms instead of 0.28 to 0.31 ms. In the simulator
   that is 3.7% to 6.2% of the local training time; local training here runs on a T4 GPU, so on a real edge device
   (seconds per batch) the share would be far smaller. Taken over all clients, the memory simply moves from the
   server to the clients (377 MB and 755 MB in total), one model each.
6. **Communication** is identical: both upload one model-sized tensor set per update.
7. **Correctness under stress.** The server's `h` equals the true average of all 500 client caches to
   4.7e-08 (float rounding) after 2,126 updates in the smoke test (`smoke/`, S3 settings, 30 simulated seconds).

> **Important:** accuracy is **not** a result of this test. With buffer K = 5 and `server_rate` 0.5 (the
> configuration of both CA2FL notebooks), CA2FL diverges at these concurrency levels: final accuracy is 10% to 18%
> for both variants, close to chance. This is the instability already diagnosed in
> `../cifar10_four_approaches/exp3_ca2fl_check/` (50 clients at once); 100 to 250 at once is harsher. The same
> configuration was kept on purpose so the cost comparison uses exactly the approaches of the main experiments. The
> client-cache variant scores a few points higher in S1 and S2 only because it gets more (and fresher) updates in
> the same time; with one seed this says nothing about accuracy.

## Third arm: CA2FL with an incremental h (Kaggle rerun)

`ca2fl_incremental_h` (`approaches/ca2fl_incremental_h.ipynb`) is the original CA2FL with the cache still on the
server, but `h` updated incrementally (`h += sum over buffered clients of (delta_i - h_i) / N`) instead of being
recomputed from all N caches. It gives the same global steps as `ca2fl` (checked in `check_incremental_h.py`, see
`incremental_h_check.csv` and `check_incremental_h.log`). It is the fair server-cache baseline: it answers how much
of the server-time gap comes from Algorithm 2's O(N) recomputation, which a careful implementation avoids, and how
much comes from keeping the caches on the server at all.

The Colab results above were measured on a different CPU, so the three arms were rerun together on one Kaggle T4
machine (`kaggle/`, same settings, seed 1). Compare arms only within one machine.

![headline table, three arms](kaggle/headline_table.png)

Values: original / incremental h / client cache.

| Metric | S1: 500 clients, 100 at once | S2: 1000 clients, 200 at once | S3: 500 clients, 250 at once |
|---|---|---|---|
| Server time per aggregation, mean | 47.6 / 3.7 / 1.6 ms | 96.1 / 4.1 / 1.8 ms | 63.8 / 4.5 / 2.0 ms |
| Aggregations the server could sustain per second | 21 / 269 / 500 | 10.4 / 241 / 444 | 15.7 / 222 / 405 |
| Server busy share of the run | 24.6% / 1.9% / 1.0% | 99.4% / 5.2% / 2.8% | 87.4% / 6.7% / 3.7% |
| Client updates processed in 600 s | 15,515 / 15,542 / 15,579 | 31,020 / 37,804 / 37,820 | 41,065 / 44,633 / 44,716 |
| Queue wait per update, mean | 5.8 / 0.03 / 0.01 ms | 648 / 0.11 / 0.02 ms | 247 / 0.16 / 0.03 ms |
| Server algorithm state, peak | 382 / 382 / 1.5 MB | 760 / 760 / 1.5 MB | 382 / 382 / 1.5 MB |
| Extra memory per client | 0 / 0 / 0.76 MB | 0 / 0 / 0.76 MB | 0 / 0 / 0.76 MB |
| Client upload preparation per update | 0.20 / 0.20 / 1.09 ms | 0.21 / 0.22 / 1.22 ms | 0.25 / 0.24 / 1.30 ms |
| Wall-clock run time of the simulation | 447 / 289 / 303 s | 1,058 / 546 / 587 s | 1,380 / 833 / 886 s |

What this changes in the claim:

1. **The incremental update removes most of the server-time gap**: 95% to 98% of the difference between the
   original and the client-cache server (S1 95%, S2 98%, S3 96%). Its time per aggregation no longer grows with
   N (3.7 ms at N = 500, 4.1 ms at N = 1000), its server is at most 7% busy, and it processes as many updates as the
   client-cache variant in all three experiments. The throughput and queueing advantage reported above is
   therefore an advantage over Algorithm 2 as written, not over a well-implemented server-side cache.
2. **What remains in server time** is a factor of about 2.2 to 2.3 (3.7 vs 1.6 ms, 4.1 vs 1.8 ms, 4.5 vs 2.0 ms):
   the incremental server still subtracts each buffered client's cached update twice (for the step and for `h`)
   and swaps cache entries, while the client-cache server only adds the uploads. At under 7% busy share this makes
   no difference to throughput here.
3. **What remains in memory is the whole gap**: the incremental server still holds one model per client, 382 MB
   (506 models) for 500 clients and 760 MB (1006 models) for 1000 clients, against 2 models (1.5 MB) for the
   client-cache server, 250x to 500x less. This, together with the fact that the server never needs an individual
   client's update (which is what lets it run under secure aggregation, see `../ca2fl_secagg/`), is the remaining
   contribution: CA2FL that is privacy-compatible and memory-light, with the same steps.
4. **The price on the client** is unchanged: one extra model per client (0.76 MB) and an upload preparation of
   1.1 to 1.3 ms instead of 0.2 ms on this machine.
5. **Correctness under stress** (smoke test, S3 settings, 30 simulated seconds): the incremental `h` equals the mean
   of all caches to 4.0e-07 and the client-cache `h` equals the mean of all client caches to 4.1e-08.

> **Note:** the Kaggle CPU is faster than the Colab one (original CA2FL: 47.6 vs 78.5 ms per aggregation in S1),
> so S2 saturates less on Kaggle (31,020 instead of 19,490 updates). The ratios between the original and the
> client-cache arm are similar on both machines (30x to 52x on Kaggle, 36x to 65x on Colab). Accuracy is again not a
> result: all arms are at 10% to 19% (see the Important callout above).

## How the test works

**The server's work is part of the simulated clock.** In `simulator.ipynb`, `on_update` takes zero simulated time,
so a slow server is never late and both variants would produce identical schedules. Here (`stress_mixins.py`,
attached as mixins, the simulator and approach notebooks are unchanged):

1. The server handles one update at a time. Handling an update takes the **real** time `on_update` took on the
   Colab CPU (`server_time_scale: 1.0`, one CPU thread), as simulated seconds.
2. Updates that arrive while the server is busy wait in a FIFO receive queue.
3. A client gets its next job only once the server has handled its update (back-pressure), so at most
   `concurrency` uploads can be waiting.
4. Client training time is unchanged (the shared clock: 0.035 s per batch x 10 slowdown / device speed, plus
   bandwidth-based latency).

**What is measured** (per update in `raw/*_updates.csv`, per evaluation in `raw/*_metrics.csv`): real seconds of
every `on_update` call and aggregation, queue length and waiting time, staleness in versions, update age in
simulated seconds, server algorithm memory (caches, `h`, buffer; for the client-cache variant its buffer is kept
only to log metrics and is not counted), uploads waiting in the queue, every client's cache size, the client's real
training time and the time it spends preparing its upload, and the total wall-clock time of the run.

> **Note:** to make the comparison fair, the update delta is computed on the client in **both** variants (the
> simulator computes it lazily on the server otherwise), so server time is aggregation only.

> **Caution:** limits of this test:
> * One seed per run, and the server time is measured on a shared Colab VM, so single numbers vary by a few
>   percent. The gaps measured here (36x to 65x in time, 250x to 500x in memory) are far larger than that.
> * The server cost of the original CA2FL follows the paper's Algorithm 2, which recomputes `h` from all N
>   caches. The incremental-h arm (section "Third arm") shows that most of that time gap disappears with an
>   incremental update; the memory gap does not.
> * Clients are assumed to keep their state between jobs and every upload to arrive, as in
>   `approaches/ca2fl_client_cache.ipynb`.

## Experiments

| Experiment | Clients | Training at once | Dirichlet alpha | Simulated seconds | Purpose |
|---|---|---|---|---|---|
| `s1_n500_conc100_alpha05` | 500 | 100 | 0.5 | 600 | large population, server loaded but not saturated |
| `s2_n1000_conc200_alpha03` | 1000 | 200 | 0.3 | 600 | very large population: CA2FL caches 1000 updates |
| `s3_n500_conc250_alpha01` | 500 | 250 | 0.1 | 600 | extreme non-IID, half the clients training at once |

Everything else is identical to the CIFAR-10 experiments in `../cifar10_four_approaches/`: `cifar_cnn`
(0.76 MB), 2 local epochs, batch 50, lr 0.03, momentum 0.9, 45,000 training images, random device speeds
(spread 0.8, jitter 0.2) and bandwidth (20 / 5 Mbps median), clock 0.035 s per batch x 10. Both approaches use
buffer K = 5 and `server_rate` 0.5. The number of clients is raised from 100 to 500 and 1000 because the cost of a
server-side cache grows with it. Dirichlet alpha 0.1 with 1000 clients is not used because some clients would get
no images.

## Files

| Path | Content |
|---|---|
| `headline_table.png` | the headline table as an image (built by `make_headline_table.py`) |
| `summary.png`, `summary.csv` | headline metrics of the three experiments |
| `<experiment>/README.md` | settings and all 37 metrics of that experiment |
| `<experiment>/stress_dashboard.png` | accuracy, updates and aggregations over time, aggregation time, memory, queue, staleness and age distributions, memory and compute bars |
| `<experiment>/stress_metrics.csv`, `settings.yaml`, `raw/`, `logs/` | numbers, exact settings, raw CSVs, logs |
| `kaggle/` | the three-arm rerun on one Kaggle T4 machine: same layout (`headline_table.png`, `summary.*`, one folder per experiment, `smoke/`) |
| `check_incremental_h.py`, `.log`, `incremental_h_check.csv` | checks that `ca2fl_incremental_h` gives the same steps as `ca2fl` |
| `smoke/` | 30-second check in S3 settings, including the `h` correctness check (`h_error` in the last metrics row) |
| `settings_<experiment>.yaml` | the settings files (with `server_time_scale`) |
| `stress_mixins.py` | the server-in-the-clock event loop and the instrumentation |
| `run_stress.py` | runs experiments x {ca2fl, ca2fl_incremental_h, ca2fl_client_cache}, one job at a time; `--smoke` for the check, `--out DIR` for the output folder |
| `make_stress_report.py` | builds all reports from `raw/` |
| `colab_stress.ipynb` | the Colab runner (T4 GPU; this folder is a Drive folder linked into the cloned project) |

## How to run

Copy this folder to Google Drive as `MyDrive/FL CA2FL stress test`, open `colab_stress.ipynb` in Colab, choose a
T4 GPU runtime and run all cells (about 1.5 hours). Or, locally from this folder:

```
python run_stress.py --smoke
python run_stress.py
python make_stress_report.py
```

The Kaggle rerun used `python run_stress.py --smoke --out kaggle` and `python run_stress.py --out kaggle`, run by
`../kaggle_runner/` (`make_kernel.py`), then `make_stress_report.py --root kaggle` and
`make_headline_table.py --root kaggle`.

> **Important:** run one job at a time and nothing else on the machine: the server's real aggregation time drives
> the simulated clock.
