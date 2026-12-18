# CA2FL with secure aggregation: server-side cache vs client-side cache

Builds on `../ca2fl_stress_test/`. The same three harsh CIFAR-10 settings (unchanged settings files) are run with
six approaches:

| Approach | What it is |
|---|---|
| `ca2fl` | original CA2FL, the server keeps one cached update per client (as in the stress test) |
| `ca2fl_client_cache` | our variant: each client keeps its own cache and uploads `Delta_i - h_i` (as in the stress test) |
| `ca2fl_client_cache_lsa` | our variant + LightSecAgg in its buffered asynchronous form (BASecAgg) |
| `ca2fl_client_cache_buffalo` | our variant + Buffalo |
| `ca2fl_lsa` | original CA2FL + LightSecAgg (needs protocol changes, see below) |
| `ca2fl_buffalo` | original CA2FL + Buffalo (needs protocol changes, see below) |

The plain arms are rerun here and agree with the stress-test reference to within 1% (S1: 78.9 vs 78.5 ms per
aggregation, 15,358 vs 15,410 updates), so the reference columns in every table are directly comparable.

> **Important:** status. S1 and S2 are complete (all six arms, Colab T4 runtime). S3 was interrupted by Colab's GPU
> usage limit and is being rerun on a 2-core CPU runtime: the two client-cache SA arms are in, the two server-cache
> SA arms and the exp1 accuracy check are still running. For S3's plain arms the stress-test reference is used. The
> CPU runtime is about 1.3x to 1.4x slower than the T4 runtime's CPU (client SA benchmark 110 vs 85 ms, LightSecAgg
> decoding 52 vs 36 ms), so compare S3's SA arms with each other, not in absolute ms with S1 and S2.

## Headline results

Values per experiment, in the order server cache / client cache. All runs: 600 simulated seconds, seed 1.

| Metric | S1: 500 clients, 100 at once | S2: 1000 clients, 200 at once | S3: 500 clients, 250 at once (CPU runtime) |
|---|---|---|---|
| **No SA**: server compute per aggregation | 78.9 / 2.1 ms (37x) | 153.1 / 2.4 ms (64x) | reference: 91.1 / 2.5 ms |
| **LightSecAgg**: server compute per aggregation | 49.0 / 42.2 ms | 67.7 / 62.8 ms | running / 58.7 ms |
| **Buffalo**: server compute per aggregation | 380 / 371 ms | 366 / 375 ms | running / 418 ms |
| of which SA decoding (LightSecAgg / Buffalo) | 37 / 366 ms | 56-57 / 353-369 ms | 52 / 411 ms |
| Server algorithm state, no SA | 382 / 1.5 MB | 760 / 1.5 MB | reference: 382 / 1.5 MB |
| Server algorithm state, LightSecAgg | 378 / **2.3 MB** | 756 / **2.3 MB** | running / 2.3 MB |
| Server algorithm state, Buffalo | 385 / **2.3 MB** | 769 / **2.3 MB** | running / 2.3 MB |
| Per-user SA storage, LightSecAgg | 2.52 / **0.53 MB** | 2.52 / **0.52 MB** | running / 1.28 MB |
| Per-user SA storage, Buffalo | 0.26 / **0.054 MB** | 0.51 / **0.11 MB** | running / 0.13 MB |
| Client updates processed: no SA / LightSecAgg / Buffalo (server cache) | 15,358 / 7,462 / 7,285 | 19,555 / 13,160 / 8,075 | ref. 32,830 / running / running |
| Client updates processed: no SA / LightSecAgg / Buffalo (client cache) | 15,594 / 7,339 / 7,275 | 37,828 / 14,185 / 7,705 | ref. 44,611 / 19,430 / 6,885 |
| Server busy share: no SA / LightSecAgg / Buffalo (client cache) | 1.4 / 16.5 / 93.5% | 3.7 / 38.4 / 99.7% | ref. 4.6 / 55.9 / 99.7% |
| Client SA work per update (offline phase), share of the job | 54-55% | 57-68% | 56-57% |
| Upload per update, no SA / LightSecAgg / Buffalo | 0.76 / 3.27 / 0.79 MB | same | same |
| SA exactness failures (LightSecAgg; Buffalo) | 0; 0 | 0; 299 and 355 (see 5.) | 0; 0 |

Full tables (45 metrics) in each experiment's `README.md`, the numbers in `secagg_metrics.csv` and `summary.csv`.

## What the results show

1. **Only the client-side cache works with secure aggregation as published.** With the client cache, both
   protocols are used unchanged: the server needs only the sum of the buffered uploads. The server-side cache needs
   protocol changes (recoveries over `new - old`, long-lived shares of every client's latest mask or key) and they
   cost every user about **5x more SA storage** (LightSecAgg 2.52 vs 0.52 MB; Buffalo 0.26-0.51 vs 0.05-0.11 MB),
   plus the server keeps N masked models (378-769 MB vs 2.3 MB). Both variants recover exactly the same sums
   (0 exactness failures with LightSecAgg in every run).
2. **With SA, the server-time gap mostly closes.** Without SA the client cache is 37x to 64x cheaper per
   aggregation. With SA, both variants pay the same decoding cost (LightSecAgg 37-57 ms, Buffalo 350-410 ms),
   which dwarfs the CA2FL step, so the gap is 1.08x to 1.16x (LightSecAgg) and none (Buffalo). The server-cache
   variant also gets faster under SA (49 vs 79 ms in S1) because SA forces it to update `h` incrementally instead
   of averaging all N caches. **This means most of the stress test's server-time gap comes from CA2FL's Algorithm 2
   recomputing `h`, which an incremental update also removes; the memory gap (N models vs 2) is inherent** (see
   `NEXT_STEPS.md`).
3. **SA halves throughput, for different reasons per protocol.** The client's offline SA work (LightSecAgg:
   encoding the mask into N shares; Buffalo: 13 Joye-Libert encryptions of the key) takes 54% to 68% of a client's
   job, so each client produces about half as many updates (S1: about 15,400 down to about 7,300). LightSecAgg's server stays
   below 56% busy; Buffalo's server is saturated (93.5% to 99.7% busy, 2.6 to 2.7 aggregations per second at
   most), so updates queue (peaks of 27 to 178, mean queue waits of 0.6 s in S1, 7 to 8 s in S2, 13 s in S3). In
   S2 the client cache with LightSecAgg still processes more updates than with Buffalo (14,185 vs 7,705).
4. **LightSecAgg vs Buffalo.** LightSecAgg is server-light but communication-heavy and grows with N: 4.3x the model
   per upload (N - 1 shares), 33 to 37 MB of shares downloaded per user over the run, decoding 37 ms at N = 500 and
   57 ms at N = 1000. Buffalo's communication is constant and small (+5% per upload, 4 MB per user over the run)
   but its server cost is constant and large (13 JL decryptions with 4096-bit exponentiations per aggregation).
   For CA2FL with many clients, LightSecAgg gives the higher throughput; Buffalo is the better fit when bandwidth,
   not server CPU, is scarce.
5. **Buffalo's exactness failures happen only where local training diverged; the cause is not confirmed.** S2's
   Buffalo arms failed 299 / 1,615 and 355 / 1,541 recoveries, S3's server-cache Buffalo arm 23 / 1,418; every other
   SA run had none. What is known:
   * The protocol arithmetic is exact at the limits: a unit test with 5 and 10 terms at the clipping bound
     (|sum| up to 4.1M, plaintext modulus 2^23) decrypts exactly, and the polynomial multiplication matches an exact
     reference.
   * These runs diverged locally (about 320 uploads with NaN training loss in each S2 Buffalo run, 12 in S3); the
     LightSecAgg runs had none. Buffalo's longer update age (15-21 s vs 8-9 s) makes divergence more likely.
   * A NaN in an update is quantised to the int64 minimum and is not counted as clipped; neither protocol can carry
     it (LightSecAgg decodes it to an arbitrary field value, Buffalo to 0), so any NaN makes the check fail.
   * But only about half of the failed recoveries contain a client with a NaN training loss, and many buffers with
     one still matched. The likely explanation is NaN/inf weights produced by a final local step after the loss was
     recorded; the logs cannot show this.
   A client-side check now prevents non-finite uploads (`SecAggClient.make_update` uploads zeros for an update with
   NaN or inf and counts it in `sa_nonfinite`; the plain client cache does the same and keeps its cache), verified
   by `check_nonfinite.py` (`check_nonfinite.log`). It prevents such uploads; whether they caused all of these
   failures is not established. The results above were made before it, so that all arms run the same code.
   **Rerun with the check (inconclusive on the cause).** Both S2 Buffalo arms were rerun with the check on Kaggle
   (`rerun_guard.py`, `s2_n1000_conc200_alpha03_guard/`, same settings and seed). Local training did not diverge
   in either run (0 NaN training losses, 0 non-finite updates, 0 clipped uploads, the check never fired), and every
   recovery matched: 0 / 1,877 and 0 / 1,865 failures, `h_error` 7.7e-08 and 2.4e-05. The runs took a different
   path from the Colab ones (faster server CPU, 9,385 and 9,325 updates instead of 8,075 and 7,705). This adds
   one more case where Buffalo is exact when training does not diverge, but it does not show whether the check
   removes the failures when it does. In the original runs, only 98 of 299 and 145 of 355 failed buffers contain
   an update with a NaN training loss.
6. **Accuracy is not comparable here.** At 100 to 250 concurrent clients CA2FL with K = 5 diverges in every arm
   (final accuracy 10% to 26%, plain CA2FL reaches NaN loss in S2), with or without SA. SA's clipping to +-100 kept
   the SA arms finite, which is a side effect, not a result. The accuracy cost of SA's quantisation is measured
   where CA2FL converges, in the exp1 check (pending).

![summary](summary.png)

## Why secure aggregation is the real test of the client-side cache

Secure aggregation (SA) lets the server learn only the SUM of a set of client updates. CA2FL needs, for every
buffer S, the calibrated step

    v = h + (1/|S|) * sum_{i in S} (Delta_i - h_i),     h = average of all N cached updates h_i.

* **Client-side cache.** Client i keeps h_i and uploads y_i = Delta_i - h_i. The server needs only sum y_i over
  the buffer, which is exactly what any buffered asynchronous SA protocol delivers. Nothing else changes: the
  server's h is updated from the same sum (h += sum y_i / N).
* **Server-side cache (original CA2FL).** The server must keep h_i, i.e. see Delta_i in the clear, which SA
  forbids. It can still be made to work: the server keeps every client's last **masked or encrypted** upload, and
  the protocol must be able to remove the masks of an **old** upload as well as of the new one, so every recovery
  is over (new mask - old mask) for each buffered client. This requires that:
  * LightSecAgg: every user keeps the encoded shares of **every other user's latest mask**, not only of masks in
    flight (N shares per user instead of about `concurrency + K`), and
  * Buffalo: the server keeps every client's last RLWE ciphertext and JL-encrypted key, and every assistant keeps
    its share of **every client's latest JL key**;
  * the server keeps N masked/encrypted models (the same memory as plaintext CA2FL);
  * h must be updated incrementally (`h += sum (Delta_new - Delta_old) / N`), because CA2FL's Algorithm 2
    recomputes h from all N caches, which cannot be done on masked caches without unmasking all of them;
  * a buffer in which a client appears twice needs a second recovery (for h over the unique clients).

So the client-side cache is what makes CA2FL compatible with off-the-shelf buffered asynchronous SA; the server-side
variant is possible only with protocol changes and long-lived key material.

## The two protocols

| | LightSecAgg, buffered asynchronous form (BASecAgg) | Buffalo |
|---|---|---|
| Paper | So et al., MLSys 2022; So, Ali, Guler, Avestimehr, *Secure Aggregation for Buffered Asynchronous FL* (arXiv 2110.02177) | Taiello, Gritti, Onen, Lorenzi, CODASPY 2025 |
| Protection of an update | one-time mask z_i in a prime field, `x + z_i` | RLWE encryption with a fresh key s_i (ring degree 2048, q = 2^32) |
| Key material | z_i is MDS (Lagrange) coded into N shares, one per user (privacy T = N/2, dropout D = N/5, U = N - D answers) | s_i is packed into 13 Joye-Libert ciphertexts (2048-bit modulus) under a fresh JL key sk_i; sk_i is Shamir-shared among k = 60 assistants (threshold t = 41) |
| Recovery when the buffer is full | U users each send the sum of their shares of the buffered masks; the server decodes the aggregate mask (O(U d)) | t assistants each send the sum of their shares of the buffered JL keys; the server reconstructs sum sk, JL-decrypts sum s_i (13 modular exponentiations, 4096-bit) and RLWE-decrypts the sum |
| Scales with N? | yes: shares per update (N - 1), share length d / (U - T), decoding O(U d) | no: everything depends on k, m and d |
| Trust | honest-but-curious server, up to T colluding users | trusted dealer for setup, honest majority of assistants (paper: malicious server with verification, not implemented here) |

Both protocols quantise updates with unbiased stochastic rounding to integers (`c = 2^12`, clipped to +-100,
BASecAgg eq. 10-11). The aggregate is exact: every recovery in every run is checked against the sum of the
quantised plaintexts (`SA exactness failures` row).

## Method

Everything from the stress test is kept: the same settings files (unchanged, same fingerprints), the same
approaches, and the **server's real work is part of the simulated clock** (one CPU thread, updates wait in a FIFO
queue while the server is busy, back-pressure on clients). On top of that (`secagg_mixins.py`):

1. **Server work is real and timed:** adding masked/encrypted uploads, computing the decoding coefficients for the
   set of users that answered, MDS decoding, Shamir reconstruction, JL decryption (gmpy2), RLWE decryption,
   unmasking, dequantisation and the CA2FL step.
2. **Recovery network wait is in the clock:** the server waits for the U-th of N users (LightSecAgg) or the t-th of
   k assistants (Buffalo) to answer, from each party's upload speed with per-aggregation jitter (lognormal 0.2).
   The server is blocked while it waits (one aggregation at a time, as in the protocols).
3. **Client work:** quantisation and masking / RLWE encryption are done for real per update (counted in "client
   upload preparation"). The model-independent per-update work (LightSecAgg: drawing the mask and encoding it into
   N shares; Buffalo: protecting the key with JL and Shamir-sharing the JL key) is measured once per run on the
   same CPU and charged to every update in the clock, scaled like local training (x `device_slowdown` / device
   speed). It is the protocols' offline phase: its **computation** adds to the job (it shares the device with
   training); its **extra upload** (LightSecAgg: N - 1 shares; Buffalo: JL ciphertexts and k key shares) uses the
   uplink while the client trains, so only the part longer than local training delays the update.
4. **Other parties' answers** are computed exactly (by linearity: the sum of the shares of several masks is the share
   of their sum) outside the server's timed work.

> **Note:** to keep wall time manageable, Buffalo's JL ciphertexts are built from a pool of 16 precomputed key powers.
> This only affects the simulation's wall time; the clock is charged the measured cost of fresh keys, and the server
> still decrypts with the reconstructed aggregate key.

> **Caution:** not implemented (they are not secure aggregation itself): Buffalo's setup phase, authenticated
> encryption of the key shares, signatures, the Round-2 consistency check and the verification phase (homomorphic
> hash, threshold ElGamal, commitments); LightSecAgg's dropout handling beyond waiting for U answers. The
> share-relay traffic is reported but its effect on the server's network is not part of the clock.

## Files

| File | What it does |
|---|---|
| `secagg_mixins.py` | the two protocols (LightSecAgg codec, Buffalo RLWE + Joye-Libert + Shamir), the SA client and server mixins, and the two secure CA2FL servers. Executed in the simulator's namespace after `../ca2fl_stress_test/stress_mixins.py` |
| `run_secagg.py` | runs the experiments (`python run_secagg.py [exp ...] [--approaches ...] [--smoke]`), one process per run, one CPU thread |
| `make_secagg_report.py` | per-experiment `secagg_metrics.csv`, `secagg_dashboard.png` and `README.md`; top-level `summary.csv` / `summary.png` |
| `colab_daemon.py`, `colab_queue.txt` | how the runs were executed on Colab (a runner that polls this branch and runs the queued jobs) |
| `NEXT_STEPS.md` | where to take the client-side cache next |
| `EQUIVALENCE.md` | the equivalence of the client-cache and server-cache steps (proof, repeated clients, how the convergence proof carries over, the SA quantisation variance term) |
| `measure_repeats.py`, `repeats.csv` | how often a client appears twice in one buffer, in every run of the project |
| `check_nonfinite.py`, `check_nonfinite.log` | unit and simulation check of the client-side non-finite guard |
| `rerun_guard.py`, `s2_n1000_conc200_alpha03_guard/` | the two S2 Buffalo arms rerun with the guard (`guard_summary.csv`) |
| `<experiment>/raw/` | the simulator's `_metrics.csv` and `_updates.csv` per run; `<experiment>/logs/` the run logs |
