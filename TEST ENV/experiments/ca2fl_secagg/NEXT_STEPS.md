# Where to take the client-side-cache CA2FL next

Notes written with the secure-aggregation experiment (`README.md`). Ordered by how much they strengthen the
contribution. Items marked **(done here)** were carried out in this experiment.

## 0. What this experiment changed in the story (read first)

* **The server-time advantage needs restating.** Under SA the server-cache variant has to update `h`
  incrementally, and it becomes almost as cheap as the client cache (S1: 49 vs 42 ms with LightSecAgg). The
  same incremental update works for plaintext CA2FL: keep `h` and a running sum, and on each update add
  `(Delta_new - Delta_old) / N`. That removes most of the stress test's 37x to 64x gap without moving the cache.
  **(done)** `ca2fl_incremental_h` is in the stress test (`../ca2fl_stress_test/README.md`, section "Third
  arm"): it removes 95% to 98% of the server-time gap; the memory gap (N models vs 2) remains.
  The claims that survive it are the ones the client cache really owns: server memory (N models vs 2), SA
  compatibility without protocol changes, and 5x less per-user SA storage.
* **Reject non-finite updates on the client.** Local training diverged in the S2 Buffalo runs (about 320 uploads
  with NaN training loss per run), and Buffalo's exactness failures happened only there; whether non-finite
  uploads caused all of them is not confirmed (`README.md`, finding 5). With SA the server cannot see or filter
  such uploads, so the check must be on the client. **(done)** `SecAggClient.make_update` uploads zeros for a
  non-finite update and counts it in `sa_nonfinite`; the plain client cache does the same (`check_nonfinite.log`).
  A Buffalo rerun on S2 with the check did not diverge, so it neither confirms nor rules out the cause
  (`README.md`, finding 5); a test needs a run that diverges, e.g. a larger `server_rate` or learning rate.
* **The client-side SA work is the throughput bottleneck** (54% to 68% of each job). Precomputing the offline
  phase while the client is idle (both protocols allow it) would remove it from the critical path; simulate a
  pool of precomputed masks/keys per client.

## 1. The contribution, stated as a claim that can be defended

"Moving CA2FL's per-client cache to the clients (a) removes the server's O(N) memory and O(N) aggregation cost and
(b) makes CA2FL compatible with buffered asynchronous secure aggregation without changing the protocol, while
producing the same global steps." (a) is shown by the stress test, (b) by this experiment **(done here)**. What a
paper still needs:

* **Equivalence, formally.** A short proposition: with no repeated client in a buffer the global step is identical
  to CA2FL; with repeated clients, the client-side version telescopes (`Delta_new - h_old`) while CA2FL calibrates
  both updates against the old cache. State and prove it; measure how often it happens (1/421, 1/439, 0/1,469 in
  the main experiments) and whether it ever matters.
* **Convergence.** The CA2FL convergence proof should carry over directly when there are no repeats; for repeats
  and for quantisation (SA needs integers), adapt the BASecAgg analysis (unbiased stochastic rounding adds a
  variance term proportional to d / c^2).
* **Several seeds.** All results are one seed. Add seeds 2 and 3 (seeds are outside the settings fingerprint).

## 2. Fix the accuracy regime before comparing accuracy

At 100 to 250 concurrent clients CA2FL with K = 5 and server_rate 0.5 diverges (10 to 18% accuracy), for both
variants, with or without SA. Accuracy comparisons in that regime say nothing. Two options:

* Tune for high concurrency: larger buffer (K proportional to concurrency, e.g. K = concurrency / 10), smaller
  server_rate, or staleness scaling of the calibration term (see `../cifar10_four_approaches/exp3_ca2fl_check/`).
  This is also a genuine research question: CA2FL's cached terms are re-applied without any staleness discount.
* Measure SA's accuracy cost where CA2FL converges (queued here as the exp1 accuracy check, 100 clients, 20 at once;
  see the README's status note).

## 3. Privacy of what the server still learns

SA hides individual uploads but the server still sees, per aggregation, the sum of K = 5 uploads and the running
h. Open questions:

* K = 5 is a small anonymity set. Quantify: minimum number of distinct clients per recovered sum; consider a larger
  K or a minimum-distinct-clients rule for releasing a sum.
* Differences of consecutive h values reveal `sum_{i in S}(Delta_i - h_i) / N` for each buffer, the same thing the
  SA output reveals, so h adds no leakage. Write this down as a lemma.
* A client seen twice in a buffer telescopes its two uploads into one term: the recovered sum is still a sum over
  the distinct clients, so the leakage does not increase, but the effective anonymity set shrinks.
* Combine with distributed DP (each client adds discrete Gaussian / Skellam noise before masking): the client-side
  cache makes this easy because the noise is added once per upload and never stored by the server.

## 4. Make SA cheap enough for asynchronous FL

The measurements show where SA costs time:

* LightSecAgg scales with N: each update ships N - 1 shares (several model sizes in total), and decoding is
  O(U d) per aggregation. Fix: share masks only within a committee of size C (or a random graph, as SecAgg+), so the
  cost depends on C, not N; with a buffered protocol any C > T-collusion bound works. Measure C = 50, 100, 200.
* Buffalo's server cost is dominated by 13 JL decryptions (4096-bit modular exponentiations) per aggregation,
  independent of N but large in absolute terms; clients pay 13 exponentiations per update. Fixes: fewer, larger
  JL plaintexts (pack more key coefficients with smaller slots), a smaller ring for the key (m = 1024), or batching
  several buffers per JL decryption (decrypt every B buffers: the RLWE part stays per buffer).
* Pipelining: the server waits for the recovery (U answers or t assistants) before it can aggregate the next
  buffer. Recovery of buffer b can overlap with collecting buffer b + 1; this hides the network wait.

## 5. Systems questions the client-side cache raises

* **Stateful clients.** A client that loses its cache (reinstall, new device) breaks the invariant `h = mean of
  caches`. Protocol: the client re-joins by uploading `Delta - 0` and telling the server to treat its old cache as
  lost, which needs one extra SA recovery of `h_i_old` (the client cannot send it in the clear). Design and test.
* **Dropouts after upload.** With SA, a client whose masked upload arrived but who does not answer the recovery is
  harmless (U-of-N); a client that drops before uploading never changed h. Both should be simulated.
* **Client memory.** One extra model per client (0.76 MB here). For large models, store the cache compressed
  (top-k or low-rank) and quantify the accuracy cost; with SA the quantised y is already integer.

## 6. Experiments to run next (concrete)

1. Seeds 2-3 for the three stress settings and the exp1 accuracy check.
2. CA2FL stable at high concurrency (K and server_rate sweep), then rerun the SA comparison there.
3. Committee LightSecAgg (C in {50, 100, 200}) vs full LightSecAgg vs Buffalo on S2 (N = 1000).
4. Larger model (e.g. ResNet-18, 11M parameters): SA costs grow with d; client-cache memory grows too.
5. Real dropouts during recovery (D > 0 users that do not answer) and client cache loss.
