# Client-side-cache CA2FL computes CA2FL's global step

This note states and proves when CA2FL with client-side caches (`approaches/ca2fl_client_cache.ipynb`) produces
exactly the same global models as the original CA2FL (`approaches/ca2fl.ipynb`, Wang et al., ICLR 2024,
Algorithm 2), what happens when a client appears twice in one buffer, how often that happens in our runs, and what
it means for the convergence guarantee, with and without secure aggregation (SA).

## 1. The two algorithms

`N` clients, buffer size `K`, server step size `eta`. Global step `t` aggregates the buffer
`B_t = ((i_1, Delta_1), ..., (i_K, Delta_K))`: the next `K` client updates in order of arrival, `i_k` the client and
`Delta_k` its update (trained weights minus the weights it started from). `S_t = {i_1, ..., i_K}` is the **set** of
distinct clients in the buffer, so `|S_t| <= K`, with equality when no client appears twice. For a client `i` in
`S_t`, `Delta_{i,last}` is its last update in `B_t`.

**CA2FL (server cache).** The server stores `h_i^t` for every client (zeros at the start) and
`h^t = (1/N) sum_i h_i^t`. At step `t`:

    v_t       = h^t + (1/K) sum_{k=1..K} (Delta_k - h_{i_k}^t)
    x_{t+1}   = x_t + eta v_t
    h_i^{t+1} = Delta_{i,last}  if i in S_t,   h_i^t otherwise
    h^{t+1}   = (1/N) sum_i h_i^{t+1}                                            (Algorithm 2: O(N d) work)

**CA2FL with an incremental h (`ca2fl_incremental_h`).** As CA2FL, with the last line replaced by

    h^{t+1}   = h^t + (1/N) sum_{i in S_t} (Delta_{i,last} - h_i^t)                (O(K d) work)

**CA2FL with client-side caches (`ca2fl_client_cache`).** Client `i` stores `c_i` (zeros at the start). When it
finishes an update `Delta`, it uploads `y = Delta - c_i` and sets `c_i = Delta`. The server stores only `g^t` and,
during a step, the running sum `Y_t` of the uploads of the buffer:

    Y_t       = sum_{k=1..K} y_k
    v'_t      = g^t + Y_t / |S_t|
    x'_{t+1}  = x'_t + eta v'_t
    g^{t+1}   = g^t + Y_t / N

## 2. Equivalence

**Lemma 1 (the incremental h is exact).** For every `t`, the incremental update gives
`h^{t+1} = (1/N) sum_i h_i^{t+1}`.

*Proof.* Only the caches of the clients in `S_t` change, and client `i in S_t` changes from `h_i^t` to
`Delta_{i,last}`. So `sum_i h_i^{t+1} = sum_i h_i^t + sum_{i in S_t} (Delta_{i,last} - h_i^t)`; divide by `N`. This
holds with repeated clients too, because the incremental update uses each distinct client once, with its last
update. QED

So `ca2fl` and `ca2fl_incremental_h` take identical steps in exact arithmetic. In floating point they differ by
rounding: in a synthetic check (50 clients, 800 steps, 153 of them with a repeated client) the largest difference of
`h` is 7.8e-07 and of the model 2.0e-04 on weights of size up to 51 (`../ca2fl_stress_test/check_incremental_h.py`).

**Lemma 2 (the server's g is the average of the client caches).** Let `c_i^{(t)}` be client `i`'s cache when
step `t` starts. Then `g^t = (1/N) sum_i c_i^{(t)}` for every `t`.

*Proof.* By induction; it holds at `t = 0` (all zeros). Let client `i in S_t` upload `m >= 1` times in `B_t`, with
updates `D_1, ..., D_m` (so `D_m = Delta_{i,last}`). Its uploads are `D_1 - c_i^{(t)}`, `D_2 - D_1`, ...,
`D_m - D_{m-1}`, and they telescope:

    sum of client i's uploads in B_t = Delta_{i,last} - c_i^{(t)}.                                         (T)

Hence `Y_t = sum_{i in S_t} (Delta_{i,last} - c_i^{(t)})`, which is exactly the change of `sum_i c_i` during the
step, and `g^{t+1} = g^t + Y_t / N` keeps the invariant. QED

**Proposition (equivalence without repeated clients).** Couple the two algorithms so that they see the same
schedule and the same local randomness (the same clients finish in the same order, each training from the global
model it was sent with the same mini-batches). If no buffer contains a client twice (`|S_t| = K` for all `t`), then
`x'_t = x_t`, `g^t = h^t` and `c_i^{(t)} = h_i^t` for every client `i` and step `t`.

*Proof.* By induction on `t`. At `t = 0` everything is zero and `x'_0 = x_0`. Assume the claim at `t`. The global
models agree, so the clients that train during step `t` start from the same weights and, by the coupling, produce
the same updates `Delta_k`. With no repeats each client in `S_t` uploads once, `y_k = Delta_k - c_{i_k}^{(t)} =
Delta_k - h_{i_k}^t`, and `|S_t| = K`, so

    v'_t = g^t + (1/K) sum_k (Delta_k - c_{i_k}^{(t)}) = h^t + (1/K) sum_k (Delta_k - h_{i_k}^t) = v_t,

which gives `x'_{t+1} = x_{t+1}`. Both caches of a client in `S_t` become its (single) update and the others are
unchanged, so `c_i^{(t+1)} = h_i^{t+1}`; by Lemma 2 and the definition of `h`, `g^{t+1} = h^{t+1}`. QED

> **Note:** the coupling is about the algorithm, not the system. In the stress test the server's computation time
> is part of the simulated clock, so the slower CA2FL server changes **when** updates are applied and therefore
> which models the clients train on. The proposition says that given the same sequence of updates both produce the
> same models; the stress test measures how the different server costs change that sequence.

## 3. When a client appears twice in a buffer

Let client `i` contribute `m >= 2` updates `D_1, ..., D_m` to `B_t`, and let `r_t = K - |S_t|` be the number of
surplus updates in the buffer. The two algorithms then differ only in the step `v`, never in the state:

* **State.** CA2FL sets `h_i^{t+1} = D_m`; the client sets `c_i = D_m` (its last upload). Lemma 1 and Lemma 2 still
  hold, so after the step `h^{t+1} = g^{t+1}` and all caches agree: the difference does not persist.
* **Step.** CA2FL counts client `i` `m` times, each against the cache from the start of the step:
  `(1/K) (sum_j D_j - m h_i^t)`. The client-side version counts it once, with its last update (by (T)):
  `(1/|S_t|) (D_m - h_i^t)`.

**Characterisation.** The client-side step is CA2FL's step applied to the **deduplicated buffer** in which each
client's last update supersedes its earlier ones, averaged over the `|S_t|` distinct clients:

    v'_t = h^t + (1/|S_t|) sum_{i in S_t} (Delta_{i,last} - h_i^t).

The superseded updates `D_1, ..., D_{m-1}` are never applied (CA2FL applies them once in `v_t` but also drops them
from the cache), so the client-side variant is CA2FL with a variable effective buffer size `|S_t|` in `[1, K]`.

**Bound.** If every update and cache satisfies `||Delta|| <= D`, write `A = sum_{i in S_t}(Delta_{i,last} - h_i^t)`
and `E` for the sum of the `r_t` superseded terms `(D_j - h_i^t)`. Then `v_t = h^t + (A + E)/K`,
`v'_t = h^t + A/(K - r_t)` and

    ||v'_t - v_t|| = || A r_t / (K (K - r_t)) - E / K || <= 2D r_t / K + 2D r_t / K = 4 D r_t / K,

so a step differs only in proportion to the share of surplus updates in its buffer, and not at all when `r_t = 0`.

## 4. How often repeats happen

`measure_repeats.py` splits every CA2FL run's update log into buffers and counts those with a repeated client
(`repeats.csv`). With `K = 5`:

| Runs | Clients / at once | Buffers | Buffers with a repeat |
|---|---|---|---|
| main experiments exp1, exp2 (`ca2fl`, `ca2fl_client_cache`) | 100 / 20 | 421; 439 | 1 (0.24%); 1 (0.23%) |
| main experiment exp3, and the exp3 CA2FL check | 100 / 50 | 1,469 each | 0 |
| stress test S1, S2, S3 (both arms) | 500 / 100; 1000 / 200; 500 / 250 | 3,082 to 8,922 | 0 |
| secure-aggregation experiment, S1 to S3 (all arms) | as the stress test | 1,377 to 7,565 | 0 |
| stress test, three-arm Kaggle rerun (incl. `ca2fl_incremental_h`) | as the stress test | 3,103 to 8,943 | 0 |
| converging C1 (4 arms x 3 seeds) | 100 / 20 | 295 to 423 | 0 |
| converging C2 (4 arms x 3 seeds) and its sweep (K = 5, 10, 20) | 500 / 100 | 777 to 3,120 | 0 |

A repeat needs one client to finish two jobs while the other `K - 1` updates of the buffer arrive. With `C`
clients training at once, about `C` updates arrive during one job, so a repeat needs a client roughly `C / K` times
faster than its peers within a single buffer: it happens only when concurrency is low relative to `K` and device
speeds are very spread (exp1 and exp2: 20 at once, 1 buffer in about 430), and never at the stress-test scale.
Over every run of the project, 4 of 185,043 buffers contain a repeated client. The converging C1 runs use the
exp1 settings and have none in 12 runs (4,369 buffers), so exp1's single repeat is a rare event even at 20 at once.

## 5. Convergence

**Without repeats.** CA2FL's convergence bound (Wang et al., ICLR 2024, Theorem on non-convex smooth objectives
under bounded local variance, bounded heterogeneity and bounded delay) is a statement about the sequence of global
models `x_t` that Algorithm 2 produces. By the proposition the client-side variant produces the same sequence
(under the same coupling), so the bound holds unchanged, with the same constants. Moving the cache adds no
assumption except that clients keep their cache between jobs and every upload arrives (Section 6).

**With repeats.** Two ways to carry the bound over:

1. *As a perturbed CA2FL.* `x'_{t+1} = x_t + eta (v_t + e_t)` with `||e_t|| <= 4 D r_t / K` (Section 3) and the
   same state. In the usual smooth non-convex descent step, `E f(x_{t+1}) <= E f(x_t) - eta <grad f, v_t + e_t> +
   (L eta^2 / 2) E||v_t + e_t||^2`, the perturbation adds at most `eta G 4D E[r_t] / K + L eta^2 (4 D r_t / K)^2`
   per step (G a gradient bound), so the bound gains a term proportional to the repeat rate `E[r_t] / K`, which is
   0 to 0.05% of updates in our runs.
2. *As CA2FL with a variable buffer.* By the characterisation, the client-side variant is CA2FL in which the
   superseded update is dropped and the buffer has `|S_t|` distinct clients. If the analysis is written for a
   buffer of size `M`, the variance term that scales as `1/M` uses `min_t |S_t|` instead of `K`.

**Secure aggregation (quantisation).** Under SA (`secagg_mixins.py`, following BASecAgg, So et al.) each client
uploads `Q(y_i)`, where `Q` is unbiased stochastic rounding at scale `c = 2^12` after clipping to `+-B`
(`B = 100`). For `|y_ij| <= B`, `E[Q(y_i)] = y_i` and `E||Q(y_i) - y_i||^2 <= d / (4 c^2)` (each coordinate has
variance at most `1/(4 c^2)`). So:

* The step is unbiased: `v''_t = v'_t + (1/|S_t|) sum_k xi_k` with `E xi_k = 0`, and the extra variance is at most
  `K d / (4 c^2 |S_t|^2)`, i.e. `d / (4 c^2 K)` per step without repeats. This adds the BASecAgg-style term
  `eta^2 L d / (8 c^2 K)` per step to the bound; with `d = 190,000` and `c = 4096` it is `1.4e-3 / K` per step
  times `eta^2 L`, small next to the client-sampling variance.
* Clipping is a bias only for coordinates beyond `+-B`. With LightSecAgg no value was ever clipped; Buffalo clipped
  values in S2 (the diverged NaN uploads, now rejected on the client, see `README.md`) and in 390 uploads of S3.
* **The server's g drifts from the client caches.** The client stores the exact `Delta`, but the server adds the
  dequantised `Q(y_i)`, so `g^t - (1/N) sum_i c_i = (1/N) sum_{s<t} sum_k xi_{s,k}`: a zero-mean random walk with
  `E||.||^2 <= (number of uploads) d / (4 c^2 N^2)`. Measured: 3e-5 to 6e-5 per coordinate (max) after 1,400 to
  3,900 aggregations (`h_error` in the SA runs; 2.3e-3 in S3 with Buffalo, where values were clipped). It is unbiased and small here, but it grows as the square root of
  the run length. A one-line fix removes it: let the client store `c_i <- c_i + Q(y_i)/c` (what the server actually
  received) instead of `c_i <- Delta`. Then `g` equals the average of the caches exactly, and the next upload
  `Delta - c_i` carries the previous rounding error forward (error feedback), so rounding errors no longer add up.
  Not implemented here, so that the experiments match the measured runs.

## 6. Assumptions the client-side cache adds

* Clients keep their cache between jobs (one model each).
* Every upload that changed a client's cache reaches the server's sum. Under SA a client whose masked upload
  arrived but who drops before the recovery is harmless (U-of-N); a client that loses its cache breaks Lemma 2 and
  must re-join with a recovery of its old cache (`NEXT_STEPS.md`, section 5).
* Non-finite updates are not uploaded: a client whose update contains NaN or inf uploads `y = 0` and keeps its
  cache, which keeps Lemma 2 (and is invisible to the server under SA otherwise).
