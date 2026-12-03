# CA2FL with client-side caches

CA2FL with the cache moved from the server to the clients ([`algorithm.png`](algorithm.png)). Implemented in
`../../../approaches/ca2fl_client_cache.ipynb` and compared in all three experiments as `CA2FL client K=5`.

## Is the algorithm correct?

Yes. Each client keeps its last update `h_i` and uploads `y_i = Delta_i - h_i`; the server keeps only the average
`h` and the running sum of the `y_i`. Then:

* `v = h + (sum of y_i) / |S|` is exactly CA2FL's calibrated step `h + mean over S of (Delta_i - h_i)`.
* `h += (sum of y_i) / N` keeps `h` equal to the average of all client caches, without the server storing them.

So as long as no client appears twice in one buffer, the global models are the same as server-side CA2FL. If a
client does appear twice, its two uploads telescope to `Delta_new - h_old` and `|S|` counts it once; `h` still stays
exactly the average of the client caches (server-side CA2FL instead calibrates both deltas against the old cache).

Points to fix in the pseudocode: `S_1 = {}` is missing from the initialisation, the first broadcast to `M_c` clients
is not shown, the client's `t` is the version it trained on (not the server's `t`), and `Delta` names both the
server's running sum and a client's update. The method assumes every upload arrives: a lost upload leaves the
client's cache out of step with `h`.

## Result

| | Exp 1 | Exp 2 | Exp 3 |
|---|---|---|---|
| Same client updates as CA2FL (who, when, how stale) | yes | yes | yes |
| Buffers with the same client twice | 1 of 421 | 1 of 439 | 0 of 1,469 |
| Final accuracy, CA2FL / client (%) | 66.95 / 65.95 | 57.60 / 61.35 | 29.85 / 32.30 |
| Mean accuracy in the second half, CA2FL / client (%) | 63.59 / 63.21 | 55.71 / 55.59 | 32.87 / 28.58 |
| Server memory, CA2FL / client (models) | 106 / 7 | 106 / 7 | 106 / 7 |
| Server time per update, CA2FL / client (ms) | 6.01 / 1.07 | 6.17 / 1.13 | 3.97 / 0.56 |

- **Accuracy: the same as CA2FL.** The runs see exactly the same client updates, so they differ only through GPU
  nondeterminism (and one buffer in exp1 and exp2). The second-half means agree within half a point in exp1 and exp2;
  the final-point gaps are noise. In exp3 both collapse at `server_rate = 0.5` (`../exp3_ca2fl_check/`); a second
  run of server-side CA2FL there ended at 35.8%, so 32.3% lies between the two. Moving the cache does not change the
  step, so it does not fix that collapse.
- **Cost: much cheaper for the server.** It holds `h`, the running sum and the 5 buffered updates (7 models)
  instead of 100 client caches plus `h` and the buffer (106 models), and aggregates 5-7x faster. It only needs the
  sum of the uploads, so it is compatible with secure aggregation. Each client stores one extra model;
  communication is unchanged.

> **Caution:** one seed per experiment.
