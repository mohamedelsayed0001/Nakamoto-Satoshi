# CIFAR-10: sync FedAvg vs FedAsync vs FedBuff vs CA2FL vs CA2FL with client-side caches

Five approaches compared under three conditions that make data heterogeneity and concurrency harder step by step.
Every approach uses the same configuration in every experiment (as defined in `../../approaches/`):

| Approach | Run | Configuration |
|---|---|---|
| Sync FedAvg | `sync_fedavg` | wait for every client of the round |
| FedAsync | `fedasync_rho=0.005` | Xie et al., *Asynchronous Federated Optimization*, Algorithm 1 with the paper's CIFAR-10 setting: mixing weight `alpha = 0.6`, polynomial staleness function `a = 0.5`, local regulariser `rho = 0.005` |
| FedBuff K=5 | `fedbuff` | `K = 5`, `server_rate = 0.5` |
| CA2FL K=5 | `ca2fl` | `K = 5`, `server_rate = 0.5`, cache of every client kept on the server |
| CA2FL client K=5 | `ca2fl_client_cache` | the same, with each client keeping its own cache ([`ca2fl_client_cache/`](ca2fl_client_cache/README.md)) |

| Experiment | Dirichlet alpha | Clients training at once |
|---|---|---|
| [`exp1_alpha05_conc20`](exp1_alpha05_conc20/README.md) | 0.5 (moderate non-IID) | 20 |
| [`exp2_alpha01_conc20`](exp2_alpha01_conc20/README.md) | 0.1 (strong non-IID) | 20 |
| [`exp3_alpha01_conc50`](exp3_alpha01_conc50/README.md) | 0.1 (strong non-IID) | 50 |

Shared by all three: CIFAR-10, `cifar_cnn`, 100 clients, 2 local epochs, batch 50, lr 0.03, 1000 simulated seconds,
a clock fixed at 0.035 s per batch (identical simulation on any machine), seed 1. They are the
`../../settings_cifar10.yaml` preset with `max_time`, `dirichlet_alpha`, `concurrency`, `seconds_per_batch` and
`seeds` changed. Run on Colab (T4): sync FedAvg, FedBuff and CA2FL on 2026-12-02; FedAsync and CA2FL client on
2026-12-03.

## Results

Final test accuracy at 1000 simulated seconds, and in brackets the accuracy of the worst-10% clients (one seed):

| Approach | Exp 1 | Exp 2 | Exp 3 |
|---|---|---|---|
| Sync FedAvg | 51.0% (35.2) | 31.8% (3.9) | 29.1% (6.3) |
| FedAsync | 63.9% (55.2) | 48.0% (23.1) | 56.7% (32.3) |
| FedBuff K=5 | **67.9%** (61.0) | 52.7% (28.8) | **63.5%** (43.3) |
| CA2FL K=5 | 67.0% (60.3) | 57.6% (42.7) | 29.9% (4.8) |
| CA2FL client K=5 | 66.0% (60.0) | **61.4%** (51.6) | 32.3% (13.9) |

- Sync FedAvg is the slowest everywhere: every round waits for its slowest client (340-580 updates vs 2,100-7,300).
- FedAsync trails FedBuff in every experiment: every update moves the global model on its own, and its updates are
  4-5x staler (18.9 vs 3.8 global versions in exp1).
- Stronger non-IID data (exp1 -> exp2) hurts every approach; the two CA2FL variants hold up best and serve the
  worst-10% of clients best.
- At 50 concurrent clients CA2FL becomes unstable at `server_rate = 0.5`. [`exp3_ca2fl_check`](exp3_ca2fl_check/README.md)
  explains why (stale cached updates applied at a fixed step, without a staleness discount) and shows it reproduces
  and that a smaller step or staleness scaling fixes it. Those variants are diagnostics only: the comparison above
  keeps the same CA2FL configuration in every experiment.
- **CA2FL client** gives the same global models as CA2FL (same update schedule in every experiment; the update rule
  only differs when a client appears twice in one buffer: once in exp1 and exp2, never in exp3). Its gaps to CA2FL
  (-1.0, +3.8, +2.5 points) are run-to-run noise: the second-half mean accuracies are 63.2 vs 63.6, 55.6 vs 55.7
  and 28.6 vs 32.9 (exp3 is unstable). What changes is the server's cost: 7 models of memory instead of 106 and
  5-7x faster aggregation. See [`ca2fl_client_cache/`](ca2fl_client_cache/README.md).

> **Caution:** one seed. Differences of a few points between close approaches are within run-to-run noise.

> **Correction:** the first version of this comparison used FedAsync without the paper's local regulariser
> (`fedasync`, alpha 0.6, polynomial staleness 0.5). It now follows the paper's Algorithm 1 (`rho = 0.005`). The old
> runs stay in `<experiment>/raw/fedasync_seed1_*` but are no longer in the reports (63.1%, 49.2%, 57.4%: within a
> point of the new ones).

## Folder layout

| Path | Content |
|---|---|
| `<experiment>/` | report: `README.md`, `key_metrics.png`/`.csv`, `comparison_*.csv`/`.png`, executed `compare.ipynb`, `settings.yaml` |
| `<experiment>/raw/` | per-seed `_metrics.csv` and `_updates.csv` of every approach |
| `<experiment>/logs/` | one log per job |
| `ca2fl_client_cache/` | CA2FL with client-side caches: the algorithm, why it is correct, what changes |
| `exp3_ca2fl_check/` | CA2FL diagnosis: two variants (`raw/`, `logs/`), figure and summary |
| `exp3_ca2fl_rerun/raw/` | the unchanged CA2FL on exp3, run a second time |
| `settings_<experiment>.yaml` | the settings of each experiment |
| `run_experiments.py` | runs experiments x approaches x seeds in parallel; skips finished jobs; builds the reports |
| `make_report.py` | builds one experiment's report from its `raw/` |
| `run_ca2fl_check.py`, `make_ca2fl_check_report.py` | the CA2FL diagnosis |
| `colab_run.ipynb` | runs everything on a Colab GPU with this folder kept on Google Drive |
| `approaches_new/` | approach notebooks newer than the commit Colab clones (copied into the clone by `colab_run.ipynb`) |

## Running

Uses the project's `simulator.ipynb`, `approaches/` and `compare.ipynb`. From this folder:

```bash
python run_experiments.py exp1_alpha05_conc20 exp2_alpha01_conc20 exp3_alpha01_conc50 --parallel 4
python make_report.py exp1_alpha05_conc20          # rebuild one report
python run_ca2fl_check.py                          # CA2FL variants; add "ca2fl" to rerun the unchanged one
python make_ca2fl_check_report.py
```

An approach can carry parameters: `--approaches fedasync:rho=0.005` runs `FedAsync(rho=0.005)`, saved as
`fedasync_rho=0.005`.

On Colab: this folder is on Google Drive as `FL experiments CIFAR-10`. Open `colab_run.ipynb` from there, choose a
T4 GPU and run all cells. CIFAR-10 is copied from `MyDrive/FL data/`, so it is not downloaded again. Finished jobs are
skipped. The 5 new jobs took 20 minutes with 2 in parallel.

> **Note:** `run_experiments.py` also applies a one-line GPU fix to older copies of `simulator.ipynb` (the server
> model is kept on the CPU, like client updates). The project's `simulator.ipynb` already contains it; on the CPU the
> results are identical either way.

> **Important:** on Colab the scripts must be called through the linked project path (as `colab_run.ipynb` does):
> Colab's working folder resolves to the Drive path, where the project root cannot be found.
