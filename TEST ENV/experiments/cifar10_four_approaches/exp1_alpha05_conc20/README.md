# exp1_alpha05_conc20

CIFAR-10, 100 clients, 20 training at once, Dirichlet alpha = 0.5,
1000 simulated seconds, seeds [1]. Approaches: Sync FedAvg, FedAsync, FedBuff K=5, CA2FL K=5, CA2FL client K=5.
All other settings are in `settings.yaml` (a copy of `settings_exp1_alpha05_conc20.yaml`).
FedAsync follows its paper (Xie et al., Algorithm 1, CIFAR-10 setting: mixing weight 0.6, polynomial staleness function a = 0.5, local regulariser rho = 0.005, `fedasync:rho=0.005`); CA2FL client is CA2FL with the
cache kept by each client (`../ca2fl_client_cache/`).

![key metrics](key_metrics.png)

| approach | Final accuracy (%) | Worst-10% clients (%) | Time to 61.1% (s) | Updates | Mean staleness |
|---|---|---|---|---|---|
| Sync FedAvg | 51.00 | 35.15 | never (0/1) | 580 | 0.0 |
| FedAsync | 63.90 | 55.16 | 640 (1/1) | 2108 | 18.86 |
| FedBuff K=5 | 67.90 | 60.99 | 542 (1/1) | 2108 | 3.77 |
| CA2FL K=5 | 66.95 | 60.30 | 421 (1/1) | 2108 | 3.77 |
| CA2FL client K=5 | 65.95 | 59.99 | 421 (1/1) | 2108 | 3.77 |

## Files

| File | Content |
|---|---|
| `key_metrics.png`, `key_metrics.csv` | the most important metrics in one figure, and the numbers behind it |
| `comparison_summary.csv` | final accuracy and loss, mean ± std over seeds |
| `comparison_additional_metrics.csv` | fairness, time and updates to reach a target, staleness, participation |
| `comparison_cost.csv` | server time, server memory, data sent |
| `comparison_*.png` | the standard comparison plots |
| `compare.ipynb` | the comparison notebook, executed on this experiment |
| `raw/` | every per-seed `_metrics.csv` and `_updates.csv`, for later cross-experiment comparisons |
| `logs/` | one log per job |
