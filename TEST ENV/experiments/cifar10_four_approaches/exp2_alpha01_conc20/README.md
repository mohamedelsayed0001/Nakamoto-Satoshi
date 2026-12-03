# exp2_alpha01_conc20

CIFAR-10, 100 clients, 20 training at once, Dirichlet alpha = 0.1,
1000 simulated seconds, seeds [1]. Approaches: Sync FedAvg, FedAsync, FedBuff K=5, CA2FL K=5, CA2FL client K=5.
All other settings are in `settings.yaml` (a copy of `settings_exp2_alpha01_conc20.yaml`).
FedAsync follows its paper (Xie et al., Algorithm 1, CIFAR-10 setting: mixing weight 0.6, polynomial staleness function a = 0.5, local regulariser rho = 0.005, `fedasync:rho=0.005`); CA2FL client is CA2FL with the
cache kept by each client (`../ca2fl_client_cache/`).

![key metrics](key_metrics.png)

| approach | Final accuracy (%) | Worst-10% clients (%) | Time to 55.2% (s) | Updates | Mean staleness |
|---|---|---|---|---|---|
| Sync FedAvg | 31.75 | 3.88 | never (0/1) | 340 | 0.0 |
| FedAsync | 48.00 | 23.07 | never (0/1) | 2198 | 18.68 |
| FedBuff K=5 | 52.65 | 28.77 | 981 (1/1) | 2198 | 3.73 |
| CA2FL K=5 | 57.60 | 42.67 | 620 (1/1) | 2198 | 3.73 |
| CA2FL client K=5 | 61.35 | 51.57 | 661 (1/1) | 2198 | 3.73 |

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
