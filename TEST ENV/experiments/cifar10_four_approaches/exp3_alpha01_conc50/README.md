# exp3_alpha01_conc50

CIFAR-10, 100 clients, 50 training at once, Dirichlet alpha = 0.1,
1000 simulated seconds, seeds [1]. Approaches: Sync FedAvg, FedAsync, FedBuff K=5, CA2FL K=5, CA2FL client K=5.
All other settings are in `settings.yaml` (a copy of `settings_exp3_alpha01_conc50.yaml`).
FedAsync follows its paper (Xie et al., Algorithm 1, CIFAR-10 setting: mixing weight 0.6, polynomial staleness function a = 0.5, local regulariser rho = 0.005, `fedasync:rho=0.005`); CA2FL client is CA2FL with the
cache kept by each client (`../ca2fl_client_cache/`).

![key metrics](key_metrics.png)

| approach | Final accuracy (%) | Worst-10% clients (%) | Time to 57.1% (s) | Updates | Mean staleness |
|---|---|---|---|---|---|
| Sync FedAvg | 29.05 | 6.34 | never (0/1) | 400 | 0.0 |
| FedAsync | 56.65 | 32.31 | 800 (1/1) | 7349 | 48.48 |
| FedBuff K=5 | 63.45 | 43.25 | 521 (1/1) | 7349 | 9.69 |
| CA2FL K=5 | 29.85 | 4.76 | never (0/1) | 7349 | 9.69 |
| CA2FL client K=5 | 32.30 | 13.85 | never (0/1) | 7349 | 9.69 |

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
