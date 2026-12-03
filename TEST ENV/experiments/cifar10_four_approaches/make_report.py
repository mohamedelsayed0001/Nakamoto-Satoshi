"""Build the report of one experiment in this folder from its raw CSVs (<experiment>/raw/).

    python make_report.py exp1_alpha05_conc20

Writes into <experiment>/:
  compare.ipynb                 the project's compare.ipynb executed on this experiment (outputs kept)
  comparison_*.csv, *.png       its tables and plots, same as the other reports
  key_metrics.png               one figure with the most important metrics
  key_metrics.csv               the numbers behind it
  settings.yaml                 the exact settings file used
  README.md                     what was run and the headline table
"""
import re, shutil, subprocess, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pandas as pd
import yaml
from nbclient import NotebookClient

HERE = Path(__file__).absolute().parent                                   # this experiment folder
ROOT = next(p for p in HERE.parents if (p / "settings.yaml").exists())   # the project (simulator, compare.ipynb)
# FedAsync runs as in its paper (Xie et al., Algorithm 1, CIFAR-10 setting): alpha 0.6, polynomial staleness function
# with a = 0.5, local regulariser rho = 0.005. The earlier "fedasync" runs (no regulariser) stay in raw/ but are
# left out of the reports.
ORDER = ["sync_fedavg", "fedasync_rho=0.005", "fedbuff", "ca2fl", "ca2fl_client_cache"]
SHORT = {"sync_fedavg": "Sync FedAvg", "fedasync_rho=0.005": "FedAsync", "fedbuff": "FedBuff K=5",
         "ca2fl": "CA2FL K=5", "ca2fl_client_cache": "CA2FL client K=5"}
COLORS = {"sync_fedavg": "#1f77b4", "fedasync_rho=0.005": "#ff7f0e", "fedbuff": "#2ca02c", "ca2fl": "#d62728",
          "ca2fl_client_cache": "#9467bd"}


def run_compare(exp, out):
    """Execute the project's compare.ipynb on <experiment>/raw/ and keep its tables and plots in <experiment>/."""
    raw = out / "raw"
    nb = nbformat.read(ROOT / "compare.ipynb", as_version=4)
    nb.cells[2].source = (nb.cells[2].source
                          .replace('SETTINGS_FILE = "settings.yaml"', f"SETTINGS_FILE = {str(HERE / f'settings_{exp}.yaml')!r}")
                          .replace("RUNS = None ", f"RUNS = {ORDER!r}")
                          )
    nb.cells[2].source = re.sub(r"^ORDER = .*$", f"ORDER = {ORDER!r}", nb.cells[2].source, flags=re.M)   # legend order
    nb.cells[4].source = nb.cells[4].source.replace("OUT = results_folder()", f"OUT = Path({str(raw)!r})")
    NotebookClient(nb, timeout=None, resources={"metadata": {"path": str(ROOT)}}).execute(stderr=subprocess.DEVNULL)
    nbformat.write(nb, out / "compare.ipynb")
    for f in raw.glob("comparison_*"):            # compare.ipynb saves next to the data; keep them beside the report
        shutil.move(str(f), out / f.name)


def key_metrics(exp, out, S):
    res = out / "raw"
    m = pd.concat([pd.read_csv(f) for f in res.glob("*_seed*_metrics.csv")])
    u = pd.concat([pd.read_csv(f) for f in res.glob("*_seed*_updates.csv") if f.stat().st_size > 1])
    runs = [r for r in ORDER if r in set(m.run)]
    final = m.groupby(["run", "seed"]).tail(1)
    best = final.groupby("run").accuracy.mean().max()
    target = round(0.9 * best, 3)

    rows = []
    for r in runs:
        f, g, ur = final[final.run == r], m[m.run == r], u[u.run == r]
        hits = [s[s.accuracy >= target].time.min() for _, s in g.groupby("seed")]
        hits = [h for h in hits if not np.isnan(h)]
        rows.append({
            "run": r, "approach": SHORT[r],
            "final_acc": 100 * f.accuracy.mean(), "final_acc_std": 100 * f.accuracy.std(),
            "worst10_acc": 100 * f.worst10_client_acc.mean(), "worst10_acc_std": 100 * f.worst10_client_acc.std(),
            "time_to_target_s": np.mean(hits) if hits else np.nan, "seeds_reaching_target": len(hits),
            "updates": f.updates.mean(), "global_versions": f.version.mean(),
            "mean_staleness": ur.staleness.mean() if len(ur) else 0.0,
            "mb_per_update": ((f.download_mb + f.upload_mb) / f.updates.clip(lower=1)).mean(),
        })
    k = pd.DataFrame(rows)
    k[["final_acc_std", "worst10_acc_std"]] = k[["final_acc_std", "worst10_acc_std"]].fillna(0.0)   # one seed: no spread
    k.round(3).to_csv(out / "key_metrics.csv", index=False)

    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    x, c, names = np.arange(len(runs)), [COLORS[r] for r in runs], [SHORT[r] for r in runs]

    def bars(a, col, title, ylabel, err=None, fmt="{:.1f}"):
        b = a.bar(x, k[col].fillna(0), yerr=None if err is None else k[err], color=c, capsize=4)
        a.set_xticks(x, names, fontsize=8, rotation=15)
        a.set(title=title, ylabel=ylabel)
        a.grid(alpha=.3, axis="y")
        for bar, v in zip(b, k[col]):
            a.annotate("never" if np.isnan(v) else fmt.format(v), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                       ha="center", va="bottom", fontsize=9, xytext=(0, 3), textcoords="offset points")

    a = ax[0, 0]
    for r in runs:
        g = m[m.run == r].assign(t=lambda d: (d.time / S["eval_interval"]).round() * S["eval_interval"])
        s = g.groupby("t").accuracy.agg(["mean", "std", "count"])
        s = s[s["count"] == g.seed.nunique()]
        a.plot(s.index, 100 * s["mean"], marker="o", markersize=3, color=COLORS[r], label=SHORT[r])
        a.fill_between(s.index, 100 * (s["mean"] - s["std"].fillna(0)), 100 * (s["mean"] + s["std"].fillna(0)),
                       color=COLORS[r], alpha=.15)
    a.axhline(100 * target, color="grey", ls="--", lw=1)
    a.set(title="Test accuracy vs simulated time" + (" (mean, band = 1 std)" if len(S["seeds"]) > 1 else ""), xlabel="Simulated time (s)", ylabel="Accuracy (%)")
    a.grid(alpha=.3)
    a.legend(fontsize=8)
    bars(ax[0, 1], "final_acc", f"Final accuracy at {S['max_time']} s", "Accuracy (%)", "final_acc_std")
    bars(ax[0, 2], "worst10_acc", "Fairness: worst-10% clients accuracy", "Accuracy (%)", "worst10_acc_std")
    bars(ax[1, 0], "time_to_target_s", f"Time to reach {100 * target:.1f}% (90% of best)", "Simulated seconds", fmt="{:.0f}")
    bars(ax[1, 1], "mean_staleness", "Mean staleness of an update", "Global versions", fmt="{:.2f}")
    bars(ax[1, 2], "updates", "Client updates received (throughput)", "Updates", fmt="{:.0f}")
    fig.suptitle(f"{exp}: CIFAR-10, Dirichlet alpha={S['dirichlet_alpha']}, {S['num_clients']} clients, "
                 f"{S['concurrency']} concurrent, {len(S['seeds'])} seeds", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "key_metrics.png", dpi=150, bbox_inches="tight")
    return k, target, runs


def main(exp):
    out = HERE / exp
    S = yaml.safe_load((HERE / f"settings_{exp}.yaml").read_text())
    shutil.copy2(HERE / f"settings_{exp}.yaml", out / "settings.yaml")
    run_compare(exp, out)
    k, target, runs = key_metrics(exp, out, S)

    def pm(mean, std):
        return mean.map("{:.2f}".format) + ((" ± " + std.map("{:.2f}".format)) if len(S["seeds"]) > 1 else "")

    t = k.assign(**{
        "Final accuracy (%)": pm(k.final_acc, k.final_acc_std),
        "Worst-10% clients (%)": pm(k.worst10_acc, k.worst10_acc_std),
        f"Time to {100 * target:.1f}% (s)": [("never" if np.isnan(v) else f"{v:.0f}") + f" ({n}/{len(S['seeds'])})"
                                            for v, n in zip(k.time_to_target_s, k.seeds_reaching_target)],
        "Updates": k.updates.round().astype(int), "Mean staleness": k.mean_staleness.round(2)})
    cols = ["approach", "Final accuracy (%)", "Worst-10% clients (%)", f"Time to {100 * target:.1f}% (s)", "Updates", "Mean staleness"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in t[cols].itertuples(index=False)]
    (out / "README.md").write_text(f"""# {exp}

CIFAR-10, {S['num_clients']} clients, {S['concurrency']} training at once, Dirichlet alpha = {S['dirichlet_alpha']},
{S['max_time']} simulated seconds, seeds {S['seeds']}. Approaches: {', '.join(SHORT[r] for r in runs)}.
All other settings are in `settings.yaml` (a copy of `settings_{exp}.yaml`).
FedAsync follows its paper (Xie et al., Algorithm 1, CIFAR-10 setting: mixing weight 0.6, polynomial staleness function a = 0.5, local regulariser rho = 0.005, `fedasync:rho=0.005`); CA2FL client is CA2FL with the
cache kept by each client (`../ca2fl_client_cache/`).

![key metrics](key_metrics.png)

{chr(10).join(lines)}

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
""")
    print(f"{exp}/ report written")
    print(t[cols].to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
