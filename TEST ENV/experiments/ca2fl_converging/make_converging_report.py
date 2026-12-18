"""Reports for the converging experiments: mean +- std over seeds of accuracy and cost, per arm.

Reads <exp>/raw/*_metrics.csv and *_updates.csv (made by run_converging.py) and writes, per experiment:
  <exp>/converging_metrics.csv   one row per (arm, seed)
  <exp>/converging_summary.csv   mean and std over seeds, per arm
  <exp>/converging.png           test accuracy over simulated time (mean, band = min..max over seeds)
and prints a markdown table per experiment. Usage: python make_converging_report.py [exp ...]
"""
import re, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).absolute().parent
ORDER = ["ca2fl", "ca2fl_incremental_h", "ca2fl_client_cache", "ca2fl_client_cache_lsa"]
LABEL = {"ca2fl": "CA2FL original (server cache)", "ca2fl_incremental_h": "CA2FL incremental h (server cache)",
         "ca2fl_client_cache": "CA2FL client cache", "ca2fl_client_cache_lsa": "CA2FL client cache + LightSecAgg"}
COLOR = {"ca2fl": "#d62728", "ca2fl_incremental_h": "#ff7f0e", "ca2fl_client_cache": "#9467bd",
         "ca2fl_client_cache_lsa": "#2ca02c"}
# (column name, format) of the summary table
METRICS = [("Final test accuracy (%)", "{:.2f}"), ("Best test accuracy (%)", "{:.2f}"),
           ("Validation accuracy, last 5 evaluations (%)", "{:.2f}"), ("Final worst-10% client accuracy (%)", "{:.2f}"),
           ("Client updates processed", "{:,.0f}"), ("Aggregations", "{:,.0f}"),
           ("Server time per aggregation, mean (ms)", "{:.2f}"), ("Server busy share of the run (%)", "{:.2f}"),
           ("Queue wait per update, mean (ms)", "{:.3f}"), ("Server state, peak (MB)", "{:.1f}"),
           ("Client upload preparation per update, mean (ms)", "{:.2f}"),
           ("Buffers with a repeated client (%)", "{:.2f}"), ("Wall-clock run time (s)", "{:,.0f}")]


def arm_of(run):
    return re.sub(r"_(buffer_size|server_rate)=[^_]+", "", run)


def one_run(mf):
    M = pd.read_csv(mf)
    U = pd.read_csv(Path(str(mf).replace("_metrics.csv", "_updates.csv")))
    last = M.iloc[-1]
    agg = U[U.aggregated]
    # buffers: the updates between two aggregations, ending with the aggregating one
    buf = U.aggregated.shift(fill_value=False).cumsum()
    rep = U.groupby(buf).client.agg(lambda c: c.duplicated().any())[U.groupby(buf).aggregated.any()]
    d = {"run": last.run, "arm": arm_of(last.run), "seed": int(last.seed),
         "Final test accuracy (%)": 100 * last.accuracy, "Best test accuracy (%)": 100 * M.accuracy.max(),
         "Validation accuracy, last 5 evaluations (%)": 100 * M.val_accuracy.tail(5).mean(),
         "Final worst-10% client accuracy (%)": 100 * last.worst10_client_acc,
         "Client updates processed": len(U), "Aggregations": int(U.aggregated.sum()),
         "Server time per aggregation, mean (ms)": 1000 * agg.server_real_seconds.mean(),
         "Server busy share of the run (%)": 100 * last.server_utilisation,
         "Queue wait per update, mean (ms)": 1000 * U.queue_wait.mean(),
         "Server state, peak (MB)": M.server_peak_mb.max(),
         "Client upload preparation per update, mean (ms)": 1000 * U.client_prepare_seconds.mean(),
         "Buffers with a repeated client (%)": 100 * rep.mean(),
         "Wall-clock run time (s)": float(last.wall_total_seconds),
         "h_error, final": last.get("h_error"), "Non-finite uploads replaced": U.get("sa_nonfinite", pd.Series([0])).sum(),
         "Non-finite deltas": U.get("delta_nonfinite", pd.Series([0])).sum()}
    return d, M


def report(exp):
    d = HERE / exp
    files = sorted((d / "raw").glob("*_metrics.csv"))
    if not files:
        print(f"{exp}: no results")
        return
    rows, curves, by_upd = [], {}, {}
    for f in files:
        r, M = one_run(f)
        rows.append(r)
        curves.setdefault(r["arm"], []).append(M[["time", "accuracy"]].set_index("time").accuracy)
        by_upd.setdefault(r["arm"], []).append(M[["updates", "accuracy"]].set_index("updates").accuracy)
    R = pd.DataFrame(rows)
    arms = [a for a in ORDER if a in set(R.arm)]
    R["arm"] = pd.Categorical(R.arm, arms)
    R = R.sort_values(["arm", "seed"])
    R.to_csv(d / "converging_metrics.csv", index=False, float_format="%.6g")
    cols = [m for m, _ in METRICS] + ["h_error, final", "Non-finite uploads replaced", "Non-finite deltas"]
    g = R.groupby("arm", observed=True)[cols]
    S = pd.concat({"mean": g.mean(), "std": g.std()}, axis=1)
    S["seeds"] = g.size()
    S.to_csv(d / "converging_summary.csv", float_format="%.6g")
    # markdown table: metric rows, arm columns, "mean +- std"
    params = (d / "params.json").read_text() if (d / "params.json").exists() else "{} (approach defaults)"
    print(f"\n### {exp}  parameters: {params}  seeds: {sorted(set(R.seed))}\n")
    print("| Metric | " + " | ".join(LABEL[a] for a in arms) + " |")
    print("|---|" + "---|" * len(arms))
    for m, fmt in METRICS:
        cells = []
        for a in arms:
            mu, sd = S.loc[a, ("mean", m)], S.loc[a, ("std", m)]
            cells.append(fmt.format(mu) + (" +- " + fmt.format(sd) if pd.notna(sd) else ""))
        print(f"| {m} | " + " | ".join(cells) + " |")
    # accuracy curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, data, xlabel in ((axes[0], curves, "Simulated time (s)"), (axes[1], by_upd, "Client updates processed")):
        for a in arms:
            # each seed evaluates at slightly different points: interpolate onto a common grid
            step = min(pd.Series(c.index).diff().median() for c in data[a])
            xmax = min(c.index.max() for c in data[a])
            grid = np.arange(0, xmax + step / 2, step)
            C = pd.concat([pd.Series(np.interp(grid, c.index, c.values), grid) for c in data[a]], axis=1)
            ax.plot(C.index, 100 * C.mean(axis=1), marker="o", markersize=3, color=COLOR[a],
                    label=f"{LABEL[a]} (n={C.shape[1]})")
            ax.fill_between(C.index, 100 * C.min(axis=1), 100 * C.max(axis=1), color=COLOR[a], alpha=.15)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test accuracy (%)")
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"{exp}: test accuracy, mean over seeds, band = min..max")
    fig.tight_layout()
    fig.savefig(d / "converging.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    for e in sys.argv[1:] or ["c1_n100_conc20_alpha05", "c2_n500_conc100_alpha05"]:
        report(e)
