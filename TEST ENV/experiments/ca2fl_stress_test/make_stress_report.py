"""Build the stress-test reports from the raw CSVs.

    python make_stress_report.py                     # all experiments that have results
    python make_stress_report.py s1_n500_conc100_alpha05
    python make_stress_report.py --root kaggle       # the three-arm rerun under kaggle/<experiment>/

The approaches are those of ORDER whose raw CSVs exist (ca2fl, ca2fl_incremental_h, ca2fl_client_cache).
Writes into each <root>/<experiment>/:
  stress_metrics.csv     every metric of the comparison, one row per metric, one column per approach (+ ratios to ca2fl)
  stress_dashboard.png   3 x 3 figure: accuracy, work done, server cost, memory, queue, staleness, client overhead
  settings.yaml          the exact settings file used
  README.md              settings and the table
and into <root>:
  summary.csv, summary.png   the headline metrics of all experiments side by side
"""
import argparse, shutil, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).absolute().parent
EXPERIMENTS = ["s1_n500_conc100_alpha05", "s2_n1000_conc200_alpha03", "s3_n500_conc250_alpha01"]
ORDER = ["ca2fl", "ca2fl_incremental_h", "ca2fl_client_cache"]
SHORT = {"ca2fl": "CA2FL (server cache)", "ca2fl_incremental_h": "CA2FL incremental h (server cache)",
         "ca2fl_client_cache": "CA2FL client cache"}
COLORS = {"ca2fl": "#d62728", "ca2fl_incremental_h": "#ff7f0e",
          "ca2fl_client_cache": "#9467bd"}     # the first and last: the colours of the main CIFAR-10 reports
ROOT = HERE                                    # results root (--root)


def present(exp):
    return [r for r in ORDER if (ROOT / exp / "raw" / f"{r}_seed1_metrics.csv").exists()]


def load(exp):
    raw = ROOT / exp / "raw"
    runs = present(exp)
    m = {r: pd.read_csv(raw / f"{r}_seed1_metrics.csv") for r in runs}
    u = {r: pd.read_csv(raw / f"{r}_seed1_updates.csv") for r in runs}
    return m, u


def metrics(exp, m, u, S):
    """One dict per approach: name -> value. Keys are human-readable metric names with units."""
    rows = {}
    for r in m:
        M, U = m[r], u[r]
        last = M.iloc[-1]
        agg = U[U.aggregated]
        T = float(last.time)
        n_upd, n_agg = len(U), int(U.aggregated.sum())
        d = {}
        # ---- accuracy (sanity: the point of the test is the cost, not accuracy) ----
        d["Final test accuracy (%)"] = 100 * last.accuracy
        d["Best test accuracy (%)"] = 100 * M.accuracy.max()
        d["Final worst-10% client accuracy (%)"] = 100 * last.worst10_client_acc
        # ---- work done in the time budget ----
        d["Simulated time budget (s)"] = S["max_time"]
        d["Client updates processed"] = n_upd
        d["Aggregations (global versions)"] = n_agg
        d["Aggregations per simulated second"] = n_agg / T
        d["Updates processed per simulated second"] = n_upd / T
        # ---- server computation ----
        d["Server time per aggregation, mean (ms)"] = 1000 * agg.server_real_seconds.mean()
        d["Server time per aggregation, p95 (ms)"] = 1000 * agg.server_real_seconds.quantile(.95)
        d["Server time per aggregation, max (ms)"] = 1000 * agg.server_real_seconds.max()
        d["Server time per received update, mean (ms)"] = 1000 * U.server_real_seconds.mean()
        d["Server compute, total (s)"] = U.server_real_seconds.sum()
        d["Server busy share of the run (%)"] = 100 * last.server_utilisation
        d["Max aggregations per second the server can sustain"] = 1 / (U.server_real_seconds.sum() / n_agg)
        # ---- receive queue and staleness ----
        d["Receive queue, peak length (updates)"] = int(M.queue_peak.max())
        d["Queue wait per update, mean (s)"] = U.queue_wait.mean()
        d["Queue wait per update, p95 (s)"] = U.queue_wait.quantile(.95)
        d["Staleness, mean (versions)"] = U.staleness.mean()
        d["Staleness, p95 (versions)"] = U.staleness.quantile(.95)
        d["Staleness, max (versions)"] = U.staleness.max()
        d["Update age when applied, mean (s)"] = U.age_seconds.mean()
        d["Update age when applied, p95 (s)"] = U.age_seconds.quantile(.95)
        # ---- memory ----
        model_mb = float(last.model_mb)
        d["Model size (MB)"] = model_mb
        d["Server algorithm state, peak (MB)"] = M.server_state_mb.max()
        d["Server algorithm state, peak (models)"] = M.server_state_mb.max() / model_mb
        d["Server memory incl. receive queue, peak (MB)"] = M.server_peak_mb.max()
        d["Client cache per client, max (MB)"] = M.client_cache_max_mb.max()
        d["Client caches, all clients (MB)"] = M.client_cache_total_mb.max()
        d["Clients holding a cache at the end"] = int(last.clients_with_cache)
        # ---- client computation ----
        d["Client upload preparation per update, mean (ms)"] = 1000 * U.client_prepare_seconds.mean()
        d["Client local training per update, mean (ms)"] = 1000 * U.client_train_seconds.mean()
        d["Client overhead vs local training (%)"] = 100 * U.client_prepare_seconds.sum() / U.client_train_seconds.sum()
        # ---- communication ----
        d["Upload per update (MB)"] = model_mb
        d["Uploaded in total (MB)"] = n_upd * model_mb
        # ---- run time ----
        d["Total wall-clock run time of the simulation (s)"] = float(last.wall_total_seconds)
        rows[r] = d
    # how long each other variant needed to do the work CA2FL did in the whole budget
    n = len(u["ca2fl"])
    for r in m:
        U2 = u[r]
        t_same = float(U2.done_time.iloc[n - 1]) if len(U2) >= n else np.nan
        rows[r]["Simulated time to process CA2FL's update count (s)"] = \
            float(m["ca2fl"].time.iloc[-1]) if r == "ca2fl" else t_same
    df = pd.DataFrame(rows)
    for r in m:
        if r != "ca2fl":
            df[ratio_col(r)] = df[r] / df["ca2fl"].replace(0, np.nan)
    return df


def ratio_col(r):
    return f"{r} / ca2fl"


def dashboard(exp, m, u, S, df, out):
    fig, ax = plt.subplots(3, 3, figsize=(16, 13))
    ax = ax.ravel()
    for r in m:
        M, U, c, lab = m[r], u[r], COLORS[r], SHORT[r]
        kw = dict(marker="o", markersize=3, color=c, label=lab)
        ax[0].plot(M.time, 100 * M.accuracy, **kw)
        ax[1].plot(U.done_time, np.arange(1, len(U) + 1), color=c, label=lab)
        A = U[U.aggregated]
        ax[2].plot(A.done_time, np.arange(1, len(A) + 1), color=c, label=lab)
        ax[3].plot(A["update"].values, 1000 * A.server_real_seconds.values, ".", markersize=2, color=c, alpha=.4, label=lab)
        ax[4].plot(M.time, M.server_peak_mb, **kw)
        ax[5].plot(M.time, M.queue_len, **kw)
        bins = np.arange(0, max(u[x].staleness.max() for x in m) + 2)
        ax[6].hist(U.staleness, bins=bins, density=True, histtype="step", color=c, label=lab, linewidth=1.5)
        ax[7].hist(U.age_seconds, bins=60, density=True, histtype="step", color=c, label=lab, linewidth=1.5)
    titles = ["Test accuracy (%) vs simulated time", "Client updates processed (cumulative)",
              "Aggregations (cumulative)", "Server time per aggregation (ms, log)",
              "Server memory incl. receive queue (MB)", "Receive queue length (updates)",
              "Staleness when applied (versions)", "Update age when applied (s)"]
    xl = ["simulated seconds"] * 3 + ["client update number", "simulated seconds", "simulated seconds",
                                      "versions", "simulated seconds"]
    for a, t, x in zip(ax, titles, xl):
        a.set_title(t, fontsize=10)
        a.set_xlabel(x)
        a.grid(alpha=.3)
        a.legend(fontsize=8)
    ax[3].set_yscale("log")
    # memory and overhead bars
    names = ["Server state\n(MB)", "Client caches,\nall clients (MB)", "Server compute\ntotal (s)",
             "Client prep\nper update (ms)"]
    keys = ["Server algorithm state, peak (MB)", "Client caches, all clients (MB)", "Server compute, total (s)",
            "Client upload preparation per update, mean (ms)"]
    x, w = np.arange(len(keys)), .8 / len(m)
    for i, r in enumerate(m):
        vals = [df.loc[k, r] for k in keys]
        bars = ax[8].bar(x + (i - (len(m) - 1) / 2) * w, vals, w, color=COLORS[r], label=SHORT[r])
        for b, v in zip(bars, vals):
            ax[8].text(b.get_x() + b.get_width() / 2, max(v, 1e-3), f"{v:.3g}", ha="center", va="bottom", fontsize=7)
    ax[8].set_xticks(x, names, fontsize=8)
    ax[8].set_yscale("symlog", linthresh=1)
    ax[8].set_title("Memory and computation (symlog)", fontsize=10)
    ax[8].grid(alpha=.3, axis="y")
    ax[8].legend(fontsize=8)
    fig.suptitle(f"{exp}: {S['num_clients']} clients, {S['concurrency']} training at once, Dirichlet alpha "
                 f"{S['dirichlet_alpha']}, {S['max_time']} simulated s (server work is part of the clock)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "stress_dashboard.png", dpi=150)
    plt.close(fig)


def fmt(v):
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "not reached"
        if v != 0 and abs(v) < 1e-3:
            return f"{v:.2e}"
        return f"{v:,.3g}" if abs(v) < 100 else f"{v:,.0f}"
    return f"{v:,}"


def table(df):
    runs = [r for r in ORDER if r in df]
    others = [r for r in runs if r != "ca2fl"]
    head = ["Metric", *[SHORT[r] for r in runs], *[f"{SHORT[r]} / CA2FL" for r in others]]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for k, row in df.iterrows():
        ratios = []
        for r in others:
            v = row[ratio_col(r)]
            ratios.append("" if not np.isfinite(v) else f"{v:.3g}x")
        lines.append("| " + " | ".join([k, *[fmt(row[r]) for r in runs], *ratios]) + " |")
    return "\n".join(lines)


def report(exp):
    out = ROOT / exp
    S = yaml.safe_load(open(HERE / f"settings_{exp}.yaml"))
    shutil.copy(HERE / f"settings_{exp}.yaml", out / "settings.yaml")
    m, u = load(exp)
    df = metrics(exp, m, u, S)
    df.to_csv(out / "stress_metrics.csv", float_format="%.6g")
    dashboard(exp, m, u, S, df, out)
    (out / "README.md").write_text(f"""# {exp}

CA2FL with a server-side cache (recomputing `h` from all caches, and updating it incrementally) against CA2FL with
client-side caches, under stress. Part of the CA2FL stress test (see the stress test's `README.md` for the method).

| Setting | Value |
|---|---|
| Dataset / model | CIFAR-10, `cifar_cnn` ({df.loc['Model size (MB)', 'ca2fl']:.3f} MB of weights) |
| Clients | {S['num_clients']} |
| Training at once (concurrency) | {S['concurrency']} |
| Dirichlet alpha | {S['dirichlet_alpha']} |
| Simulated time budget | {S['max_time']} s |
| Local training | {S['local_epochs']} epochs, batch {S['batch_size']}, lr {S['lr']}, momentum {S['momentum']} |
| All approaches | buffer K = 5, server_rate 0.5 (as in `approaches/ca2fl*.ipynb`) |
| Server work in the clock | yes, scale {S['server_time_scale']} (simulated s per real s of server work) |
| Seed | {S['seeds']} |

![stress dashboard](stress_dashboard.png)

## All metrics

The ratio columns divide each variant's value by the original CA2FL's.

{table(df)}

## Files

| File | Content |
|---|---|
| `stress_dashboard.png` | the figure above |
| `stress_metrics.csv` | the table above |
| `settings.yaml` | the exact settings |
| `raw/` | per-run metrics (one row per evaluation) and updates (one row per client update) |
| `logs/` | one log per run |
""")
    return df


def summary(dfs):
    keys = ["Final test accuracy (%)", "Client updates processed", "Aggregations per simulated second",
            "Server time per aggregation, mean (ms)", "Server busy share of the run (%)",
            "Queue wait per update, mean (s)", "Staleness, mean (versions)", "Update age when applied, mean (s)",
            "Server algorithm state, peak (MB)", "Server memory incl. receive queue, peak (MB)",
            "Client cache per client, max (MB)", "Client upload preparation per update, mean (ms)",
            "Client overhead vs local training (%)", "Simulated time to process CA2FL's update count (s)",
            "Total wall-clock run time of the simulation (s)"]
    rows = []
    for exp, df in dfs.items():
        for k in keys:
            row = dict(experiment=exp, metric=k)
            row.update({r: df.loc[k, r] for r in ORDER if r in df})
            row.update({ratio_col(r): df.loc[k, ratio_col(r)] for r in ORDER if r in df and r != "ca2fl"})
            rows.append(row)
    s = pd.DataFrame(rows)
    s.to_csv(ROOT / "summary.csv", index=False, float_format="%.6g")

    plot = ["Aggregations per simulated second", "Server time per aggregation, mean (ms)",
            "Server algorithm state, peak (MB)", "Update age when applied, mean (s)",
            "Queue wait per update, mean (s)", "Total wall-clock run time of the simulation (s)"]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    x = np.arange(len(dfs))
    for a, k in zip(ax.ravel(), plot):
        runs = [r for r in ORDER if all(r in dfs[e] for e in dfs)]
        w = .8 / len(runs)
        for i, r in enumerate(runs):
            vals = [dfs[e].loc[k, r] for e in dfs]
            bars = a.bar(x + (i - (len(runs) - 1) / 2) * w, vals, w, color=COLORS[r], label=SHORT[r])
            for b, v in zip(bars, vals):
                a.text(b.get_x() + b.get_width() / 2, v, f"{v:.3g}", ha="center", va="bottom", fontsize=7)
        a.set_xticks(x, [e.split("_", 1)[0].upper() + "\n" + e.split("_", 1)[1] for e in dfs], fontsize=8)
        a.set_title(k, fontsize=10)
        a.grid(alpha=.3, axis="y")
        a.legend(fontsize=8)
    fig.suptitle("CA2FL stress test: server-side cache vs client-side caches", fontsize=12)
    fig.tight_layout()
    fig.savefig(ROOT / "summary.png", dpi=150)
    plt.close(fig)
    return s


def main():
    global ROOT
    p = argparse.ArgumentParser()
    p.add_argument("experiments", nargs="*")
    p.add_argument("--root", default=None, help="results root (default: this folder)")
    a = p.parse_args()
    ROOT = Path(a.root).absolute() if a.root else HERE
    exps = a.experiments or [e for e in EXPERIMENTS if {"ca2fl", "ca2fl_client_cache"} <= set(present(e))]
    dfs = {e: report(e) for e in exps}
    for e, df in dfs.items():
        print(f"== {e}")
        print(df.to_string(float_format=lambda v: f"{v:.4g}"))
    if dfs:
        summary(dfs)


if __name__ == "__main__":
    main()
