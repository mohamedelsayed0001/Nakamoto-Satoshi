"""Build the secure-aggregation reports from the raw CSVs.

    python make_secagg_report.py                      # every experiment that has results
    python make_secagg_report.py s1_n500_conc100_alpha05

Writes into each <experiment>/:
  secagg_metrics.csv      every metric, one row per metric, one column per approach, plus the two stress-test
                          reference columns (the original runs of ../ca2fl_stress_test/, not rerun here)
  secagg_dashboard.png    3 x 3 figure
  README.md               settings, SA parameters, the table
and into this folder:
  summary.csv, summary.png
"""
import shutil, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
try:
    import yaml
    def read_settings(f):
        return yaml.safe_load(open(f))
except ImportError:                       # minimal reader for these flat settings files (no PyYAML installed)
    def read_settings(f):
        out = {}
        for line in open(f):
            line = line.split("#", 1)[0].strip()
            if ":" in line:
                k, v = (x.strip() for x in line.split(":", 1))
                try:
                    out[k] = int(v)
                except ValueError:
                    try:
                        out[k] = float(v)
                    except ValueError:
                        out[k] = v
        return out

HERE = Path(__file__).absolute().parent
STRESS = HERE.parent / "ca2fl_stress_test"
EXPERIMENTS = ["s1_n500_conc100_alpha05", "s2_n1000_conc200_alpha03", "s3_n500_conc250_alpha01", "exp1_alpha05_conc20"]
ORDER = ["ca2fl", "ca2fl_client_cache", "ca2fl_lsa", "ca2fl_client_cache_lsa", "ca2fl_buffalo",
         "ca2fl_client_cache_buffalo"]
SHORT = {"ca2fl": "CA2FL server cache", "ca2fl_client_cache": "CA2FL client cache",
         "ca2fl_lsa": "server cache + LightSecAgg", "ca2fl_client_cache_lsa": "client cache + LightSecAgg",
         "ca2fl_buffalo": "server cache + Buffalo", "ca2fl_client_cache_buffalo": "client cache + Buffalo"}
COLORS = {"ca2fl": "#d62728", "ca2fl_client_cache": "#9467bd", "ca2fl_lsa": "#ff7f0e",
          "ca2fl_client_cache_lsa": "#1f77b4", "ca2fl_buffalo": "#8c564b", "ca2fl_client_cache_buffalo": "#2ca02c"}
REF = {"ca2fl": "reference: ca2fl", "ca2fl_client_cache": "reference: ca2fl_client_cache"}


def load(exp):
    raw = HERE / exp / "raw"
    runs = [r for r in ORDER if (raw / f"{r}_seed1_metrics.csv").exists()]
    m = {r: pd.read_csv(raw / f"{r}_seed1_metrics.csv") for r in runs}
    u = {r: pd.read_csv(raw / f"{r}_seed1_updates.csv") for r in runs}
    return runs, m, u


def metrics(m, u, S, runs):
    rows = {}
    K, conc, N = 5, S["concurrency"], S["num_clients"]
    for r in runs:
        M, U = m[r], u[r]
        last = M.iloc[-1]
        agg = U[U.aggregated]
        T = float(last.time)
        n_upd, n_agg = len(U), int(U.aggregated.sum())
        model_mb = float(last.model_mb)
        sa = "sa_protocol" in M.columns and isinstance(last.get("sa_protocol"), str)
        d = {}
        d["Final test accuracy (%)"] = 100 * last.accuracy
        d["Best test accuracy (%)"] = 100 * M.accuracy.max()
        d["Final worst-10% client accuracy (%)"] = 100 * last.worst10_client_acc
        d["Client updates processed"] = n_upd
        d["Aggregations (global versions)"] = n_agg
        d["Aggregations per simulated second"] = n_agg / T
        d["Updates processed per simulated second"] = n_upd / T
        # server
        d["Server compute per aggregation, mean (ms)"] = 1000 * agg.server_real_seconds.mean()
        d["Server compute per aggregation, p95 (ms)"] = 1000 * agg.server_real_seconds.quantile(.95)
        d["  of which SA decoding / decryption, mean (ms)"] = 1000 * agg.sa_decode_seconds.mean() if sa else 0.0
        d["Server compute per received update, mean (ms)"] = 1000 * U.server_real_seconds.mean()
        d["Recovery network wait per aggregation, mean (ms)"] = 1000 * agg.sa_wait_seconds.mean() if sa else 0.0
        d["Server handling per aggregation incl. wait, mean (ms)"] = \
            d["Server compute per aggregation, mean (ms)"] + d["Recovery network wait per aggregation, mean (ms)"]
        d["Recoveries per aggregation"] = agg.sa_recoveries.mean() if sa else 0.0
        d["Server compute, total (s)"] = U.server_real_seconds.sum()
        d["Server busy share of the run (%)"] = 100 * last.server_utilisation
        d["Max aggregations per second the server can sustain"] = 1000 / d["Server handling per aggregation incl. wait, mean (ms)"] \
            if n_agg else np.nan
        # queue, staleness
        d["Receive queue, peak length (updates)"] = int(M.queue_peak.max())
        d["Queue wait per update, mean (s)"] = U.queue_wait.mean()
        d["Staleness, mean (versions)"] = U.staleness.mean()
        d["Staleness, p95 (versions)"] = U.staleness.quantile(.95)
        d["Update age when applied, mean (s)"] = U.age_seconds.mean()
        d["Update age when applied, p95 (s)"] = U.age_seconds.quantile(.95)
        # correctness
        d["SA exactness failures / recoveries"] = f"{int(last.sa_mismatch_total)} / {int(last.sa_recoveries_total)}" if sa else "-"
        d["Quantised values clipped (count)"] = int(U.sa_clipped.sum()) if sa else 0
        d["h error vs true cache average (max abs)"] = float(last.h_error)
        # memory
        d["Model size (MB)"] = model_mb
        d["Server algorithm state, peak (MB)"] = M.server_state_mb.max()
        d["Server memory incl. receive queue, peak (MB)"] = M.server_peak_mb.max()
        d["Client cache per client, max (MB)"] = M.client_cache_max_mb.max()
        # client cost
        d["Client upload preparation per update, mean (ms)"] = 1000 * U.client_prepare_seconds.mean()
        d["Client SA crypto per update, measured on server CPU (ms)"] = 1000 * float(last.sa_client_bench_seconds) if sa else 0.0
        d["Client SA delay per update in the clock, mean (s)"] = \
            (U.sa_client_compute_s + U.sa_client_upload_s).mean() if sa else 0.0
        job = (U.arrival_time - U.download_time).mean()
        d["Client job length, download to arrival, mean (s)"] = job
        d["Client SA delay vs job length (%)"] = 100 * d["Client SA delay per update in the clock, mean (s)"] / job
        # communication and SA storage
        extra = float(last.sa_client_extra_upload_bytes) / 1e6 if sa else 0.0
        d["Upload per update, model or masked model (MB)"] = model_mb
        d["Extra SA upload per update (MB)"] = extra
        d["Upload per update incl. SA (MB)"] = model_mb + extra
        proto = last.get("sa_protocol") if sa else None
        cache = bool(last.get("sa_server_cache", 0)) if sa else False
        if proto == "lsa":
            L = int(last.sa_L)
            share = L * 4 / 1e6
            d["SA share size (MB)"] = share
            d["Per-user SA download over the run (MB)"] = n_upd * share          # one share of every update
            d["Per-user SA storage (MB)"] = (N if cache else conc + K) * share
            d["Recovery traffic per aggregation (MB)"] = int(last.sa_U) * share
            d["Server relay traffic per update (MB)"] = 2 * extra                 # shares in and out
        elif proto == "buffalo":
            sb = 2 * 2048 // 8 / 1e6 + 1e-6 * 3
            d["SA share size (MB)"] = sb
            d["Per-user SA download over the run (MB)"] = n_upd * sb             # per assistant
            d["Per-user SA storage (MB)"] = (N if cache else conc + K) * sb       # per assistant
            d["Recovery traffic per aggregation (MB)"] = int(last.sa_t) * sb + int(last.sa_k) * K * sb
            d["Server relay traffic per update (MB)"] = extra + int(last.sa_k) * sb
        else:
            for k in ["SA share size (MB)", "Per-user SA download over the run (MB)", "Per-user SA storage (MB)",
                      "Recovery traffic per aggregation (MB)", "Server relay traffic per update (MB)"]:
                d[k] = 0.0
        d["Total wall-clock run time of the simulation (s)"] = float(last.wall_total_seconds)
        rows[r] = d
    df = pd.DataFrame(rows)
    return df


def add_reference(df, exp):
    f = STRESS / exp / "stress_metrics.csv"
    if not f.exists():
        return df
    ref = pd.read_csv(f, index_col=0)
    rename = {"Server time per aggregation, mean (ms)": "Server compute per aggregation, mean (ms)",
              "Server time per aggregation, p95 (ms)": "Server compute per aggregation, p95 (ms)",
              "Server time per received update, mean (ms)": "Server compute per received update, mean (ms)",
              "Upload per update (MB)": "Upload per update, model or masked model (MB)"}
    ref = ref.rename(index=rename)
    for r, col in REF.items():
        if r in ref.columns:
            df[col] = ref[r].reindex(df.index)
    return df


def dashboard(exp, runs, m, u, S, out):
    fig, ax = plt.subplots(3, 3, figsize=(17, 13))
    ax = ax.ravel()
    for r in runs:
        M, U, c, lab = m[r], u[r], COLORS[r], SHORT[r]
        kw = dict(marker="o", markersize=3, color=c, label=lab)
        A = U[U.aggregated]
        ax[0].plot(M.time, 100 * M.accuracy, **kw)
        ax[1].plot(U.done_time, np.arange(1, len(U) + 1), color=c, label=lab)
        ax[2].plot(A.done_time, np.arange(1, len(A) + 1), color=c, label=lab)
        ax[3].plot(A["update"].values, 1000 * A.server_real_seconds.values, ".", markersize=2, color=c, alpha=.4, label=lab)
        ax[4].plot(M.time, M.server_peak_mb, **kw)
        ax[5].plot(M.time, M.queue_len, **kw)
        ax[6].hist(U.age_seconds, bins=60, density=True, histtype="step", color=c, label=lab, linewidth=1.5)
        job = U.arrival_time - U.download_time
        ax[7].hist(job, bins=60, density=True, histtype="step", color=c, label=lab, linewidth=1.5)
        ax[8].plot(M.time, M.server_utilisation * 100, **kw)
    titles = ["Test accuracy (%) vs simulated time", "Client updates processed (cumulative)",
              "Aggregations (cumulative)", "Server compute per aggregation (ms, log)",
              "Server memory incl. receive queue (MB, log)", "Receive queue length (updates)",
              "Update age when applied (s)", "Client job length incl. SA (s)", "Server busy share so far (%)"]
    xl = ["simulated seconds"] * 3 + ["client update number", "simulated seconds", "simulated seconds",
                                      "seconds", "seconds", "simulated seconds"]
    for a, t, x in zip(ax, titles, xl):
        a.set_title(t, fontsize=10)
        a.set_xlabel(x)
        a.grid(alpha=.3)
        a.legend(fontsize=8)
    ax[3].set_yscale("log")
    ax[4].set_yscale("log")
    fig.suptitle(f"{exp}: {S['num_clients']} clients, {S['concurrency']} at once, alpha {S['dirichlet_alpha']}, "
                 f"{S['max_time']} simulated s: CA2FL variants with and without secure aggregation", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "secagg_dashboard.png", dpi=150)
    plt.close(fig)


def fmt(v):
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
        return "-"
    if isinstance(v, (float, np.floating)):
        if v != 0 and abs(v) < 1e-3:
            return f"{v:.2e}"
        return f"{v:,.3g}" if abs(v) < 100 else f"{v:,.0f}"
    return f"{v:,}"


def table(df):
    cols = list(df.columns)
    head = "| Metric | " + " | ".join(SHORT.get(c, c) for c in cols) + " |"
    lines = [head, "|---" * (len(cols) + 1) + "|"]
    for k, row in df.iterrows():
        lines.append(f"| {k} | " + " | ".join(fmt(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def params_table(m, runs):
    lines = []
    for r in runs:
        last = m[r].iloc[-1]
        if "sa_protocol" not in m[r] or not isinstance(last.get("sa_protocol"), str):
            continue
        if last.sa_protocol == "lsa":
            p = (f"N={int(last.sa_N)}, privacy T={int(last.sa_T)}, dropout D={int(last.sa_D)}, answers awaited "
                 f"U={int(last.sa_U)}, share length L={int(last.sa_L)} (field elements, 24-bit prime field)")
        else:
            p = (f"k={int(last.sa_k)} assistants, threshold t={int(last.sa_t)}, RLWE ring m={int(last.sa_ring_m)}, "
                 f"q=2^{int(last.sa_logq)}, {int(last.sa_rlwe_blocks)} ciphertext blocks, JL modulus "
                 f"{int(last.sa_jl_bits)} bits, {int(last.sa_jl_ciphertexts)} JL ciphertexts per key")
        lines.append(f"| {SHORT[r]} | {p} |")
    return "| Approach | SA parameters |\n|---|---|\n" + "\n".join(lines)


EXTRA = {"exp1_alpha05_conc20": HERE.parent / "cifar10_four_approaches" / "settings_exp1_alpha05_conc20.yaml"}


def settings_file(exp):
    return EXTRA.get(exp, STRESS / f"settings_{exp}.yaml")


def report(exp):
    out = HERE / exp
    S = read_settings(settings_file(exp))
    S.setdefault("server_time_scale", 1.0)
    shutil.copy(settings_file(exp), out / "settings.yaml")
    runs, m, u = load(exp)
    df = add_reference(metrics(m, u, S, runs), exp)
    df.to_csv(out / "secagg_metrics.csv", float_format="%.6g")
    dashboard(exp, runs, m, u, S, out)
    (out / "README.md").write_text(f"""# {exp}

CA2FL with a server-side cache and with client-side caches, each without secure aggregation (SA), with
LightSecAgg (buffered asynchronous form) and with Buffalo. Part of the CA2FL secure-aggregation experiment (see
`../README.md` for the method). The last two columns are the stress-test reference runs
(`../../ca2fl_stress_test/{exp}/`), copied, not rerun.

| Setting | Value |
|---|---|
| Clients / training at once / Dirichlet alpha | {S['num_clients']} / {S['concurrency']} / {S['dirichlet_alpha']} |
| Simulated time budget | {S['max_time']} s |
| CA2FL | buffer K = 5, server_rate 0.5 (as in `approaches/ca2fl*.ipynb`) |
| Server work in the clock | yes (one CPU thread, scale {S['server_time_scale']}), plus the recovery network wait |
| Seed | {S['seeds']} |

{params_table(m, runs)}

![dashboard](secagg_dashboard.png)

## All metrics

{table(df)}
""", encoding="utf-8")
    return df


SUMMARY_KEYS = ["Final test accuracy (%)", "Client updates processed", "Aggregations per simulated second",
                "Server compute per aggregation, mean (ms)", "  of which SA decoding / decryption, mean (ms)",
                "Recovery network wait per aggregation, mean (ms)", "Server busy share of the run (%)",
                "Queue wait per update, mean (s)", "Update age when applied, mean (s)",
                "Server algorithm state, peak (MB)", "Client SA crypto per update, measured on server CPU (ms)",
                "Client SA delay vs job length (%)", "Upload per update incl. SA (MB)", "Per-user SA storage (MB)",
                "Per-user SA download over the run (MB)", "SA exactness failures / recoveries",
                "Total wall-clock run time of the simulation (s)"]


def summary(dfs):
    rows = []
    for exp, df in dfs.items():
        for k in SUMMARY_KEYS:
            row = dict(experiment=exp, metric=k)
            row.update({c: df.loc[k, c] if k in df.index else np.nan for c in df.columns})
            rows.append(row)
    s = pd.DataFrame(rows)
    s.to_csv(HERE / "summary.csv", index=False, float_format="%.6g")
    plot = ["Aggregations per simulated second", "Server compute per aggregation, mean (ms)",
            "Server busy share of the run (%)", "Server algorithm state, peak (MB)",
            "Update age when applied, mean (s)", "Client SA delay vs job length (%)"]
    fig, ax = plt.subplots(2, 3, figsize=(18, 9))
    exps = list(dfs)
    x = np.arange(len(exps))
    w = .8 / len(ORDER)
    for a, k in zip(ax.ravel(), plot):
        for i, r in enumerate(ORDER):
            vals = [dfs[e].loc[k, r] if r in dfs[e].columns else np.nan for e in exps]
            bars = a.bar(x + (i - (len(ORDER) - 1) / 2) * w, vals, w, color=COLORS[r], label=SHORT[r])
            for b, v in zip(bars, vals):
                if v == v:
                    a.text(b.get_x() + b.get_width() / 2, v, f"{v:.3g}", ha="center", va="bottom", fontsize=6,
                           rotation=90)
        a.set_xticks(x, [e.split("_", 1)[0].upper() + "\n" + e.split("_", 1)[1] for e in exps], fontsize=8)
        a.set_title(k, fontsize=10)
        a.grid(alpha=.3, axis="y")
        if k in ("Server compute per aggregation, mean (ms)", "Server algorithm state, peak (MB)"):
            a.set_yscale("log")
    ax[0, 0].legend(fontsize=8)
    fig.suptitle("CA2FL with and without secure aggregation (server work in the simulated clock)", fontsize=12)
    fig.tight_layout()
    fig.savefig(HERE / "summary.png", dpi=150)
    plt.close(fig)
    return s


def main():
    exps = sys.argv[1:] or [e for e in EXPERIMENTS if (HERE / e / "raw").exists()]
    dfs = {e: report(e) for e in exps}
    for e, df in dfs.items():
        print(f"== {e}")
        print(df.to_string(max_colwidth=14))
    if dfs:
        summary(dfs)


if __name__ == "__main__":
    main()
