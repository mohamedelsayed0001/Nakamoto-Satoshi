"""Draw the headline comparison table as an image: headline_table.png (values read from <experiment>/stress_metrics.csv).

    python make_headline_table.py                  # this folder's experiments (two or three arms, whatever is there)
    python make_headline_table.py --root kaggle    # the three-arm rerun
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).absolute().parent
EXPS = [("s1_n500_conc100_alpha05", "S1: 500 clients, 100 at once, alpha 0.5"),
        ("s2_n1000_conc200_alpha03", "S2: 1000 clients, 200 at once, alpha 0.3"),
        ("s3_n500_conc250_alpha01", "S3: 500 clients, 250 at once, alpha 0.1")]
SERVER, INCR, CLIENT, GOOD, BAD = "#d62728", "#ff7f0e", "#9467bd", "#e6f4ea", "#fdecea"
ARMS = [("ca2fl", "CA2FL original\n(server cache)", SERVER),
        ("ca2fl_incremental_h", "CA2FL incremental h\n(server cache)", INCR),
        ("ca2fl_client_cache", "CA2FL client-side\n(our approach)", CLIENT)]

# (row label, metric in stress_metrics.csv, format, lower is better?)
ROWS = [
    ("Server time per aggregation", "Server time per aggregation, mean (ms)", "{:.1f} ms", True),
    ("Server busy share of the run", "Server busy share of the run (%)", "{:.1f}%", True),
    ("Aggregations per simulated second", "Aggregations per simulated second", "{:.2f}", False),
    ("Client updates processed in 600 s", "Client updates processed", "{:,.0f}", False),
    ("Time to do the original's 600 s of work", "Simulated time to process CA2FL's update count (s)", "{:.0f} s", True),
    ("Receive queue, peak length", "Receive queue, peak length (updates)", "{:.0f}", True),
    ("Queue wait per update, mean", "Queue wait per update, mean (s)", "{:,.2f} ms", True),
    ("Update age when applied, mean", "Update age when applied, mean (s)", "{:.2f} s", True),
    ("Staleness, mean (versions)", "Staleness, mean (versions)", "{:.1f}", True),
    ("Server memory (algorithm state)", "Server algorithm state, peak (MB)", "{:.1f} MB", True),
    ("Server memory incl. waiting uploads", "Server memory incl. receive queue, peak (MB)", "{:.1f} MB", True),
    ("Extra memory per client", "Client cache per client, max (MB)", "{:.2f} MB", True),
    ("Client upload preparation per update", "Client upload preparation per update, mean (ms)", "{:.2f} ms", True),
    ("Upload per update", "Upload per update (MB)", "{:.2f} MB", True),
    ("Wall-clock run time of the simulation", "Total wall-clock run time of the simulation (s)", "{:,.0f} s", True),
]


def cell(fmt, v):
    return fmt.format(v).replace(".0 ms", " ms") if v == v else "-"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=None)
    root = Path(p.parse_args().root).absolute() if p.parse_args().root else HERE
    data = {e: pd.read_csv(root / e / "stress_metrics.csv", index_col=0) for e, _ in EXPS}
    arms = [a for a in ARMS if all(a[0] in d for d in data.values())]
    n_rows, n_arms = len(ROWS), len(arms)
    fig, ax = plt.subplots(figsize=(17 if n_arms == 2 else 22, 0.52 * (n_rows + 3)))
    ax.set_xlim(0, 100)
    ax.set_ylim(n_rows + 2.2, 0)
    ax.axis("off")
    x_label, w_label = 0, 25 if n_arms == 2 else 19
    col_w = (100 - w_label) / 3
    sub_w = col_w / n_arms

    # header: experiment names, then the two approaches under each
    for j, (_, title) in enumerate(EXPS):
        x0 = w_label + j * col_w
        ax.add_patch(plt.Rectangle((x0, 0), col_w, 1, color="#333333"))
        ax.text(x0 + col_w / 2, 0.5, title, ha="center", va="center", color="white", fontsize=10.5, weight="bold")
        for k, (_, name, color) in enumerate(arms):
            ax.add_patch(plt.Rectangle((x0 + k * sub_w, 1), sub_w, 1.1, color=color))
            ax.text(x0 + k * sub_w + sub_w / 2, 1.55, name, ha="center", va="center", color="white", fontsize=9, weight="bold")
    ax.add_patch(plt.Rectangle((x_label, 0), w_label, 2.1, color="#333333"))
    ax.text(x_label + 1, 1.05, "Metric", va="center", color="white", fontsize=11, weight="bold")

    for i, (label, metric, fmt, lower) in enumerate(ROWS):
        y = 2.1 + i
        stripe = "#f7f7f7" if i % 2 else "white"
        ax.add_patch(plt.Rectangle((x_label, y), w_label, 1, color=stripe))
        ax.text(x_label + 1, y + 0.5, label, va="center", fontsize=10)
        for j, (e, _) in enumerate(EXPS):
            vals = [float(data[e].loc[metric, a]) for a, _, _ in arms]
            if fmt.endswith(" ms") and metric.endswith("(s)"):          # seconds shown in ms
                vals = [1000 * v for v in vals]
            best = min(vals) if lower else max(vals)
            worst = max(vals) if lower else min(vals)
            for k, v in enumerate(vals):
                x0 = w_label + j * col_w + k * sub_w
                tie = abs(best - worst) <= 0.03 * max(abs(best), abs(worst), 1e-12)   # all within 3%: a tie
                near_best = abs(v - best) <= 0.03 * max(abs(best), abs(v), 1e-12)
                near_worst = abs(v - worst) <= 0.03 * max(abs(worst), abs(v), 1e-12)
                color = stripe if tie else (GOOD if near_best else BAD if near_worst else stripe)
                ax.add_patch(plt.Rectangle((x0, y), sub_w, 1, color=color))
                ax.text(x0 + sub_w / 2, y + 0.5, cell(fmt, v), ha="center", va="center", fontsize=10,
                        weight="bold" if (not tie and near_best) else "normal")
                ratio = (vals[0] / v if lower else v / vals[0]) if v > 0 else 0
                if k > 0 and not tie and ratio >= 1.3:
                    ax.text(x0 + sub_w - 0.3, y + 0.85, (f"{ratio:,.0f}x" if ratio >= 100 else f"{ratio:.3g}x") + " vs orig.",
                            ha="right", va="bottom", fontsize=6.5, color="#1e7b34")

    # grid lines
    for j in range(4):
        ax.plot([w_label + j * col_w] * 2, [0, n_rows + 2.1], color="#999999", lw=1.2)
    for j in range(3):
        for k in range(1, n_arms):
            ax.plot([w_label + j * col_w + k * sub_w] * 2, [1, n_rows + 2.1], color="#dddddd", lw=0.8)
    ax.plot([0, 100], [n_rows + 2.1] * 2, color="#999999", lw=1.2)
    ax.text(0, n_rows + 2.15,
            "Green = best (within 3%), red = worst, no colour = all within 3% (a tie). CIFAR-10, 600 simulated seconds, seed 1, "
            "buffer K = 5, server_rate 0.5; the server's real aggregation time is part of the simulated clock.",
            va="top", fontsize=8.5, color="#555555")
    fig.suptitle("CA2FL stress test: server-side cache (original and incremental h) vs client-side caches" if n_arms == 3 else
                 "CA2FL stress test: original (server-side cache) vs client-side caches", fontsize=14, weight="bold",
                 y=0.995)
    fig.tight_layout()
    fig.savefig(root / "headline_table.png", dpi=150, bbox_inches="tight")
    print("saved", root / "headline_table.png")


if __name__ == "__main__":
    main()
