"""Draw the headline comparison table as an image: headline_table.png (values read from <experiment>/stress_metrics.csv).

    python make_headline_table.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).absolute().parent
EXPS = [("s1_n500_conc100_alpha05", "S1: 500 clients, 100 at once, alpha 0.5"),
        ("s2_n1000_conc200_alpha03", "S2: 1000 clients, 200 at once, alpha 0.3"),
        ("s3_n500_conc250_alpha01", "S3: 500 clients, 250 at once, alpha 0.1")]
SERVER, CLIENT, GOOD, BAD = "#d62728", "#9467bd", "#e6f4ea", "#fdecea"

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
    data = {e: pd.read_csv(HERE / e / "stress_metrics.csv", index_col=0) for e, _ in EXPS}
    n_rows = len(ROWS)
    fig, ax = plt.subplots(figsize=(17, 0.52 * (n_rows + 3)))
    ax.set_xlim(0, 100)
    ax.set_ylim(n_rows + 2.2, 0)
    ax.axis("off")
    x_label, w_label = 0, 25
    col_w = (100 - w_label) / 3
    sub_w = col_w / 2

    # header: experiment names, then the two approaches under each
    for j, (_, title) in enumerate(EXPS):
        x0 = w_label + j * col_w
        ax.add_patch(plt.Rectangle((x0, 0), col_w, 1, color="#333333"))
        ax.text(x0 + col_w / 2, 0.5, title, ha="center", va="center", color="white", fontsize=10.5, weight="bold")
        for k, (name, color) in enumerate([("CA2FL original\n(server cache)", SERVER), ("CA2FL client-side\n(our approach)", CLIENT)]):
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
            s, c = data[e].loc[metric, "ca2fl"], data[e].loc[metric, "ca2fl_client_cache"]
            if fmt.endswith(" ms") and metric.endswith("(s)"):          # seconds shown in ms
                s, c = 1000 * s, 1000 * c
            close = abs(s - c) <= 0.03 * max(abs(s), abs(c), 1e-12)          # within 3%: a tie
            better_c = (c < s) if lower else (c > s)
            for k, v in enumerate((s, c)):
                x0 = w_label + j * col_w + k * sub_w
                if close:
                    color = stripe
                else:
                    wins = better_c if k == 1 else not better_c
                    color = GOOD if wins else BAD
                ax.add_patch(plt.Rectangle((x0, y), sub_w, 1, color=color))
                ax.text(x0 + sub_w / 2, y + 0.5, cell(fmt, v), ha="center", va="center", fontsize=10,
                        weight="bold" if (not close and (better_c if k == 1 else not better_c)) else "normal")
            ratio = s / c if lower else c / s
            if not close and better_c and c > 0 and ratio >= 1.3:
                ax.text(w_label + j * col_w + col_w - 0.4, y + 0.85, (f"{ratio:,.0f}x better" if ratio >= 100 else f"{ratio:.3g}x better"), ha="right", va="bottom",
                        fontsize=7, color="#1e7b34")

    # grid lines
    for j in range(4):
        ax.plot([w_label + j * col_w] * 2, [0, n_rows + 2.1], color="#999999", lw=1.2)
    for j in range(3):
        ax.plot([w_label + j * col_w + sub_w] * 2, [1, n_rows + 2.1], color="#dddddd", lw=0.8)
    ax.plot([0, 100], [n_rows + 2.1] * 2, color="#999999", lw=1.2)
    ax.text(0, n_rows + 2.15,
            "Green = better, red = worse, no colour = within 3% (a tie). CIFAR-10, 600 simulated seconds, seed 1, "
            "buffer K = 5, server_rate 0.5; the server's real aggregation time is part of the simulated clock.",
            va="top", fontsize=8.5, color="#555555")
    fig.suptitle("CA2FL stress test: original (server-side cache) vs client-side caches", fontsize=14, weight="bold",
                 y=0.995)
    fig.tight_layout()
    fig.savefig(HERE / "headline_table.png", dpi=150, bbox_inches="tight")
    print("saved", HERE / "headline_table.png")


if __name__ == "__main__":
    main()
