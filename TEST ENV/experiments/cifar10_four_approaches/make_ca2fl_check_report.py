"""Build exp3_ca2fl_check/ca2fl_check.png and summary.csv: the CA2FL variants next to the original exp3 CA2FL,
its plain rerun, and FedBuff.

    python make_ca2fl_check_report.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).absolute().parent
EXP = "exp3_alpha01_conc50"
OUT = HERE / "exp3_ca2fl_check"
RUNS = [  # (file prefix, raw folder, legend, colour)
    ("fedbuff", HERE / EXP / "raw", "FedBuff K=5 (original)", "#2ca02c"),
    ("ca2fl", HERE / EXP / "raw", "CA2FL K=5, server_rate 0.5 (original)", "#d62728"),
    ("ca2fl", HERE / "exp3_ca2fl_rerun" / "raw", "CA2FL K=5, server_rate 0.5 (rerun)", "#ff9896"),
    ("ca2fl_server_rate=0.2", OUT / "raw", "CA2FL K=5, server_rate 0.2", "#9467bd"),
    ("ca2fl_stale", OUT / "raw", "CA2FL K=5, staleness-scaled deltas", "#8c564b"),
]


def main():
    rows, curves = [], {}
    for prefix, folder, label, colour in RUNS:
        m = pd.read_csv(folder / f"{prefix}_seed1_metrics.csv")
        u = pd.read_csv(folder / f"{prefix}_seed1_updates.csv")
        acc = m.accuracy.to_numpy() * 100
        half = acc[len(acc) // 2:]
        last = m.iloc[-1]
        rows.append({"run": label, "final_acc_pct": round(acc[-1], 2), "best_acc_pct": round(acc.max(), 2),
                     "mean_acc_2nd_half_pct": round(float(half.mean()), 2),
                     "worst10_clients_acc_pct": round(last.worst10_client_acc * 100, 2),
                     "final_test_loss": round(last.loss, 3),
                     "acc_jitter_2nd_half_pts": round(float(np.mean(np.abs(np.diff(half)))), 2),
                     "client_train_loss_last500": round(u.train_loss.tail(500).mean(), 3),
                     "updates": int(last.updates), "mean_staleness": round(u.staleness.mean(), 2)})
        curves[label] = (m.time, acc, m.loss, colour)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "summary.csv", index=False)

    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    for label, (time, acc, loss, colour) in curves.items():
        ax[0].plot(time, acc, marker="o", markersize=3, color=colour, label=label)
        ax[1].plot(time, loss, marker="o", markersize=3, color=colour, label=label)
    ax[0].set(title="Test accuracy vs simulated time", xlabel="Simulated time (s)", ylabel="Accuracy (%)")
    ax[1].set(title="Test loss vs simulated time", xlabel="Simulated time (s)", ylabel="Test loss")
    b = ax[2].bar(range(len(t)), t.final_acc_pct, color=[c for *_, c in curves.values()])
    ax[2].set_xticks(range(len(t)), [r.replace(" (", "\n(").replace("K=5, ", "K=5\n") for r in t.run], fontsize=7)
    ax[2].set(title="Final accuracy at 1000 s", ylabel="Accuracy (%)")
    for bar, v in zip(b, t.final_acc_pct):
        ax[2].annotate(f"{v:.1f}", (bar.get_x() + bar.get_width() / 2, v), ha="center", va="bottom", fontsize=9,
                       xytext=(0, 3), textcoords="offset points")
    for a in ax:
        a.grid(alpha=.3)
    ax[0].legend(fontsize=8)
    fig.suptitle(f"Why CA2FL degrades in {EXP} (CIFAR-10, alpha=0.1, 50 concurrent, seed 1)", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "ca2fl_check.png", dpi=150, bbox_inches="tight")
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
