"""Global student accuracy per round: FedKD (published loss) vs FedKD without hidden-state loss vs plain FedAvg."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
INK, MUTED, GRID, BG = "#1f1f1e", "#6b6a63", "#e4e3de", "#fcfcfb"
METHODS = [("FedKD (published loss)", "#eb6834", "-"), ("FedKD without hidden-state loss", "#2a78d6", "-"),
           ("FedAvg (student only)", INK, "--")]
PANELS = [("State Farm (5 unseen drivers)", ["statefarm_baseline_frozen", "fedkd_nohid_sf", "fedavg_sf_s0"]),
          ("CIFAR-100 (official test set)", ["cifar100_baseline_frozen", "fedkd_nohid_c100", "fedavg_c100_s0"])]


def series(folder):
    recs = [json.loads(l) for l in open(os.path.join(RES, folder, "run", "metrics.jsonl")) if l.strip()]
    return [r["round"] for r in recs], [100 * r["global_student_acc"] for r in recs]


def main():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=BG)
    for ax, (title, folders) in zip(axes, PANELS):
        ax.set_facecolor(BG)
        for (label, color, ls), folder in zip(METHODS, folders):
            x, y = series(folder)
            ax.plot(x, y, color=color, ls=ls, lw=2.2, label=f"{label}: {y[-1]:.1f}%")
        ax.set_xlim(1, 30)
        ax.set_ylim(0, 100)
        ax.set_title(title, loc="left", fontsize=12, color=INK)
        ax.set_xlabel("Round", color=MUTED)
        ax.set_ylabel("Global student accuracy (%)", color=MUTED)
        ax.grid(color=GRID, lw=1)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=MUTED)
        ax.legend(frameon=False, labelcolor=INK, loc="lower right", fontsize=9)
    fig.suptitle("Removing FedKD's hidden-state loss recovers FedAvg-level accuracy", x=0.01, ha="left", color=INK,
                 fontsize=12)
    fig.text(0.01, 0.005, "Same ViT-S student, rounds, local epochs, lr and splits in all runs; FedKD teacher: ViT-B, "
             "last 2 blocks trainable. No noise. Legend: accuracy after round 30.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    out = os.path.join(RES, "summary_plots", "accuracy_fedkd_vs_nohid_vs_fedavg.png")
    fig.savefig(out, dpi=150, facecolor=BG)
    print("saved", out)


if __name__ == "__main__":
    main()
