"""State Farm: global student accuracy per round, FedAvg vs FedKD without hidden-state loss, one panel per noise level.

sigma=1e-2 has 3 seeds (42, 43, 44): line = mean, band = min-max. Other noise levels: 1 seed.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
INK, MUTED, GRID, BG = "#1f1f1e", "#6b6a63", "#e4e3de", "#fcfcfb"
BLUE = "#2a78d6"
PANELS = [("No noise", "fedavg_sf_s0", "fedkd_nohid_sf"), ("σ = 1e-4", "fedavg_sf_s1em4", "fedkd_nohid_sf_s1em4"),
          ("σ = 1e-3", "fedavg_sf_s1em3", "fedkd_nohid_sf_s1em3"),
          ("σ = 1e-2 (3 seeds)", "fedavg_sf_s1em2", "fedkd_nohid_sf_s1em2")]


def curve(folder):
    recs = [json.loads(l) for l in open(os.path.join(RES, folder, "run", "metrics.jsonl")) if l.strip()]
    return np.array([100 * r["global_student_acc"] for r in recs])


def runs(folder):
    out = [curve(folder)]
    for s in (43, 44):
        if os.path.exists(os.path.join(RES, f"{folder}_seed{s}", "run", "metrics.jsonl")):
            out.append(curve(f"{folder}_seed{s}"))
    return np.stack(out)


def main():
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), facecolor=BG, sharey=True)
    for ax, (title, fa, kd) in zip(axes, PANELS):
        ax.set_facecolor(BG)
        means = {}
        for label, folder, color, ls in [("FedAvg (student only)", fa, INK, "--"),
                                         ("FedKD without hidden-state loss", kd, BLUE, "-")]:
            y = runs(folder)
            x = np.arange(1, y.shape[1] + 1)
            m = y.mean(0)
            means[label] = m[-5:].mean()
            if len(y) > 1:
                ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.12, lw=0)
            ax.plot(x, m, color=color, ls=ls, lw=2, label=label)
        gap = means["FedKD without hidden-state loss"] - means["FedAvg (student only)"]
        ax.set_title(f"{title}\nlast-5 gap: {gap:+.1f} pts", loc="left", fontsize=11, color=INK)
        ax.set_xlim(1, 30)
        ax.set_ylim(0, 100)
        ax.set_xlabel("Round", color=MUTED)
        ax.grid(color=GRID, lw=1)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=MUTED)
    axes[0].set_ylabel("Global student accuracy (%)", color=MUTED)
    axes[0].legend(frameon=False, labelcolor=INK, loc="lower right", fontsize=9)
    fig.suptitle("State Farm: FedKD without hidden-state loss vs FedAvg, by client-side noise level", x=0.01,
                 ha="left", color=INK, fontsize=13)
    fig.text(0.01, 0.01, "Accuracy on the 5 unseen drivers. Clip 4, Gaussian noise on each released student update. "
             "Gap = FedKD minus FedAvg, mean of the last 5 rounds. σ = 1e-2: line = mean of seeds 42-44, band = "
             "min-max; other panels: 1 seed.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    out = os.path.join(RES, "summary_plots", "sf_accuracy_gap_by_sigma.png")
    fig.savefig(out, dpi=150, facecolor=BG)
    print("saved", out)


if __name__ == "__main__":
    main()
