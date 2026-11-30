"""Student accuracy vs noise level for FedKD without hidden-state loss and FedAvg (both datasets).

Each point is the mean global student accuracy over the last 5 of 30 rounds (State Farm moves 2-4 points per round).
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
INK, MUTED, GRID, BG = "#1f1f1e", "#6b6a63", "#e4e3de", "#fcfcfb"
SIGMAS = ["0", "1e-4", "1e-3", "1e-2"]
METHODS = {  # label: (color, linestyle, marker, {dataset: [folder per sigma]})
    "FedKD without hidden-state loss": ("#2a78d6", "-", "s", {
        "sf": ["fedkd_nohid_sf", "fedkd_nohid_sf_s1em4", "fedkd_nohid_sf_s1em3", "fedkd_nohid_sf_s1em2"],
        "c100": ["fedkd_nohid_c100", "fedkd_nohid_c100_s1em4", "fedkd_nohid_c100_s1em3", "fedkd_nohid_c100_s1em2"]}),
    "FedAvg (student only)": (INK, "--", "D", {
        "sf": ["fedavg_sf_s0", "fedavg_sf_s1em4", "fedavg_sf_s1em3", "fedavg_sf_s1em2"],
        "c100": ["fedavg_c100_s0", "fedavg_c100_s1em4", "fedavg_c100_s1em3", "fedavg_c100_s1em2"]}),
}
PANELS = [("State Farm (5 unseen drivers)", "sf"), ("CIFAR-100 (official test set)", "c100")]


def acc1(folder):
    recs = [json.loads(l) for l in open(os.path.join(RES, folder, "run", "metrics.jsonl")) if l.strip()]
    return 100 * sum(r["global_student_acc"] for r in recs[-5:]) / 5


def acc(folder):
    """Mean over the seeds that exist (folder, folder_seed43, folder_seed44); also returns (min, max, n)."""
    vals = [acc1(folder)] + [acc1(f"{folder}_seed{s}") for s in (43, 44)
                             if os.path.exists(os.path.join(RES, f"{folder}_seed{s}", "run", "metrics.jsonl"))]
    return sum(vals) / len(vals), min(vals), max(vals), len(vals)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=BG)
    table = {}
    for ax, (title, ds) in zip(axes, PANELS):
        ax.set_facecolor(BG)
        for label, (color, ls, marker, folders) in METHODS.items():
            stats = [acc(f) for f in folders[ds]]
            ys = [m for m, _, _, _ in stats]
            table[(ds, label)] = stats
            ax.plot(range(4), ys, color=color, ls=ls, lw=2.2, marker=marker, ms=7, markeredgecolor=BG,
                    markeredgewidth=1.5, label=label)
            for i, (m, lo, hi, n) in enumerate(stats):
                if n > 1:
                    ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], color=color, capsize=5, lw=1.5)
                    ax.annotate(f"{m:.1f}% ({n} seeds)", (i, m), xytext=(12, 0), textcoords="offset points",
                                ha="left", va="center", fontsize=8, color=INK)
        ax.set_xticks(range(4), ["no noise", "σ=1e-4", "σ=1e-3", "σ=1e-2"])
        ax.set_ylim(0, 100)
        ax.set_xlim(-0.3, 3.9)
        ax.set_title(title, loc="left", fontsize=12, color=INK)
        ax.set_xlabel("Client-side noise on each released update", color=MUTED)
        ax.set_ylabel("Global student accuracy (%)", color=MUTED)
        ax.grid(color=GRID, lw=1)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=MUTED)
        ax.legend(frameon=False, labelcolor=INK, loc="lower left", fontsize=9)
    fig.suptitle("Accuracy under noise: FedKD without hidden-state loss vs FedAvg", x=0.01, ha="left",
                 color=INK, fontsize=12)
    fig.text(0.01, 0.005, "Mean of the last 5 of 30 rounds. Same student, clip norms (State Farm 4, CIFAR 2) and noise in "
             "every method; ε per client: 1.5e9 / 1.5e7 / 1.5e5.\n"
             "State Farm σ=1e-2: mean of seeds 42-44, bar = "
             "min-max; all other points: 1 seed.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    out = os.path.join(RES, "summary_plots", "accuracy_vs_sigma_methods.png")
    fig.savefig(out, dpi=150, facecolor=BG)
    print("saved", out)
    for (ds, label), stats in table.items():
        print(f"{ds:5s} {label:32s} " + "  ".join(f"{m:5.1f}(n={n})" for m, _, _, n in stats))


if __name__ == "__main__":
    main()
