"""Student accuracy vs noise level for FedKD (published), FedKD without hidden-state loss and FedAvg (both datasets).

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
    "FedKD (published loss)": ("#eb6834", "-", "o", {
        "sf": ["statefarm_baseline_frozen", "dp_sf_s1em4", "dp_sf_s1em3", "dp_sf_s1em2"],
        "c100": ["cifar100_baseline_frozen", "dp_c100_s1em4", "dp_c100_s1em3", "dp_c100_s1em2"]}),
    "FedKD without hidden-state loss": ("#2a78d6", "-", "s", {
        "sf": ["fedkd_nohid_sf", "fedkd_nohid_sf_s1em4", "fedkd_nohid_sf_s1em3", "fedkd_nohid_sf_s1em2"],
        "c100": ["fedkd_nohid_c100", "fedkd_nohid_c100_s1em4", "fedkd_nohid_c100_s1em3", "fedkd_nohid_c100_s1em2"]}),
    "FedAvg (student only)": (INK, "--", "D", {
        "sf": ["fedavg_sf_s0", "fedavg_sf_s1em4", "fedavg_sf_s1em3", "fedavg_sf_s1em2"],
        "c100": ["fedavg_c100_s0", "fedavg_c100_s1em4", "fedavg_c100_s1em3", "fedavg_c100_s1em2"]}),
}
PANELS = [("State Farm (5 unseen drivers)", "sf"), ("CIFAR-100 (official test set)", "c100")]


def acc(folder):
    recs = [json.loads(l) for l in open(os.path.join(RES, folder, "run", "metrics.jsonl")) if l.strip()]
    return 100 * sum(r["global_student_acc"] for r in recs[-5:]) / 5


def main():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=BG)
    table = {}
    for ax, (title, ds) in zip(axes, PANELS):
        ax.set_facecolor(BG)
        for label, (color, ls, marker, folders) in METHODS.items():
            ys = [acc(f) for f in folders[ds]]
            table[(ds, label)] = ys
            ax.plot(range(4), ys, color=color, ls=ls, lw=2.2, marker=marker, ms=7, markeredgecolor=BG,
                    markeredgewidth=1.5, label=label)
        ax.set_xticks(range(4), ["no noise", "σ=1e-4", "σ=1e-3", "σ=1e-2"])
        ax.set_ylim(0, 100)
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
    fig.suptitle("Accuracy under noise: FedKD vs FedKD without hidden-state loss vs FedAvg", x=0.01, ha="left",
                 color=INK, fontsize=12)
    fig.text(0.01, 0.005, "Mean of the last 5 of 30 rounds. Same student, clip norms (State Farm 4, CIFAR 2) and noise in "
             "every method; ε per client: 1.5e9 / 1.5e7 / 1.5e5.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    out = os.path.join(RES, "summary_plots", "accuracy_vs_sigma_methods.png")
    fig.savefig(out, dpi=150, facecolor=BG)
    print("saved", out)
    for (ds, label), ys in table.items():
        print(f"{ds:5s} {label:32s} " + "  ".join(f"{y:5.1f}" for y in ys))


if __name__ == "__main__":
    main()
