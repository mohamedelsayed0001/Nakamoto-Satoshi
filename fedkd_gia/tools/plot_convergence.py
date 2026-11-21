"""Global student accuracy per round: frozen-teacher baseline vs each defense level (both datasets)."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
INK, MUTED, GRID, BG = "#1f1f1e", "#6b6a63", "#e4e3de", "#fcfcfb"
# Baseline = accent; noise levels = one blue ramp, light -> dark as sigma grows; DP-SGD = ink, dashed.
STYLE = {"none": ("#eb6834", "-", "no noise (baseline)"), "1e-4": ("#86b6ef", "-", "σ=1e-4"),
         "1e-3": ("#2a78d6", "-", "σ=1e-3"), "1e-2": ("#0d3f80", "-", "σ=1e-2"),
         "dpsgd": (INK, "--", "DP-SGD ε=8")}
PANELS = [("State Farm (frozen teacher)", "statefarm_baseline_frozen", "dp_sf_s1em", None),
          ("CIFAR-100 (frozen teacher)", "cifar100_baseline_frozen", "dp_c100_s1em", "dpsgd_c100_eps8_small")]


def series(folder):
    recs = [json.loads(l) for l in open(os.path.join(RES, folder, "run", "metrics.jsonl")) if l.strip()]
    return [r["round"] for r in recs], [100 * r["global_student_acc"] for r in recs]


def main():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=BG)
    for ax, (title, base, stem, dpsgd) in zip(axes, PANELS):
        ax.set_facecolor(BG)
        runs = [("none", base)] + [(f"1e-{k}", f"{stem}{k}") for k in (4, 3, 2)] + ([("dpsgd", dpsgd)] if dpsgd else [])
        for key, folder in runs:
            color, ls, label = STYLE[key]
            x, y = series(folder)
            ax.plot(x, y, color=color, ls=ls, lw=2.4 if key == "none" else 2, label=label, zorder=4 if key == "none" else 3)
        ax.set_xlim(1, 30)
        ax.set_ylim(0, 82)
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
        ax.legend(frameon=False, labelcolor=INK, loc="center right" if dpsgd else "upper left", bbox_to_anchor=(1, 0.42) if dpsgd else None, fontsize=9)
    fig.suptitle("Convergence: frozen-teacher baseline vs each defense", x=0.01, ha="left", color=INK, fontsize=12)
    fig.text(0.01, 0.005, "Global student accuracy after each round (State Farm: 5 unseen drivers; CIFAR-100: official "
             "test set). Noise: client-side clip + Gaussian on each update; DP-SGD: per-image, last block only.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    out = os.path.join(RES, "summary_plots", "convergence_baseline_vs_noise.png")
    fig.savefig(out, dpi=150, facecolor=BG)
    print("saved", out)


if __name__ == "__main__":
    main()
