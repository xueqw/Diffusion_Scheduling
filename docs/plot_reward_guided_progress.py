from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "docs" / "figures"


def _style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.18, linewidth=0.8)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["svg.fonttype"] = "none"

    teacher_mean = 86.9141
    heft = 90.9401
    baseline = 89.2656
    reward_ft4 = 88.9714
    reward_gpu = 88.9453

    base_candidates = np.array([92.2630, 92.2865], dtype=np.float64)
    refined_candidates = np.array([88.9714, 88.9453], dtype=np.float64)
    best_of_k_gain = np.array([3.2917, 3.3411], dtype=np.float64)
    teacher_gap = np.array([2.0573, 2.0313], dtype=np.float64)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.8), constrained_layout=True)
    fig.patch.set_facecolor("#f6f2ea")

    accent_blue = "#1f4e79"
    accent_navy = "#16324f"
    accent_gold = "#d28f1f"
    accent_red = "#b54a2d"
    accent_green = "#2f7d4c"
    accent_gray = "#7b7f87"
    accent_dark = "#202124"

    # Panel A: overall comparison
    ax = axes[0]
    _style_axes(ax)
    ax.set_facecolor("#fffdf9")
    labels = [
        "Teacher\nmean",
        "HEFT",
        "Multi-heuristic\nbaseline",
        "Reward\nft4",
        "Reward\nGPU",
    ]
    values = np.array([teacher_mean, heft, baseline, reward_ft4, reward_gpu], dtype=np.float64)
    colors = [accent_gold, accent_red, accent_green, accent_blue, accent_navy]
    bars = ax.bar(labels, values, color=colors, width=0.72)
    ax.set_title("K=8 Final Makespan", fontsize=14, color=accent_dark)
    ax.set_ylabel("Makespan")
    ax.set_ylim(86.2, 91.8)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + 0.08,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=10,
            color=accent_dark,
        )
    ax.annotate(
        "Reward-guided is below the\nprevious diffusion baseline",
        xy=(3.5, reward_gpu),
        xytext=(1.8, 91.2),
        arrowprops={"arrowstyle": "->", "color": accent_navy, "lw": 1.2},
        fontsize=10,
        color=accent_dark,
    )

    # Panel B: proposal-init to final repair
    ax = axes[1]
    ax.set_facecolor("#fffdf9")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="x", alpha=0.18, linewidth=0.8)
    run_labels = ["Reward ft4", "Reward GPU"]
    y_pos = np.array([1, 0], dtype=np.float64)
    ax.hlines(y_pos, refined_candidates, base_candidates, color=accent_gray, linewidth=4, alpha=0.6)
    ax.scatter(base_candidates, y_pos, s=85, color=accent_gray, label="Proposal-init base", zorder=3)
    ax.scatter(refined_candidates, y_pos, s=95, color=accent_blue, label="Best-of-8 refined", zorder=4)
    for idx, gain in enumerate(best_of_k_gain):
        ax.text(
            (base_candidates[idx] + refined_candidates[idx]) / 2.0,
            y_pos[idx] + 0.12,
            f"-{gain:.2f}",
            ha="center",
            va="bottom",
            fontsize=10,
            color=accent_dark,
        )
        ax.text(
            base_candidates[idx] + 0.10,
            y_pos[idx] - 0.18,
            f"base {base_candidates[idx]:.2f}",
            fontsize=9,
            color=accent_gray,
        )
        ax.text(
            refined_candidates[idx] - 0.10,
            y_pos[idx] - 0.18,
            f"final {refined_candidates[idx]:.2f}",
            ha="right",
            fontsize=9,
            color=accent_blue,
        )
    ax.set_yticks(y_pos, labels=run_labels)
    ax.set_title("Proposal to Refined Candidate", fontsize=14, color=accent_dark)
    ax.set_xlabel("Makespan")
    ax.set_xlim(88.2, 92.8)
    ax.legend(frameon=False, fontsize=9, loc="lower right")

    # Panel C: what changed after GPU continuation
    ax = axes[2]
    _style_axes(ax)
    ax.set_facecolor("#fffdf9")
    x = np.arange(2)
    width = 0.48
    bars = ax.bar(x, teacher_gap, width=width, color=accent_gold, label="Gap to teacher")
    ax.set_xticks(x, labels=run_labels)
    ax.set_ylabel("Teacher gap", color=accent_dark)
    ax.set_title("GPU Continuation Effects", fontsize=14, color=accent_dark)
    ax.set_ylim(0.0, 3.8)
    for bar, value in zip(bars, teacher_gap):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + 0.08,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=10,
            color=accent_dark,
        )

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, best_of_k_gain, marker="o", linewidth=2.4, color=accent_blue, label="Best-of-K gain")
    ax2.set_ylabel("Proposal to best improvement", color=accent_blue)
    ax2.set_ylim(0.0, 4.0)
    for idx, value in enumerate(best_of_k_gain):
        ax2.text(
            x[idx],
            value + 0.08,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=10,
            color=accent_blue,
        )

    handles_1, labels_1 = ax.get_legend_handles_labels()
    handles_2, labels_2 = ax2.get_legend_handles_labels()
    ax.legend(handles_1 + handles_2, labels_1 + labels_2, frameon=False, fontsize=9, loc="upper right")
    ax.text(
        0.03,
        0.05,
        "GPU continuation slightly reduced\nfinal makespan and slightly increased\nrepair gain.",
        transform=ax.transAxes,
        fontsize=10,
        color=accent_dark,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f1eadb", "edgecolor": "none"},
    )

    fig.suptitle(
        "Reward-Guided Diffusion Refiner: Progress After GPU Continuation",
        fontsize=18,
        color=accent_dark,
    )

    png_path = OUTPUT_DIR / "dag_priority_reward_guided_progress.png"
    svg_path = OUTPUT_DIR / "dag_priority_reward_guided_progress.svg"
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(svg_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {png_path}")
    print(f"Saved {svg_path}")


if __name__ == "__main__":
    main()
