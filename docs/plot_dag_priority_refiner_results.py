from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


K_VALUES = np.array([1, 2, 4, 8, 16, 32], dtype=np.int32)

HEFT_MAKESPAN = 90.9401

PROPOSAL_INIT_DIFFUSION = np.array([92.5286, 91.4036, 90.2240, 89.3438, 88.4323, 87.6380])
NO_DENOISE = np.array([92.5286, 91.9479, 91.1901, 90.5573, 89.9115, 89.1016])
NOISY_GNN = np.array([92.4479, 91.2448, 90.1615, 89.2526, 88.3802, 87.6380])

SEED_IDS = ["1", "7", "19", "31"]
SEED_MAKESPANS = np.array([87.5469, 87.6380, 87.6849, 87.8281])

PERTURBATION_KEYS = [
    "Priority RMSE",
    "Abs Delta",
    "Position Delta",
    "Pair Flip",
]
REFINER_DIAGNOSTICS = np.array([0.1550, 0.1246, 1.2577, 0.0596])
NO_DENOISE_DIAGNOSTICS = np.array([0.2453, 0.1969, 1.9811, 0.1028])


def _style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.18, linewidth=0.8)


def main():
    output_dir = Path("docs") / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["svg.fonttype"] = "none"

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    fig.patch.set_facecolor("#f6f2ea")

    accent_blue = "#1f4e79"
    accent_gold = "#d28f1f"
    accent_red = "#b54a2d"
    accent_green = "#2f7d4c"
    accent_dark = "#202124"

    # Panel A: K curve
    ax = axes[0, 0]
    _style_axes(ax)
    ax.set_facecolor("#fffdf9")
    ax.plot(K_VALUES, PROPOSAL_INIT_DIFFUSION, marker="o", linewidth=2.6, color=accent_blue, label="Proposal-init diffusion")
    ax.plot(K_VALUES, NO_DENOISE, marker="o", linewidth=2.2, color=accent_red, label="No-denoise ablation")
    ax.plot(K_VALUES, NOISY_GNN, marker="o", linewidth=2.2, color=accent_green, label="Noisy-GNN")
    ax.axhline(HEFT_MAKESPAN, linestyle="--", linewidth=1.6, color=accent_gold, label="HEFT")
    ax.set_xscale("log", base=2)
    ax.set_xticks(K_VALUES, labels=[str(value) for value in K_VALUES])
    ax.set_title("K Curve on Hard Synthetic", fontsize=14, color=accent_dark)
    ax.set_xlabel("Best-of-K candidates")
    ax.set_ylabel("Makespan")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.annotate(
        "Denoising gain at K=32: -1.46\nvs no-denoise",
        xy=(32, PROPOSAL_INIT_DIFFUSION[-1]),
        xytext=(9, 91.1),
        arrowprops={"arrowstyle": "->", "color": accent_blue, "lw": 1.2},
        fontsize=9,
        color=accent_dark,
    )

    # Panel B: final comparison against HEFT
    ax = axes[0, 1]
    _style_axes(ax)
    ax.set_facecolor("#fffdf9")
    labels = ["HEFT", "Proposal", "No-denoise\nK=32", "Diffusion\nK=32", "Noisy-GNN\nK=32"]
    values = np.array([HEFT_MAKESPAN, PROPOSAL_INIT_DIFFUSION[0], NO_DENOISE[-1], PROPOSAL_INIT_DIFFUSION[-1], NOISY_GNN[-1]])
    colors = [accent_gold, "#7b7f87", accent_red, accent_blue, accent_green]
    bars = ax.bar(labels, values, color=colors, width=0.72)
    ax.set_title("Where We Stand vs HEFT", fontsize=14, color=accent_dark)
    ax.set_ylabel("Makespan")
    ax.set_ylim(values.min() - 1.0, values.max() + 1.0)
    for bar, value in zip(bars, values):
        gap = value - HEFT_MAKESPAN
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + 0.18,
            f"{value:.2f}\n({gap:+.2f})",
            ha="center",
            va="bottom",
            fontsize=9,
            color=accent_dark,
        )

    # Panel C: multi-seed stability
    ax = axes[1, 0]
    _style_axes(ax)
    ax.set_facecolor("#fffdf9")
    x = np.arange(len(SEED_IDS))
    ax.bar(x, SEED_MAKESPANS, color=accent_blue, width=0.55, alpha=0.85)
    ax.scatter(x, SEED_MAKESPANS, color="#0d2538", zorder=3, s=28)
    mean_value = float(SEED_MAKESPANS.mean())
    std_value = float(SEED_MAKESPANS.std())
    ax.axhline(HEFT_MAKESPAN, linestyle="--", linewidth=1.6, color=accent_gold, label="HEFT")
    ax.axhline(mean_value, linestyle="-", linewidth=1.4, color=accent_dark, alpha=0.8, label="Seed mean")
    ax.fill_between(
        [-0.6, len(SEED_IDS) - 0.4],
        mean_value - std_value,
        mean_value + std_value,
        color=accent_blue,
        alpha=0.12,
        label=f"Std = {std_value:.2f}",
    )
    ax.set_xticks(x, labels=[f"seed {seed}" for seed in SEED_IDS])
    ax.set_title("K=32 Stability Across Seeds", fontsize=14, color=accent_dark)
    ax.set_ylabel("Makespan")
    ax.set_ylim(min(SEED_MAKESPANS.min(), HEFT_MAKESPAN) - 0.8, max(SEED_MAKESPANS.max(), HEFT_MAKESPAN) + 0.4)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.text(
        0.02,
        0.05,
        f"Mean = {mean_value:.2f}\nStd = {std_value:.2f}",
        transform=ax.transAxes,
        fontsize=10,
        color=accent_dark,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f1eadb", "edgecolor": "none"},
    )

    # Panel D: perturbation diagnostics
    ax = axes[1, 1]
    _style_axes(ax)
    ax.set_facecolor("#fffdf9")
    normalized_refiner = REFINER_DIAGNOSTICS / NO_DENOISE_DIAGNOSTICS
    positions = np.arange(len(PERTURBATION_KEYS))
    bars = ax.bar(positions, normalized_refiner, color=accent_blue, width=0.58)
    ax.axhline(1.0, linestyle="--", linewidth=1.4, color=accent_red)
    ax.set_xticks(positions, labels=PERTURBATION_KEYS, rotation=18, ha="right")
    ax.set_title("Refiner Uses Smaller, Better-Targeted Edits", fontsize=14, color=accent_dark)
    ax.set_ylabel("Refiner / No-denoise")
    ax.set_ylim(0.0, 1.15)
    for bar, raw_refiner, raw_no_denoise in zip(bars, REFINER_DIAGNOSTICS, NO_DENOISE_DIAGNOSTICS):
        ratio = raw_refiner / raw_no_denoise
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            ratio + 0.03,
            f"{ratio:.2f}x",
            ha="center",
            va="bottom",
            fontsize=9,
            color=accent_dark,
        )
    ax.text(
        0.02,
        0.93,
        "Lower is better.\nDespite smaller edits,\nrefiner achieves better makespan.",
        transform=ax.transAxes,
        fontsize=10,
        color=accent_dark,
        va="top",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f1eadb", "edgecolor": "none"},
    )

    fig.suptitle(
        "Proposal-Init Diffusion Refiner: What It Adds Beyond Noisy Search",
        fontsize=18,
        color=accent_dark,
    )

    svg_path = output_dir / "dag_priority_refiner_overview.svg"
    png_path = output_dir / "dag_priority_refiner_overview.png"
    fig.savefig(svg_path, dpi=200, bbox_inches="tight")
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {svg_path}")
    print(f"Saved {png_path}")


if __name__ == "__main__":
    main()
