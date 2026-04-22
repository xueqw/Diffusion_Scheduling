import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "docs" / "dag_priority_same_proposal_gaussian_vs_diffusion.json"
OUTPUT_DIR = ROOT / "docs" / "figures"


def _style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.18, linewidth=0.8)


def _extract_series(payload):
    k_values = np.array([int(key) for key in payload["same_proposal_budget"].keys()], dtype=np.int32)
    proposal = float(payload["proposal_only"]["makespan_mean"])
    gaussian = np.array([payload["same_proposal_budget"][str(k)]["gaussian"]["makespan_mean"] for k in k_values], dtype=np.float64)
    no_denoise = np.array([payload["same_proposal_budget"][str(k)]["no_denoise"]["makespan_mean"] for k in k_values], dtype=np.float64)
    diffusion = np.array([payload["same_proposal_budget"][str(k)]["diffusion"]["makespan_mean"] for k in k_values], dtype=np.float64)
    diff_minus_gaussian = np.array([
        payload["same_proposal_budget"][str(k)]["diffusion_vs_gaussian"]["left_minus_right_mean"]
        for k in k_values
    ], dtype=np.float64)
    diffusion_win = np.array([
        payload["same_proposal_budget"][str(k)]["diffusion_vs_gaussian"]["left_win_rate"]
        for k in k_values
    ], dtype=np.float64)
    gaussian_win = np.array([
        payload["same_proposal_budget"][str(k)]["diffusion_vs_gaussian"]["right_win_rate"]
        for k in k_values
    ], dtype=np.float64)
    tie_rate = np.array([
        payload["same_proposal_budget"][str(k)]["diffusion_vs_gaussian"]["tie_rate"]
        for k in k_values
    ], dtype=np.float64)
    return {
        "k_values": k_values,
        "proposal": proposal,
        "gaussian": gaussian,
        "no_denoise": no_denoise,
        "diffusion": diffusion,
        "diff_minus_gaussian": diff_minus_gaussian,
        "diffusion_win": diffusion_win,
        "gaussian_win": gaussian_win,
        "tie_rate": tie_rate,
        "teacher_mean": float(payload["teacher_makespan_mean"]),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = json.loads(INPUT_PATH.read_text(encoding="utf-8"))
    data = _extract_series(payload)

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["svg.fonttype"] = "none"

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.8), constrained_layout=True)
    fig.patch.set_facecolor("#f6f2ea")

    accent_blue = "#1f4e79"
    accent_gold = "#d28f1f"
    accent_red = "#b54a2d"
    accent_green = "#2f7d4c"
    accent_dark = "#202124"
    accent_gray = "#6f747b"

    k_values = data["k_values"]
    proposal_line = np.full_like(k_values, data["proposal"], dtype=np.float64)

    # Panel A: same-proposal K curve
    ax = axes[0]
    _style_axes(ax)
    ax.set_facecolor("#fffdf9")
    ax.plot(k_values, proposal_line, marker="o", linewidth=2.0, color=accent_gray, label="Proposal only")
    ax.plot(k_values, data["gaussian"], marker="o", linewidth=2.3, color=accent_green, label="Proposal + Gaussian")
    ax.plot(k_values, data["no_denoise"], marker="o", linewidth=2.1, color=accent_red, label="Proposal + no-denoise")
    ax.plot(k_values, data["diffusion"], marker="o", linewidth=2.6, color=accent_blue, label="Proposal + diffusion")
    ax.axhline(data["teacher_mean"], linestyle="--", linewidth=1.5, color=accent_gold, label="Teacher mean")
    ax.set_xscale("log", base=2)
    ax.set_xticks(k_values, labels=[str(value) for value in k_values])
    ax.set_title("Same-Proposal Best-of-K", fontsize=14, color=accent_dark)
    ax.set_xlabel("Candidate budget K")
    ax.set_ylabel("Makespan")
    ax.legend(frameon=False, fontsize=9, loc="upper right")

    # Panel B: diffusion advantage over Gaussian
    ax = axes[1]
    _style_axes(ax)
    ax.set_facecolor("#fffdf9")
    bars = ax.bar(np.arange(len(k_values)), data["diff_minus_gaussian"], color=accent_blue, width=0.58)
    ax.axhline(0.0, linestyle="--", linewidth=1.3, color=accent_red)
    ax.set_xticks(np.arange(len(k_values)), labels=[f"K={value}" for value in k_values])
    ax.set_title("Diffusion Minus Gaussian", fontsize=14, color=accent_dark)
    ax.set_ylabel("Mean makespan delta")
    ax.text(
        0.02,
        0.96,
        "Lower is better.\nNegative means diffusion wins on average.",
        transform=ax.transAxes,
        va="top",
        fontsize=10,
        color=accent_dark,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f1eadb", "edgecolor": "none"},
    )
    for bar, value in zip(bars, data["diff_minus_gaussian"]):
        offset = -0.03 if value < 0 else 0.03
        va = "top" if value < 0 else "bottom"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + offset,
            f"{value:+.2f}",
            ha="center",
            va=va,
            fontsize=10,
            color=accent_dark,
        )

    # Panel C: pairwise outcome split
    ax = axes[2]
    _style_axes(ax)
    ax.set_facecolor("#fffdf9")
    x = np.arange(len(k_values))
    width = 0.58
    ax.bar(x, data["diffusion_win"], width=width, color=accent_blue, label="Diffusion wins")
    ax.bar(x, data["tie_rate"], width=width, bottom=data["diffusion_win"], color="#d7d2c7", label="Tie")
    ax.bar(
        x,
        data["gaussian_win"],
        width=width,
        bottom=data["diffusion_win"] + data["tie_rate"],
        color=accent_green,
        label="Gaussian wins",
    )
    ax.set_xticks(x, labels=[f"K={value}" for value in k_values])
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Pairwise Outcomes vs Gaussian", fontsize=14, color=accent_dark)
    ax.set_ylabel("Fraction of test graphs")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    for index, k in enumerate(k_values):
        ax.text(
            x[index],
            1.02,
            f"{data['diffusion'][index]:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
            color=accent_dark,
        )

    fig.suptitle(
        "Experiment B: Same-Proposal Gaussian vs Diffusion",
        fontsize=18,
        color=accent_dark,
    )

    svg_path = OUTPUT_DIR / "dag_priority_same_proposal_gaussian_vs_diffusion.svg"
    png_path = OUTPUT_DIR / "dag_priority_same_proposal_gaussian_vs_diffusion.png"
    fig.savefig(svg_path, dpi=200, bbox_inches="tight")
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {svg_path}")
    print(f"Saved {png_path}")


if __name__ == "__main__":
    main()
