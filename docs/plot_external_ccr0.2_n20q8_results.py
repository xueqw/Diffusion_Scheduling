import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SWEEP_PATH = ROOT / "docs" / "external_ccr0.2_n20q8_same_proposal_sweeps.json"
REPORT_PATH = ROOT / "docs" / "external_ccr0.2_n20q8_run.md"
OUTPUT_DIR = ROOT / "docs" / "figures"


def _style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.18, linewidth=0.8)


def _extract_scalar(report_text, label):
    match = re.search(rf"- {re.escape(label)}: `([0-9.]+)`", report_text)
    if not match:
        raise ValueError(f"Could not find {label} in report")
    return float(match.group(1))


def _load_payload():
    sweep_payload = json.loads(SWEEP_PATH.read_text(encoding="utf-8"))
    report_text = REPORT_PATH.read_text(encoding="utf-8")

    evaluation = sweep_payload["evaluation"]
    k_values = np.array([int(k) for k in evaluation.keys()], dtype=np.int32)

    return {
        "k_values": k_values,
        "teacher": _extract_scalar(report_text, "HEFT mean makespan"),
        "proposal": _extract_scalar(report_text, "Proposal-only mean makespan"),
        "gaussian": np.array([evaluation[str(k)]["gaussian_mean"] for k in k_values], dtype=np.float64),
        "diffusion": np.array([evaluation[str(k)]["diffusion_mean"] for k in k_values], dtype=np.float64),
        "no_denoise": np.array([evaluation[str(k)]["no_denoise_mean"] for k in k_values], dtype=np.float64),
        "best_gaussian_std": [evaluation[str(k)]["best_gaussian_std"] for k in k_values],
        "diff_minus_gaussian": np.array(
            [evaluation[str(k)]["diffusion_minus_gaussian_mean"] for k in k_values],
            dtype=np.float64,
        ),
        "diff_minus_no_denoise": np.array(
            [evaluation[str(k)]["diffusion_minus_no_denoise_mean"] for k in k_values],
            dtype=np.float64,
        ),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = _load_payload()

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["svg.fonttype"] = "none"

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.8), constrained_layout=True)
    fig.patch.set_facecolor("#f6f2ea")

    accent_blue = "#1f4e79"
    accent_green = "#2f7d4c"
    accent_red = "#b54a2d"
    accent_gold = "#d28f1f"
    accent_gray = "#6f747b"
    accent_dark = "#202124"

    k_values = data["k_values"]
    proposal_line = np.full_like(k_values, data["proposal"], dtype=np.float64)
    teacher_line = np.full_like(k_values, data["teacher"], dtype=np.float64)

    # Panel A: K-curve overview
    ax = axes[0]
    _style_axes(ax)
    ax.set_facecolor("#fffdf9")
    ax.plot(k_values, teacher_line, linestyle="--", linewidth=1.8, color=accent_gold, label="HEFT")
    ax.plot(k_values, proposal_line, marker="o", linewidth=2.0, color=accent_gray, label="Proposal only")
    ax.plot(k_values, data["gaussian"], marker="o", linewidth=2.2, color=accent_green, label="Best Gaussian")
    ax.plot(k_values, data["no_denoise"], marker="o", linewidth=2.0, color=accent_red, label="No-denoise")
    ax.plot(k_values, data["diffusion"], marker="o", linewidth=2.6, color=accent_blue, label="Diffusion")
    ax.set_xscale("log", base=2)
    ax.set_xticks(k_values, labels=[str(value) for value in k_values])
    ax.set_title("External Folder Best-of-K", fontsize=14, color=accent_dark)
    ax.set_xlabel("Candidate budget K")
    ax.set_ylabel("Makespan")
    ax.legend(frameon=False, fontsize=9, loc="upper right")

    # Panel B: diffusion deltas
    ax = axes[1]
    _style_axes(ax)
    ax.set_facecolor("#fffdf9")
    x = np.arange(len(k_values), dtype=np.float64)
    width = 0.34
    bars_a = ax.bar(x - width / 2.0, data["diff_minus_gaussian"], width=width, color=accent_blue, label="Diffusion - Gaussian")
    bars_b = ax.bar(x + width / 2.0, data["diff_minus_no_denoise"], width=width, color=accent_red, label="Diffusion - no-denoise")
    ax.axhline(0.0, linestyle="--", linewidth=1.3, color=accent_gray)
    ax.set_xticks(x, labels=[f"K={value}" for value in k_values])
    ax.set_title("Diffusion Advantage", fontsize=14, color=accent_dark)
    ax.set_ylabel("Mean makespan delta")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    for bars in [bars_a, bars_b]:
        for bar in bars:
            value = float(bar.get_height())
            offset = -0.03 if value < 0 else 0.03
            va = "top" if value < 0 else "bottom"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                value + offset,
                f"{value:+.2f}",
                ha="center",
                va=va,
                fontsize=9,
                color=accent_dark,
            )

    # Panel C: overall position at K=32
    ax = axes[2]
    _style_axes(ax)
    ax.set_facecolor("#fffdf9")
    labels = ["HEFT", "Proposal", "Gaussian@32", "No-denoise@32", "Diffusion@32"]
    values = [
        data["teacher"],
        data["proposal"],
        float(data["gaussian"][-1]),
        float(data["no_denoise"][-1]),
        float(data["diffusion"][-1]),
    ]
    colors = [accent_gold, accent_gray, accent_green, accent_red, accent_blue]
    ypos = np.arange(len(labels))
    ax.barh(ypos, values, color=colors, height=0.62)
    ax.set_yticks(ypos, labels=labels)
    ax.invert_yaxis()
    ax.set_title("Overall Position at K=32", fontsize=14, color=accent_dark)
    ax.set_xlabel("Makespan")
    for index, value in enumerate(values):
        ax.text(value + 0.3, index, f"{value:.2f}", va="center", fontsize=9, color=accent_dark)

    fig.suptitle(
        "External Run: ccr=0.2, n=20, q=8",
        fontsize=18,
        color=accent_dark,
    )

    svg_path = OUTPUT_DIR / "external_ccr0.2_n20q8_overview.svg"
    png_path = OUTPUT_DIR / "external_ccr0.2_n20q8_overview.png"
    fig.savefig(svg_path, dpi=200, bbox_inches="tight")
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {svg_path}")
    print(f"Saved {png_path}")


if __name__ == "__main__":
    main()
