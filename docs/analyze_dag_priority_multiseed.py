import json
from argparse import ArgumentParser, Namespace
from pathlib import Path

import numpy as np

from analyze_dag_priority_diffusion_necessity import ROOT, run_analysis


def build_args(cli_args, seed):
  return Namespace(
      dataset=cli_args.dataset,
      baseline_ckpt=cli_args.baseline_ckpt,
      diffusion_ckpt=cli_args.diffusion_ckpt,
      output_json=cli_args.output_json,
      output_md=cli_args.output_md,
      seed=int(seed),
      k_values=[int(value) for value in cli_args.k_values],
      noisy_gnn_noise_std=float(cli_args.noisy_gnn_noise_std),
      inference_diffusion_steps=int(cli_args.inference_diffusion_steps),
      refine_start_step=int(cli_args.refine_start_step),
      refine_noise_scale=float(cli_args.refine_noise_scale),
      hidden_dim=int(cli_args.hidden_dim),
      n_layers=int(cli_args.n_layers),
  )


def summarize_scalar(values):
  values = np.asarray(values, dtype=np.float64)
  return {
      "mean": float(values.mean()),
      "std": float(values.std()),
      "min": float(values.min()),
      "max": float(values.max()),
  }


def aggregate_seed_summaries(seed_summaries, k_values):
  aggregate = {
      "diffusion_vs_noisy_gnn": {},
      "matched_denoise": {},
      "teacher_makespan_mean": summarize_scalar(
          [summary["teacher_makespan_mean"] for summary in seed_summaries.values()]
      ),
  }

  for k in k_values:
    key = str(k)
    diff_minus_noisy = [
        seed_summaries[str(seed)]["diffusion_vs_noisy_gnn"][key]["pairwise"]["left_minus_right_mean"]
        for seed in seed_summaries
    ]
    diffusion_means = [
        seed_summaries[str(seed)]["diffusion_vs_noisy_gnn"][key]["diffusion"]["makespan_mean"]
        for seed in seed_summaries
    ]
    noisy_means = [
        seed_summaries[str(seed)]["diffusion_vs_noisy_gnn"][key]["noisy_gnn"]["makespan_mean"]
        for seed in seed_summaries
    ]
    diffusion_win_rates = [
        seed_summaries[str(seed)]["diffusion_vs_noisy_gnn"][key]["pairwise"]["left_win_rate"]
        for seed in seed_summaries
    ]
    noisy_win_rates = [
        seed_summaries[str(seed)]["diffusion_vs_noisy_gnn"][key]["pairwise"]["right_win_rate"]
        for seed in seed_summaries
    ]
    tie_rates = [
        seed_summaries[str(seed)]["diffusion_vs_noisy_gnn"][key]["pairwise"]["tie_rate"]
        for seed in seed_summaries
    ]

    matched_diff_minus_nodenoise = [
        seed_summaries[str(seed)]["matched_denoise"][key]["pairwise"]["left_minus_right_mean"]
        for seed in seed_summaries
    ]

    aggregate["diffusion_vs_noisy_gnn"][key] = {
        "diffusion_minus_noisy": summarize_scalar(diff_minus_noisy),
        "diffusion_makespan_mean": summarize_scalar(diffusion_means),
        "noisy_gnn_makespan_mean": summarize_scalar(noisy_means),
        "diffusion_win_rate": summarize_scalar(diffusion_win_rates),
        "noisy_gnn_win_rate": summarize_scalar(noisy_win_rates),
        "tie_rate": summarize_scalar(tie_rates),
        "negative_seed_fraction": float(np.mean(np.asarray(diff_minus_noisy) < 0.0)),
        "nonpositive_seed_fraction": float(np.mean(np.asarray(diff_minus_noisy) <= 0.0)),
        "seed_values": {
            str(seed): float(seed_summaries[str(seed)]["diffusion_vs_noisy_gnn"][key]["pairwise"]["left_minus_right_mean"])
            for seed in seed_summaries
        },
    }
    aggregate["matched_denoise"][key] = {
        "diffusion_minus_no_denoise": summarize_scalar(matched_diff_minus_nodenoise),
        "negative_seed_fraction": float(np.mean(np.asarray(matched_diff_minus_nodenoise) < 0.0)),
        "seed_values": {
            str(seed): float(seed_summaries[str(seed)]["matched_denoise"][key]["pairwise"]["left_minus_right_mean"])
            for seed in seed_summaries
        },
    }
  return aggregate


def render_markdown(report):
  lines = []
  lines.append("# Multi-Seed Stability Analysis")
  lines.append("")
  lines.append("## Setup")
  lines.append("")
  lines.append(f"- dataset: `{report['config']['dataset']}`")
  lines.append(f"- baseline checkpoint: `{report['config']['baseline_ckpt']}`")
  lines.append(f"- diffusion checkpoint: `{report['config']['diffusion_ckpt']}`")
  lines.append(f"- seeds: `{', '.join(str(seed) for seed in report['config']['seeds'])}`")
  lines.append(f"- K values: `{', '.join(str(k) for k in report['config']['k_values'])}`")
  lines.append("")
  lines.append("## Diffusion vs noisy-GNN")
  lines.append("")
  for k in report["config"]["k_values"]:
    payload = report["aggregate"]["diffusion_vs_noisy_gnn"][str(k)]
    diff_minus_noisy = payload["diffusion_minus_noisy"]
    lines.append(f"### K = {k}")
    lines.append("")
    lines.append(
        f"- diffusion-minus-noisy: `{diff_minus_noisy['mean']:.4f} ± {diff_minus_noisy['std']:.4f}`"
    )
    lines.append(
        f"- diffusion makespan mean across seeds: `{payload['diffusion_makespan_mean']['mean']:.4f} ± {payload['diffusion_makespan_mean']['std']:.4f}`"
    )
    lines.append(
        f"- noisy-GNN makespan mean across seeds: `{payload['noisy_gnn_makespan_mean']['mean']:.4f} ± {payload['noisy_gnn_makespan_mean']['std']:.4f}`"
    )
    lines.append(
        f"- diffusion win rate across seeds: `{payload['diffusion_win_rate']['mean']:.4f} ± {payload['diffusion_win_rate']['std']:.4f}`"
    )
    lines.append(
        f"- negative-seed fraction: `{payload['negative_seed_fraction']:.4f}`"
    )
    lines.append(
        f"- per-seed diffusion-minus-noisy: `{payload['seed_values']}`"
    )
    lines.append("")
  lines.append("## Matched Denoise")
  lines.append("")
  for k in report["config"]["k_values"]:
    payload = report["aggregate"]["matched_denoise"][str(k)]
    diff_minus_nodenoise = payload["diffusion_minus_no_denoise"]
    lines.append(f"### K = {k}")
    lines.append("")
    lines.append(
        f"- diffusion-minus-no-denoise: `{diff_minus_nodenoise['mean']:.4f} ± {diff_minus_nodenoise['std']:.4f}`"
    )
    lines.append(
        f"- negative-seed fraction: `{payload['negative_seed_fraction']:.4f}`"
    )
    lines.append(
        f"- per-seed diffusion-minus-no-denoise: `{payload['seed_values']}`"
    )
    lines.append("")
  return "\n".join(lines)


def main():
  parser = ArgumentParser()
  parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "dag_priority_synth_hard_multi" / "test.json")
  parser.add_argument("--baseline_ckpt", type=Path, default=ROOT / "models" / "dag_priority_hard_multi_first" / "0" / "checkpoints" / "epoch=7-step=320.ckpt")
  parser.add_argument("--diffusion_ckpt", type=Path, required=True)
  parser.add_argument("--output_json", type=Path, required=True)
  parser.add_argument("--output_md", type=Path, required=True)
  parser.add_argument("--seeds", type=int, nargs="+", default=[1, 7, 19, 31, 42])
  parser.add_argument("--k_values", type=int, nargs="+", default=[8, 16, 32])
  parser.add_argument("--noisy_gnn_noise_std", type=float, default=0.10)
  parser.add_argument("--inference_diffusion_steps", type=int, default=20)
  parser.add_argument("--refine_start_step", type=int, default=25)
  parser.add_argument("--refine_noise_scale", type=float, default=1.0)
  parser.add_argument("--hidden_dim", type=int, default=64)
  parser.add_argument("--n_layers", type=int, default=4)
  args = parser.parse_args()

  seed_summaries = {}
  for seed in args.seeds:
    print(f"[seed={seed}] running analysis")
    seed_summary = run_analysis(build_args(args, seed))
    seed_summaries[str(seed)] = seed_summary

  report = {
      "config": {
          "dataset": str(args.dataset),
          "baseline_ckpt": str(args.baseline_ckpt),
          "diffusion_ckpt": str(args.diffusion_ckpt),
          "seeds": [int(seed) for seed in args.seeds],
          "k_values": [int(k) for k in args.k_values],
          "noisy_gnn_noise_std": float(args.noisy_gnn_noise_std),
          "inference_diffusion_steps": int(args.inference_diffusion_steps),
          "refine_start_step": int(args.refine_start_step),
          "refine_noise_scale": float(args.refine_noise_scale),
      },
      "per_seed": seed_summaries,
      "aggregate": aggregate_seed_summaries(seed_summaries, args.k_values),
  }

  args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
  args.output_md.write_text(render_markdown(report), encoding="utf-8")
  print(f"Saved {args.output_json}")
  print(f"Saved {args.output_md}")


if __name__ == "__main__":
  main()
