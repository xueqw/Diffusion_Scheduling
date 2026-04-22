import json
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs"))

from analyze_same_proposal_gaussian_vs_diffusion import (  # noqa: E402
    best_candidate,
    build_model_args,
    diffusion_candidates,
    finalize_group,
    gaussian_candidates,
    graph_to_device,
    load_model,
    proposal_priority,
    schedule_from_priority,
    summarize_pairwise,
)

sys.path.insert(0, str(ROOT / "difusco"))
from co_datasets.dag_priority_dataset import DAGPriorityDataset  # noqa: E402


def evaluate_seed(dataset_path, diffusion_ckpt, seed, std_values, k_values, inference_diffusion_steps,
                  refine_start_step, refine_noise_scale, hidden_dim, n_layers):
    device = torch.device("cpu")
    torch.set_grad_enabled(False)

    dataset = DAGPriorityDataset(
        data_file=str(dataset_path),
        split="test",
        teacher_selection="first",
        teacher_order_key="teacher_order",
        teacher_priority_key="teacher_priority",
    )
    model_args = build_model_args(
        dataset_path=dataset_path,
        validation_examples=len(dataset),
        hidden_dim=hidden_dim,
        n_layers=n_layers,
    )
    model_args.inference_diffusion_steps = inference_diffusion_steps
    model_args.dag_refine_start_step = refine_start_step
    model_args.dag_refine_noise_scale = refine_noise_scale
    model = load_model(model_args, diffusion_ckpt, device)

    max_k = max(k_values)
    std_values = [float(value) for value in std_values]
    teacher_values = []
    proposal_values = []
    diffusion_records = {str(k): [] for k in k_values}
    no_denoise_records = {str(k): [] for k in k_values}
    gaussian_records = {
        f"{std:.4f}": {str(k): [] for k in k_values}
        for std in std_values
    }

    for _, graph_data, _ in dataset:
        graph_data = graph_to_device(graph_data, device)
        teacher_makespan = float(graph_data.teacher_makespan.reshape(-1)[0].item()) if hasattr(
            graph_data, "teacher_makespan") else np.nan
        teacher_values.append(teacher_makespan)

        proposal = proposal_priority(model, graph_data)
        proposal_schedule = schedule_from_priority(proposal, graph_data)
        proposal_values.append(float(proposal_schedule["makespan"]))

        no_denoise = diffusion_candidates(
            model,
            graph_data,
            sample_count=max_k,
            seed=seed,
            skip_denoise=True,
        )
        diffusion = diffusion_candidates(
            model,
            graph_data,
            sample_count=max_k,
            seed=seed,
            skip_denoise=False,
        )

        gaussian_pools = {
            f"{std:.4f}": gaussian_candidates(
                proposal,
                graph_data,
                sample_count=max_k,
                seed=seed,
                noise_std=std,
            )
            for std in std_values
        }

        for k in k_values:
            diffusion_best = best_candidate(diffusion[:k], graph_data)
            no_denoise_best = best_candidate(no_denoise[:k], graph_data)
            diffusion_records[str(k)].append(float(diffusion_best["schedule"]["makespan"]))
            no_denoise_records[str(k)].append(float(no_denoise_best["schedule"]["makespan"]))
            for std in std_values:
                gaussian_best = best_candidate(gaussian_pools[f"{std:.4f}"][:k], graph_data)
                gaussian_records[f"{std:.4f}"][str(k)].append(float(gaussian_best["schedule"]["makespan"]))

    summary = {
        "dataset": str(dataset_path),
        "seed": int(seed),
        "teacher_makespan_mean": float(np.mean(np.asarray(teacher_values, dtype=np.float64))),
        "proposal_only": finalize_group(proposal_values, teacher_values),
        "diffusion": {},
        "no_denoise": {},
        "gaussian": {},
    }

    for k in k_values:
        key = str(k)
        summary["diffusion"][key] = finalize_group(diffusion_records[key], teacher_values)
        summary["no_denoise"][key] = finalize_group(no_denoise_records[key], teacher_values)
    for std in std_values:
        std_key = f"{std:.4f}"
        summary["gaussian"][std_key] = {}
        for k in k_values:
            key = str(k)
            summary["gaussian"][std_key][key] = finalize_group(gaussian_records[std_key][key], teacher_values)
    return summary


def choose_best_stds(tuning_seed_summaries, std_values, k_values):
    per_k_best = {}
    for k in k_values:
        key = str(k)
        best_std = None
        best_value = None
        for std in std_values:
            std_key = f"{float(std):.4f}"
            values = [summary["gaussian"][std_key][key]["makespan_mean"] for summary in tuning_seed_summaries]
            mean_value = float(np.mean(np.asarray(values, dtype=np.float64)))
            if best_value is None or mean_value < best_value:
                best_std = std_key
                best_value = mean_value
        per_k_best[key] = {
            "std": best_std,
            "gaussian_makespan_mean": float(best_value),
        }
    return per_k_best


def aggregate_eval(eval_seed_summaries, best_stds, k_values):
    aggregated = {}
    for k in k_values:
        key = str(k)
        std_key = best_stds[key]["std"]
        gaussian_values = [summary["gaussian"][std_key][key]["makespan_mean"] for summary in eval_seed_summaries]
        diffusion_values = [summary["diffusion"][key]["makespan_mean"] for summary in eval_seed_summaries]
        no_denoise_values = [summary["no_denoise"][key]["makespan_mean"] for summary in eval_seed_summaries]
        aggregated[key] = {
            "best_gaussian_std": std_key,
            "gaussian_mean": float(np.mean(np.asarray(gaussian_values, dtype=np.float64))),
            "gaussian_std": float(np.std(np.asarray(gaussian_values, dtype=np.float64))),
            "diffusion_mean": float(np.mean(np.asarray(diffusion_values, dtype=np.float64))),
            "diffusion_std": float(np.std(np.asarray(diffusion_values, dtype=np.float64))),
            "no_denoise_mean": float(np.mean(np.asarray(no_denoise_values, dtype=np.float64))),
            "no_denoise_std": float(np.std(np.asarray(no_denoise_values, dtype=np.float64))),
            "diffusion_minus_gaussian_mean": float(np.mean(np.asarray(diffusion_values) - np.asarray(gaussian_values))),
            "diffusion_minus_gaussian_std": float(np.std(np.asarray(diffusion_values) - np.asarray(gaussian_values))),
            "diffusion_minus_no_denoise_mean": float(np.mean(np.asarray(diffusion_values) - np.asarray(no_denoise_values))),
            "diffusion_minus_no_denoise_std": float(np.std(np.asarray(diffusion_values) - np.asarray(no_denoise_values))),
            "negative_seed_fraction_vs_gaussian": float(np.mean(np.asarray(diffusion_values) < np.asarray(gaussian_values))),
            "negative_seed_fraction_vs_no_denoise": float(np.mean(np.asarray(diffusion_values) < np.asarray(no_denoise_values))),
            "per_seed": {
                str(summary["seed"]): {
                    "gaussian": float(summary["gaussian"][std_key][key]["makespan_mean"]),
                    "diffusion": float(summary["diffusion"][key]["makespan_mean"]),
                    "no_denoise": float(summary["no_denoise"][key]["makespan_mean"]),
                }
                for summary in eval_seed_summaries
            },
        }
    return aggregated


def render_markdown(payload):
    lines = []
    lines.append("# Same-Proposal Sweep Experiments")
    lines.append("")
    lines.append("## Setup")
    lines.append("")
    lines.append(f"- tuning dataset: `{payload['config']['tuning_dataset']}`")
    lines.append(f"- evaluation dataset: `{payload['config']['evaluation_dataset']}`")
    lines.append(f"- diffusion checkpoint: `{payload['config']['diffusion_ckpt']}`")
    lines.append(f"- tuning seeds: `{', '.join(map(str, payload['config']['tuning_seeds']))}`")
    lines.append(f"- evaluation seeds: `{', '.join(map(str, payload['config']['evaluation_seeds']))}`")
    lines.append(f"- std sweep: `{', '.join(f'{value:.2f}' for value in payload['config']['std_values'])}`")
    lines.append(f"- K values: `{', '.join(map(str, payload['config']['k_values']))}`")
    lines.append("")
    lines.append("## Experiment A: Gaussian Std Sweep")
    lines.append("")
    for k, best in payload["best_stds"].items():
        lines.append(
            f"- K={k}: best tuned Gaussian std = `{best['std']}` "
            f"(tuning makespan `{best['gaussian_makespan_mean']:.4f}`)"
        )
    lines.append("")
    lines.append("## Experiment B: Multi-Seed Evaluation")
    lines.append("")
    for k, entry in payload["evaluation"].items():
        lines.append(f"### K = {k}")
        lines.append("")
        lines.append(f"- best Gaussian std: `{entry['best_gaussian_std']}`")
        lines.append(f"- Gaussian: `{entry['gaussian_mean']:.4f} +/- {entry['gaussian_std']:.4f}`")
        lines.append(f"- diffusion: `{entry['diffusion_mean']:.4f} +/- {entry['diffusion_std']:.4f}`")
        lines.append(f"- no-denoise: `{entry['no_denoise_mean']:.4f} +/- {entry['no_denoise_std']:.4f}`")
        lines.append(
            f"- diffusion-minus-Gaussian: "
            f"`{entry['diffusion_minus_gaussian_mean']:+.4f} +/- {entry['diffusion_minus_gaussian_std']:.4f}`"
        )
        lines.append(
            f"- diffusion-minus-no-denoise: "
            f"`{entry['diffusion_minus_no_denoise_mean']:+.4f} +/- {entry['diffusion_minus_no_denoise_std']:.4f}`"
        )
        lines.append(
            f"- negative seed fraction vs Gaussian: `{entry['negative_seed_fraction_vs_gaussian']:.4f}`"
        )
        lines.append(
            f"- negative seed fraction vs no-denoise: `{entry['negative_seed_fraction_vs_no_denoise']:.4f}`"
        )
        lines.append("")
    return "\n".join(lines)


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--tuning_dataset", type=Path, default=ROOT / "data" / "dag_priority_synth_hard_multi" / "val.json")
    parser.add_argument("--evaluation_dataset", type=Path, default=ROOT / "data" / "dag_priority_synth_hard_multi" / "test.json")
    parser.add_argument(
        "--diffusion_ckpt",
        type=Path,
        default=ROOT / "models" / "dag_priority_diffusion_refiner_bestknown_random_e6" / "0" / "checkpoints" / "epoch=4-step=200.ckpt",
    )
    parser.add_argument("--output_json", type=Path, default=ROOT / "docs" / "dag_priority_same_proposal_sweeps.json")
    parser.add_argument("--output_md", type=Path, default=ROOT / "docs" / "dag_priority_same_proposal_sweeps.md")
    parser.add_argument("--tuning_seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--evaluation_seeds", type=int, nargs="+", default=[1, 7, 19, 31, 42])
    parser.add_argument("--std_values", type=float, nargs="+", default=[0.03, 0.05, 0.10, 0.15, 0.20, 0.30])
    parser.add_argument("--k_values", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--inference_diffusion_steps", type=int, default=20)
    parser.add_argument("--refine_start_step", type=int, default=25)
    parser.add_argument("--refine_noise_scale", type=float, default=1.0)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--n_layers", type=int, default=4)
    return parser.parse_args()


def main():
    args = parse_args()
    tuning_results = []
    for seed in args.tuning_seeds:
        tuning_results.append(
            evaluate_seed(
                dataset_path=args.tuning_dataset,
                diffusion_ckpt=args.diffusion_ckpt,
                seed=seed,
                std_values=args.std_values,
                k_values=args.k_values,
                inference_diffusion_steps=args.inference_diffusion_steps,
                refine_start_step=args.refine_start_step,
                refine_noise_scale=args.refine_noise_scale,
                hidden_dim=args.hidden_dim,
                n_layers=args.n_layers,
            )
        )

    best_stds = choose_best_stds(tuning_results, args.std_values, args.k_values)

    unique_eval_stds = sorted({float(entry["std"]) for entry in best_stds.values()})
    eval_results = []
    for seed in args.evaluation_seeds:
        eval_results.append(
            evaluate_seed(
                dataset_path=args.evaluation_dataset,
                diffusion_ckpt=args.diffusion_ckpt,
                seed=seed,
                std_values=unique_eval_stds,
                k_values=args.k_values,
                inference_diffusion_steps=args.inference_diffusion_steps,
                refine_start_step=args.refine_start_step,
                refine_noise_scale=args.refine_noise_scale,
                hidden_dim=args.hidden_dim,
                n_layers=args.n_layers,
            )
        )

    payload = {
        "config": {
            "tuning_dataset": str(args.tuning_dataset),
            "evaluation_dataset": str(args.evaluation_dataset),
            "diffusion_ckpt": str(args.diffusion_ckpt),
            "tuning_seeds": [int(seed) for seed in args.tuning_seeds],
            "evaluation_seeds": [int(seed) for seed in args.evaluation_seeds],
            "std_values": [float(value) for value in args.std_values],
            "k_values": [int(value) for value in args.k_values],
            "inference_diffusion_steps": int(args.inference_diffusion_steps),
            "refine_start_step": int(args.refine_start_step),
            "refine_noise_scale": float(args.refine_noise_scale),
        },
        "best_stds": best_stds,
        "tuning_results": tuning_results,
        "evaluation": aggregate_eval(eval_results, best_stds, args.k_values),
        "evaluation_seed_results": eval_results,
    }

    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    args.output_md.write_text(render_markdown(payload), encoding="utf-8")
    print(f"Saved {args.output_json}")
    print(f"Saved {args.output_md}")


if __name__ == "__main__":
    main()
