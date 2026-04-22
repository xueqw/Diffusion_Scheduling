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
    gaussian_candidates,
    graph_to_device,
    load_model,
    proposal_priority,
)

sys.path.insert(0, str(ROOT / "difusco"))
from co_datasets.dag_priority_dataset import DAGPriorityDataset  # noqa: E402
from utils.dag_scheduling_utils import ready_set_choice_accuracy  # noqa: E402
from utils.dag_teacher_utils import order_from_priority  # noqa: E402


def load_best_stds(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return {str(key): float(value["std"]) for key, value in payload["best_stds"].items()}


def mean_metrics(records, key):
    values = np.asarray([record[key] for record in records], dtype=np.float64)
    return {
        "mean": float(values.mean()) if values.size else np.nan,
        "std": float(values.std()) if values.size else np.nan,
    }


def build_subset(records, metric_key, top_fraction):
    scores = np.asarray([record[metric_key] for record in records], dtype=np.float64)
    subset_size = max(1, int(np.ceil(scores.shape[0] * float(top_fraction))))
    selected = np.argsort(scores)[-subset_size:]
    return [records[int(index)] for index in selected]


def main():
    parser = ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "dag_priority_synth_hard_multi" / "test.json")
    parser.add_argument(
        "--diffusion_ckpt",
        type=Path,
        default=ROOT / "models" / "dag_priority_diffusion_refiner_bestknown_random_e6" / "0" / "checkpoints" / "epoch=4-step=200.ckpt",
    )
    parser.add_argument("--best_std_json", type=Path, default=ROOT / "docs" / "dag_priority_same_proposal_sweeps.json")
    parser.add_argument("--output_json", type=Path, default=ROOT / "docs" / "dag_priority_same_proposal_hard_subsets.json")
    parser.add_argument("--output_md", type=Path, default=ROOT / "docs" / "dag_priority_same_proposal_hard_subsets.md")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--k_values", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--top_fraction", type=float, default=0.25)
    parser.add_argument("--inference_diffusion_steps", type=int, default=20)
    parser.add_argument("--refine_start_step", type=int, default=25)
    parser.add_argument("--refine_noise_scale", type=float, default=1.0)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--n_layers", type=int, default=4)
    args = parser.parse_args()

    best_stds = load_best_stds(args.best_std_json)
    std_values = sorted({best_stds[str(k)] for k in args.k_values})

    device = torch.device("cpu")
    torch.set_grad_enabled(False)
    dataset = DAGPriorityDataset(
        data_file=str(args.dataset),
        split="test",
        teacher_selection="first",
        teacher_order_key="teacher_order",
        teacher_priority_key="teacher_priority",
    )
    model_args = build_model_args(
        dataset_path=args.dataset,
        validation_examples=len(dataset),
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
    )
    model_args.inference_diffusion_steps = args.inference_diffusion_steps
    model_args.dag_refine_start_step = args.refine_start_step
    model_args.dag_refine_noise_scale = args.refine_noise_scale
    model = load_model(model_args, args.diffusion_ckpt, device)

    max_k = max(args.k_values)
    records = []
    for _, graph_data, _ in dataset:
        graph_data = graph_to_device(graph_data, device)
        proposal = proposal_priority(model, graph_data)
        proposal_candidates = [proposal]
        proposal_best = best_candidate(proposal_candidates, graph_data)

        teacher_priority = graph_data.target_priority.detach().cpu().numpy().astype(np.float32)
        teacher_order = order_from_priority(teacher_priority)
        edge_index_np = graph_data.edge_index.detach().cpu().numpy()
        machine_costs_np = graph_data.machine_costs.detach().cpu().numpy()
        comm_costs_np = graph_data.comm_costs.detach().cpu().numpy()

        no_denoise = diffusion_candidates(model, graph_data, max_k, args.seed, skip_denoise=True)
        diffusion = diffusion_candidates(model, graph_data, max_k, args.seed, skip_denoise=False)
        gaussian_pools = {
            f"{std:.4f}": gaussian_candidates(proposal, graph_data, max_k, args.seed, std)
            for std in std_values
        }

        record = {
            "teacher_makespan": float(graph_data.teacher_makespan.reshape(-1)[0].item()),
            "proposal_makespan": float(proposal_best["schedule"]["makespan"]),
            "proposal_gap": float(proposal_best["schedule"]["makespan"] - float(graph_data.teacher_makespan.reshape(-1)[0].item())),
            "proposal_ready_set_error": float(1.0 - ready_set_choice_accuracy(proposal, teacher_order, edge_index_np)),
            "communication_ratio": float(comm_costs_np.sum() / max(machine_costs_np.mean(axis=1).sum(), 1e-8)),
        }

        for k in args.k_values:
            key = str(k)
            std_key = f"{best_stds[key]:.4f}"
            record[f"gaussian_k{key}"] = float(best_candidate(gaussian_pools[std_key][:k], graph_data)["schedule"]["makespan"])
            record[f"no_denoise_k{key}"] = float(best_candidate(no_denoise[:k], graph_data)["schedule"]["makespan"])
            record[f"diffusion_k{key}"] = float(best_candidate(diffusion[:k], graph_data)["schedule"]["makespan"])
        records.append(record)

    subsets = {
        "proposal_gap_top25": build_subset(records, "proposal_gap", args.top_fraction),
        "ready_set_error_top25": build_subset(records, "proposal_ready_set_error", args.top_fraction),
        "communication_ratio_top25": build_subset(records, "communication_ratio", args.top_fraction),
    }

    payload = {
        "config": {
            "dataset": str(args.dataset),
            "diffusion_ckpt": str(args.diffusion_ckpt),
            "seed": int(args.seed),
            "top_fraction": float(args.top_fraction),
            "k_values": [int(k) for k in args.k_values],
            "best_stds": {str(k): float(best_stds[str(k)]) for k in args.k_values},
        },
        "subsets": {},
    }

    for subset_name, subset_records in subsets.items():
        entry = {
            "size": int(len(subset_records)),
            "proposal_gap": mean_metrics(subset_records, "proposal_gap"),
            "proposal_ready_set_error": mean_metrics(subset_records, "proposal_ready_set_error"),
            "communication_ratio": mean_metrics(subset_records, "communication_ratio"),
            "k_metrics": {},
        }
        for k in args.k_values:
            key = str(k)
            gaussian_values = [record[f"gaussian_k{key}"] for record in subset_records]
            no_denoise_values = [record[f"no_denoise_k{key}"] for record in subset_records]
            diffusion_values = [record[f"diffusion_k{key}"] for record in subset_records]
            entry["k_metrics"][key] = {
                "gaussian": mean_metrics([{"value": value} for value in gaussian_values], "value"),
                "no_denoise": mean_metrics([{"value": value} for value in no_denoise_values], "value"),
                "diffusion": mean_metrics([{"value": value} for value in diffusion_values], "value"),
                "diffusion_minus_gaussian_mean": float(np.mean(np.asarray(diffusion_values) - np.asarray(gaussian_values))),
                "diffusion_minus_no_denoise_mean": float(np.mean(np.asarray(diffusion_values) - np.asarray(no_denoise_values))),
            }
        payload["subsets"][subset_name] = entry

    lines = []
    lines.append("# Same-Proposal Hard Subset Analysis")
    lines.append("")
    lines.append(f"- dataset: `{args.dataset}`")
    lines.append(f"- diffusion checkpoint: `{args.diffusion_ckpt}`")
    lines.append(f"- seed: `{args.seed}`")
    lines.append("")
    for subset_name, entry in payload["subsets"].items():
        lines.append(f"## {subset_name}")
        lines.append("")
        lines.append(f"- subset size: `{entry['size']}`")
        lines.append(f"- proposal gap mean: `{entry['proposal_gap']['mean']:.4f}`")
        lines.append(f"- ready-set error mean: `{entry['proposal_ready_set_error']['mean']:.4f}`")
        lines.append(f"- communication ratio mean: `{entry['communication_ratio']['mean']:.4f}`")
        lines.append("")
        for k, metric in entry["k_metrics"].items():
            lines.append(f"### K = {k}")
            lines.append("")
            lines.append(f"- Gaussian: `{metric['gaussian']['mean']:.4f}`")
            lines.append(f"- diffusion: `{metric['diffusion']['mean']:.4f}`")
            lines.append(f"- no-denoise: `{metric['no_denoise']['mean']:.4f}`")
            lines.append(f"- diffusion-minus-Gaussian: `{metric['diffusion_minus_gaussian_mean']:+.4f}`")
            lines.append(f"- diffusion-minus-no-denoise: `{metric['diffusion_minus_no_denoise_mean']:+.4f}`")
            lines.append("")

    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    args.output_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {args.output_json}")
    print(f"Saved {args.output_md}")


if __name__ == "__main__":
    main()
