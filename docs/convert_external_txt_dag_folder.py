import ast
import json
import re
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "difusco"))

from utils.dag_scheduling_utils import run_heft_schedule  # noqa: E402


FILE_RE = re.compile(
    r"^_(?P<instance>\d+)_(?P<kind>dag|computation_costs|task_amount|vm_speed_price)_q=(?P<q>\d+)\.txt$"
)


def summarize_machine_costs(machine_costs):
    machine_costs = np.asarray(machine_costs, dtype=np.float32)
    quantiles = np.quantile(machine_costs, [0.25, 0.5, 0.75], axis=1).astype(np.float32).T
    stats = np.stack([
        machine_costs.mean(axis=1),
        machine_costs.min(axis=1),
        machine_costs.max(axis=1),
        machine_costs.std(axis=1),
    ], axis=1).astype(np.float32)
    return np.concatenate([stats, quantiles], axis=1).astype(np.float32)


def parse_dag_file(path):
    edges = []
    comm_costs = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            src_str, dst_str, cost_str = line.split()
            src = int(src_str) - 1
            dst = int(dst_str) - 1
            cost = float(cost_str)
            edges.append([src, dst])
            comm_costs.append(cost)
    return np.asarray(edges, dtype=np.int64), np.asarray(comm_costs, dtype=np.float32)


def parse_matrix_file(path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            rows.append([float(token) for token in line.split()])
    return np.asarray(rows, dtype=np.float32)


def parse_vector_file(path):
    values = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            values.append(float(line))
    return np.asarray(values, dtype=np.float32)


def parse_vm_speed_price(path):
    content = path.read_text(encoding="utf-8").strip()
    return ast.literal_eval(content) if content else {}


def build_records(input_dir):
    grouped = {}
    for path in sorted(input_dir.glob("*.txt")):
      match = FILE_RE.match(path.name)
      if not match:
          continue
      instance_id = int(match.group("instance"))
      grouped.setdefault(instance_id, {})[match.group("kind")] = path

    if not grouped:
        raise FileNotFoundError(f"No matching txt instances found under {input_dir}")

    records = []
    for instance_id in sorted(grouped):
        files = grouped[instance_id]
        required = {"dag", "computation_costs", "task_amount", "vm_speed_price"}
        missing = required.difference(files)
        if missing:
            raise ValueError(f"Instance {instance_id} missing files: {sorted(missing)}")

        edge_index, comm_costs = parse_dag_file(files["dag"])
        machine_costs = parse_matrix_file(files["computation_costs"])
        task_amounts = parse_vector_file(files["task_amount"])
        vm_speed_price = parse_vm_speed_price(files["vm_speed_price"])

        num_nodes = int(machine_costs.shape[0])
        if task_amounts.shape[0] != num_nodes:
            raise ValueError(
                f"Instance {instance_id} task count mismatch: "
                f"task_amount={task_amounts.shape[0]} vs machine_costs={num_nodes}"
            )
        if edge_index.size and int(edge_index.max()) >= num_nodes:
            raise ValueError(f"Instance {instance_id} edge index exceeds num_nodes")

        node_features = summarize_machine_costs(machine_costs)
        edge_features = comm_costs[:, None].astype(np.float32)
        teacher_schedule = run_heft_schedule(edge_index.T, machine_costs, comm_costs)

        records.append({
            "instance_id": int(instance_id),
            "source_folder": str(input_dir),
            "num_nodes": num_nodes,
            "edge_index": edge_index.tolist(),
            "node_features": node_features.tolist(),
            "edge_features": edge_features.tolist(),
            "machine_costs": machine_costs.tolist(),
            "comm_costs": comm_costs.tolist(),
            "task_amounts": task_amounts.tolist(),
            "vm_speed_price": vm_speed_price,
            "teacher_order": np.asarray(teacher_schedule["order"], dtype=np.int64).tolist(),
            "teacher_orders": [np.asarray(teacher_schedule["order"], dtype=np.int64).tolist()],
            "teacher_makespan": float(teacher_schedule["makespan"]),
            "teacher_makespans": [float(teacher_schedule["makespan"])],
            "teacher_upward_ranks": np.asarray(teacher_schedule["upward_ranks"], dtype=np.float32).tolist(),
            "generator_graph_mode": "external_txt",
            "generator_edge_prob": None,
            "includes_upward_rank_feature": False,
        })
    return records


def main():
    parser = ArgumentParser()
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output_json", type=Path, required=True)
    args = parser.parse_args()

    records = build_records(args.input_dir)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "records": records,
        "metadata": {
            "input_dir": str(args.input_dir),
            "record_count": len(records),
        },
    }
    args.output_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(records)} records to {args.output_json}")


if __name__ == "__main__":
    main()
