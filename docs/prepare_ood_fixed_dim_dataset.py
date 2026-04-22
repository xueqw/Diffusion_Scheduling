import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np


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


def transform_record(record):
    updated = dict(record)
    machine_costs = np.asarray(record["machine_costs"], dtype=np.float32)
    updated["node_features"] = summarize_machine_costs(machine_costs).tolist()
    return updated


def process_split(input_path, output_path):
    payload = json.loads(Path(input_path).read_text(encoding="utf-8"))
    records = payload["records"] if isinstance(payload, dict) and isinstance(payload.get("records"), list) else payload
    transformed = [transform_record(record) for record in records]
    output_payload = {"records": transformed} if isinstance(payload, list) else dict(payload)
    output_payload["records"] = transformed
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output_payload, ensure_ascii=False), encoding="utf-8")


def main():
    parser = ArgumentParser()
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = parser.parse_args()

    for split in args.splits:
        process_split(args.input_dir / f"{split}.json", args.output_dir / f"{split}.json")
        print(f"Processed {split}")


if __name__ == "__main__":
    main()
