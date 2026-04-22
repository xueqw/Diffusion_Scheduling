import copy
import json
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path


SOURCE_FAMILIES = {
    "heft": lambda label: label.startswith("heft"),
    "noisy_gnn": lambda label: label.startswith("noisy_gnn"),
    "hybrid": lambda label: label.startswith("hybrid"),
}


VARIANTS = {
    "all": lambda label: True,
    "remove_heft": lambda label: not SOURCE_FAMILIES["heft"](label),
    "remove_noisy_gnn": lambda label: not SOURCE_FAMILIES["noisy_gnn"](label),
    "remove_hybrid": lambda label: not SOURCE_FAMILIES["hybrid"](label),
    "only_heft": SOURCE_FAMILIES["heft"],
    "only_noisy_gnn": SOURCE_FAMILIES["noisy_gnn"],
    "only_hybrid": SOURCE_FAMILIES["hybrid"],
}


def load_payload(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("records"), list):
        return payload
    raise ValueError(f"Unsupported payload in {path}")


def source_candidates(record):
    orders = dict(record.get("best_known_teacher_source_orders", {}))
    makespans = dict(record.get("best_known_teacher_source_makespans", {}))
    correction_ratios = dict(record.get("best_known_teacher_source_correction_ratios", {}))
    candidates = []
    for label, order in orders.items():
        candidates.append({
            "label": label,
            "order": list(order),
            "makespan": float(makespans[label]),
            "correction_ratio": float(correction_ratios.get(label, 0.0)),
        })
    return candidates


def build_variant_record(record, variant_name):
    predicate = VARIANTS[variant_name]
    candidates = [candidate for candidate in source_candidates(record) if predicate(candidate["label"])]
    if not candidates:
        raise ValueError(f"Variant {variant_name} has no candidates for record")

    candidates = sorted(candidates, key=lambda item: (item["makespan"], item["label"]))
    updated = copy.deepcopy(record)
    updated["teacher_order"] = list(candidates[0]["order"])
    updated["teacher_orders"] = [list(candidate["order"]) for candidate in candidates]
    updated["teacher_makespan"] = float(candidates[0]["makespan"])
    updated["teacher_makespans"] = [float(candidate["makespan"]) for candidate in candidates]
    updated["best_known_teacher_labels"] = [candidate["label"] for candidate in candidates]
    updated["best_known_teacher_count"] = int(len(candidates))
    updated["best_known_teacher_variant"] = variant_name
    updated["best_known_teacher_variant_source_counts"] = dict(
        Counter(
            "heft" if label.startswith("heft")
            else "noisy_gnn" if label.startswith("noisy_gnn")
            else "hybrid" if label.startswith("hybrid")
            else "other"
            for label in updated["best_known_teacher_labels"]
        )
    )
    return updated


def build_variant_split(input_path, output_path, variant_name):
    payload = load_payload(input_path)
    records = [build_variant_record(record, variant_name) for record in payload["records"]]
    metadata = dict(payload.get("metadata", {})) if isinstance(payload.get("metadata"), dict) else {}
    metadata["teacher_source_variant"] = variant_name
    output_payload = dict(payload)
    output_payload["records"] = records
    output_payload["metadata"] = metadata
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output_payload, ensure_ascii=False), encoding="utf-8")
    return {
        "variant": variant_name,
        "record_count": len(records),
        "teacher_count_distribution": dict(Counter(record["best_known_teacher_count"] for record in records)),
        "winner_label_counts": dict(Counter(record["best_known_teacher_labels"][0] for record in records)),
        "mean_teacher_makespan": float(sum(record["teacher_makespan"] for record in records) / max(len(records), 1)),
    }


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS.keys()))
    parser.add_argument("--summary_path", type=Path, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    summary = {
        "input_dir": str(args.input_dir),
        "output_root": str(args.output_root),
        "variants": {},
    }
    for variant in args.variants:
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant}")
        split_summaries = {}
        for split in args.splits:
            split_summaries[split] = build_variant_split(
                input_path=args.input_dir / f"{split}.json",
                output_path=args.output_root / variant / f"{split}.json",
                variant_name=variant,
            )
        summary["variants"][variant] = split_summaries
        print(f"[{variant}] built {', '.join(args.splits)}")

    if args.summary_path is not None:
        args.summary_path.parent.mkdir(parents=True, exist_ok=True)
        args.summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
