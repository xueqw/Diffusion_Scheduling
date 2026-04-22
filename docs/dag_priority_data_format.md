# DAG Priority Data Format

The new `dag_priority` task expects each sample to describe one DAG scheduling instance.

## Supported containers

- one `.pkl`, `.pickle`, `.pt`, `.pth`, or `.json` file per sample
- one `.jsonl` file containing many samples
- one `.pkl`, `.pt`, or `.json` file containing a list of samples
- a glob pattern such as `data/train/*.pkl`

## Required fields per sample

- `edge_index`: dependency edges as `[2, E]` or `[E, 2]`
- one of:
  - `teacher_order`: permutation of node ids
  - `teacher_priority`: float priority vector of length `num_nodes`
  - `teacher_orders`: list of teacher permutations
  - `teacher_priorities`: list of float priority vectors

## Optional fields

- `num_nodes`: integer node count
- `node_features`: shape `[num_nodes, feature_dim]`
- `edge_features`: shape `[E, edge_feature_dim]`
- `machine_costs`: shape `[num_nodes, num_machines]`
- `comm_costs`: shape `[E]` or `[E, num_machines, num_machines]`
- `teacher_makespan`: scalar
- `teacher_makespans`: list of makespans aligned with `teacher_orders`/`teacher_priorities`
- `canonical_teacher_order`, `canonical_teacher_orders`, `canonical_teacher_makespan`, `canonical_teacher_makespans`:
  useful when a derived dataset rewrites `teacher_*` but still wants to preserve the original teacher
- `best_known_teacher_labels`, `best_known_teacher_count`, `best_known_teacher_source_makespans`,
  `best_known_teacher_source_orders`, `best_known_teacher_source_correction_ratios`:
  optional metadata for datasets built from per-method winner selection
- generator metadata such as `generator_graph_mode`, `generator_edge_prob`, `generator_upward_ranks`, or `task_types`

## Notes

- If `node_features` is missing, the dataset will still build a usable feature matrix from:
  - machine cost statistics, if available
  - indegree and outdegree
  - forward and reverse DAG levels
- If `teacher_order` is provided, the loader maps it to a continuous target priority vector in `[-1, 1]`.
- If `teacher_orders` is provided, the loader keeps the whole teacher set and can:
  - use the first teacher for backward-compatible single-teacher training
  - randomly sample a teacher during training
  - expose all teachers to the model for multi-teacher losses or evaluation
- When `machine_costs` is present, validation and test also decode the predicted priorities into a legal list schedule and report `makespan`.
- For the current batched training setup, every sample in one dataset split should use the same `num_machines`.
- The synthetic generator `data/generate_dag_priority_synth.py` now supports `default` and `hard` difficulty profiles; both emit JSON files in this format.
- The builder `docs/build_dag_priority_best_known_teachers.py` emits a compatible derived dataset where:
  - `teacher_order` becomes the current best-known single teacher
  - `teacher_orders` stores the sorted method winners for multi-teacher training
  - `canonical_teacher_*` keeps the original HEFT-style teacher for reference
