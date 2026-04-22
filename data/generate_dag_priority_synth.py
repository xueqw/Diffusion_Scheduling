"""Generate synthetic DAG-priority scheduling datasets."""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'difusco'))

from utils.dag_scheduling_utils import (
    build_predecessor_successor_lists,
    compute_upward_ranks,
    list_schedule_order,
    run_heft_schedule,
)


PROFILE_DEFAULTS = {
    'default': {
        'train_size': 256,
        'val_size': 64,
        'test_size': 64,
        'min_nodes': 8,
        'max_nodes': 18,
        'num_machines': 3,
        'graph_mode': 'random',
        'edge_prob_min': 0.12,
        'edge_prob_max': 0.28,
        'base_cost_min': 1.0,
        'base_cost_max': 12.0,
        'machine_scalar_min': 0.7,
        'machine_scalar_max': 1.5,
        'machine_noise_min': 0.85,
        'machine_noise_max': 1.15,
        'comm_cost_min': 0.2,
        'comm_cost_max': 2.5,
        'heavy_edge_prob': 0.0,
        'heavy_edge_scale_min': 1.0,
        'heavy_edge_scale_max': 1.0,
        'task_type_count': 1,
        'near_tie_prob': 0.0,
        'quantize_step': 0.0,
        'layered_local_edge_prob': 0.6,
        'layered_skip_edge_prob': 0.15,
        'num_teacher_orders': 1,
        'teacher_rank_step': 0.0,
        'teacher_max_attempts': 8,
    },
    'hard': {
        'train_size': 320,
        'val_size': 96,
        'test_size': 96,
        'min_nodes': 16,
        'max_nodes': 36,
        'num_machines': 4,
        'graph_mode': 'mixed',
        'edge_prob_min': 0.08,
        'edge_prob_max': 0.22,
        'base_cost_min': 1.0,
        'base_cost_max': 18.0,
        'machine_scalar_min': 0.55,
        'machine_scalar_max': 1.75,
        'machine_noise_min': 0.72,
        'machine_noise_max': 1.28,
        'comm_cost_min': 0.3,
        'comm_cost_max': 4.5,
        'heavy_edge_prob': 0.22,
        'heavy_edge_scale_min': 1.8,
        'heavy_edge_scale_max': 3.8,
        'task_type_count': 4,
        'near_tie_prob': 0.3,
        'quantize_step': 0.25,
        'layered_local_edge_prob': 0.72,
        'layered_skip_edge_prob': 0.24,
        'num_teacher_orders': 4,
        'teacher_rank_step': 2.0,
        'teacher_max_attempts': 48,
    },
}


def build_random_dag(num_nodes, edge_prob, rng):
  edges = []
  for src in range(num_nodes):
    for dst in range(src + 1, num_nodes):
      if rng.random() < edge_prob:
        edges.append((src, dst))

  for dst in range(1, num_nodes):
    if not any(edge[1] == dst for edge in edges):
      parent = int(rng.integers(0, dst))
      edges.append((parent, dst))

  edges = sorted(set(edges))
  return np.asarray(edges, dtype=np.int64).T


def build_layered_dag(num_nodes, rng, local_edge_prob, skip_edge_prob):
  num_layers = int(rng.integers(3, min(8, num_nodes) + 1))
  layer_sizes = np.ones(num_layers, dtype=np.int64)
  layer_sizes += rng.multinomial(num_nodes - num_layers, np.full(num_layers, 1.0 / num_layers))

  layers = []
  start = 0
  for size in layer_sizes.tolist():
    layers.append(list(range(start, start + size)))
    start += size

  edges = set()
  for layer_idx, layer_nodes in enumerate(layers):
    if layer_idx > 0:
      for dst in layer_nodes:
        parent_layer = int(rng.integers(0, layer_idx))
        parent = int(rng.choice(layers[parent_layer]))
        edges.add((parent, dst))

    if layer_idx < len(layers) - 1:
      for src in layer_nodes:
        child_layer = int(rng.integers(layer_idx + 1, len(layers)))
        child = int(rng.choice(layers[child_layer]))
        edges.add((src, child))

      for target_layer in range(layer_idx + 1, len(layers)):
        prob = local_edge_prob if target_layer == layer_idx + 1 else skip_edge_prob
        for src in layer_nodes:
          for dst in layers[target_layer]:
            if rng.random() < prob:
              edges.add((src, dst))

  edges = sorted(edges)
  return np.asarray(edges, dtype=np.int64).T


def build_dag(num_nodes, rng, graph_mode, edge_prob_min, edge_prob_max,
              layered_local_edge_prob, layered_skip_edge_prob):
  if graph_mode == 'random':
    edge_prob = float(rng.uniform(edge_prob_min, edge_prob_max))
    return build_random_dag(num_nodes, edge_prob, rng), edge_prob, 'random'

  if graph_mode == 'layered':
    edge_index = build_layered_dag(
        num_nodes,
        rng,
        local_edge_prob=layered_local_edge_prob,
        skip_edge_prob=layered_skip_edge_prob,
    )
    return edge_index, np.nan, 'layered'

  if graph_mode == 'mixed':
    if rng.random() < 0.5:
      return build_dag(
          num_nodes,
          rng,
          'random',
          edge_prob_min,
          edge_prob_max,
          layered_local_edge_prob,
          layered_skip_edge_prob,
      )
    return build_dag(
        num_nodes,
        rng,
        'layered',
        edge_prob_min,
        edge_prob_max,
        layered_local_edge_prob,
        layered_skip_edge_prob,
    )

  raise ValueError(f'Unsupported graph mode "{graph_mode}"')


def make_machine_costs(num_nodes, num_machines, rng, args):
  base_cost = rng.uniform(args.base_cost_min, args.base_cost_max, size=(num_nodes, 1)).astype(np.float32)
  machine_scalars = rng.uniform(
      args.machine_scalar_min,
      args.machine_scalar_max,
      size=(1, num_machines),
  ).astype(np.float32)
  task_type_count = max(1, int(args.task_type_count))
  task_types = rng.integers(0, task_type_count, size=num_nodes)
  type_preferences = rng.uniform(
      0.6,
      1.7,
      size=(task_type_count, num_machines),
  ).astype(np.float32)
  machine_noise = rng.uniform(
      args.machine_noise_min,
      args.machine_noise_max,
      size=(num_nodes, num_machines),
  ).astype(np.float32)

  machine_costs = (
      base_cost *
      machine_scalars *
      type_preferences[task_types] *
      machine_noise
  ).astype(np.float32)

  if args.near_tie_prob > 0.0:
    near_tie_mask = rng.random(num_nodes) < args.near_tie_prob
    if near_tie_mask.any():
      tied_mean = machine_costs[near_tie_mask].mean(axis=1, keepdims=True)
      machine_costs[near_tie_mask] = 0.7 * machine_costs[near_tie_mask] + 0.3 * tied_mean

  if args.quantize_step > 0.0:
    machine_costs = np.round(machine_costs / args.quantize_step) * args.quantize_step

  return np.clip(machine_costs, 0.5, None).astype(np.float32), task_types


def make_comm_costs(num_edges, rng, args):
  comm_costs = rng.uniform(args.comm_cost_min, args.comm_cost_max, size=num_edges).astype(np.float32)
  if args.heavy_edge_prob > 0.0:
    heavy_mask = rng.random(num_edges) < args.heavy_edge_prob
    if heavy_mask.any():
      heavy_scale = rng.uniform(
          args.heavy_edge_scale_min,
          args.heavy_edge_scale_max,
          size=int(heavy_mask.sum()),
      ).astype(np.float32)
      comm_costs[heavy_mask] *= heavy_scale
  if args.quantize_step > 0.0:
    comm_costs = np.round(comm_costs / args.quantize_step) * args.quantize_step
  return np.clip(comm_costs, 0.05, None).astype(np.float32)


def sample_heft_equivalent_orders(edge_index,
                                  upward_ranks,
                                  canonical_makespan,
                                  machine_costs,
                                  comm_costs,
                                  rng,
                                  num_orders,
                                  rank_step,
                                  max_attempts):
  """Sample alternative HEFT-like orders and keep only makespan-equivalent ones."""
  num_nodes = machine_costs.shape[0]
  if num_orders <= 1:
    return []

  predecessors, successors = build_predecessor_successor_lists(num_nodes, edge_index)
  if rank_step > 0.0:
    bucket_ranks = np.round(upward_ranks / rank_step).astype(np.int64)
  else:
    bucket_ranks = upward_ranks.astype(np.float32)

  accepted = []
  seen = set()
  attempts = max(num_orders * max_attempts, num_orders)
  for _ in range(attempts):
    indegree = np.array([len(preds) for preds in predecessors], dtype=np.int64)
    ready = {node for node, degree in enumerate(indegree) if degree == 0}
    order = []
    while ready:
      ready_nodes = np.asarray(sorted(ready), dtype=np.int64)
      if rank_step > 0.0:
        best_bucket = int(bucket_ranks[ready_nodes].max())
        candidates = ready_nodes[bucket_ranks[ready_nodes] == best_bucket]
      else:
        best_rank = float(upward_ranks[ready_nodes].max())
        candidates = ready_nodes[np.isclose(upward_ranks[ready_nodes], best_rank)]

      if candidates.shape[0] == 1:
        chosen = int(candidates[0])
      else:
        exact_ranks = upward_ranks[candidates]
        top_exact = float(exact_ranks.max())
        best_exact = candidates[np.isclose(exact_ranks, top_exact)]
        chosen = int(rng.choice(best_exact if best_exact.shape[0] > 1 else candidates))

      ready.remove(chosen)
      order.append(chosen)
      for nxt in successors[chosen]:
        indegree[nxt] -= 1
        if indegree[nxt] == 0:
          ready.add(nxt)

    order_key = tuple(order)
    if order_key in seen:
      continue
    seen.add(order_key)
    candidate_schedule = list_schedule_order(order, edge_index, machine_costs, comm_costs)
    if abs(float(candidate_schedule['makespan']) - float(canonical_makespan)) > 1e-6:
      continue
    accepted.append(np.asarray(order, dtype=np.int64))
    if len(accepted) >= num_orders - 1:
      break

  return accepted


def make_record(rng, min_nodes, max_nodes, num_machines, args, include_upward_rank_feature=False):
  num_nodes = int(rng.integers(min_nodes, max_nodes + 1))
  edge_index, edge_prob, graph_mode = build_dag(
      num_nodes,
      rng,
      args.graph_mode,
      args.edge_prob_min,
      args.edge_prob_max,
      args.layered_local_edge_prob,
      args.layered_skip_edge_prob,
  )

  machine_costs, task_types = make_machine_costs(num_nodes, num_machines, rng, args)
  edge_comm_costs = make_comm_costs(edge_index.shape[1], rng, args)
  upward_ranks = compute_upward_ranks(num_nodes, edge_index, machine_costs, edge_comm_costs)
  teacher_schedule = run_heft_schedule(edge_index, machine_costs, edge_comm_costs)
  teacher_order = teacher_schedule['order']
  teacher_rng = np.random.default_rng(int(rng.integers(0, np.iinfo(np.uint32).max)))
  teacher_orders = [np.asarray(teacher_order, dtype=np.int64)]
  teacher_orders.extend(sample_heft_equivalent_orders(
      edge_index=edge_index,
      upward_ranks=upward_ranks,
      canonical_makespan=teacher_schedule['makespan'],
      machine_costs=machine_costs,
      comm_costs=edge_comm_costs,
      rng=teacher_rng,
      num_orders=int(args.num_teacher_orders),
      rank_step=float(args.teacher_rank_step),
      max_attempts=int(args.teacher_max_attempts),
  ))
  teacher_makespans = [
      float(list_schedule_order(order, edge_index, machine_costs, edge_comm_costs)['makespan'])
      for order in teacher_orders
  ]
  mean_costs = machine_costs.mean(axis=1)

  feature_parts = [
      machine_costs,
      mean_costs[:, None],
      machine_costs.min(axis=1, keepdims=True),
      machine_costs.max(axis=1, keepdims=True),
  ]
  if include_upward_rank_feature:
    feature_parts.append(upward_ranks[:, None])
  node_features = np.concatenate(feature_parts, axis=1).astype(np.float32)
  edge_features = edge_comm_costs[:, None].astype(np.float32)

  return {
      'num_nodes': num_nodes,
      'edge_index': edge_index.T.tolist(),
      'node_features': node_features.tolist(),
      'edge_features': edge_features.tolist(),
      'machine_costs': machine_costs.tolist(),
      'comm_costs': edge_comm_costs.tolist(),
      'teacher_order': list(map(int, teacher_order)),
      'teacher_orders': [list(map(int, order.tolist())) for order in teacher_orders],
      'teacher_makespan': teacher_schedule['makespan'],
      'teacher_makespans': teacher_makespans,
      'generator_upward_ranks': upward_ranks.tolist(),
      'includes_upward_rank_feature': bool(include_upward_rank_feature),
      'generator_graph_mode': graph_mode,
      'generator_edge_prob': None if np.isnan(edge_prob) else float(edge_prob),
      'task_types': task_types.tolist(),
  }


def write_split(path, count, rng, args):
  records = [
      make_record(
          rng,
          args.min_nodes,
          args.max_nodes,
          args.num_machines,
          args=args,
          include_upward_rank_feature=args.include_upward_rank_feature,
      )
      for _ in range(count)
  ]
  with open(path, 'w', encoding='utf-8') as handle:
    json.dump({'records': records}, handle)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--output_dir', type=str, default='data/dag_priority_synth')
  parser.add_argument('--difficulty_profile', type=str, default='default', choices=sorted(PROFILE_DEFAULTS))
  parser.add_argument('--train_size', type=int, default=None)
  parser.add_argument('--val_size', type=int, default=None)
  parser.add_argument('--test_size', type=int, default=None)
  parser.add_argument('--min_nodes', type=int, default=None)
  parser.add_argument('--max_nodes', type=int, default=None)
  parser.add_argument('--num_machines', type=int, default=None)
  parser.add_argument('--graph_mode', type=str, default=None, choices=['random', 'layered', 'mixed'])
  parser.add_argument('--edge_prob_min', type=float, default=None)
  parser.add_argument('--edge_prob_max', type=float, default=None)
  parser.add_argument('--base_cost_min', type=float, default=None)
  parser.add_argument('--base_cost_max', type=float, default=None)
  parser.add_argument('--machine_scalar_min', type=float, default=None)
  parser.add_argument('--machine_scalar_max', type=float, default=None)
  parser.add_argument('--machine_noise_min', type=float, default=None)
  parser.add_argument('--machine_noise_max', type=float, default=None)
  parser.add_argument('--comm_cost_min', type=float, default=None)
  parser.add_argument('--comm_cost_max', type=float, default=None)
  parser.add_argument('--heavy_edge_prob', type=float, default=None)
  parser.add_argument('--heavy_edge_scale_min', type=float, default=None)
  parser.add_argument('--heavy_edge_scale_max', type=float, default=None)
  parser.add_argument('--task_type_count', type=int, default=None)
  parser.add_argument('--near_tie_prob', type=float, default=None)
  parser.add_argument('--quantize_step', type=float, default=None)
  parser.add_argument('--layered_local_edge_prob', type=float, default=None)
  parser.add_argument('--layered_skip_edge_prob', type=float, default=None)
  parser.add_argument('--num_teacher_orders', type=int, default=None)
  parser.add_argument('--teacher_rank_step', type=float, default=None)
  parser.add_argument('--teacher_max_attempts', type=int, default=None)
  parser.add_argument('--include_upward_rank_feature', action='store_true')
  parser.add_argument('--seed', type=int, default=1234)
  args = parser.parse_args()

  profile = PROFILE_DEFAULTS[args.difficulty_profile]
  for key, value in profile.items():
    if getattr(args, key) is None:
      setattr(args, key, value)

  os.makedirs(args.output_dir, exist_ok=True)
  rng = np.random.default_rng(args.seed)

  write_split(os.path.join(args.output_dir, 'train.json'), args.train_size, rng, args)
  write_split(os.path.join(args.output_dir, 'val.json'), args.val_size, rng, args)
  write_split(os.path.join(args.output_dir, 'test.json'), args.test_size, rng, args)
  print(f'Wrote synthetic dataset to {args.output_dir}')


if __name__ == '__main__':
  main()
