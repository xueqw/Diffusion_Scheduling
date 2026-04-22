"""Utilities for decoding DAG priorities into legal schedules."""

import heapq
from collections import deque

import numpy as np


def _normalize_edge_index(edge_index):
  edge_index = np.asarray(edge_index, dtype=np.int64)
  if edge_index.ndim != 2:
    raise ValueError("edge_index must be rank-2")
  if edge_index.shape[0] == 2:
    return edge_index
  if edge_index.shape[1] == 2:
    return edge_index.T
  raise ValueError("edge_index must have shape [2, E] or [E, 2]")


def build_predecessor_successor_lists(num_nodes, edge_index):
  """Create predecessor and successor adjacency lists."""
  edge_index = _normalize_edge_index(edge_index)
  predecessors = [[] for _ in range(num_nodes)]
  successors = [[] for _ in range(num_nodes)]
  for src, dst in edge_index.T:
    if src == dst:
      continue
    predecessors[dst].append(src)
    successors[src].append(dst)
  return predecessors, successors


def compute_topological_levels(num_nodes, edge_index):
  """Longest predecessor distance for each node in a DAG."""
  predecessors, successors = build_predecessor_successor_lists(num_nodes, edge_index)
  indegree = np.array([len(preds) for preds in predecessors], dtype=np.int64)
  levels = np.zeros(num_nodes, dtype=np.float32)
  ready = [node for node, degree in enumerate(indegree) if degree == 0]
  queue_head = 0
  while queue_head < len(ready):
    node = ready[queue_head]
    queue_head += 1
    for nxt in successors[node]:
      levels[nxt] = max(levels[nxt], levels[node] + 1.0)
      indegree[nxt] -= 1
      if indegree[nxt] == 0:
        ready.append(nxt)
  return levels


def compute_reverse_levels(num_nodes, edge_index):
  """Longest successor distance for each node in a DAG."""
  predecessors, successors = build_predecessor_successor_lists(num_nodes, edge_index)
  outdegree = np.array([len(succs) for succs in successors], dtype=np.int64)
  levels = np.zeros(num_nodes, dtype=np.float32)
  ready = [node for node, degree in enumerate(outdegree) if degree == 0]
  queue_head = 0
  while queue_head < len(ready):
    node = ready[queue_head]
    queue_head += 1
    for prev in predecessors[node]:
      levels[prev] = max(levels[prev], levels[node] + 1.0)
      outdegree[prev] -= 1
      if outdegree[prev] == 0:
        ready.append(prev)
  return levels


def compute_topological_order(num_nodes, edge_index):
  """Return one legal topological order for a DAG."""
  _, successors = build_predecessor_successor_lists(num_nodes, edge_index)
  indegree = np.bincount(_normalize_edge_index(edge_index)[1], minlength=num_nodes).astype(np.int64)
  ready = deque([node for node, degree in enumerate(indegree) if degree == 0])
  order = []
  while ready:
    node = ready.popleft()
    order.append(node)
    for nxt in successors[node]:
      indegree[nxt] -= 1
      if indegree[nxt] == 0:
        ready.append(nxt)

  if len(order) != num_nodes:
    raise ValueError("compute_topological_order expected a DAG but found a cycle")
  return np.asarray(order, dtype=np.int64)


def _mean_comm_per_edge(comm_costs, num_edges):
  if comm_costs is None:
    return np.zeros(num_edges, dtype=np.float32)

  comm_costs = np.asarray(comm_costs, dtype=np.float32)
  if comm_costs.shape[0] != num_edges:
    raise ValueError("comm_costs must align with edge_index")
  if comm_costs.ndim == 1:
    return comm_costs.astype(np.float32)
  return comm_costs.reshape(num_edges, -1).mean(axis=1).astype(np.float32)


def compute_upward_ranks(num_nodes, edge_index, machine_costs, comm_costs=None):
  """Compute HEFT upward ranks using mean compute and communication costs."""
  edge_index = _normalize_edge_index(edge_index)
  machine_costs = np.asarray(machine_costs, dtype=np.float32)
  if machine_costs.ndim != 2 or machine_costs.shape[0] != num_nodes:
    raise ValueError("machine_costs must have shape [num_nodes, num_machines]")

  _, successors = build_predecessor_successor_lists(num_nodes, edge_index)
  edge_comm_costs = _mean_comm_per_edge(comm_costs, edge_index.shape[1])
  edge_lookup = {
      (int(src), int(dst)): float(edge_comm_costs[idx])
      for idx, (src, dst) in enumerate(edge_index.T)
  }
  mean_costs = machine_costs.mean(axis=1).astype(np.float32)
  topological_order = compute_topological_order(num_nodes, edge_index)
  ranks = np.zeros(num_nodes, dtype=np.float32)
  for node in reversed(topological_order.tolist()):
    if not successors[node]:
      ranks[node] = float(mean_costs[node])
      continue
    child_terms = [
        edge_lookup[(node, child)] + float(ranks[child])
        for child in successors[node]
    ]
    ranks[node] = float(mean_costs[node]) + max(child_terms)
  return ranks


def decode_upward_rank_order(edge_index, machine_costs, comm_costs=None):
  """Construct the HEFT-style task order from upward ranks."""
  edge_index = _normalize_edge_index(edge_index)
  machine_costs = np.asarray(machine_costs, dtype=np.float32)
  num_nodes = machine_costs.shape[0]
  upward_ranks = compute_upward_ranks(num_nodes, edge_index, machine_costs, comm_costs)

  predecessors, successors = build_predecessor_successor_lists(num_nodes, edge_index)
  indegree = np.array([len(preds) for preds in predecessors], dtype=np.int64)
  ready = {node for node, degree in enumerate(indegree) if degree == 0}
  order = []
  while ready:
    node = max(ready, key=lambda idx: (float(upward_ranks[idx]), -idx))
    ready.remove(node)
    order.append(node)
    for nxt in successors[node]:
      indegree[nxt] -= 1
      if indegree[nxt] == 0:
        ready.add(nxt)

  if len(order) != num_nodes:
    raise ValueError("decode_upward_rank_order expected a DAG but found a cycle")
  return np.asarray(order, dtype=np.int64), upward_ranks


def direct_upward_rank_priority(edge_index, machine_costs, comm_costs=None):
  """Return a priority vector induced directly by HEFT upward ranks."""
  upward_ranks = compute_upward_ranks(
      np.asarray(machine_costs, dtype=np.float32).shape[0],
      edge_index,
      machine_costs,
      comm_costs,
  )
  return -upward_ranks.astype(np.float32)


def run_heft_schedule(edge_index, machine_costs, comm_costs=None):
  """Run the explicit HEFT ordering plus EFT machine assignment."""
  order, upward_ranks = decode_upward_rank_order(edge_index, machine_costs, comm_costs)
  schedule = list_schedule_order(order, edge_index, machine_costs, comm_costs)
  schedule['upward_ranks'] = upward_ranks
  return schedule


def decode_priority_to_topological_order(priority, edge_index, num_nodes=None):
  """Decode a priority vector into a legal topological order using a ready-set heap."""
  priority = np.asarray(priority, dtype=np.float32).reshape(-1)
  edge_index = _normalize_edge_index(edge_index)
  if num_nodes is None:
    num_nodes = priority.shape[0]
  if priority.shape[0] != num_nodes:
    raise ValueError("priority length does not match num_nodes")

  predecessors, successors = build_predecessor_successor_lists(num_nodes, edge_index)
  indegree = np.array([len(preds) for preds in predecessors], dtype=np.int64)

  ready_heap = [(float(priority[node]), int(node)) for node, degree in enumerate(indegree) if degree == 0]
  heapq.heapify(ready_heap)

  decoded = []
  while ready_heap:
    _, node = heapq.heappop(ready_heap)
    decoded.append(node)
    for nxt in successors[node]:
      indegree[nxt] -= 1
      if indegree[nxt] == 0:
        heapq.heappush(ready_heap, (float(priority[nxt]), int(nxt)))

  if len(decoded) != num_nodes:
    raise ValueError("decode_priority_to_topological_order expected a DAG but found a cycle")

  raw_order = np.argsort(priority, kind='stable')
  raw_positions = np.empty(num_nodes, dtype=np.int64)
  raw_positions[raw_order] = np.arange(num_nodes, dtype=np.int64)
  decoded_positions = np.empty(num_nodes, dtype=np.int64)
  decoded_positions[np.asarray(decoded, dtype=np.int64)] = np.arange(num_nodes, dtype=np.int64)
  correction_ratio = float(np.mean(raw_positions != decoded_positions))

  return np.asarray(decoded, dtype=np.int64), correction_ratio


def compute_reachability_matrix(num_nodes, edge_index):
  """Reachability mask where reach[i, j] means i can reach j."""
  _, successors = build_predecessor_successor_lists(num_nodes, edge_index)
  reachability = np.zeros((num_nodes, num_nodes), dtype=bool)
  for src in range(num_nodes):
    queue = deque(successors[src])
    while queue:
      node = queue.popleft()
      if reachability[src, node]:
        continue
      reachability[src, node] = True
      queue.extend(successors[node])
  return reachability


def incomparable_pair_accuracy(priority, teacher_order, edge_index):
  """Accuracy on node pairs with no precedence relation in either direction."""
  priority = np.asarray(priority, dtype=np.float32).reshape(-1)
  teacher_order = np.asarray(teacher_order, dtype=np.int64).reshape(-1)
  num_nodes = priority.shape[0]
  teacher_positions = np.empty(num_nodes, dtype=np.int64)
  teacher_positions[teacher_order] = np.arange(num_nodes, dtype=np.int64)
  reachability = compute_reachability_matrix(num_nodes, edge_index)

  left, right = np.triu_indices(num_nodes, k=1)
  incomparable = ~(reachability[left, right] | reachability[right, left])
  pair_count = int(incomparable.sum())
  if pair_count == 0:
    return 1.0, 0

  left = left[incomparable]
  right = right[incomparable]
  desired = np.sign(teacher_positions[right] - teacher_positions[left])
  predicted = np.sign(priority[right] - priority[left])
  return float((desired == predicted).mean()), pair_count


def ready_set_choice_accuracy(priority, teacher_order, edge_index):
  """Teacher agreement on which ready node should be selected next."""
  priority = np.asarray(priority, dtype=np.float32).reshape(-1)
  teacher_order = np.asarray(teacher_order, dtype=np.int64).reshape(-1)
  num_nodes = priority.shape[0]
  predecessors, successors = build_predecessor_successor_lists(num_nodes, edge_index)
  indegree = np.array([len(preds) for preds in predecessors], dtype=np.int64)
  ready = {node for node, degree in enumerate(indegree) if degree == 0}

  correct = 0
  total = 0
  for teacher_node in teacher_order.tolist():
    if teacher_node not in ready:
      raise ValueError("Teacher order must be a legal topological order")
    predicted_node = min(ready, key=lambda idx: (float(priority[idx]), int(idx)))
    correct += int(predicted_node == teacher_node)
    total += 1
    ready.remove(teacher_node)
    for nxt in successors[teacher_node]:
      indegree[nxt] -= 1
      if indegree[nxt] == 0:
        ready.add(nxt)
  return float(correct / total) if total else 1.0


def _lookup_comm_cost(task_machine, pred_machine, edge_cost):
  if edge_cost is None:
    return 0.0

  edge_cost = np.asarray(edge_cost, dtype=np.float32)
  if edge_cost.ndim == 0:
    return 0.0 if pred_machine == task_machine else float(edge_cost)
  if edge_cost.ndim == 1:
    if edge_cost.shape[0] == 1:
      return 0.0 if pred_machine == task_machine else float(edge_cost[0])
    if pred_machine < edge_cost.shape[0] and task_machine < edge_cost.shape[0]:
      return float(edge_cost[pred_machine if pred_machine != task_machine else task_machine])
  if edge_cost.ndim == 2:
    return float(edge_cost[pred_machine, task_machine])
  raise ValueError("Unsupported communication cost shape")


def list_schedule_order(order, edge_index, machine_costs, comm_costs=None):
  """Schedule a legal topological order with earliest-finish-time machine assignment."""
  order = np.asarray(order, dtype=np.int64).reshape(-1)
  edge_index = _normalize_edge_index(edge_index)
  machine_costs = np.asarray(machine_costs, dtype=np.float32)
  if machine_costs.ndim != 2:
    raise ValueError("machine_costs must have shape [num_nodes, num_machines]")

  num_nodes, num_machines = machine_costs.shape
  predecessors, _ = build_predecessor_successor_lists(num_nodes, edge_index)

  edge_to_index = {}
  for idx, (src, dst) in enumerate(edge_index.T):
    edge_to_index[(int(src), int(dst))] = idx

  machine_available = np.zeros(num_machines, dtype=np.float32)
  start_times = np.zeros(num_nodes, dtype=np.float32)
  finish_times = np.zeros(num_nodes, dtype=np.float32)
  assigned_machines = np.full(num_nodes, -1, dtype=np.int64)

  if comm_costs is not None:
    comm_costs = np.asarray(comm_costs, dtype=np.float32)
    if comm_costs.shape[0] != edge_index.shape[1]:
      raise ValueError("comm_costs must align with edge_index")

  for task in order:
    best_machine = 0
    best_start = 0.0
    best_finish = np.inf
    for machine in range(num_machines):
      earliest_start = float(machine_available[machine])
      for pred in predecessors[task]:
        pred_machine = assigned_machines[pred]
        if pred_machine < 0:
          raise ValueError("Order must be topological before scheduling")
        edge_idx = edge_to_index[(pred, int(task))]
        edge_cost = None if comm_costs is None else comm_costs[edge_idx]
        transfer = _lookup_comm_cost(machine, pred_machine, edge_cost)
        earliest_start = max(earliest_start, float(finish_times[pred] + transfer))
      finish_time = earliest_start + float(machine_costs[task, machine])
      if finish_time < best_finish:
        best_machine = machine
        best_start = earliest_start
        best_finish = finish_time

    assigned_machines[task] = best_machine
    start_times[task] = best_start
    finish_times[task] = best_finish
    machine_available[best_machine] = best_finish

  return {
      'order': order,
      'start_times': start_times,
      'finish_times': finish_times,
      'assigned_machines': assigned_machines,
      'makespan': float(finish_times.max() if finish_times.size else 0.0),
  }


def priority_to_schedule(priority, edge_index, machine_costs=None, comm_costs=None):
  """Decode priorities and optionally build a machine schedule."""
  order, correction_ratio = decode_priority_to_topological_order(priority, edge_index)
  result = {
      'order': order,
      'correction_ratio': correction_ratio,
  }
  if machine_costs is not None:
    result.update(list_schedule_order(order, edge_index, machine_costs, comm_costs))
  return result
