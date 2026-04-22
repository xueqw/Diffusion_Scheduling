"""Utilities for DAG teacher priorities and ordering targets."""

import numpy as np


def normalize_teacher_order(order, num_nodes):
  """Validate and normalize a teacher ordering into a dense numpy array."""
  order = np.asarray(order, dtype=np.int64).reshape(-1)
  if order.shape[0] != num_nodes:
    raise ValueError(f"Teacher order length {order.shape[0]} does not match num_nodes {num_nodes}")
  if np.unique(order).shape[0] != num_nodes:
    raise ValueError("Teacher order must be a permutation without duplicates")
  if num_nodes > 0 and (order.min() < 0 or order.max() >= num_nodes):
    raise ValueError("Teacher order must contain node ids in [0, num_nodes)")
  return order


def normalize_teacher_priority(priority, num_nodes):
  """Validate and normalize one teacher priority vector."""
  priority = np.asarray(priority, dtype=np.float32).reshape(-1)
  if priority.shape[0] != num_nodes:
    raise ValueError(
        f"Teacher priority length {priority.shape[0]} does not match num_nodes {num_nodes}")
  return priority.astype(np.float32)


def priority_from_order(order, num_nodes):
  """Map a permutation to a continuous priority vector in [-1, 1]."""
  order = normalize_teacher_order(order, num_nodes)
  if num_nodes <= 1:
    return np.zeros(num_nodes, dtype=np.float32)

  priority = np.zeros(num_nodes, dtype=np.float32)
  ranks = np.linspace(-1.0, 1.0, num_nodes, dtype=np.float32)
  priority[order] = ranks
  return priority


def order_from_priority(priority):
  """Convert a priority vector into a stable node order."""
  priority = np.asarray(priority, dtype=np.float32).reshape(-1)
  return np.argsort(priority, kind='stable').astype(np.int64)


def priority_to_positions(priority):
  """Convert a priority vector to integer positions where smaller means earlier."""
  priority = np.asarray(priority, dtype=np.float32).reshape(-1)
  order = np.argsort(priority, kind='stable')
  positions = np.empty_like(order)
  positions[order] = np.arange(order.shape[0], dtype=np.int64)
  return positions


def _dedupe_orders(orders):
  unique = []
  seen = set()
  for order in orders:
    key = tuple(np.asarray(order, dtype=np.int64).reshape(-1).tolist())
    if key in seen:
      continue
    seen.add(key)
    unique.append(np.asarray(order, dtype=np.int64).reshape(-1))
  return unique


def _dedupe_priorities(priorities):
  unique = []
  seen = set()
  for priority in priorities:
    order = order_from_priority(priority)
    key = tuple(order.tolist())
    if key in seen:
      continue
    seen.add(key)
    unique.append(np.asarray(priority, dtype=np.float32).reshape(-1))
  return unique


def resolve_teacher_orders(record,
                           num_nodes,
                           order_key='teacher_order',
                           orders_key='teacher_orders',
                           priority_key='teacher_priority',
                           priorities_key='teacher_priorities'):
  """Resolve one or more teacher orders from a record."""
  orders = []

  if orders_key in record and record[orders_key] is not None:
    for order in record[orders_key]:
      orders.append(normalize_teacher_order(order, num_nodes))

  if order_key in record and record[order_key] is not None:
    orders.append(normalize_teacher_order(record[order_key], num_nodes))

  if not orders:
    if priorities_key in record and record[priorities_key] is not None:
      for priority in record[priorities_key]:
        orders.append(order_from_priority(normalize_teacher_priority(priority, num_nodes)))
    elif priority_key in record and record[priority_key] is not None:
      orders.append(order_from_priority(normalize_teacher_priority(record[priority_key], num_nodes)))

  orders = _dedupe_orders(orders)
  if not orders:
    raise ValueError(
        f"Record must contain one of '{orders_key}', '{order_key}', '{priorities_key}', or '{priority_key}'")
  return orders


def resolve_teacher_priorities(record,
                               num_nodes,
                               priority_key='teacher_priority',
                               priorities_key='teacher_priorities',
                               order_key='teacher_order',
                               orders_key='teacher_orders'):
  """Resolve one or more teacher priority targets from a record."""
  priorities = []

  if priorities_key in record and record[priorities_key] is not None:
    for priority in record[priorities_key]:
      priorities.append(normalize_teacher_priority(priority, num_nodes))

  if priority_key in record and record[priority_key] is not None:
    priorities.append(normalize_teacher_priority(record[priority_key], num_nodes))

  if not priorities:
    orders = resolve_teacher_orders(
        record,
        num_nodes,
        order_key=order_key,
        orders_key=orders_key,
        priority_key=priority_key,
        priorities_key=priorities_key,
    )
    priorities = [priority_from_order(order, num_nodes) for order in orders]

  priorities = _dedupe_priorities(priorities)
  if not priorities:
    raise ValueError(
        f"Record must contain one of '{priorities_key}', '{priority_key}', '{orders_key}', or '{order_key}'")
  return priorities


def resolve_teacher_priority(record,
                             num_nodes,
                             priority_key='teacher_priority',
                             order_key='teacher_order',
                             priorities_key='teacher_priorities',
                             orders_key='teacher_orders'):
  """Extract one teacher priority from a record, deriving it from orders if needed."""
  return resolve_teacher_priorities(
      record,
      num_nodes,
      priority_key=priority_key,
      priorities_key=priorities_key,
      order_key=order_key,
      orders_key=orders_key,
  )[0]


def choose_teacher_priority(record,
                            num_nodes,
                            selection='first',
                            rng=None,
                            priority_key='teacher_priority',
                            priorities_key='teacher_priorities',
                            order_key='teacher_order',
                            orders_key='teacher_orders'):
  """Choose one teacher priority according to a selection policy."""
  priorities = resolve_teacher_priorities(
      record,
      num_nodes,
      priority_key=priority_key,
      priorities_key=priorities_key,
      order_key=order_key,
      orders_key=orders_key,
  )
  if selection == 'random' and len(priorities) > 1:
    rng = rng if rng is not None else np.random.default_rng()
    return priorities[int(rng.integers(0, len(priorities)))]
  return priorities[0]


def priority_tensor_from_record(record,
                                num_nodes,
                                priority_key='teacher_priority',
                                order_key='teacher_order',
                                priorities_key='teacher_priorities',
                                orders_key='teacher_orders'):
  """Torch helper for downstream model code."""
  import torch

  priority = resolve_teacher_priority(
      record,
      num_nodes,
      priority_key=priority_key,
      order_key=order_key,
      priorities_key=priorities_key,
      orders_key=orders_key,
  )
  return torch.from_numpy(priority).float()
