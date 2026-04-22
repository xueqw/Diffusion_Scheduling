"""Dataset for DAG priority learning and scheduling."""

import glob
import json
import os
import pickle

import numpy as np
import torch
from torch_geometric.data import Data as GraphData

from utils.dag_scheduling_utils import compute_reverse_levels, compute_topological_levels
from utils.dag_teacher_utils import choose_teacher_priority, resolve_teacher_priorities


class DAGPriorityDataset(torch.utils.data.Dataset):
  """Load DAG scheduling instances from pickles, torch files, or JSON/JSONL."""

  def __init__(self,
               data_file,
               split='train',
               teacher_selection='first',
               teacher_order_key='teacher_order',
               teacher_priority_key='teacher_priority',
               preserve_all_teachers=True,
               random_seed=0):
    self.data_file = data_file
    self.split = split
    self.teacher_selection = teacher_selection
    self.teacher_order_key = teacher_order_key
    self.teacher_priority_key = teacher_priority_key
    self.preserve_all_teachers = preserve_all_teachers
    self.rng = np.random.default_rng(random_seed)
    self.records = self._load_records(data_file)
    print(f'Loaded "{data_file}" with {len(self.records)} examples')

  def __len__(self):
    return len(self.records)

  def _load_records(self, data_file):
    if any(token in data_file for token in ['*', '?', '[']):
      paths = sorted(glob.glob(data_file))
      if not paths:
        raise FileNotFoundError(f'No files matched dataset glob "{data_file}"')
      return paths

    if os.path.isdir(data_file):
      paths = []
      for pattern in ['*.pkl', '*.pickle', '*.pt', '*.pth', '*.json']:
        paths.extend(glob.glob(os.path.join(data_file, pattern)))
      paths = sorted(paths)
      if not paths:
        raise FileNotFoundError(f'No supported dataset files found under "{data_file}"')
      return paths

    ext = os.path.splitext(data_file)[1].lower()
    if ext == '.jsonl':
      with open(data_file, 'r', encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]

    if ext in ['.json', '.pt', '.pth', '.pkl', '.pickle']:
      payload = self._read_record(data_file)
      if isinstance(payload, list):
        return payload
      if isinstance(payload, dict):
        if 'records' in payload and isinstance(payload['records'], list):
          return payload['records']
        return [payload]

    raise FileNotFoundError(f'Unsupported DAG dataset source "{data_file}"')

  def _read_record(self, record_source):
    if not isinstance(record_source, str):
      return record_source

    ext = os.path.splitext(record_source)[1].lower()
    if ext in ['.pt', '.pth']:
      return torch.load(record_source, map_location='cpu')
    if ext in ['.pkl', '.pickle']:
      with open(record_source, 'rb') as handle:
        return pickle.load(handle)
    if ext == '.json':
      with open(record_source, 'r', encoding='utf-8') as handle:
        return json.load(handle)
    raise ValueError(f'Unsupported DAG record file "{record_source}"')

  def _normalize_edge_index(self, edge_index):
    edge_index = np.asarray(edge_index, dtype=np.int64)
    if edge_index.ndim != 2:
      raise ValueError("edge_index must be rank-2")
    if edge_index.shape[0] == 2:
      return edge_index
    if edge_index.shape[1] == 2:
      return edge_index.T
    raise ValueError("edge_index must have shape [2, E] or [E, 2]")

  def _augment_node_features(self, record, edge_index, num_nodes):
    feature_parts = []

    if 'node_features' in record and record['node_features'] is not None:
      node_features = np.asarray(record['node_features'], dtype=np.float32)
      if node_features.ndim == 1:
        node_features = node_features[:, None]
      if node_features.shape[0] != num_nodes:
        raise ValueError("node_features shape does not match num_nodes")
      feature_parts.append(node_features)

    machine_costs = record.get('machine_costs')
    if machine_costs is not None:
      machine_costs = np.asarray(machine_costs, dtype=np.float32)
      if machine_costs.ndim != 2 or machine_costs.shape[0] != num_nodes:
        raise ValueError("machine_costs must have shape [num_nodes, num_machines]")
      stats = np.stack([
          machine_costs.mean(axis=1),
          machine_costs.min(axis=1),
          machine_costs.max(axis=1),
          machine_costs.std(axis=1),
      ], axis=1).astype(np.float32)
      feature_parts.append(stats)

    indegree = np.bincount(edge_index[1], minlength=num_nodes).astype(np.float32)
    outdegree = np.bincount(edge_index[0], minlength=num_nodes).astype(np.float32)
    topo_level = compute_topological_levels(num_nodes, edge_index)
    reverse_level = compute_reverse_levels(num_nodes, edge_index)
    feature_parts.append(np.stack([indegree, outdegree, topo_level, reverse_level], axis=1))

    if not feature_parts:
      return np.zeros((num_nodes, 1), dtype=np.float32)
    return np.concatenate(feature_parts, axis=1).astype(np.float32)

  def __getitem__(self, idx):
    record = self._read_record(self.records[idx])
    if not isinstance(record, dict):
      raise ValueError("Each DAG dataset entry must resolve to a dict")

    edge_index = self._normalize_edge_index(record['edge_index'])
    num_nodes = int(record.get('num_nodes') or 0)
    if num_nodes <= 0:
      if 'node_features' in record and record['node_features'] is not None:
        num_nodes = int(np.asarray(record['node_features']).shape[0])
      elif 'machine_costs' in record and record['machine_costs'] is not None:
        num_nodes = int(np.asarray(record['machine_costs']).shape[0])
      elif edge_index.size:
        num_nodes = int(edge_index.max()) + 1

    node_features = self._augment_node_features(record, edge_index, num_nodes)
    all_teacher_priorities = resolve_teacher_priorities(
        record,
        num_nodes,
        priority_key=self.teacher_priority_key,
        order_key=self.teacher_order_key,
    )
    target_priority = choose_teacher_priority(
        record,
        num_nodes,
        selection=self.teacher_selection,
        rng=self.rng,
        priority_key=self.teacher_priority_key,
        order_key=self.teacher_order_key,
    )

    edge_attr = record.get('edge_features')
    if edge_attr is not None:
      edge_attr = np.asarray(edge_attr, dtype=np.float32)
      if edge_attr.ndim == 1:
        edge_attr = edge_attr[:, None]
      if edge_attr.shape[0] != edge_index.shape[1]:
        raise ValueError("edge_features must align with edge_index")

    machine_costs = record.get('machine_costs')
    if machine_costs is not None:
      machine_costs = np.asarray(machine_costs, dtype=np.float32)

    comm_costs = record.get('comm_costs')
    if comm_costs is not None:
      comm_costs = np.asarray(comm_costs, dtype=np.float32)

    graph_data = GraphData(
        x=torch.from_numpy(node_features).float(),
        edge_index=torch.from_numpy(edge_index).long(),
        target_priority=torch.from_numpy(target_priority).float(),
    )

    if self.preserve_all_teachers:
      teacher_priority_matrix = np.stack(all_teacher_priorities, axis=0).astype(np.float32)
      graph_data.teacher_priorities_flat = torch.from_numpy(teacher_priority_matrix.reshape(-1)).float()
      graph_data.teacher_counts = torch.tensor([teacher_priority_matrix.shape[0]], dtype=torch.long)

    if edge_attr is not None:
      graph_data.edge_attr = torch.from_numpy(edge_attr).float()

    if machine_costs is not None:
      graph_data.machine_costs = torch.from_numpy(machine_costs).float()

    if comm_costs is not None:
      graph_data.comm_costs = torch.from_numpy(comm_costs).float()

    teacher_makespan = record.get('teacher_makespan')
    if teacher_makespan is not None:
      graph_data.teacher_makespan = torch.tensor([teacher_makespan], dtype=torch.float32)

    point_indicator = np.array([num_nodes], dtype=np.int64)
    return (
        torch.LongTensor(np.array([idx], dtype=np.int64)),
        graph_data,
        torch.from_numpy(point_indicator).long(),
    )
