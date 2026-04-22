"""Lightning module for baseline DAG priority learning."""

import os

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data
from pytorch_lightning.utilities import rank_zero_info
from torch_geometric.data import DataLoader as GraphDataLoader

from co_datasets.dag_priority_dataset import DAGPriorityDataset
from utils.dag_scheduling_utils import (
    direct_upward_rank_priority,
    incomparable_pair_accuracy,
    priority_to_schedule,
    ready_set_choice_accuracy,
    run_heft_schedule,
)
from utils.dag_teacher_utils import order_from_priority, priority_to_positions
from utils.lr_schedulers import get_schedule_fn


class DAGPriorityLayer(nn.Module):
  """A simple residual message-passing layer for DAG priority regression."""

  def __init__(self, hidden_dim):
    super().__init__()
    self.in_mlp = nn.Sequential(
        nn.Linear(hidden_dim * 3, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, hidden_dim),
    )
    self.out_mlp = nn.Sequential(
        nn.Linear(hidden_dim * 3, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, hidden_dim),
    )
    self.update = nn.Sequential(
        nn.Linear(hidden_dim * 3, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, hidden_dim),
    )
    self.norm = nn.LayerNorm(hidden_dim)

  def forward(self, h, edge_index, edge_attr):
    src, dst = edge_index

    msg_features = torch.cat([h[src], h[dst], edge_attr], dim=-1)
    incoming = self.in_mlp(msg_features)
    outgoing = self.out_mlp(msg_features)

    agg_in = torch.zeros_like(h)
    agg_out = torch.zeros_like(h)
    agg_in.index_add_(0, dst, incoming)
    agg_out.index_add_(0, src, outgoing)

    delta = self.update(torch.cat([h, agg_in, agg_out], dim=-1))
    return self.norm(h + delta)


class DAGPriorityNetwork(nn.Module):
  """Predict one scalar priority score per node."""

  def __init__(self, node_dim, edge_dim, hidden_dim, n_layers):
    super().__init__()
    self.node_proj = nn.Linear(node_dim, hidden_dim)
    self.edge_proj = nn.Linear(edge_dim, hidden_dim)
    self.layers = nn.ModuleList([DAGPriorityLayer(hidden_dim) for _ in range(n_layers)])
    self.head = nn.Sequential(
        nn.LayerNorm(hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, 1),
    )

  def forward(self, x, edge_index, edge_attr=None):
    if edge_attr is None:
      edge_attr = x.new_zeros((edge_index.shape[1], 1))
    if edge_attr.ndim == 1:
      edge_attr = edge_attr[:, None]

    h = self.node_proj(x)
    edge_h = self.edge_proj(edge_attr)
    for layer in self.layers:
      h = layer(h, edge_index, edge_h)
    return self.head(h).squeeze(-1)


class DAGPriorityModel(pl.LightningModule):
  """Train a DAG encoder to predict continuous node priorities."""

  def __init__(self, param_args=None):
    super().__init__()
    self.args = param_args

    train_teacher_selection = 'random' if self.args.dag_train_teacher_mode == 'random' else 'first'
    self.train_dataset = DAGPriorityDataset(
        data_file=os.path.join(self.args.storage_path, self.args.training_split),
        split='train',
        teacher_selection=train_teacher_selection,
        teacher_order_key=self.args.dag_teacher_order_key,
        teacher_priority_key=self.args.dag_teacher_priority_key,
    )
    self.test_dataset = DAGPriorityDataset(
        data_file=os.path.join(self.args.storage_path, self.args.test_split),
        split='test',
        teacher_selection='first',
        teacher_order_key=self.args.dag_teacher_order_key,
        teacher_priority_key=self.args.dag_teacher_priority_key,
    )
    self.validation_dataset = DAGPriorityDataset(
        data_file=os.path.join(self.args.storage_path, self.args.validation_split),
        split='val',
        teacher_selection='first',
        teacher_order_key=self.args.dag_teacher_order_key,
        teacher_priority_key=self.args.dag_teacher_priority_key,
    )

    sample = self.train_dataset[0][1]
    node_dim = sample.x.shape[-1]
    edge_dim = sample.edge_attr.shape[-1] if hasattr(sample, 'edge_attr') else 1
    self.model = DAGPriorityNetwork(
        node_dim=node_dim,
        edge_dim=edge_dim,
        hidden_dim=self.args.hidden_dim,
        n_layers=self.args.n_layers,
    )
    self.num_training_steps_cached = None

  def forward(self, graph_data):
    edge_attr = graph_data.edge_attr if hasattr(graph_data, 'edge_attr') else None
    return self.model(graph_data.x.float(), graph_data.edge_index.long(), edge_attr)

  def _split_sizes(self, point_indicator):
    return [int(size) for size in point_indicator.reshape(-1).tolist()]

  def _split_score_slices(self, scores, point_indicator):
    offset = 0
    slices = []
    for size in self._split_sizes(point_indicator):
      slices.append(scores[offset:offset + size])
      offset += size
    return slices

  def _split_teacher_priority_sets(self, graph_data, point_indicator, device=None):
    device = device if device is not None else graph_data.target_priority.device
    sizes = self._split_sizes(point_indicator)
    if not hasattr(graph_data, 'teacher_priorities_flat') or not hasattr(graph_data, 'teacher_counts'):
      return [graph_data.target_priority[offset:offset + size].float().unsqueeze(0).to(device)
              for offset, size in zip(np.cumsum([0] + sizes[:-1]), sizes)]

    teacher_counts = [int(count) for count in graph_data.teacher_counts.reshape(-1).tolist()]
    teacher_flat = graph_data.teacher_priorities_flat.float().to(device)
    teacher_offset = 0
    teacher_sets = []
    for size, teacher_count in zip(sizes, teacher_counts):
      flat_size = size * teacher_count
      local_flat = teacher_flat[teacher_offset:teacher_offset + flat_size]
      teacher_sets.append(local_flat.view(teacher_count, size))
      teacher_offset += flat_size
    return teacher_sets

  def _pairwise_ranking_loss_single(self, scores, targets):
    size = int(scores.shape[0])
    sample_size = max(0, int(self.args.dag_pairwise_sample_size))
    if size < 2:
      return scores.new_tensor(0.0)

    if sample_size <= 0 or (size * (size - 1)) // 2 <= sample_size:
      left, right = torch.triu_indices(size, size, offset=1, device=scores.device)
    else:
      left = torch.randint(0, size, (sample_size,), device=scores.device)
      right = torch.randint(0, size - 1, (sample_size,), device=scores.device)
      right = right + (right >= left).long()

    margins = torch.sign(targets[right] - targets[left])
    valid = margins != 0
    if not valid.any():
      return scores.new_tensor(0.0)

    diffs = scores[right] - scores[left]
    return F.softplus(-(margins[valid] * diffs[valid])).mean()

  def _pairwise_ranking_loss(self, scores, targets, point_indicator):
    losses = []
    for local_scores, local_targets in zip(
        self._split_score_slices(scores, point_indicator),
        self._split_score_slices(targets, point_indicator),
    ):
      losses.append(self._pairwise_ranking_loss_single(local_scores, local_targets))

    if not losses:
      return scores.new_tensor(0.0)
    return torch.stack(losses).mean()

  def _multi_teacher_fit_losses(self, scores, graph_data, point_indicator):
    value_losses = []
    rank_losses = []
    teacher_sets = self._split_teacher_priority_sets(graph_data, point_indicator, scores.device)
    for local_scores, local_teacher_targets in zip(self._split_score_slices(scores, point_indicator), teacher_sets):
      local_candidates = []
      for teacher_targets in local_teacher_targets:
        value_loss = F.mse_loss(local_scores, teacher_targets)
        rank_loss = self._pairwise_ranking_loss_single(local_scores, teacher_targets)
        total_loss = (
            self.args.dag_value_loss_weight * value_loss +
            self.args.dag_rank_loss_weight * rank_loss
        )
        local_candidates.append((total_loss, value_loss, rank_loss))

      best_idx = int(torch.argmin(torch.stack([candidate[0] for candidate in local_candidates])).item())
      value_losses.append(local_candidates[best_idx][1])
      rank_losses.append(local_candidates[best_idx][2])

    return torch.stack(value_losses).mean(), torch.stack(rank_losses).mean()

  def _precedence_margin_loss(self, scores, edge_index):
    src, dst = edge_index.long()
    valid = src != dst
    if not valid.any():
      return scores.new_tensor(0.0)
    margins = scores[dst[valid]] - scores[src[valid]]
    return F.relu(self.args.dag_precedence_margin - margins).mean()

  def training_step(self, batch, batch_idx):
    del batch_idx
    _, graph_data, point_indicator = batch
    scores = self.forward(graph_data)

    if self.args.dag_train_teacher_mode == 'min_loss' and hasattr(graph_data, 'teacher_priorities_flat'):
      value_loss, rank_loss = self._multi_teacher_fit_losses(scores, graph_data, point_indicator)
    else:
      targets = graph_data.target_priority.float()
      value_loss = F.mse_loss(scores, targets)
      rank_loss = self._pairwise_ranking_loss(scores, targets, point_indicator)

    precedence_loss = self._precedence_margin_loss(scores, graph_data.edge_index)
    loss = (
        self.args.dag_value_loss_weight * value_loss +
        self.args.dag_rank_loss_weight * rank_loss +
        self.args.dag_precedence_loss_weight * precedence_loss
    )

    teacher_count_mean = float(graph_data.teacher_counts.float().mean().item()) if hasattr(
        graph_data, 'teacher_counts') else 1.0
    self.log('train/loss', loss, prog_bar=True)
    self.log('train/value_loss', value_loss)
    self.log('train/rank_loss', rank_loss)
    self.log('train/precedence_loss', precedence_loss)
    self.log('train/teacher_count_mean', teacher_count_mean)
    return loss

  def _pairwise_accuracy(self, scores, targets):
    positions = priority_to_positions(targets)
    left, right = np.triu_indices(scores.shape[0], k=1)
    if left.size == 0:
      return 1.0
    desired = np.sign(positions[right] - positions[left])
    predicted = np.sign(scores[right] - scores[left])
    return float((desired == predicted).mean())

  def _teacher_priorities_np(self, graph_data):
    num_nodes = int(graph_data.x.shape[0])
    if hasattr(graph_data, 'teacher_priorities_flat') and hasattr(graph_data, 'teacher_counts'):
      teacher_count = int(graph_data.teacher_counts.reshape(-1)[0].item())
      flat = graph_data.teacher_priorities_flat.detach().cpu().numpy().astype(np.float32)
      return flat.reshape(teacher_count, num_nodes)
    targets = graph_data.target_priority.detach().cpu().numpy().astype(np.float32)
    return targets.reshape(1, num_nodes)

  def _best_teacher_metric_bundle(self, scores_np, teacher_priorities_np, edge_index_np):
    best_priority_mse = np.inf
    best_pairwise_accuracy = 0.0
    best_incomparable_accuracy = 0.0
    incomparable_pairs = 0
    best_ready_choice_accuracy = 0.0

    for teacher_priority in teacher_priorities_np:
      teacher_order = order_from_priority(teacher_priority)
      incomparable_acc, incomparable_pairs = incomparable_pair_accuracy(scores_np, teacher_order, edge_index_np)
      best_priority_mse = min(best_priority_mse, float(np.mean((scores_np - teacher_priority) ** 2)))
      best_pairwise_accuracy = max(best_pairwise_accuracy, self._pairwise_accuracy(scores_np, teacher_priority))
      best_incomparable_accuracy = max(best_incomparable_accuracy, float(incomparable_acc))
      best_ready_choice_accuracy = max(
          best_ready_choice_accuracy,
          float(ready_set_choice_accuracy(scores_np, teacher_order, edge_index_np)),
      )

    return {
        'priority_mse': float(best_priority_mse),
        'pairwise_accuracy': float(best_pairwise_accuracy),
        'incomparable_pair_accuracy': float(best_incomparable_accuracy),
        'incomparable_pair_count': float(incomparable_pairs),
        'ready_set_choice_accuracy': float(best_ready_choice_accuracy),
        'teacher_count': float(teacher_priorities_np.shape[0]),
    }

  def _best_ready_choice_accuracy(self, priority, teacher_priorities_np, edge_index_np):
    best = 0.0
    for teacher_priority in teacher_priorities_np:
      teacher_order = order_from_priority(teacher_priority)
      best = max(best, float(ready_set_choice_accuracy(priority, teacher_order, edge_index_np)))
    return float(best)

  def _best_of_k_schedule(self, scores_np, edge_index_np, machine_costs_np, comm_costs_np):
    best_schedule = priority_to_schedule(
        scores_np,
        edge_index_np,
        machine_costs=machine_costs_np,
        comm_costs=comm_costs_np,
    )
    sample_count = max(1, int(self.args.dag_best_of_k_samples))
    if sample_count <= 1 or float(self.args.dag_best_of_k_noise_std) <= 0.0:
      return best_schedule

    graph_seed = int(
        self.args.dag_best_of_k_seed +
        1009 * scores_np.shape[0] +
        9176 * edge_index_np.shape[1]
    )
    rng = np.random.default_rng(graph_seed)
    for _ in range(sample_count - 1):
      noisy_scores = scores_np + rng.normal(
          loc=0.0,
          scale=float(self.args.dag_best_of_k_noise_std),
          size=scores_np.shape,
      ).astype(np.float32)
      candidate_schedule = priority_to_schedule(
          noisy_scores,
          edge_index_np,
          machine_costs=machine_costs_np,
          comm_costs=comm_costs_np,
      )
      if candidate_schedule['makespan'] < best_schedule['makespan']:
        best_schedule = candidate_schedule
    return best_schedule

  def _evaluate_graph(self, graph_data, scores, split='val'):
    del split
    scores_np = scores.detach().cpu().numpy().astype(np.float32)
    edge_index_np = graph_data.edge_index.detach().cpu().numpy()
    teacher_priorities_np = self._teacher_priorities_np(graph_data)

    metrics = self._best_teacher_metric_bundle(scores_np, teacher_priorities_np, edge_index_np)

    machine_costs_np = (
        graph_data.machine_costs.detach().cpu().numpy()
        if hasattr(graph_data, 'machine_costs') else None
    )
    comm_costs_np = (
        graph_data.comm_costs.detach().cpu().numpy()
        if hasattr(graph_data, 'comm_costs') else None
    )
    schedule = priority_to_schedule(
        scores_np,
        edge_index_np,
        machine_costs=machine_costs_np,
        comm_costs=comm_costs_np,
    )
    metrics['correction_ratio'] = float(schedule['correction_ratio'])

    if 'makespan' in schedule:
      metrics['makespan'] = float(schedule['makespan'])
      metrics['solved_cost'] = float(schedule['makespan'])
      upward_rank_priority = direct_upward_rank_priority(edge_index_np, machine_costs_np, comm_costs_np)
      upward_rank_schedule = priority_to_schedule(
          upward_rank_priority,
          edge_index_np,
          machine_costs_np,
          comm_costs_np,
      )
      metrics['upward_rank_makespan'] = float(upward_rank_schedule['makespan'])
      metrics['upward_rank_ready_set_choice_accuracy'] = self._best_ready_choice_accuracy(
          upward_rank_priority,
          teacher_priorities_np,
          edge_index_np,
      )
      heft_schedule = run_heft_schedule(edge_index_np, machine_costs_np, comm_costs_np)
      metrics['heft_makespan'] = float(heft_schedule['makespan'])

      if int(self.args.dag_best_of_k_samples) > 1 and float(self.args.dag_best_of_k_noise_std) > 0.0:
        best_of_k_schedule = self._best_of_k_schedule(scores_np, edge_index_np, machine_costs_np, comm_costs_np)
        metrics['best_of_k_makespan'] = float(best_of_k_schedule['makespan'])
        metrics['best_of_k_improvement'] = float(schedule['makespan'] - best_of_k_schedule['makespan'])

      if hasattr(graph_data, 'teacher_makespan'):
        teacher_makespan = float(graph_data.teacher_makespan.reshape(-1)[0].item())
        metrics['teacher_makespan'] = teacher_makespan
        metrics['makespan_gap'] = float(schedule['makespan'] - teacher_makespan)
        metrics['upward_rank_gap'] = float(upward_rank_schedule['makespan'] - teacher_makespan)
        metrics['heft_gap'] = float(heft_schedule['makespan'] - teacher_makespan)
        if 'best_of_k_makespan' in metrics:
          metrics['best_of_k_gap'] = float(metrics['best_of_k_makespan'] - teacher_makespan)
    else:
      metrics['solved_cost'] = metrics['priority_mse']

    return metrics

  def validation_step(self, batch, batch_idx):
    del batch_idx
    _, graph_data, point_indicator = batch
    del point_indicator
    scores = self.forward(graph_data)
    metrics = self._evaluate_graph(graph_data, scores, split='val')
    for key, value in metrics.items():
      self.log(f'val/{key}', value, on_epoch=True, prog_bar=(key == 'solved_cost'), sync_dist=True)
    return metrics

  def test_step(self, batch, batch_idx, split='test'):
    del batch_idx
    _, graph_data, point_indicator = batch
    del point_indicator
    scores = self.forward(graph_data)
    metrics = self._evaluate_graph(graph_data, scores, split=split)
    for key, value in metrics.items():
      self.log(f'{split}/{key}', value, on_epoch=True, prog_bar=(key == 'solved_cost'), sync_dist=True)
    return metrics

  def get_total_num_training_steps(self) -> int:
    if self.num_training_steps_cached is not None:
      return self.num_training_steps_cached
    dataset = self.train_dataloader()
    if self.trainer.max_steps and self.trainer.max_steps > 0:
      return self.trainer.max_steps

    dataset_size = (
        self.trainer.limit_train_batches * len(dataset)
        if self.trainer.limit_train_batches != 0
        else len(dataset)
    )
    num_devices = max(1, self.trainer.num_devices)
    effective_batch_size = self.trainer.accumulate_grad_batches * num_devices
    self.num_training_steps_cached = (dataset_size // effective_batch_size) * self.trainer.max_epochs
    return self.num_training_steps_cached

  def configure_optimizers(self):
    rank_zero_info('Parameters: %d' % sum([p.numel() for p in self.model.parameters()]))
    rank_zero_info('Training steps: %d' % self.get_total_num_training_steps())

    optimizer = torch.optim.AdamW(
        self.model.parameters(),
        lr=self.args.learning_rate,
        weight_decay=self.args.weight_decay,
    )
    if self.args.lr_scheduler == 'constant':
      return optimizer

    scheduler = get_schedule_fn(self.args.lr_scheduler, self.get_total_num_training_steps())(optimizer)
    return {
        'optimizer': optimizer,
        'lr_scheduler': {
            'scheduler': scheduler,
            'interval': 'step',
        },
    }

  def train_dataloader(self):
    return GraphDataLoader(
        self.train_dataset,
        batch_size=self.args.batch_size,
        shuffle=True,
        num_workers=self.args.num_workers,
        pin_memory=True,
        persistent_workers=self.args.num_workers > 0,
        drop_last=False,
    )

  def test_dataloader(self):
    print("Test dataset size:", len(self.test_dataset))
    return GraphDataLoader(self.test_dataset, batch_size=1, shuffle=False)

  def val_dataloader(self):
    val_size = min(len(self.validation_dataset), self.args.validation_examples)
    val_dataset = torch.utils.data.Subset(self.validation_dataset, range(val_size))
    print("Validation dataset size:", len(val_dataset))
    return GraphDataLoader(val_dataset, batch_size=1, shuffle=False)
