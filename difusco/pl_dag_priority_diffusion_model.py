"""Lightning module for diffusion-based DAG priority generation."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning.utilities import rank_zero_info

from models.nn import timestep_embedding
from pl_dag_priority_model import DAGPriorityLayer, DAGPriorityModel, DAGPriorityNetwork
from utils.dag_scheduling_utils import priority_to_schedule
from utils.diffusion_schedulers import GaussianDiffusion, InferenceSchedule
from utils.lr_schedulers import get_schedule_fn


class DAGPriorityDiffusionNetwork(nn.Module):
  """Predict Gaussian diffusion noise over node priorities."""

  def __init__(self, node_dim, edge_dim, hidden_dim, n_layers):
    super().__init__()
    self.hidden_dim = hidden_dim
    self.node_proj = nn.Linear(node_dim, hidden_dim)
    self.noisy_proj = nn.Sequential(
        nn.Linear(1, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, hidden_dim),
    )
    self.proposal_proj = nn.Sequential(
        nn.Linear(1, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, hidden_dim),
    )
    self.edge_proj = nn.Linear(edge_dim, hidden_dim)
    self.time_embed = nn.Sequential(
        nn.Linear(hidden_dim, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, hidden_dim),
    )
    self.time_layers = nn.ModuleList([
        nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        ) for _ in range(n_layers)
    ])
    self.layers = nn.ModuleList([DAGPriorityLayer(hidden_dim) for _ in range(n_layers)])
    self.head = nn.Sequential(
        nn.LayerNorm(hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, 1),
    )

  def forward(self, x, noisy_priority, proposal_priority, timesteps, edge_index, edge_attr=None):
    if edge_attr is None:
      edge_attr = x.new_zeros((edge_index.shape[1], 1))
    if edge_attr.ndim == 1:
      edge_attr = edge_attr[:, None]

    h = (
        self.node_proj(x) +
        self.noisy_proj(noisy_priority[:, None]) +
        self.proposal_proj(proposal_priority[:, None])
    )
    edge_h = self.edge_proj(edge_attr)
    time_h = self.time_embed(timestep_embedding(timesteps.float(), self.hidden_dim))

    for layer, time_layer in zip(self.layers, self.time_layers):
      h = layer(h + time_layer(time_h), edge_index, edge_h)
    return self.head(h).squeeze(-1)


class DAGPriorityValueNetwork(nn.Module):
  """Predict schedule improvement for a continuous priority vector on one DAG."""

  def __init__(self, node_dim, edge_dim, hidden_dim, n_layers):
    super().__init__()
    self.node_proj = nn.Linear(node_dim, hidden_dim)
    self.priority_proj = nn.Sequential(
        nn.Linear(1, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, hidden_dim),
    )
    self.proposal_proj = nn.Sequential(
        nn.Linear(1, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, hidden_dim),
    )
    self.edge_proj = nn.Linear(edge_dim, hidden_dim)
    self.layers = nn.ModuleList([DAGPriorityLayer(hidden_dim) for _ in range(n_layers)])
    self.head = nn.Sequential(
        nn.LayerNorm(hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, 1),
    )

  def forward(self, x, priority, proposal_priority, edge_index, edge_attr=None):
    if edge_attr is None:
      edge_attr = x.new_zeros((edge_index.shape[1], 1))
    if edge_attr.ndim == 1:
      edge_attr = edge_attr[:, None]

    h = (
        self.node_proj(x) +
        self.priority_proj(priority[:, None]) +
        self.proposal_proj(proposal_priority[:, None])
    )
    edge_h = self.edge_proj(edge_attr)
    for layer in self.layers:
      h = layer(h, edge_index, edge_h)
    pooled = h.mean(dim=0)
    return self.head(pooled).reshape(())


class DAGPriorityDiffusionModel(DAGPriorityModel):
  """Train a Gaussian diffusion model over continuous DAG priorities."""

  def __init__(self, param_args=None):
    if param_args.diffusion_type != 'gaussian':
      raise ValueError("DAG priority diffusion currently supports Gaussian diffusion only")
    super().__init__(param_args=param_args)
    sample = self.train_dataset[0][1]
    node_dim = sample.x.shape[-1]
    edge_dim = sample.edge_attr.shape[-1] if hasattr(sample, 'edge_attr') else 1
    self.proposal_model = DAGPriorityNetwork(
        node_dim=node_dim,
        edge_dim=edge_dim,
        hidden_dim=self.args.hidden_dim,
        n_layers=self.args.n_layers,
    )
    self.model = DAGPriorityDiffusionNetwork(
        node_dim=node_dim,
        edge_dim=edge_dim,
        hidden_dim=self.args.hidden_dim,
        n_layers=self.args.n_layers,
    )
    self.value_model = DAGPriorityValueNetwork(
        node_dim=node_dim,
        edge_dim=edge_dim,
        hidden_dim=self.args.hidden_dim,
        n_layers=self.args.n_layers,
    )
    self.diffusion = GaussianDiffusion(
        T=self.args.diffusion_steps,
        schedule=self.args.diffusion_schedule,
    )

  def load_state_dict(self, state_dict, strict=True):
    has_value_model = any(key.startswith('value_model.') for key in state_dict.keys())
    if not has_value_model:
      strict = False
    return super().load_state_dict(state_dict, strict=strict)

  def forward(self, graph_data, noisy_priority, timesteps, proposal_priority=None):
    edge_attr = graph_data.edge_attr if hasattr(graph_data, 'edge_attr') else None
    if proposal_priority is None:
      proposal_priority = noisy_priority.new_zeros(noisy_priority.shape)
    return self.model(
        graph_data.x.float(),
        noisy_priority.float(),
        proposal_priority.float(),
        timesteps.float(),
        graph_data.edge_index.long(),
        edge_attr,
    )

  def _proposal_forward_local(self, local_graph):
    return self.proposal_model(
        local_graph['x'].float(),
        local_graph['edge_index'].long(),
        local_graph['edge_attr'],
    )

  def _graph_slices(self, graph_data, point_indicator):
    sizes = self._split_sizes(point_indicator)
    edge_index = graph_data.edge_index.long()
    edge_attr = graph_data.edge_attr if hasattr(graph_data, 'edge_attr') else None
    machine_costs = graph_data.machine_costs if hasattr(graph_data, 'machine_costs') else None
    comm_costs = graph_data.comm_costs if hasattr(graph_data, 'comm_costs') else None

    offset = 0
    for size in sizes:
      end = offset + size
      edge_mask = (edge_index[0] >= offset) & (edge_index[0] < end)
      local_edge_index = edge_index[:, edge_mask] - offset
      yield {
          'x': graph_data.x[offset:end].float(),
          'edge_index': local_edge_index.long(),
          'edge_attr': edge_attr[edge_mask].float() if edge_attr is not None else None,
          'machine_costs': machine_costs[offset:end].float() if machine_costs is not None else None,
          'comm_costs': comm_costs[edge_mask].float() if comm_costs is not None else None,
      }
      offset = end

  def _sample_noisy_priority(self, target_priority, timestep, epsilon=None):
    target_priority = target_priority.float().reshape(-1)
    epsilon = torch.randn_like(target_priority) if epsilon is None else epsilon.float().reshape(-1)
    alphabar_t = float(self.diffusion.alphabar[int(timestep)])
    scale = target_priority.new_tensor(np.sqrt(max(alphabar_t, 1e-8)))
    noise_scale = target_priority.new_tensor(np.sqrt(max(1.0 - alphabar_t, 0.0)))
    xt = scale * target_priority + noise_scale * epsilon
    return xt, epsilon

  def _predict_x0(self, xt, epsilon_pred, timestep):
    alphabar_t = float(self.diffusion.alphabar[int(timestep)])
    scale = xt.new_tensor(np.sqrt(max(alphabar_t, 1e-8)))
    noise_scale = xt.new_tensor(np.sqrt(max(1.0 - alphabar_t, 0.0)))
    return (xt - noise_scale * epsilon_pred) / scale

  def _predict_epsilon_from_x0(self, xt, x0_pred, timestep):
    alphabar_t = float(self.diffusion.alphabar[int(timestep)])
    scale = xt.new_tensor(np.sqrt(max(alphabar_t, 1e-8)))
    noise_scale = xt.new_tensor(np.sqrt(max(1.0 - alphabar_t, 0.0)))
    if float(noise_scale.abs().item()) < 1e-8:
      return torch.zeros_like(xt)
    return (xt - scale * x0_pred) / noise_scale

  def _value_forward_local(self, local_graph, priority_scores, proposal_scores):
    return self.value_model(
        local_graph['x'].float(),
        priority_scores.float(),
        proposal_scores.float(),
        local_graph['edge_index'].long(),
        local_graph['edge_attr'],
    )

  def _local_priority_makespan(self, local_graph, priority_scores):
    if local_graph['machine_costs'] is None:
      return None
    schedule = priority_to_schedule(
        priority_scores.detach().cpu().numpy().astype(np.float32),
        local_graph['edge_index'].detach().cpu().numpy(),
        machine_costs=local_graph['machine_costs'].detach().cpu().numpy(),
        comm_costs=(
            local_graph['comm_costs'].detach().cpu().numpy()
            if local_graph['comm_costs'] is not None else None
        ),
    )
    return float(schedule['makespan']) if 'makespan' in schedule else None

  def _reward_regression_loss(self, local_graph, proposal_scores, target_priority, x0_pred):
    reward_weight = float(getattr(self.args, 'dag_reward_loss_weight', 0.0))
    if reward_weight <= 0.0 or local_graph['machine_costs'] is None:
      zero = proposal_scores.new_zeros(())
      return zero

    proposal_detached = proposal_scores.detach()
    proposal_makespan = self._local_priority_makespan(local_graph, proposal_detached)
    if proposal_makespan is None:
      return proposal_scores.new_zeros(())

    candidates = [
        (proposal_detached, 0.0),
    ]
    target_makespan = self._local_priority_makespan(local_graph, target_priority.detach())
    if target_makespan is not None:
      candidates.append((target_priority.detach(), float(proposal_makespan - target_makespan)))
    denoised_makespan = self._local_priority_makespan(local_graph, x0_pred.detach())
    if denoised_makespan is not None:
      candidates.append((x0_pred.detach(), float(proposal_makespan - denoised_makespan)))

    probe_noise = float(getattr(self.args, 'dag_reward_probe_noise', 0.0))
    if probe_noise > 0.0:
      probe_priority = proposal_detached + torch.randn_like(proposal_detached) * probe_noise
      probe_makespan = self._local_priority_makespan(local_graph, probe_priority.detach())
      if probe_makespan is not None:
        candidates.append((probe_priority.detach(), float(proposal_makespan - probe_makespan)))

    losses = []
    for candidate_priority, reward_target in candidates:
      predicted_reward = self._value_forward_local(local_graph, candidate_priority, proposal_detached)
      target_reward = predicted_reward.new_tensor(float(reward_target))
      losses.append(F.smooth_l1_loss(predicted_reward, target_reward))
    return torch.stack(losses).mean() if losses else proposal_scores.new_zeros(())

  def _guided_epsilon_prediction(self, graph_data, xt, proposal_priority, timestep, edge_attr=None):
    timestep_tensor = xt.new_full((xt.shape[0],), float(timestep))
    epsilon_pred = self.model(
        graph_data.x.float(),
        xt,
        proposal_priority,
        timestep_tensor,
        graph_data.edge_index.long(),
        edge_attr.float() if edge_attr is not None else None,
    )
    guidance_scale = float(getattr(self.args, 'dag_reward_guidance_scale', 0.0))
    if guidance_scale <= 0.0 or not hasattr(graph_data, 'machine_costs'):
      return epsilon_pred

    with torch.inference_mode(False), torch.enable_grad():
      node_x = graph_data.x.float().detach().clone()
      proposal_cond = proposal_priority.detach().clone()
      edge_index = graph_data.edge_index.long().detach().clone()
      edge_attr_local = (
          edge_attr.float().detach().clone()
          if edge_attr is not None else None
      )
      x0_pred = self._predict_x0(xt.detach(), epsilon_pred.detach(), timestep)
      guided_x0 = x0_pred.detach().clone().requires_grad_(True)
      predicted_reward = self.value_model(
          node_x,
          guided_x0,
          proposal_cond,
          edge_index,
          edge_attr_local,
      )
      reward_grad = torch.autograd.grad(
          predicted_reward,
          guided_x0,
          retain_graph=False,
          create_graph=False,
      )[0]

    grad_norm = reward_grad.norm(p=2).clamp(min=1e-6)
    guided_x0 = x0_pred.detach() + guidance_scale * (reward_grad / grad_norm)
    return self._predict_epsilon_from_x0(xt, guided_x0, timestep).detach()

  def _gaussian_posterior_step(self, xt, pred, timestep, target_t):
    timestep = int(timestep)
    target_t = int(target_t)
    atbar = float(self.diffusion.alphabar[timestep])
    atbar_target = float(self.diffusion.alphabar[target_t])

    if self.args.inference_trick is None or timestep <= 1:
      at = float(self.diffusion.alpha[timestep])
      z = torch.randn_like(xt) if target_t > 0 else torch.zeros_like(xt)
      atbar_prev = float(self.diffusion.alphabar[max(timestep - 1, 0)])
      beta_tilde = float(
          self.diffusion.beta[timestep - 1] * (1.0 - atbar_prev) / max(1.0 - atbar, 1e-8)
      )
      xt_target = (1.0 / np.sqrt(at)) * (xt - ((1.0 - at) / np.sqrt(max(1.0 - atbar, 1e-8))) * pred)
      if target_t > 0:
        xt_target = xt_target + np.sqrt(max(beta_tilde, 0.0)) * z
      return xt_target

    if self.args.inference_trick == 'ddim':
      xt_target = np.sqrt(max(atbar_target / max(atbar, 1e-8), 0.0)) * (
          xt - np.sqrt(max(1.0 - atbar, 0.0)) * pred
      )
      xt_target = xt_target + np.sqrt(max(1.0 - atbar_target, 0.0)) * pred
      return xt_target

    raise ValueError(f"Unknown inference trick {self.args.inference_trick}")

  def _training_losses_for_teacher(self, local_graph, target_priority, timestep, proposal_scores, epsilon=None):
    target_priority = target_priority.float()
    xt, epsilon = self._sample_noisy_priority(target_priority, timestep, epsilon=epsilon)
    timestep_tensor = xt.new_full((xt.shape[0],), float(timestep))
    epsilon_pred = self.model(
        local_graph['x'],
        xt,
        proposal_scores,
        timestep_tensor,
        local_graph['edge_index'],
        local_graph['edge_attr'],
    )
    denoise_loss = F.mse_loss(epsilon_pred, epsilon.float())
    x0_pred = self._predict_x0(xt, epsilon_pred, timestep)
    value_loss = F.mse_loss(x0_pred, target_priority)
    rank_loss = self._pairwise_ranking_loss_single(x0_pred, target_priority)
    precedence_loss = self._precedence_margin_loss(x0_pred, local_graph['edge_index'])
    total_loss = denoise_loss
    if not bool(getattr(self.args, 'dag_disable_diffusion_aux_losses', False)):
      if not bool(getattr(self.args, 'dag_disable_diffusion_value_loss', False)):
        total_loss = total_loss + self.args.dag_value_loss_weight * value_loss
      total_loss = total_loss + (
          self.args.dag_rank_loss_weight * rank_loss +
          self.args.dag_precedence_loss_weight * precedence_loss
      )
    proposal_value_loss = F.mse_loss(proposal_scores, target_priority)
    proposal_rank_loss = self._pairwise_ranking_loss_single(proposal_scores, target_priority)
    proposal_precedence_loss = self._precedence_margin_loss(proposal_scores, local_graph['edge_index'])
    proposal_total_loss = (
        self.args.dag_value_loss_weight * proposal_value_loss +
        self.args.dag_rank_loss_weight * proposal_rank_loss +
        self.args.dag_precedence_loss_weight * proposal_precedence_loss
    )
    total_loss = total_loss + float(self.args.dag_proposal_loss_weight) * proposal_total_loss
    reward_loss = self._reward_regression_loss(local_graph, proposal_scores, target_priority, x0_pred)
    total_loss = total_loss + float(getattr(self.args, 'dag_reward_loss_weight', 0.0)) * reward_loss
    return {
        'total': total_loss,
        'denoise': denoise_loss,
        'value': value_loss,
        'rank': rank_loss,
        'precedence': precedence_loss,
        'proposal_total': proposal_total_loss,
        'proposal_value': proposal_value_loss,
        'proposal_rank': proposal_rank_loss,
        'proposal_precedence': proposal_precedence_loss,
        'reward': reward_loss,
    }

  def training_step(self, batch, batch_idx):
    del batch_idx
    _, graph_data, point_indicator = batch
    teacher_sets = self._split_teacher_priority_sets(graph_data, point_indicator, device=graph_data.x.device)
    chosen_targets = self._split_score_slices(graph_data.target_priority.float(), point_indicator)

    total_losses = []
    denoise_losses = []
    value_losses = []
    rank_losses = []
    precedence_losses = []
    proposal_losses = []
    proposal_value_losses = []
    proposal_rank_losses = []
    proposal_precedence_losses = []
    reward_losses = []
    chosen_teacher_indices = []

    for local_graph, teacher_candidates, default_target in zip(
        self._graph_slices(graph_data, point_indicator),
        teacher_sets,
        chosen_targets,
    ):
      timestep = int(np.random.randint(1, self.diffusion.T + 1))
      shared_noise = torch.randn_like(default_target.float())
      proposal_scores = self._proposal_forward_local(local_graph)
      if self.args.dag_train_teacher_mode == 'min_loss' and teacher_candidates.shape[0] > 1:
        candidates = [
            self._training_losses_for_teacher(
                local_graph,
                teacher_target,
                timestep,
                proposal_scores,
                epsilon=shared_noise,
            )
            for teacher_target in teacher_candidates
        ]
        best_idx = int(torch.argmin(torch.stack([candidate['total'] for candidate in candidates])).item())
        chosen = candidates[best_idx]
      else:
        best_idx = 0
        chosen = self._training_losses_for_teacher(
            local_graph,
            default_target,
            timestep,
            proposal_scores,
            epsilon=shared_noise,
        )

      total_losses.append(chosen['total'])
      denoise_losses.append(chosen['denoise'])
      value_losses.append(chosen['value'])
      rank_losses.append(chosen['rank'])
      precedence_losses.append(chosen['precedence'])
      proposal_losses.append(chosen['proposal_total'])
      proposal_value_losses.append(chosen['proposal_value'])
      proposal_rank_losses.append(chosen['proposal_rank'])
      proposal_precedence_losses.append(chosen['proposal_precedence'])
      reward_losses.append(chosen['reward'])
      chosen_teacher_indices.append(float(best_idx))

    loss = torch.stack(total_losses).mean()
    teacher_count_mean = float(graph_data.teacher_counts.float().mean().item()) if hasattr(
        graph_data, 'teacher_counts') else 1.0
    self.log('train/loss', loss, prog_bar=True)
    self.log('train/denoise_loss', torch.stack(denoise_losses).mean())
    self.log('train/value_loss', torch.stack(value_losses).mean())
    self.log('train/rank_loss', torch.stack(rank_losses).mean())
    self.log('train/precedence_loss', torch.stack(precedence_losses).mean())
    self.log('train/proposal_loss', torch.stack(proposal_losses).mean())
    self.log('train/proposal_value_loss', torch.stack(proposal_value_losses).mean())
    self.log('train/proposal_rank_loss', torch.stack(proposal_rank_losses).mean())
    self.log('train/proposal_precedence_loss', torch.stack(proposal_precedence_losses).mean())
    self.log('train/reward_loss', torch.stack(reward_losses).mean())
    self.log('train/teacher_count_mean', teacher_count_mean)
    self.log('train/chosen_teacher_index_mean', float(np.mean(chosen_teacher_indices)))
    return loss

  def _sample_candidate_priorities(self, graph_data):
    total_samples = max(
        1,
        int(self.args.sequential_sampling) * int(self.args.parallel_sampling),
        int(self.args.dag_best_of_k_samples),
    )
    num_nodes = int(graph_data.x.shape[0])
    base_seed = int(self.args.dag_best_of_k_seed + 1009 * num_nodes + 9176 * graph_data.edge_index.shape[1])
    device = graph_data.x.device
    edge_attr = graph_data.edge_attr if hasattr(graph_data, 'edge_attr') else None
    proposal_priority = self.proposal_model(
        graph_data.x.float(),
        graph_data.edge_index.long(),
        edge_attr.float() if edge_attr is not None else None,
    )
    refine_with_proposal = bool(getattr(self.args, 'dag_refine_with_proposal', False))
    candidates = [proposal_priority.detach().cpu().numpy().astype(np.float32)] if refine_with_proposal else []
    start_t = int(getattr(self.args, 'dag_refine_start_step', 0))
    if refine_with_proposal:
      if start_t <= 0:
        start_t = max(1, self.diffusion.T // 2)
      start_t = min(start_t, self.diffusion.T)
      inference_horizon = min(int(self.args.inference_diffusion_steps), start_t)
      schedule_T = start_t
    else:
      inference_horizon = int(self.args.inference_diffusion_steps)
      schedule_T = self.diffusion.T

    sample_loops = max(total_samples - len(candidates), 0)
    for sample_idx in range(sample_loops):
      generator = torch.Generator(device=device)
      generator.manual_seed(base_seed + sample_idx)
      if refine_with_proposal:
        scaled_noise = (
            torch.randn((num_nodes,), generator=generator, device=device) *
            float(getattr(self.args, 'dag_refine_noise_scale', 1.0))
        )
        xt, _ = self._sample_noisy_priority(proposal_priority.detach(), start_t, epsilon=scaled_noise)
      else:
        xt = torch.randn((num_nodes,), generator=generator, device=device)

      if bool(getattr(self.args, 'dag_skip_denoise', False)):
        candidates.append(xt.detach().cpu().numpy().astype(np.float32))
        continue

      time_schedule = InferenceSchedule(
          inference_schedule=self.args.inference_schedule,
          T=schedule_T,
          inference_T=inference_horizon,
      )
      for step_idx in range(inference_horizon):
        timestep, target_t = time_schedule(step_idx)
        epsilon_pred = self._guided_epsilon_prediction(
            graph_data,
            xt,
            proposal_priority,
            timestep,
            edge_attr=edge_attr,
        )
        xt = self._gaussian_posterior_step(xt, epsilon_pred, timestep, target_t)
      candidates.append(xt.detach().cpu().numpy().astype(np.float32))
    return candidates

  def _pick_best_candidate(self, graph_data, candidate_priorities):
    if len(candidate_priorities) == 1:
      return candidate_priorities[0], None

    machine_costs_np = (
        graph_data.machine_costs.detach().cpu().numpy()
        if hasattr(graph_data, 'machine_costs') else None
    )
    comm_costs_np = (
        graph_data.comm_costs.detach().cpu().numpy()
        if hasattr(graph_data, 'comm_costs') else None
    )
    edge_index_np = graph_data.edge_index.detach().cpu().numpy()

    best_priority = candidate_priorities[0]
    best_index = 0
    best_schedule = priority_to_schedule(
        best_priority,
        edge_index_np,
        machine_costs=machine_costs_np,
        comm_costs=comm_costs_np,
    )
    base_makespan = float(best_schedule['makespan']) if 'makespan' in best_schedule else None

    for candidate_index, candidate in enumerate(candidate_priorities[1:], start=1):
      schedule = priority_to_schedule(
          candidate,
          edge_index_np,
          machine_costs=machine_costs_np,
          comm_costs=comm_costs_np,
      )
      if 'makespan' not in schedule:
        continue
      if schedule['makespan'] < best_schedule['makespan']:
        best_priority = candidate
        best_index = candidate_index
        best_schedule = schedule

    extra_metrics = None
    if base_makespan is not None:
      proposal_priority = candidate_priorities[0]
      proposal_order = np.argsort(proposal_priority, kind='stable')
      best_order = np.argsort(best_priority, kind='stable')
      proposal_positions = np.empty_like(proposal_order)
      proposal_positions[proposal_order] = np.arange(proposal_order.shape[0], dtype=np.int64)
      best_positions = np.empty_like(best_order)
      best_positions[best_order] = np.arange(best_order.shape[0], dtype=np.int64)
      left, right = np.triu_indices(proposal_priority.shape[0], k=1)
      if left.size:
        proposal_pair_sign = np.sign(proposal_priority[right] - proposal_priority[left])
        best_pair_sign = np.sign(best_priority[right] - best_priority[left])
        pair_flip_ratio = float(np.mean(proposal_pair_sign != best_pair_sign))
      else:
        pair_flip_ratio = 0.0
      extra_metrics = {
          'diffusion_base_makespan': base_makespan,
          'diffusion_best_of_k_makespan': float(best_schedule['makespan']),
          'diffusion_best_of_k_improvement': float(base_makespan - best_schedule['makespan']),
          'diffusion_sample_count': float(len(candidate_priorities)),
          'proposal_wins': float(best_index == 0),
          'refined_wins': float(best_index != 0),
          'best_candidate_index': float(best_index),
          'proposal_to_best_priority_rmse': float(
              np.sqrt(np.mean((best_priority.astype(np.float32) - proposal_priority.astype(np.float32)) ** 2))
          ),
          'proposal_to_best_abs_delta_mean': float(
              np.mean(np.abs(best_priority.astype(np.float32) - proposal_priority.astype(np.float32)))
          ),
          'proposal_to_best_position_delta_mean': float(
              np.mean(np.abs(best_positions - proposal_positions))
          ),
          'proposal_to_best_order_change_ratio': float(
              np.mean(proposal_order != best_order)
          ),
          'proposal_to_best_pair_flip_ratio': pair_flip_ratio,
      }
    return best_priority, extra_metrics

  def _evaluate_sampled_graph(self, graph_data):
    candidate_priorities = self._sample_candidate_priorities(graph_data)
    chosen_priority, extra_metrics = self._pick_best_candidate(graph_data, candidate_priorities)
    scores = torch.from_numpy(chosen_priority).to(graph_data.x.device)
    metrics = self._evaluate_graph(graph_data, scores)
    if extra_metrics is not None:
      metrics.update(extra_metrics)
      metrics['makespan'] = extra_metrics['diffusion_best_of_k_makespan']
      metrics['solved_cost'] = extra_metrics['diffusion_best_of_k_makespan']
      if 'teacher_makespan' in metrics:
        metrics['makespan_gap'] = float(metrics['makespan'] - metrics['teacher_makespan'])
    return metrics

  def validation_step(self, batch, batch_idx):
    del batch_idx
    _, graph_data, point_indicator = batch
    del point_indicator
    metrics = self._evaluate_sampled_graph(graph_data)
    for key, value in metrics.items():
      self.log(f'val/{key}', value, on_epoch=True, prog_bar=(key == 'solved_cost'), sync_dist=True)
    return metrics

  def test_step(self, batch, batch_idx, split='test'):
    del batch_idx
    _, graph_data, point_indicator = batch
    del point_indicator
    metrics = self._evaluate_sampled_graph(graph_data)
    for key, value in metrics.items():
      self.log(f'{split}/{key}', value, on_epoch=True, prog_bar=(key == 'solved_cost'), sync_dist=True)
    return metrics

  def configure_optimizers(self):
    params = (
        list(self.model.parameters()) +
        list(self.proposal_model.parameters()) +
        list(self.value_model.parameters())
    )
    rank_zero_info('Parameters: %d' % sum(p.numel() for p in params))
    rank_zero_info('Training steps: %d' % self.get_total_num_training_steps())

    optimizer = torch.optim.AdamW(
        params,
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
