# Diffusion Value-Loss Ablation

## Definition

This ablation keeps the original reward-guided recipe except for one change:

- remove the diffusion-side `value_loss` on `x0_pred`

It still keeps:

- diffusion `denoise_loss`
- diffusion `rank_loss`
- diffusion `precedence_loss`
- proposal branch supervision
- reward regression loss

## Run

- Base checkpoint: `models/dag_priority_diffusion_reward_guided_bestknown_random_ft4/0/checkpoints/last.ckpt`
- New run: `models/dag_rg_ft7_dropvalue_gpu_escalated/gpu0`
- Resume schedule: continue from epoch `3` to `6` (`num_epochs = 7`)
- Dataset: `data/dag_priority_synth_hard_best_known`
- Key flag: `--dag_disable_diffusion_value_loss`

## Result

- Best saved test checkpoint: `epoch=5-step=240.ckpt`
- Test `solved_cost`: `89.1146`
- Test `teacher_makespan`: `86.9141`
- Test `makespan_gap`: `+2.2005`
- Test `diffusion_base_makespan`: `92.7500`
- Test `diffusion_best_of_k_improvement`: `3.6354`
- Test `proposal_wins`: `0.2396`
- Test `refined_wins`: `0.7604`

## Comparison

- Current reward-guided mainline (`models/dag_rg_ft7_gpu_escalated/gpu0`): `88.9453`
- Diffusion value-loss ablation: `89.1146`
- Absolute difference: `+0.1693` worse

- Denoise + proposal + reward ablation: `89.1172`
- Value-only ablation is slightly better than dropping all diffusion aux losses, but still clearly worse than the mainline.

## Interpretation

- The diffusion-side `value_loss` is helping.
- Removing only `value_loss` hurts by almost the same amount as removing all diffusion-side auxiliary losses.
- In this setting, the main benefit of the diffusion auxiliary package may be dominated by the direct `x0` value alignment term.
