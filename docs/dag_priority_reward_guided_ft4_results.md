# Reward-Guided Fine-Tune Results

## Setup

- Base checkpoint: `models/dag_priority_diffusion_refiner_bestknown_random_e6/0/checkpoints/epoch=4-step=200.ckpt`
- Fine-tune run: `models/dag_priority_diffusion_reward_guided_bestknown_random_ft4`
- Dataset: `data/dag_priority_synth_hard_best_known`
- Train mode: `random`
- Epochs: `4`
- Reward settings:
  - `dag_reward_loss_weight = 0.5`
  - `dag_reward_probe_noise = 0.05`
  - `dag_reward_guidance_scale = 0.1`
- Inference:
  - `K = 8`
  - `refine_start_step = 25`
  - `inference_diffusion_steps = 20`

## Best validation checkpoint

- Checkpoint: `models/dag_priority_diffusion_reward_guided_bestknown_random_ft4/0/checkpoints/epoch=3-step=160.ckpt`
- Validation `solved_cost`: `95.4427`
- Validation `makespan_gap`: `+2.4714`
- Validation `diffusion_best_of_k_improvement`: `3.2995`

## Test results

- Test `solved_cost`: `88.9714`
- Test `teacher_makespan`: `86.9141`
- Test `makespan_gap`: `+2.0573`
- Test `heft_makespan`: `90.9401`
- Test `heft_gap`: `+4.0260`
- Test `diffusion_base_makespan`: `92.2630`
- Test `diffusion_best_of_k_improvement`: `3.2917`
- Test `proposal_wins`: `0.2604`
- Test `refined_wins`: `0.7396`

## Comparison to previous multi-heuristic teacher baseline

- Previous `multi-heuristic teacher` diffusion baseline at `K=8`: `89.2656`
- Reward-guided fine-tune at `K=8`: `88.9714`
- Absolute improvement vs previous baseline: `0.2943`

## Interpretation

- Reward-guided fine-tuning improved the same-`K=8` test makespan versus the previous best `multi-heuristic teacher` diffusion checkpoint.
- The reward-guided model still trails the test teacher mean, but it increases the proposal-to-best improvement while preserving the proposal-init refiner behavior.
