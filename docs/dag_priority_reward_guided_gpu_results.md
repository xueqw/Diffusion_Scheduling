# Reward-Guided GPU Fine-Tune Results

## Run

- Base checkpoint: `models/dag_priority_diffusion_reward_guided_bestknown_random_ft4/0/checkpoints/last.ckpt`
- Fine-tune run: `models/dag_rg_ft7_gpu_escalated/gpu0`
- Dataset: `data/dag_priority_synth_hard_best_known`
- Resume schedule: continue from epoch `3` to `6` (`num_epochs = 7`)
- Device: single GPU (`RTX 4060 Laptop GPU`)
- Core settings:
  - `batch_size = 8`
  - `num_workers = 0`
  - `diffusion_steps = 50`
  - `inference_diffusion_steps = 20`
  - `dag_best_of_k_samples = 8`
  - `dag_train_teacher_mode = random`
  - `dag_refine_with_proposal = true`
  - `dag_refine_start_step = 25`
  - `dag_refine_noise_scale = 1.0`
  - `dag_reward_loss_weight = 0.5`
  - `dag_reward_probe_noise = 0.05`
  - `dag_reward_guidance_scale = 0.1`

## Saved checkpoints

- `models/dag_rg_ft7_gpu_escalated/gpu0/checkpoints/epoch=4-step=200.ckpt`
- `models/dag_rg_ft7_gpu_escalated/gpu0/checkpoints/epoch=5-step=240.ckpt`
- `models/dag_rg_ft7_gpu_escalated/gpu0/checkpoints/epoch=6-step=280.ckpt`
- `models/dag_rg_ft7_gpu_escalated/gpu0/checkpoints/last.ckpt`
- `models/dag_rg_ft7_gpu_escalated/gpu0/checkpoints/manual_final.ckpt`

## Best validation point

- Best validation row came from `epoch=6-step=280`
- Validation `solved_cost`: `94.1016`
- Validation `makespan_gap`: `+2.3750`
- Validation `diffusion_best_of_k_improvement`: `3.3984`

## Test results

- Test checkpoint: `models/dag_rg_ft7_gpu_escalated/gpu0/checkpoints/epoch=6-step=280.ckpt`
- Test `solved_cost`: `88.9453`
- Test `teacher_makespan`: `86.9141`
- Test `makespan_gap`: `+2.0313`
- Test `heft_makespan`: `90.9401`
- Test `heft_gap`: `+4.0260`
- Test `diffusion_base_makespan`: `92.2865`
- Test `diffusion_best_of_k_improvement`: `3.3411`
- Test `proposal_wins`: `0.2604`
- Test `refined_wins`: `0.7396`

## Comparison

- Previous reward-guided run (`ft4`) at `K=8`: `88.9714`
- This GPU continuation at `K=8`: `88.9453`
- Absolute improvement vs previous reward-guided run: `0.0260`
- Previous multi-heuristic diffusion baseline at `K=8`: `89.2656`
- Absolute improvement vs previous non-reward baseline: `0.3203`
