# External DAG Folder Run: `ccr=0.2 / n=20 / q=8`

## Dataset Conversion

- Source folder: `D:\d\xue_information\学习\大学\Computer Science\科研\异构调度算法\研究成果\Paper For Comparation Among Four ql\Experiment DAG\ccr=0.2\n=20q=8`
- Parsed 25 instances, each with:
  - `*_dag_q=8.txt`: interpreted as `src dst comm_cost`
  - `*_computation_costs_q=8.txt`: interpreted as task-machine runtime matrix
  - `*_task_amount_q=8.txt`: preserved as metadata only
  - `*_vm_speed_price_q=8.txt`: preserved as metadata only
- Nodes are converted to zero-based indexing.
- `edge_features = comm_costs[:, None]`.
- `node_features` use fixed-dim runtime summaries so the existing checkpoint can handle `q=8` inputs.
- `teacher_order` / `teacher_makespan` are set to HEFT on the converted instance.

## Checkpoint

- Diffusion checkpoint: `models/dag_priority_diffusion_refiner_bestknown_random_e6/0/checkpoints/epoch=4-step=200.ckpt`

## Core Numbers

- HEFT mean makespan: `224.1829`
- Proposal-only mean makespan: `234.4280`
- Proposal gap vs HEFT: `+10.2451`

## Same-Proposal Sweep

- K=8:
  - best Gaussian std: `0.1500`
  - Gaussian: `223.6547 +/- 0.6829`
  - diffusion: `223.3478 +/- 0.6764`
  - no-denoise: `223.2050 +/- 0.6861`
- K=16:
  - best Gaussian std: `0.1000`
  - Gaussian: `221.9295 +/- 0.8100`
  - diffusion: `221.4093 +/- 0.5804`
  - no-denoise: `221.4233 +/- 0.2130`
- K=32:
  - best Gaussian std: `0.2000`
  - Gaussian: `219.6694 +/- 0.2396`
  - diffusion: `219.7554 +/- 0.3612`
  - no-denoise: `219.9824 +/- 0.3874`

## Takeaway

- On this external `q=8` folder, the current checkpoint clearly improves over proposal-only and over HEFT once best-of-K reranking is allowed.
- Diffusion is slightly better than tuned Gaussian at `K=8` and `K=16`, but slightly worse at `K=32`.
- Diffusion is not consistently better than no-denoise on this folder: it loses slightly at `K=8`, is roughly tied at `K=16`, and wins at `K=32`.
