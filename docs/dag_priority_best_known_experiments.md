# Best-Known Teacher Experiments

## Dataset build

- Source dataset: `data/dag_priority_synth_hard_multi`
- New dataset: `data/dag_priority_synth_hard_best_known`
- Builder definition:
  - `teacher_order` = per-graph best of `{HEFT, noisy-GNN K=32, hybrid K=32}`
  - `teacher_orders` = unique method winners sorted by makespan
  - `canonical_teacher_*` fields preserve the original HEFT-style teacher

### Build summary

- Train winner counts: `hybrid_k32=186`, `noisy_gnn_k32=77`, `heft=57`
- Val winner counts: `hybrid_k32=63`, `noisy_gnn_k32=20`, `heft=13`
- Test winner counts: `hybrid_k32=61`, `noisy_gnn_k32=18`, `heft=17`
- Mean improvement vs canonical teacher:
  - train: `4.0164`
  - val: `5.0026`
  - test: `4.0260`

## Experiment 1

- Setup: keep proposal-init refiner unchanged, finetune on `best-known single teacher`
- Checkpoint: `models/dag_priority_diffusion_refiner_bestknown_first_e6/0/checkpoints/epoch=2-step=120.ckpt`

### Best-of-8 sanity

- Test makespan on best-known dataset: `89.2057`
- Test HEFT makespan on the original hard benchmark: `90.9401`

### Same-K vs noisy-GNN on original hard benchmark

- `K=4`: noisy-GNN `90.1615`, diffusion `90.5391`
- `K=8`: noisy-GNN `89.2526`, diffusion `89.5469`
- `K=16`: noisy-GNN `88.3802`, diffusion `88.5755`
- `K=32`: noisy-GNN `87.6380`, diffusion `87.8255`

### Matched denoise

- `K=4`: diffusion beats no-denoise by `0.6927`
- `K=8`: diffusion beats no-denoise by `0.9010`
- `K=16`: diffusion beats no-denoise by `1.1120`
- `K=32`: diffusion beats no-denoise by `1.1927`

## Experiment 2

- Setup: same dataset, but train with `teacher_orders` and `dag_train_teacher_mode=min_loss`
- Checkpoint: `models/dag_priority_diffusion_refiner_bestknown_top3_minloss_e6/0/checkpoints/epoch=4-step=200.ckpt`

### Best-of-8 sanity

- Test makespan on best-known dataset: `89.2083`
- Test HEFT makespan on the original hard benchmark: `90.9401`

### Same-K vs noisy-GNN on original hard benchmark

- `K=4`: noisy-GNN `90.1615`, diffusion `90.3021`
- `K=8`: noisy-GNN `89.2526`, diffusion `89.2708`
- `K=16`: noisy-GNN `88.3802`, diffusion `88.4818`
- `K=32`: noisy-GNN `87.6380`, diffusion `87.7109`

### Matched denoise

- `K=4`: diffusion beats no-denoise by `0.9167`
- `K=8`: diffusion beats no-denoise by `1.1068`
- `K=16`: diffusion beats no-denoise by `1.0130`
- `K=32`: diffusion beats no-denoise by `1.0365`

## Takeaway

- `best-known teacher` clearly improves the supervision signal: most graphs are no longer best explained by pure HEFT.
- `top-3 + min_loss` is better than `single best-known teacher` for same-K fairness, especially at `K=8/16/32`.
- Even after the teacher upgrade, diffusion still has not cleanly exceeded noisy-GNN in mean makespan, but the gap is now very small:
  - `K=8`: `+0.0182`
  - `K=16`: `+0.1016`
  - `K=32`: `+0.0729`
- Denoising is still real and useful in both experiments; the remaining gap is mainly proposal quality / search-space quality, not “diffusion has no effect”.
