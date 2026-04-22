# Diffusion Necessity Analysis

## Setup

- dataset: `E:\Github Project\Diffusion Scheduling\data\dag_priority_synth_hard_multi\test.json`
- baseline checkpoint: `E:\Github Project\Diffusion Scheduling\models\dag_priority_hard_multi_first\0\checkpoints\epoch=7-step=320.ckpt`
- diffusion checkpoint: `E:\Github Project\Diffusion Scheduling\models\dag_priority_diffusion_refiner_hard_first_e6\0\checkpoints\epoch=4-step=200.ckpt`
- seed: `7`
- teacher mean makespan: `90.9401`

## Diffusion vs noisy-GNN

### K = 4

- noisy-GNN makespan mean: `90.1615`
- diffusion makespan mean: `90.2240`
- diffusion win rate: `0.3958`
- noisy-GNN win rate: `0.3854`
- tie rate: `0.2188`
- mean diffusion-minus-noisy makespan: `0.0625`

### K = 8

- noisy-GNN makespan mean: `89.2526`
- diffusion makespan mean: `89.3438`
- diffusion win rate: `0.4375`
- noisy-GNN win rate: `0.3854`
- tie rate: `0.1771`
- mean diffusion-minus-noisy makespan: `0.0911`

### K = 16

- noisy-GNN makespan mean: `88.3802`
- diffusion makespan mean: `88.4323`
- diffusion win rate: `0.3958`
- noisy-GNN win rate: `0.3646`
- tie rate: `0.2396`
- mean diffusion-minus-noisy makespan: `0.0521`

### K = 32

- noisy-GNN makespan mean: `87.6380`
- diffusion makespan mean: `87.6380`
- diffusion win rate: `0.3229`
- noisy-GNN win rate: `0.4062`
- tie rate: `0.2708`
- mean diffusion-minus-noisy makespan: `0.0000`

## Hybrid complementarity

### K = 4 total budget (`2+2`)

- hybrid makespan mean: `89.9245`
- hybrid win rate vs noisy-GNN: `0.3021`
- hybrid win rate vs diffusion: `0.2917`
- winner source diffusion rate: `0.3646`
- winner source noisy-GNN rate: `0.6354`

### K = 8 total budget (`4+4`)

- hybrid makespan mean: `89.1120`
- hybrid win rate vs noisy-GNN: `0.3021`
- hybrid win rate vs diffusion: `0.2708`
- winner source diffusion rate: `0.3958`
- winner source noisy-GNN rate: `0.6042`

### K = 16 total budget (`8+8`)

- hybrid makespan mean: `88.3073`
- hybrid win rate vs noisy-GNN: `0.2917`
- hybrid win rate vs diffusion: `0.2396`
- winner source diffusion rate: `0.4375`
- winner source noisy-GNN rate: `0.5625`

### K = 32 total budget (`16+16`)

- hybrid makespan mean: `87.6432`
- hybrid win rate vs noisy-GNN: `0.2396`
- hybrid win rate vs diffusion: `0.2708`
- winner source diffusion rate: `0.3958`
- winner source noisy-GNN rate: `0.6042`

## Matched denoise test

### K = 4

- diffusion makespan mean: `90.2240`
- no-denoise makespan mean: `91.1901`
- diffusion win rate: `0.4062`
- no-denoise win rate: `0.1562`
- tie rate: `0.4375`
- mean diffusion-minus-no-denoise makespan: `-0.9661`

### K = 8

- diffusion makespan mean: `89.3438`
- no-denoise makespan mean: `90.5573`
- diffusion win rate: `0.5104`
- no-denoise win rate: `0.1562`
- tie rate: `0.3333`
- mean diffusion-minus-no-denoise makespan: `-1.2135`

### K = 16

- diffusion makespan mean: `88.4323`
- no-denoise makespan mean: `89.9115`
- diffusion win rate: `0.6042`
- no-denoise win rate: `0.1354`
- tie rate: `0.2604`
- mean diffusion-minus-no-denoise makespan: `-1.4792`

### K = 32

- diffusion makespan mean: `87.6380`
- no-denoise makespan mean: `89.1016`
- diffusion win rate: `0.6667`
- no-denoise win rate: `0.1562`
- tie rate: `0.1771`
- mean diffusion-minus-no-denoise makespan: `-1.4635`

## Interpretation

- `diffusion` still does not show a clean mean-performance advantage over `noisy-GNN`; at `K=32` they tie on mean makespan.
- The pairwise win rates are mixed rather than one-sided, which means we still do not have evidence that diffusion is strictly necessary as a full replacement for noisy-GNN.
- The fair-budget `hybrid` runs (`K/2 + K/2`) are mildly better than either single-source pool at `K=4/8/16`, which suggests the two candidate generators are not fully redundant.
- That hybrid advantage disappears by `K=32`, so the current complementarity signal is real but still limited to the lower-budget regime.
- The strongest positive result remains the matched denoise test: with the same proposal neighborhood and the same random seed, denoising beats no-denoise by a large margin.
- So the current evidence supports:
  - diffusion is doing real local repair
  - diffusion may add useful diversity under tighter sampling budgets
  - diffusion is not yet proven necessary relative to noisy-GNN at larger `K`
