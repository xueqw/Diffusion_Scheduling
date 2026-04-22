# Diffusion Necessity Analysis

## Setup

- dataset: `E:\Github Project\Diffusion Scheduling\data\dag_priority_synth_hard_multi\test.json`
- baseline checkpoint: `E:\Github Project\Diffusion Scheduling\models\dag_priority_hard_multi_first\0\checkpoints\epoch=7-step=320.ckpt`
- diffusion checkpoint: `E:\Github Project\Diffusion Scheduling\models\dag_priority_diffusion_residual_readyset_first_e6\0\checkpoints\epoch=5-step=240.ckpt`
- seed: `7`
- teacher mean makespan: `90.9401`

## Diffusion vs noisy-GNN

### K = 4

- noisy-GNN makespan mean: `90.1615`
- diffusion makespan mean: `91.3724`
- diffusion win rate: `0.3021`
- noisy-GNN win rate: `0.5521`
- tie rate: `0.1458`
- mean diffusion-minus-noisy makespan: `1.2109`

### K = 8

- noisy-GNN makespan mean: `89.2526`
- diffusion makespan mean: `90.0547`
- diffusion win rate: `0.3229`
- noisy-GNN win rate: `0.5104`
- tie rate: `0.1667`
- mean diffusion-minus-noisy makespan: `0.8021`

### K = 16

- noisy-GNN makespan mean: `88.3802`
- diffusion makespan mean: `89.2370`
- diffusion win rate: `0.2917`
- noisy-GNN win rate: `0.5104`
- tie rate: `0.1979`
- mean diffusion-minus-noisy makespan: `0.8568`

## Hybrid complementarity

### K = 4 total budget (`2+2`)

- hybrid makespan mean: `90.1823`
- hybrid win rate vs noisy-GNN: `0.1979`
- hybrid win rate vs diffusion: `0.4375`
- winner source diffusion rate: `0.2708`
- winner source noisy-GNN rate: `0.7292`

### K = 8 total budget (`4+4`)

- hybrid makespan mean: `89.3880`
- hybrid win rate vs noisy-GNN: `0.2396`
- hybrid win rate vs diffusion: `0.4271`
- winner source diffusion rate: `0.3021`
- winner source noisy-GNN rate: `0.6979`

### K = 16 total budget (`8+8`)

- hybrid makespan mean: `88.6641`
- hybrid win rate vs noisy-GNN: `0.2188`
- hybrid win rate vs diffusion: `0.3646`
- winner source diffusion rate: `0.3229`
- winner source noisy-GNN rate: `0.6771`

## Matched denoise test

### K = 4

- diffusion makespan mean: `91.3724`
- no-denoise makespan mean: `91.2318`
- diffusion win rate: `0.2396`
- no-denoise win rate: `0.2396`
- tie rate: `0.5208`
- mean diffusion-minus-no-denoise makespan: `0.1406`

### K = 8

- diffusion makespan mean: `90.0547`
- no-denoise makespan mean: `90.2292`
- diffusion win rate: `0.3854`
- no-denoise win rate: `0.2396`
- tie rate: `0.3750`
- mean diffusion-minus-no-denoise makespan: `-0.1745`

### K = 16

- diffusion makespan mean: `89.2370`
- no-denoise makespan mean: `89.3802`
- diffusion win rate: `0.3958`
- no-denoise win rate: `0.3646`
- tie rate: `0.2396`
- mean diffusion-minus-no-denoise makespan: `-0.1432`
