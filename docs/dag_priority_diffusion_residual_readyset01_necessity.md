# Diffusion Necessity Analysis

## Setup

- dataset: `E:\Github Project\Diffusion Scheduling\data\dag_priority_synth_hard_multi\test.json`
- baseline checkpoint: `E:\Github Project\Diffusion Scheduling\models\dag_priority_hard_multi_first\0\checkpoints\epoch=7-step=320.ckpt`
- diffusion checkpoint: `E:\Github Project\Diffusion Scheduling\models\dag_priority_diffusion_residual_readyset01_first_e6\0\checkpoints\epoch=4-step=200.ckpt`
- seed: `7`
- teacher mean makespan: `90.9401`

## Diffusion vs noisy-GNN

### K = 4

- noisy-GNN makespan mean: `90.1615`
- diffusion makespan mean: `92.4167`
- diffusion win rate: `0.1979`
- noisy-GNN win rate: `0.6875`
- tie rate: `0.1146`
- mean diffusion-minus-noisy makespan: `2.2552`

### K = 8

- noisy-GNN makespan mean: `89.2526`
- diffusion makespan mean: `91.1276`
- diffusion win rate: `0.2188`
- noisy-GNN win rate: `0.6875`
- tie rate: `0.0938`
- mean diffusion-minus-noisy makespan: `1.8750`

### K = 16

- noisy-GNN makespan mean: `88.3802`
- diffusion makespan mean: `90.1615`
- diffusion win rate: `0.1979`
- noisy-GNN win rate: `0.6562`
- tie rate: `0.1458`
- mean diffusion-minus-noisy makespan: `1.7812`

## Hybrid complementarity

### K = 4 total budget (`2+2`)

- hybrid makespan mean: `90.2526`
- hybrid win rate vs noisy-GNN: `0.1562`
- hybrid win rate vs diffusion: `0.5625`
- winner source diffusion rate: `0.2708`
- winner source noisy-GNN rate: `0.7292`

### K = 8 total budget (`4+4`)

- hybrid makespan mean: `89.5521`
- hybrid win rate vs noisy-GNN: `0.1146`
- hybrid win rate vs diffusion: `0.5729`
- winner source diffusion rate: `0.1979`
- winner source noisy-GNN rate: `0.8021`

### K = 16 total budget (`8+8`)

- hybrid makespan mean: `88.6120`
- hybrid win rate vs noisy-GNN: `0.1458`
- hybrid win rate vs diffusion: `0.5417`
- winner source diffusion rate: `0.2188`
- winner source noisy-GNN rate: `0.7812`

## Matched denoise test

### K = 4

- diffusion makespan mean: `92.4167`
- no-denoise makespan mean: `92.2839`
- diffusion win rate: `0.1771`
- no-denoise win rate: `0.1562`
- tie rate: `0.6667`
- mean diffusion-minus-no-denoise makespan: `0.1328`

### K = 8

- diffusion makespan mean: `91.1276`
- no-denoise makespan mean: `91.2448`
- diffusion win rate: `0.2812`
- no-denoise win rate: `0.1875`
- tie rate: `0.5312`
- mean diffusion-minus-no-denoise makespan: `-0.1172`

### K = 16

- diffusion makespan mean: `90.1615`
- no-denoise makespan mean: `90.4557`
- diffusion win rate: `0.3438`
- no-denoise win rate: `0.1562`
- tie rate: `0.5000`
- mean diffusion-minus-no-denoise makespan: `-0.2943`
