# Diffusion Necessity Analysis

## Setup

- dataset: `data\dag_priority_synth_hard_multi\test.json`
- baseline checkpoint: `models\dag_priority_hard_multi_first\0\checkpoints\epoch=7-step=320.ckpt`
- diffusion checkpoint: `models\dag_priority_diffusion_refiner_bestknown_random_e6\0\checkpoints\epoch=4-step=200.ckpt`
- seed: `7`
- teacher mean makespan: `90.9401`

## Diffusion vs noisy-GNN

### K = 4

- noisy-GNN makespan mean: `90.1615`
- diffusion makespan mean: `90.3021`
- diffusion win rate: `0.3750`
- noisy-GNN win rate: `0.3958`
- tie rate: `0.2292`
- mean diffusion-minus-noisy makespan: `0.1406`

### K = 8

- noisy-GNN makespan mean: `89.2526`
- diffusion makespan mean: `89.2656`
- diffusion win rate: `0.3854`
- noisy-GNN win rate: `0.3854`
- tie rate: `0.2292`
- mean diffusion-minus-noisy makespan: `0.0130`

### K = 16

- noisy-GNN makespan mean: `88.3802`
- diffusion makespan mean: `88.1120`
- diffusion win rate: `0.4375`
- noisy-GNN win rate: `0.3333`
- tie rate: `0.2292`
- mean diffusion-minus-noisy makespan: `-0.2682`

### K = 32

- noisy-GNN makespan mean: `87.6380`
- diffusion makespan mean: `87.5833`
- diffusion win rate: `0.3438`
- noisy-GNN win rate: `0.3958`
- tie rate: `0.2604`
- mean diffusion-minus-noisy makespan: `-0.0547`

## Hybrid complementarity

### K = 4 total budget (`2+2`)

- hybrid makespan mean: `90.1276`
- hybrid win rate vs noisy-GNN: `0.2500`
- hybrid win rate vs diffusion: `0.3021`
- winner source diffusion rate: `0.3438`
- winner source noisy-GNN rate: `0.6562`

### K = 8 total budget (`4+4`)

- hybrid makespan mean: `89.0833`
- hybrid win rate vs noisy-GNN: `0.2500`
- hybrid win rate vs diffusion: `0.2500`
- winner source diffusion rate: `0.3750`
- winner source noisy-GNN rate: `0.6250`

### K = 16 total budget (`8+8`)

- hybrid makespan mean: `88.4010`
- hybrid win rate vs noisy-GNN: `0.2604`
- hybrid win rate vs diffusion: `0.2188`
- winner source diffusion rate: `0.3854`
- winner source noisy-GNN rate: `0.6146`

### K = 32 total budget (`16+16`)

- hybrid makespan mean: `87.6562`
- hybrid win rate vs noisy-GNN: `0.2604`
- hybrid win rate vs diffusion: `0.2396`
- winner source diffusion rate: `0.4375`
- winner source noisy-GNN rate: `0.5625`

## Matched denoise test

### K = 4

- diffusion makespan mean: `90.3021`
- no-denoise makespan mean: `91.4635`
- diffusion win rate: `0.4375`
- no-denoise win rate: `0.1354`
- tie rate: `0.4271`
- mean diffusion-minus-no-denoise makespan: `-1.1615`

### K = 8

- diffusion makespan mean: `89.2656`
- no-denoise makespan mean: `90.3646`
- diffusion win rate: `0.5208`
- no-denoise win rate: `0.1562`
- tie rate: `0.3229`
- mean diffusion-minus-no-denoise makespan: `-1.0990`

### K = 16

- diffusion makespan mean: `88.1120`
- no-denoise makespan mean: `89.5599`
- diffusion win rate: `0.6042`
- no-denoise win rate: `0.1667`
- tie rate: `0.2292`
- mean diffusion-minus-no-denoise makespan: `-1.4479`

### K = 32

- diffusion makespan mean: `87.5833`
- no-denoise makespan mean: `88.8620`
- diffusion win rate: `0.6562`
- no-denoise win rate: `0.1354`
- tie rate: `0.2083`
- mean diffusion-minus-no-denoise makespan: `-1.2786`
