# Diffusion Necessity Analysis

## Setup

- dataset: `data\dag_priority_synth_hard_multi\test.json`
- baseline checkpoint: `models\dag_priority_hard_multi_first\0\checkpoints\epoch=7-step=320.ckpt`
- diffusion checkpoint: `models\dag_priority_diffusion_refiner_bestknown_first_e6\0\checkpoints\epoch=2-step=120.ckpt`
- seed: `7`
- teacher mean makespan: `90.9401`

## Diffusion vs noisy-GNN

### K = 4

- noisy-GNN makespan mean: `90.1615`
- diffusion makespan mean: `90.5391`
- diffusion win rate: `0.3750`
- noisy-GNN win rate: `0.3958`
- tie rate: `0.2292`
- mean diffusion-minus-noisy makespan: `0.3776`

### K = 8

- noisy-GNN makespan mean: `89.2526`
- diffusion makespan mean: `89.5469`
- diffusion win rate: `0.3750`
- noisy-GNN win rate: `0.4375`
- tie rate: `0.1875`
- mean diffusion-minus-noisy makespan: `0.2943`

### K = 16

- noisy-GNN makespan mean: `88.3802`
- diffusion makespan mean: `88.5755`
- diffusion win rate: `0.3333`
- noisy-GNN win rate: `0.4375`
- tie rate: `0.2292`
- mean diffusion-minus-noisy makespan: `0.1953`

### K = 32

- noisy-GNN makespan mean: `87.6380`
- diffusion makespan mean: `87.8255`
- diffusion win rate: `0.3333`
- noisy-GNN win rate: `0.4375`
- tie rate: `0.2292`
- mean diffusion-minus-noisy makespan: `0.1875`

## Hybrid complementarity

### K = 4 total budget (`2+2`)

- hybrid makespan mean: `90.1380`
- hybrid win rate vs noisy-GNN: `0.2812`
- hybrid win rate vs diffusion: `0.2708`
- winner source diffusion rate: `0.3958`
- winner source noisy-GNN rate: `0.6042`

### K = 8 total budget (`4+4`)

- hybrid makespan mean: `89.2865`
- hybrid win rate vs noisy-GNN: `0.2292`
- hybrid win rate vs diffusion: `0.3021`
- winner source diffusion rate: `0.3750`
- winner source noisy-GNN rate: `0.6250`

### K = 16 total budget (`8+8`)

- hybrid makespan mean: `88.3385`
- hybrid win rate vs noisy-GNN: `0.2604`
- hybrid win rate vs diffusion: `0.3125`
- winner source diffusion rate: `0.3750`
- winner source noisy-GNN rate: `0.6250`

### K = 32 total budget (`16+16`)

- hybrid makespan mean: `87.6615`
- hybrid win rate vs noisy-GNN: `0.2292`
- hybrid win rate vs diffusion: `0.3021`
- winner source diffusion rate: `0.3333`
- winner source noisy-GNN rate: `0.6667`

## Matched denoise test

### K = 4

- diffusion makespan mean: `90.5391`
- no-denoise makespan mean: `91.2318`
- diffusion win rate: `0.3438`
- no-denoise win rate: `0.1875`
- tie rate: `0.4688`
- mean diffusion-minus-no-denoise makespan: `-0.6927`

### K = 8

- diffusion makespan mean: `89.5469`
- no-denoise makespan mean: `90.4479`
- diffusion win rate: `0.4375`
- no-denoise win rate: `0.1771`
- tie rate: `0.3854`
- mean diffusion-minus-no-denoise makespan: `-0.9010`

### K = 16

- diffusion makespan mean: `88.5755`
- no-denoise makespan mean: `89.6875`
- diffusion win rate: `0.5833`
- no-denoise win rate: `0.1250`
- tie rate: `0.2917`
- mean diffusion-minus-no-denoise makespan: `-1.1120`

### K = 32

- diffusion makespan mean: `87.8255`
- no-denoise makespan mean: `89.0182`
- diffusion win rate: `0.6354`
- no-denoise win rate: `0.1667`
- tie rate: `0.1979`
- mean diffusion-minus-no-denoise makespan: `-1.1927`
