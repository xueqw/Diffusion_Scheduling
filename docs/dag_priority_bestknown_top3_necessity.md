# Diffusion Necessity Analysis

## Setup

- dataset: `data\dag_priority_synth_hard_multi\test.json`
- baseline checkpoint: `models\dag_priority_hard_multi_first\0\checkpoints\epoch=7-step=320.ckpt`
- diffusion checkpoint: `models\dag_priority_diffusion_refiner_bestknown_top3_minloss_e6\0\checkpoints\epoch=4-step=200.ckpt`
- seed: `7`
- teacher mean makespan: `90.9401`

## Diffusion vs noisy-GNN

### K = 4

- noisy-GNN makespan mean: `90.1615`
- diffusion makespan mean: `90.3021`
- diffusion win rate: `0.3854`
- noisy-GNN win rate: `0.4271`
- tie rate: `0.1875`
- mean diffusion-minus-noisy makespan: `0.1406`

### K = 8

- noisy-GNN makespan mean: `89.2526`
- diffusion makespan mean: `89.2708`
- diffusion win rate: `0.4062`
- noisy-GNN win rate: `0.3854`
- tie rate: `0.2083`
- mean diffusion-minus-noisy makespan: `0.0182`

### K = 16

- noisy-GNN makespan mean: `88.3802`
- diffusion makespan mean: `88.4818`
- diffusion win rate: `0.4479`
- noisy-GNN win rate: `0.3229`
- tie rate: `0.2292`
- mean diffusion-minus-noisy makespan: `0.1016`

### K = 32

- noisy-GNN makespan mean: `87.6380`
- diffusion makespan mean: `87.7109`
- diffusion win rate: `0.3854`
- noisy-GNN win rate: `0.3854`
- tie rate: `0.2292`
- mean diffusion-minus-noisy makespan: `0.0729`

## Hybrid complementarity

### K = 4 total budget (`2+2`)

- hybrid makespan mean: `89.9375`
- hybrid win rate vs noisy-GNN: `0.2812`
- hybrid win rate vs diffusion: `0.3333`
- winner source diffusion rate: `0.3542`
- winner source noisy-GNN rate: `0.6458`

### K = 8 total budget (`4+4`)

- hybrid makespan mean: `89.1146`
- hybrid win rate vs noisy-GNN: `0.2708`
- hybrid win rate vs diffusion: `0.2708`
- winner source diffusion rate: `0.3854`
- winner source noisy-GNN rate: `0.6146`

### K = 16 total budget (`8+8`)

- hybrid makespan mean: `88.3568`
- hybrid win rate vs noisy-GNN: `0.2917`
- hybrid win rate vs diffusion: `0.2396`
- winner source diffusion rate: `0.4062`
- winner source noisy-GNN rate: `0.5938`

### K = 32 total budget (`16+16`)

- hybrid makespan mean: `87.7422`
- hybrid win rate vs noisy-GNN: `0.2500`
- hybrid win rate vs diffusion: `0.2396`
- winner source diffusion rate: `0.4479`
- winner source noisy-GNN rate: `0.5521`

## Matched denoise test

### K = 4

- diffusion makespan mean: `90.3021`
- no-denoise makespan mean: `91.2188`
- diffusion win rate: `0.4062`
- no-denoise win rate: `0.1458`
- tie rate: `0.4479`
- mean diffusion-minus-no-denoise makespan: `-0.9167`

### K = 8

- diffusion makespan mean: `89.2708`
- no-denoise makespan mean: `90.3776`
- diffusion win rate: `0.5000`
- no-denoise win rate: `0.1979`
- tie rate: `0.3021`
- mean diffusion-minus-no-denoise makespan: `-1.1068`

### K = 16

- diffusion makespan mean: `88.4818`
- no-denoise makespan mean: `89.4948`
- diffusion win rate: `0.5312`
- no-denoise win rate: `0.1979`
- tie rate: `0.2708`
- mean diffusion-minus-no-denoise makespan: `-1.0130`

### K = 32

- diffusion makespan mean: `87.7109`
- no-denoise makespan mean: `88.7474`
- diffusion win rate: `0.5729`
- no-denoise win rate: `0.1979`
- tie rate: `0.2292`
- mean diffusion-minus-no-denoise makespan: `-1.0365`
