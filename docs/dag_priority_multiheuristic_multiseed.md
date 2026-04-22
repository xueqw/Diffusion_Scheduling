# Multi-Seed Stability Analysis

## Setup

- dataset: `data\dag_priority_synth_hard_multi\test.json`
- baseline checkpoint: `models\dag_priority_hard_multi_first\0\checkpoints\epoch=7-step=320.ckpt`
- diffusion checkpoint: `models\dag_priority_diffusion_refiner_bestknown_random_e6\0\checkpoints\epoch=4-step=200.ckpt`
- seeds: `1, 7, 19, 31, 42`
- K values: `8, 16, 32`

## Diffusion vs noisy-GNN

### K = 8

- diffusion-minus-noisy: `0.1453 ± 0.1235`
- diffusion makespan mean across seeds: `89.3135 ± 0.0877`
- noisy-GNN makespan mean across seeds: `89.1682 ± 0.0510`
- diffusion win rate across seeds: `0.3646 ± 0.0401`
- negative-seed fraction: `0.0000`
- per-seed diffusion-minus-noisy: `{'1': 0.109375, '7': 0.013020833333333334, '19': 0.2578125, '31': 0.026041666666666668, '42': 0.3203125}`

### K = 16

- diffusion-minus-noisy: `0.0755 ± 0.1902`
- diffusion makespan mean across seeds: `88.3276 ± 0.1396`
- noisy-GNN makespan mean across seeds: `88.2521 ± 0.0702`
- diffusion win rate across seeds: `0.4021 ± 0.0306`
- negative-seed fraction: `0.2000`
- per-seed diffusion-minus-noisy: `{'1': 0.020833333333333332, '7': -0.2682291666666667, '19': 0.21875, '31': 0.2604166666666667, '42': 0.14583333333333334}`

### K = 32

- diffusion-minus-noisy: `0.1161 ± 0.1685`
- diffusion makespan mean across seeds: `87.6797 ± 0.0999`
- noisy-GNN makespan mean across seeds: `87.5635 ± 0.0757`
- diffusion win rate across seeds: `0.3604 ± 0.0376`
- negative-seed fraction: `0.4000`
- per-seed diffusion-minus-noisy: `{'1': -0.11979166666666667, '7': -0.0546875, '19': 0.21614583333333334, '31': 0.2760416666666667, '42': 0.2630208333333333}`

## Matched Denoise

### K = 8

- diffusion-minus-no-denoise: `-1.1057 ± 0.2658`
- negative-seed fraction: `1.0000`
- per-seed diffusion-minus-no-denoise: `{'1': -1.2708333333333333, '7': -1.0989583333333333, '19': -1.1510416666666667, '31': -1.3932291666666667, '42': -0.6145833333333334}`

### K = 16

- diffusion-minus-no-denoise: `-1.1458 ± 0.2564`
- negative-seed fraction: `1.0000`
- per-seed diffusion-minus-no-denoise: `{'1': -1.3697916666666667, '7': -1.4479166666666667, '19': -1.1979166666666667, '31': -0.9505208333333334, '42': -0.7630208333333334}`

### K = 32

- diffusion-minus-no-denoise: `-0.9115 ± 0.2834`
- negative-seed fraction: `1.0000`
- per-seed diffusion-minus-no-denoise: `{'1': -1.2057291666666667, '7': -1.2786458333333333, '19': -0.8125, '31': -0.7083333333333334, '42': -0.5520833333333334}`
