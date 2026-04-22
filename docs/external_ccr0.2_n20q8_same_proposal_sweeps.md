# Same-Proposal Sweep Experiments

## Setup

- tuning dataset: `E:\Github Project\Diffusion Scheduling\data\external_ccr0.2_n20q8\test.json`
- evaluation dataset: `E:\Github Project\Diffusion Scheduling\data\external_ccr0.2_n20q8\test.json`
- diffusion checkpoint: `E:\Github Project\Diffusion Scheduling\models\dag_priority_diffusion_refiner_bestknown_random_e6\0\checkpoints\epoch=4-step=200.ckpt`
- tuning seeds: `7`
- evaluation seeds: `1, 7, 19, 31, 42`
- std sweep: `0.03, 0.05, 0.10, 0.15, 0.20, 0.30`
- K values: `8, 16, 32`

## Experiment A: Gaussian Std Sweep

- K=8: best tuned Gaussian std = `0.1500` (tuning makespan `223.3138`)
- K=16: best tuned Gaussian std = `0.1000` (tuning makespan `221.1333`)
- K=32: best tuned Gaussian std = `0.2000` (tuning makespan `219.6098`)

## Experiment B: Multi-Seed Evaluation

### K = 8

- best Gaussian std: `0.1500`
- Gaussian: `223.6547 +/- 0.6829`
- diffusion: `223.3478 +/- 0.6764`
- no-denoise: `223.2050 +/- 0.6861`
- diffusion-minus-Gaussian: `-0.3069 +/- 0.8471`
- diffusion-minus-no-denoise: `+0.1428 +/- 0.2236`
- negative seed fraction vs Gaussian: `0.6000`
- negative seed fraction vs no-denoise: `0.4000`

### K = 16

- best Gaussian std: `0.1000`
- Gaussian: `221.9295 +/- 0.8100`
- diffusion: `221.4093 +/- 0.5804`
- no-denoise: `221.4233 +/- 0.2130`
- diffusion-minus-Gaussian: `-0.5202 +/- 0.8343`
- diffusion-minus-no-denoise: `-0.0139 +/- 0.5864`
- negative seed fraction vs Gaussian: `0.8000`
- negative seed fraction vs no-denoise: `0.4000`

### K = 32

- best Gaussian std: `0.2000`
- Gaussian: `219.6694 +/- 0.2396`
- diffusion: `219.7554 +/- 0.3612`
- no-denoise: `219.9824 +/- 0.3874`
- diffusion-minus-Gaussian: `+0.0859 +/- 0.5191`
- diffusion-minus-no-denoise: `-0.2271 +/- 0.3240`
- negative seed fraction vs Gaussian: `0.4000`
- negative seed fraction vs no-denoise: `0.8000`
