# Same-Proposal Sweep Experiments

## Setup

- tuning dataset: `E:\Github Project\Diffusion Scheduling\data\dag_priority_synth_ood_harder_fixeddim\val.json`
- evaluation dataset: `E:\Github Project\Diffusion Scheduling\data\dag_priority_synth_ood_harder_fixeddim\test.json`
- diffusion checkpoint: `E:\Github Project\Diffusion Scheduling\models\dag_priority_diffusion_refiner_bestknown_random_e6\0\checkpoints\epoch=4-step=200.ckpt`
- tuning seeds: `7`
- evaluation seeds: `7`
- std sweep: `0.03, 0.05, 0.10, 0.15, 0.20, 0.30`
- K values: `8, 16, 32`

## Experiment A: Gaussian Std Sweep

- K=8: best tuned Gaussian std = `0.1000` (tuning makespan `176.7734`)
- K=16: best tuned Gaussian std = `0.1000` (tuning makespan `174.8047`)
- K=32: best tuned Gaussian std = `0.1000` (tuning makespan `173.4727`)

## Experiment B: Multi-Seed Evaluation

### K = 8

- best Gaussian std: `0.1000`
- Gaussian: `172.6094 +/- 0.0000`
- diffusion: `172.8594 +/- 0.0000`
- no-denoise: `174.5312 +/- 0.0000`
- diffusion-minus-Gaussian: `+0.2500 +/- 0.0000`
- diffusion-minus-no-denoise: `-1.6719 +/- 0.0000`
- negative seed fraction vs Gaussian: `0.0000`
- negative seed fraction vs no-denoise: `1.0000`

### K = 16

- best Gaussian std: `0.1000`
- Gaussian: `170.7227 +/- 0.0000`
- diffusion: `170.8398 +/- 0.0000`
- no-denoise: `172.1211 +/- 0.0000`
- diffusion-minus-Gaussian: `+0.1172 +/- 0.0000`
- diffusion-minus-no-denoise: `-1.2812 +/- 0.0000`
- negative seed fraction vs Gaussian: `0.0000`
- negative seed fraction vs no-denoise: `1.0000`

### K = 32

- best Gaussian std: `0.1000`
- Gaussian: `169.0117 +/- 0.0000`
- diffusion: `169.4102 +/- 0.0000`
- no-denoise: `170.2695 +/- 0.0000`
- diffusion-minus-Gaussian: `+0.3984 +/- 0.0000`
- diffusion-minus-no-denoise: `-0.8594 +/- 0.0000`
- negative seed fraction vs Gaussian: `0.0000`
- negative seed fraction vs no-denoise: `1.0000`
