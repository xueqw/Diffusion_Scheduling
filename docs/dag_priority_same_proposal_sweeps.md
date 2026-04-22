# Same-Proposal Sweep Experiments

## Setup

- tuning dataset: `E:\Github Project\Diffusion Scheduling\data\dag_priority_synth_hard_multi\val.json`
- evaluation dataset: `E:\Github Project\Diffusion Scheduling\data\dag_priority_synth_hard_multi\test.json`
- diffusion checkpoint: `E:\Github Project\Diffusion Scheduling\models\dag_priority_diffusion_refiner_bestknown_random_e6\0\checkpoints\epoch=4-step=200.ckpt`
- tuning seeds: `7`
- evaluation seeds: `1, 7, 19, 31, 42`
- std sweep: `0.03, 0.05, 0.10, 0.15, 0.20, 0.30`
- K values: `8, 16, 32`

## Experiment A: Gaussian Std Sweep

- K=8: best tuned Gaussian std = `0.0500` (tuning makespan `95.5938`)
- K=16: best tuned Gaussian std = `0.1000` (tuning makespan `94.7448`)
- K=32: best tuned Gaussian std = `0.1000` (tuning makespan `94.1042`)

## Experiment B: Multi-Seed Evaluation

### K = 8

- best Gaussian std: `0.0500`
- Gaussian: `89.4807 +/- 0.0609`
- diffusion: `89.3135 +/- 0.0877`
- no-denoise: `90.4193 +/- 0.2041`
- diffusion-minus-Gaussian: `-0.1672 +/- 0.0713`
- diffusion-minus-no-denoise: `-1.1057 +/- 0.2658`
- negative seed fraction vs Gaussian: `1.0000`
- negative seed fraction vs no-denoise: `1.0000`

### K = 16

- best Gaussian std: `0.1000`
- Gaussian: `88.3578 +/- 0.1954`
- diffusion: `88.3276 +/- 0.1396`
- no-denoise: `89.4734 +/- 0.1928`
- diffusion-minus-Gaussian: `-0.0302 +/- 0.2409`
- diffusion-minus-no-denoise: `-1.1458 +/- 0.2564`
- negative seed fraction vs Gaussian: `0.4000`
- negative seed fraction vs no-denoise: `1.0000`

### K = 32

- best Gaussian std: `0.1000`
- Gaussian: `87.7062 +/- 0.1521`
- diffusion: `87.6797 +/- 0.0999`
- no-denoise: `88.5911 +/- 0.1957`
- diffusion-minus-Gaussian: `-0.0266 +/- 0.1638`
- diffusion-minus-no-denoise: `-0.9115 +/- 0.2834`
- negative seed fraction vs Gaussian: `0.8000`
- negative seed fraction vs no-denoise: `1.0000`
