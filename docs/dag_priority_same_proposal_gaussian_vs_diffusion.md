# Same-Proposal Gaussian vs Diffusion

## Setup

- dataset: `E:\Github Project\Diffusion Scheduling\data\dag_priority_synth_hard_multi\test.json`
- diffusion checkpoint: `E:\Github Project\Diffusion Scheduling\models\dag_priority_diffusion_refiner_bestknown_random_e6\0\checkpoints\epoch=4-step=200.ckpt`
- seed: `7`
- Gaussian noise std: `0.1000`
- teacher mean makespan: `90.9401`

## Proposal Only

- proposal makespan mean: `92.9844`
- proposal gap mean: `2.0443`

## Same-K Results

### K = 8

- Gaussian best-of-8: `89.4219`
- no-denoise best-of-8: `90.3646`
- diffusion best-of-8: `89.2656`
- diffusion-minus-Gaussian: `-0.1562`
- diffusion-minus-no-denoise: `-1.0990`
- Gaussian-minus-proposal: `-3.5625`
- no-denoise-minus-proposal: `-2.6198`
- diffusion-minus-proposal: `-3.7188`
- diffusion win rate vs Gaussian: `0.3854`
- diffusion win rate vs no-denoise: `0.5208`

### K = 16

- Gaussian best-of-16: `88.5026`
- no-denoise best-of-16: `89.5599`
- diffusion best-of-16: `88.1120`
- diffusion-minus-Gaussian: `-0.3906`
- diffusion-minus-no-denoise: `-1.4479`
- Gaussian-minus-proposal: `-4.4818`
- no-denoise-minus-proposal: `-3.4245`
- diffusion-minus-proposal: `-4.8724`
- diffusion win rate vs Gaussian: `0.4167`
- diffusion win rate vs no-denoise: `0.6042`

### K = 32

- Gaussian best-of-32: `87.8125`
- no-denoise best-of-32: `88.8620`
- diffusion best-of-32: `87.5833`
- diffusion-minus-Gaussian: `-0.2292`
- diffusion-minus-no-denoise: `-1.2786`
- Gaussian-minus-proposal: `-5.1719`
- no-denoise-minus-proposal: `-4.1224`
- diffusion-minus-proposal: `-5.4010`
- diffusion win rate vs Gaussian: `0.3333`
- diffusion win rate vs no-denoise: `0.6562`
