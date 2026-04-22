# Same-Proposal Hard Subset Analysis

- dataset: `E:\Github Project\Diffusion Scheduling\data\dag_priority_synth_hard_multi\test.json`
- diffusion checkpoint: `E:\Github Project\Diffusion Scheduling\models\dag_priority_diffusion_refiner_bestknown_random_e6\0\checkpoints\epoch=4-step=200.ckpt`
- seed: `7`

## proposal_gap_top25

- subset size: `24`
- proposal gap mean: `8.6771`
- ready-set error mean: `0.3735`
- communication ratio mean: `1.1613`

### K = 8

- Gaussian: `100.4271`
- diffusion: `99.9167`
- no-denoise: `101.1042`
- diffusion-minus-Gaussian: `-0.5104`
- diffusion-minus-no-denoise: `-1.1875`

### K = 16

- Gaussian: `98.9583`
- diffusion: `98.3125`
- no-denoise: `99.5312`
- diffusion-minus-Gaussian: `-0.6458`
- diffusion-minus-no-denoise: `-1.2188`

### K = 32

- Gaussian: `98.0833`
- diffusion: `97.3229`
- no-denoise: `98.9271`
- diffusion-minus-Gaussian: `-0.7604`
- diffusion-minus-no-denoise: `-1.6042`

## ready_set_error_top25

- subset size: `24`
- proposal gap mean: `1.7812`
- ready-set error mean: `0.5050`
- communication ratio mean: `0.8489`

### K = 8

- Gaussian: `93.0208`
- diffusion: `93.0729`
- no-denoise: `94.2604`
- diffusion-minus-Gaussian: `+0.0521`
- diffusion-minus-no-denoise: `-1.1875`

### K = 16

- Gaussian: `92.0729`
- diffusion: `91.2917`
- no-denoise: `92.8854`
- diffusion-minus-Gaussian: `-0.7812`
- diffusion-minus-no-denoise: `-1.5938`

### K = 32

- Gaussian: `91.4271`
- diffusion: `90.6667`
- no-denoise: `92.3542`
- diffusion-minus-Gaussian: `-0.7604`
- diffusion-minus-no-denoise: `-1.6875`

## communication_ratio_top25

- subset size: `24`
- proposal gap mean: `2.8750`
- ready-set error mean: `0.3532`
- communication ratio mean: `1.8419`

### K = 8

- Gaussian: `89.7188`
- diffusion: `91.3021`
- no-denoise: `92.4167`
- diffusion-minus-Gaussian: `+1.5833`
- diffusion-minus-no-denoise: `-1.1146`

### K = 16

- Gaussian: `89.4583`
- diffusion: `89.4271`
- no-denoise: `91.3854`
- diffusion-minus-Gaussian: `-0.0312`
- diffusion-minus-no-denoise: `-1.9583`

### K = 32

- Gaussian: `88.5729`
- diffusion: `88.9375`
- no-denoise: `90.8333`
- diffusion-minus-Gaussian: `+0.3646`
- diffusion-minus-no-denoise: `-1.8958`
