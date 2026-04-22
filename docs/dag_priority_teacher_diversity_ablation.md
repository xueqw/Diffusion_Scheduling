# Teacher Diversity Ablation

## Goal

Compare four proposal-init diffusion supervision settings on the same `hard_multi` benchmark:

1. single `HEFT` teacher
2. multi-heuristic teacher
3. best-known single teacher
4. best-known top-3 teacher set

## Definitions

- `single HEFT teacher`
  - original `data/dag_priority_synth_hard_multi`
  - train mode: `first`
  - checkpoint: `models/dag_priority_diffusion_refiner_hard_first_e6/0/checkpoints/epoch=4-step=200.ckpt`
- `multi-heuristic teacher`
  - derived `data/dag_priority_synth_hard_best_known`
  - `teacher_orders` comes from per-graph method winners in `{HEFT, noisy-GNN K=32, hybrid K=32}`
  - train mode: `random`
  - checkpoint: `models/dag_priority_diffusion_refiner_bestknown_random_e6/0/checkpoints/epoch=4-step=200.ckpt`
- `best-known single teacher`
  - derived `data/dag_priority_synth_hard_best_known`
  - train mode: `first`
  - checkpoint: `models/dag_priority_diffusion_refiner_bestknown_first_e6/0/checkpoints/epoch=2-step=120.ckpt`
- `best-known top-3 teacher set`
  - derived `data/dag_priority_synth_hard_best_known`
  - train mode: `min_loss`
  - checkpoint: `models/dag_priority_diffusion_refiner_bestknown_top3_minloss_e6/0/checkpoints/epoch=4-step=200.ckpt`

## Same-K vs noisy-GNN

`diffusion-minus-noisy` smaller is better; negative means diffusion is ahead.

| Teacher setting | K=4 | K=8 | K=16 | K=32 |
| --- | ---: | ---: | ---: | ---: |
| single HEFT teacher | `+0.0625` | `+0.0911` | `+0.0521` | `+0.0000` |
| multi-heuristic teacher | `+0.1406` | `+0.0130` | `-0.2682` | `-0.0547` |
| best-known single teacher | `+0.3776` | `+0.2943` | `+0.1953` | `+0.1875` |
| best-known top-3 teacher set | `+0.1406` | `+0.0182` | `+0.1016` | `+0.0729` |

## Absolute diffusion makespan

| Teacher setting | K=4 | K=8 | K=16 | K=32 |
| --- | ---: | ---: | ---: | ---: |
| single HEFT teacher | `90.2240` | `89.3438` | `88.4323` | `87.6380` |
| multi-heuristic teacher | `90.3021` | `89.2656` | `88.1120` | `87.5833` |
| best-known single teacher | `90.5391` | `89.5469` | `88.5755` | `87.8255` |
| best-known top-3 teacher set | `90.3021` | `89.2708` | `88.4818` | `87.7109` |

## Pairwise win-rate vs noisy-GNN

`diffusion win rate` is the fraction of graphs where diffusion beats noisy-GNN.

| Teacher setting | K=4 | K=8 | K=16 | K=32 |
| --- | ---: | ---: | ---: | ---: |
| single HEFT teacher | `0.3958` | `0.4375` | `0.3958` | `0.3229` |
| multi-heuristic teacher | `0.3750` | `0.3854` | `0.4375` | `0.3438` |
| best-known single teacher | `0.3750` | `0.3750` | `0.3333` | `0.3333` |
| best-known top-3 teacher set | `0.3854` | `0.4062` | `0.4479` | `0.3854` |

## Denoising still matters

Matched denoise remained helpful in all four settings. At `K=32`, diffusion beats `no-denoise` by:

- single HEFT teacher: `1.4635`
- multi-heuristic teacher: `1.2786`
- best-known single teacher: `1.1927`
- best-known top-3 teacher set: `1.0365`

So the main ablation signal is not "denoising stopped working". The main signal is how the teacher distribution shapes the proposal/refinement search space.

## Interpretation

- `best-known single teacher` is the weakest of the four. Replacing HEFT with only one stronger teacher does **not** help; it appears to collapse useful mode diversity.
- `best-known top-3 + min_loss` is much better than `best-known single teacher`, which shows teacher diversity is genuinely important.
- `multi-heuristic teacher` is the first setting that starts to beat noisy-GNN in same-`K` mean makespan:
  - `K=16`: `-0.2682`
  - `K=32`: `-0.0547`
- The strongest current takeaway is:
  - teacher quality alone is not enough
  - teacher diversity is the key ingredient
  - a diverse heuristic teacher pool is more effective than a single best teacher

## Practical takeaway

If we continue this line, the best next supervision recipe is not `single best-known teacher`. It is:

- keep a diverse teacher set per graph
- prefer distributions that preserve multiple strong modes
- then decide whether `random`, `min_loss`, or a softer mixture objective gives the best tradeoff
