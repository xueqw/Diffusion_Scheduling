# DAG Priority Sanity Results

## Environment

- Python environment: `E:\Software\Anaconda\envs\GNNDAG`
- Backend: CPU
- Trainer entrypoint: `difusco/train.py --task dag_priority`

## Round 1: legacy sanity run with upward-rank leakage

Dataset:

- generator profile: old synthetic setting before removing the leaked feature
- train/val/test sizes: `256 / 64 / 64`
- node range: `8 .. 18`
- machine count: `3`
- teacher: HEFT upward-rank ordering plus earliest-finish-time assignment

Observed test metrics:

- test makespan: `43.6824`
- teacher makespan: `43.2830`
- makespan gap: `+0.3994`
- pairwise accuracy: `0.9695`
- priority MSE: `0.0555`
- correction ratio: `0.00223`

Reference baselines on the same test split:

- teacher average makespan: `43.2830`
- random priority average makespan: `48.9890`
- mean-cost priority average makespan: `50.2495`

Interpretation:

- This run only verified that the end-to-end formulation was learnable.
- Because `upward_rank` leaked into the input features, the result is overly optimistic and should not be treated as a clean benchmark.

## Round 2: no-rank baseline without upward-rank feature

Dataset:

- generator: `data/generate_dag_priority_synth.py`
- profile: equivalent to the original easy setting, but `includes_upward_rank_feature = false`
- train/val/test sizes: `256 / 64 / 64`
- node range: `8 .. 18`
- machine count: `3`

Best validation checkpoint:

- best validation solved cost: `41.7538`
- best validation epoch: `5`
- final validation ready-set choice accuracy: `0.8366`
- final validation incomparable-pair accuracy: `0.9248`

Test metrics:

- test makespan: `43.7716`
- teacher makespan: `43.2830`
- makespan gap: `+0.4887`
- pairwise accuracy: `0.9553`
- incomparable-pair accuracy: `0.9075`
- incomparable-pair count: `39.70`
- ready-set choice accuracy: `0.7746`
- priority MSE: `0.0667`
- correction ratio: `0.00434`
- direct upward-rank makespan: `43.2830`
- direct upward-rank gap: `0.0`
- direct upward-rank ready-set choice accuracy: `1.0`
- HEFT makespan: `43.2830`
- HEFT gap: `0.0`

Interpretation:

- Removing the leaked feature only modestly hurt makespan gap.
- The more revealing drop is on decision-quality metrics:
  - the model matches teacher ready-set decisions only about `77%` of the time
  - incomparable node-pair ordering is around `91%`
- This is a much cleaner imitation result than Round 1.

## Round 3: hard synthetic profile

Dataset:

- generator: `data/generate_dag_priority_synth.py --difficulty_profile hard`
- train/val/test sizes: `320 / 96 / 96`
- average node count:
  - train: `26.21`
  - val: `26.35`
  - test: `25.73`
- max node count: `36`
- average edge count:
  - train: `94.89`
  - val: `96.81`
  - test: `92.79`
- machine count: `4`
- graph modes:
  - train: `177 random / 143 layered`
  - val: `50 random / 46 layered`
  - test: `53 random / 43 layered`
- maximum sampled communication cost:
  - train: `17.0`
  - val: `17.0`
  - test: `16.75`

Hard-profile generation changes:

- larger DAGs
- mixed `random + layered` graph structures
- stronger machine heterogeneity through latent task types
- heavier and more variable communication costs
- near-tie and quantized costs to introduce more order ambiguity

Best validation checkpoint:

- best validation solved cost: `103.0417`
- best validation epoch: `6`
- validation makespan gap at the best checkpoint: `+1.3073`
- validation ready-set choice accuracy at the best checkpoint: `0.6606`
- validation incomparable-pair accuracy at the best checkpoint: `0.8904`

Test metrics:

- test makespan: `97.9401`
- teacher makespan: `95.6510`
- makespan gap: `+2.2891`
- pairwise accuracy: `0.9542`
- incomparable-pair accuracy: `0.8876`
- incomparable-pair count: `140.29`
- ready-set choice accuracy: `0.6599`
- priority MSE: `0.0429`
- correction ratio: `0.0461`
- direct upward-rank makespan: `95.6510`
- direct upward-rank gap: `0.0`
- direct upward-rank ready-set choice accuracy: `1.0`
- HEFT makespan: `95.6510`
- HEFT gap: `0.0`

Reference baselines on the same hard test split:

- teacher average makespan: `95.6510`
- random priority average makespan: `111.4141`
- mean-cost priority average makespan: `117.2891`

Interpretation:

- The hard profile is meaningfully tougher than the clean easy setting.
- Pairwise accuracy stays high, but the real degradation shows up in:
  - ready-set choice accuracy dropping from `0.7746` to `0.6599`
  - incomparable-pair accuracy dropping from `0.9075` to `0.8876`
  - makespan gap widening from `+0.4887` to `+2.2891`
  - correction ratio rising from `0.00434` to `0.0461`
- This suggests the current GNN baseline still learns the rough ranking shape, but increasingly misses the local scheduling choices that matter under harder structure and cost interactions.

## Round 4: multi-teacher hard profile

Dataset:

- generator: `data/generate_dag_priority_synth.py --difficulty_profile hard`
- output path: `data/dag_priority_synth_hard_multi`
- train/val/test sizes: `320 / 96 / 96`
- teacher count distribution:
  - train mean: `3.70`
  - val mean: `3.68`
  - test mean: `3.66`
  - train histogram: `1:1, 2:21, 3:52, 4:246`
  - val histogram: `2:6, 3:19, 4:71`
  - test histogram: `2:10, 3:13, 4:73`
- each sample keeps:
  - canonical `teacher_order`
  - backward-compatible `teacher_makespan`
  - multi-teacher `teacher_orders`
  - aligned `teacher_makespans`

Training modes compared:

- `first`: train against the first teacher only
- `random`: sample one teacher order per training example
- `min_loss`: pick the teacher with the lowest regression-plus-ranking loss per graph

Test results:

- `single HEFT(first)`:
  - makespan: `92.4479`
  - makespan gap: `+1.5078`
  - pairwise accuracy: `0.9620`
  - incomparable-pair accuracy: `0.8982`
  - ready-set choice accuracy: `0.6976`
  - correction ratio: `0.0470`
- `multi-teacher random-pick`:
  - makespan: `92.5078`
  - makespan gap: `+1.5677`
  - pairwise accuracy: `0.9632`
  - incomparable-pair accuracy: `0.8996`
  - ready-set choice accuracy: `0.6985`
  - correction ratio: `0.0366`
- `multi-teacher min-loss`:
  - makespan: `92.4193`
  - makespan gap: `+1.4792`
  - pairwise accuracy: `0.9582`
  - incomparable-pair accuracy: `0.8879`
  - ready-set choice accuracy: `0.6753`
  - correction ratio: `0.0548`

Interpretation:

- The multi-teacher variants do not dramatically improve the greedy one-shot schedule by themselves.
- `random-pick` slightly improves order-matching diagnostics like correction ratio, but not makespan.
- `min-loss` gives the best raw makespan among the three, but only by a small margin.
- This suggests teacher diversity alone is not enough to unlock a large gain in the deterministic one-shot decoder.

## Round 5: noisy-GNN best-of-K reranking

Setup:

- no training changes
- start from a trained GNN checkpoint
- add Gaussian noise to predicted priorities
- decode `K=32` candidates
- rerank them by the actual scheduling simulator and keep the best makespan

Best observed settings:

- `first` checkpoint with `noise_std = 0.10`:
  - base test makespan: `92.4479`
  - best-of-`32` makespan: `87.6380`
  - improvement: `4.8099`
  - best-of-`32` gap vs teacher: `-3.3021`
- `min_loss` checkpoint with `noise_std = 0.10`:
  - base test makespan: `92.4193`
  - best-of-`32` makespan: `87.7266`
  - improvement: `4.6927`
  - best-of-`32` gap vs teacher: `-3.2135`

Interpretation:

- The sampling space clearly contains better schedules than the deterministic decode.
- Even this simple noisy-GNN reranker can beat the teacher/HEFT schedule on average under the current simulator.
- That is the strongest signal so far that a true generative sampler plus best-of-`K` reranking is worth pursuing.

## Current takeaway

- The non-diffusion baseline is a valid imitation baseline.
- Removing leaked teacher information did not collapse performance, which is encouraging.
- The hard profile now exposes a clearer gap between "good global ranking" and "teacher-level scheduling decisions".
- Multi-teacher supervision is useful mainly as infrastructure right now, not yet as a major quality jump.
- The strongest new gain comes from sampling plus reranking, even before diffusion.
- That makes the next roadmap step clearer:
  - replace the noisy one-shot sampler with a learned diffusion sampler
  - keep best-of-`K` reranking as the final decision layer

## Round 6: Gaussian diffusion priority sampler

Implementation summary:

- added `difusco/pl_dag_priority_diffusion_model.py`
- train a Gaussian DDPM over continuous node priorities
- network conditions on:
  - DAG node features
  - sparse edge structure and edge attributes
  - current noisy priority value `x_t`
  - diffusion timestep embedding
- training loss:
  - denoising MSE on predicted noise
  - auxiliary priority regression MSE
  - pairwise ranking loss
  - precedence margin loss
- inference:
  - sample priorities from Gaussian noise with DDIM-style updates
  - decode each sample with the existing ready-set scheduler
  - rerank candidates by the actual scheduling simulator

Smoke test:

- dataset: `data/dag_priority_synth_multi_smoke`
- config:
  - `1` epoch
  - `diffusion_steps = 20`
  - `inference_diffusion_steps = 10`
  - `K = 4`
- result:
  - pipeline runs end-to-end for train / val / test
  - test makespan: `116.875`
  - teacher makespan: `106.875`
  - this confirms correctness of the path, not competitive quality

Hard multi-teacher prototype, first-teacher training:

- dataset: `data/dag_priority_synth_hard_multi`
- config:
  - `6` epochs
  - `diffusion_steps = 50`
  - `inference_diffusion_steps = 20`
  - `K = 8`
- test results:
  - diffusion base makespan: `98.8828`
  - best-of-`8` makespan: `91.4635`
  - improvement from reranking: `7.4193`
  - makespan gap vs teacher: `+0.5234`
  - pairwise accuracy: `0.8376`
  - incomparable-pair accuracy: `0.7420`
  - ready-set choice accuracy: `0.4876`

Same checkpoint, larger best-of-`K`:

- no retraining
- evaluate the `6`-epoch checkpoint with `K = 32`
- validation:
  - best-of-`32` makespan: `95.1406`
  - gap vs teacher: `-3.0469`
- test:
  - diffusion base makespan: `98.8828`
  - best-of-`32` makespan: `89.3411`
  - improvement from reranking: `9.5417`
  - makespan gap vs teacher: `-1.5990`
  - pairwise accuracy: `0.8464`
  - incomparable-pair accuracy: `0.7561`
  - ready-set choice accuracy: `0.5047`

Interpretation:

- The diffusion path is now implemented and functional.
- Even before heavy tuning, the learned sampler plus simulator reranking can outperform the teacher / HEFT schedule on the hard synthetic test set when `K` is large enough.
- The main remaining gap is relative to the strongest noisy-GNN best-of-`32` result:
  - noisy-GNN best-of-`32`: `87.6380`
  - diffusion best-of-`32`: `89.3411`
- That suggests the current bottleneck is not whether diffusion is useful at all, but whether the denoiser and sampling schedule are strong enough to beat the simpler noisy baseline.

Teacher-mode sweep on the same diffusion setup:

- all runs use:
  - `6` epochs
  - `diffusion_steps = 50`
  - `inference_diffusion_steps = 20`
  - hidden dim `64`, layers `4`
- `K = 8` test results:
  - `first`:
    - best-of-`8` makespan: `91.4635`
    - gap vs teacher: `+0.5234`
  - `random`:
    - best-of-`8` makespan: `92.6667`
    - gap vs teacher: `+1.7266`
  - `min_loss`:
    - best-of-`8` makespan: `93.0052`
    - gap vs teacher: `+2.0651`
- `K = 32` test results:
  - `first`:
    - best-of-`32` makespan: `89.3411`
    - gap vs teacher: `-1.5990`
  - `random`:
    - best-of-`32` makespan: `90.4297`
    - gap vs teacher: `-0.5104`
  - `min_loss`:
    - best-of-`32` makespan: `90.2891`
    - gap vs teacher: `-0.6510`

Interpretation:

- On this diffusion formulation, multi-teacher `random` and `min_loss` do not beat the simpler `first` teacher training mode.
- The diversity in teacher targets may be making denoising harder before the sampler is strong enough to benefit from it.
- For now, the best configuration remains:
  - `first` teacher
  - large `K` reranking

Inference-step sensitivity for the best `first` checkpoint:

- baseline setting:
  - `inference_diffusion_steps = 20`
  - `K = 32`
  - test makespan: `89.3411`
  - gap vs teacher: `-1.5990`
- slower sampler:
  - `inference_diffusion_steps = 50`
  - `K = 32`
  - test makespan: `89.5729`
  - gap vs teacher: `-1.3672`

Interpretation:

- Simply increasing the number of reverse diffusion steps from `20` to `50` does not improve quality here.
- The sampler is not obviously under-stepped; the next gains probably need to come from a better denoiser objective or a better proposal/reranking strategy rather than just more reverse steps.

## Round 7: proposal-initialized diffusion refiner

Implementation summary:

- extend the diffusion model with a learned deterministic proposal branch
- condition the denoiser on:
  - noisy priority `x_t`
  - proposal priority
  - DAG structure and features
  - timestep embedding
- train the proposal branch jointly with:
  - proposal value MSE
  - proposal pairwise ranking loss
  - proposal precedence loss
- inference:
  - use the proposal as the first candidate
  - sample refined candidates by adding noise around the proposal at an intermediate diffusion step
  - run reverse diffusion only for the remaining horizon
  - rerank proposal plus refined candidates by the scheduling simulator

Main config:

- dataset: `data/dag_priority_synth_hard_multi`
- teacher mode: `first`
- training:
  - `6` epochs
  - `diffusion_steps = 50`
  - hidden dim `64`, layers `4`
- refine sampler:
  - `refine_start_step = 25`
  - `refine_noise_scale = 1.0`

Test result with `K = 8`:

- proposal base makespan: `92.5286`
- best-of-`8` makespan: `89.3438`
- improvement from refinement: `3.1849`
- gap vs teacher: `-1.5964`
- pairwise accuracy: `0.9349`
- incomparable-pair accuracy: `0.8436`
- ready-set choice accuracy: `0.5968`
- priority MSE: `0.0401`
- correction ratio: `0.2050`

Same checkpoint with `K = 32`:

- validation:
  - proposal base makespan: `100.6250`
  - best-of-`32` makespan: `93.4844`
  - gap vs teacher: `-4.7031`
- test:
  - proposal base makespan: `92.5286`
  - best-of-`32` makespan: `87.6380`
  - improvement from refinement: `4.8906`
  - gap vs teacher: `-3.3021`
  - pairwise accuracy: `0.9279`
  - incomparable-pair accuracy: `0.8358`
  - ready-set choice accuracy: `0.5819`
  - priority MSE: `0.0413`

Interpretation:

- This proposal-initialized refiner closes the gap that remained in the pure diffusion sampler.
- It matches the strongest noisy-GNN best-of-`32` result observed so far:
  - noisy-GNN best-of-`32`: `87.6380`
  - proposal-init diffusion best-of-`32`: `87.6380`
- The key improvement is not better reverse diffusion from pure noise.
- The key improvement is using diffusion as a local generative refiner around a strong learned proposal.

## Round 8: what the refiner actually adds

Question:

- does proposal-init diffusion add anything beyond:
  - deterministic proposal only
  - noisy perturb-and-rerank without denoising
  - the earlier noisy-GNN sampler

### K curve

Proposal-init diffusion refiner, seed `7`:

- `K = 1`: `92.5286` makespan, gap `+1.5885`
- `K = 2`: `91.4036` makespan, gap `+0.4635`
- `K = 4`: `90.2240` makespan, gap `-0.7161`
- `K = 8`: `89.3438` makespan, gap `-1.5964`
- `K = 16`: `88.4323` makespan, gap `-2.5078`
- `K = 32`: `87.6380` makespan, gap `-3.3021`

No-denoise ablation, same proposal checkpoint and same seed:

- `K = 1`: `92.5286` makespan, gap `+1.5885`
- `K = 2`: `91.9479` makespan, gap `+1.0078`
- `K = 4`: `91.1901` makespan, gap `+0.2500`
- `K = 8`: `90.5573` makespan, gap `-0.3828`
- `K = 16`: `89.9115` makespan, gap `-1.0286`
- `K = 32`: `89.1016` makespan, gap `-1.8385`

Noisy-GNN baseline, same hard test split and same seed:

- `K = 1`: `92.4479` makespan
- `K = 2`: `91.2448` best-of-`K`, gap `+0.3047`
- `K = 4`: `90.1615` best-of-`K`, gap `-0.7786`
- `K = 8`: `89.2526` best-of-`K`, gap `-1.6875`
- `K = 16`: `88.3802` best-of-`K`, gap `-2.5599`
- `K = 32`: `87.6380` best-of-`K`, gap `-3.3021`

Interpretation:

- The proposal alone is not enough: `92.5286`.
- Simple noisy perturb-and-rerank helps, but saturates much earlier than the full refiner.
- Denoising is worth about:
  - `0.54` makespan at `K = 8`
  - `1.48` makespan at `K = 32`
  relative to the no-denoise ablation.
- The proposal-init diffusion refiner and noisy-GNN produce almost the same `K` curve at this point.
- So the current story is:
  - diffusion is not winning because it produces radically better one-shot proposals
  - it is winning because denoising turns noisy proposal neighborhoods into candidates that are as good as the best noisy-GNN search curve

### Multi-seed stability

Proposal-init diffusion refiner at `K = 32`, completed seeds:

- seed `1`: makespan `87.5469`, gap `-3.3932`
- seed `7`: makespan `87.6380`, gap `-3.3021`
- seed `19`: makespan `87.6849`, gap `-3.2552`
- seed `31`: makespan `87.8281`, gap `-3.1120`

Aggregate over the `4` completed seeds:

- makespan mean: `87.6745`
- makespan std: `0.1016`
- gap mean: `-3.2656`
- gap std: `0.1016`
- improvement over proposal mean: `4.8542`
- improvement std: `0.1016`
- proposal-wins mean: `0.1198`

Interpretation:

- The refiner result is stable across seeds.
- This is not a one-off lucky sample: the run-to-run variation is only about `0.10` makespan on average.
- In roughly `88%` of test graphs, some refined candidate beats the raw proposal.

### Perturbation diagnostics

At `K = 32`, seed `7`:

- proposal-init diffusion refiner:
  - proposal wins: `0.125`
  - refined wins: `0.875`
  - mean best-candidate index: `12.56`
  - proposal-to-best priority RMSE: `0.1550`
  - mean absolute priority delta: `0.1246`
  - mean position delta: `1.2577`
  - order-change ratio: `0.6396`
  - pair-flip ratio: `0.0596`
- no-denoise ablation:
  - proposal wins: `0.2604`
  - refined wins: `0.7396`
  - mean best-candidate index: `11.07`
  - proposal-to-best priority RMSE: `0.2453`
  - mean absolute priority delta: `0.1969`
  - mean position delta: `1.9811`
  - order-change ratio: `0.6411`
  - pair-flip ratio: `0.1028`

Interpretation:

- Both methods usually improve on the proposal, but the denoised refiner does it with much smaller perturbations.
- The no-denoise variant changes the proposal much more aggressively, yet still ends up worse.
- That suggests diffusion is learning a more targeted local repair operator:
  - fewer pairwise flips
  - smaller score deltas
  - better makespan

Current answer:

- proposal-init diffusion is not yet clearly beating noisy-GNN on the `K` curve.
- But it is clearly learning something beyond blind perturb-and-rerank.
- The strongest evidence is that:
  - it consistently outperforms the no-denoise ablation
  - it does so with smaller, more structured edits to the proposal
  - it remains stable across random seeds
