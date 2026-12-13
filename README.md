# ubm-controls

Control experiments for Meta FAIR's Universal Brain Model (UBM, 2026), run with UBM's own code and recipe.

UBM is pretrained jointly on EEG, MEG, iEEG, fMRI and fNIRS (113.1k h). Its paper reports that joint training helps MEG (+2.9 NeuralBench points) and iEEG (+1.4) and costs no device anything, that the joint approach scales, and that UBM ranks first on every device benchmark. These experiments test whether those results need the five devices together, or follow from simpler causes: EEG data volume, model size, pretraining seed.

Not affiliated with Meta. UBM: https://github.com/facebookresearch/universal-brain · NeuralBench: https://github.com/facebookresearch/neuroai · project page: https://aidemos.atmeta.com/universal-brain/

## Experiments

| # | Question | Status |
|---|---|---|
| [01](experiments/01-eeg-meg/) | Is the MEG gain explained by EEG alone? EEG+MEG vs MEG-only | ready to run |
| [02](experiments/02-size-matched-baselines/) | Does UBM stay first against size-matched public checkpoints? | spec |
| [03](experiments/03-eeg-ieeg/) | Is the iEEG gain explained by EEG alone? | spec |
| [04](experiments/04-single-device-scaling/) | Do single-device models scale like the joint model? | spec |
| [05](experiments/05-pretraining-seeds/) | How large is pretraining-seed variance? | spec |
| [06](experiments/06-non-brain-controls/) | Is the second device's help brain-specific? | spec |

Each spec gives the claim, design, data, compute, how to read the outcome and the procedure; 03–05 reuse 01's code. A spec plus [docs/agent.md](docs/agent.md) is enough for a coding agent to run it.

## Quick start (experiment 01)

Needs a Linux node with GPUs, a ≥4 TB volume and the credentials in [docs/data.md](docs/data.md#manual-steps). On 8×H100: days of data download and preprocessing, then ≈5 h of pretraining for both arms in parallel.

```bash
git clone https://github.com/csiki/ubm-controls.git && cd ubm-controls
source scripts/env.sh && bash scripts/setup.sh && source .venv/bin/activate
python -m ubm_controls.fetch run --devices eeg meg --delete-raw
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node 4 -m ubm_controls.run train --devices eeg meg --gpus 4 &
CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --standalone --nproc_per_node 4 -m ubm_controls.run train --devices meg --gpus 4
```

Evaluation, comparison and checks: [experiments/01-eeg-meg](experiments/01-eeg-meg/README.md#procedure).

## Layout

```
experiments/          one spec per experiment (results.md added after a run)
docs/
  data.md             coverage per device, datasets, access, manual steps
  compute.md          GPU-hours, preprocessing, disk
  deviations.md       differences from the paper's runs
  loaders.md          study loaders added by this repo
  agent.md            procedure and rules for running a spec
scripts/
  env.sh              paths and environment (WS=/workspace by default)
  setup.sh            uv venv, pinned universal-brain and neuroai, this package
src/ubm_controls/
  run.py              config / prepare / train for any device subset
  fetch.py            per study: download, cache, delete raw
  evaluate.py         NeuralBench evaluation, one task queue per GPU
  compare.py          A − B on normalized scores, bootstrap interval
  storage.py          cache size estimate
  smoke.py            2-study end-to-end test
  loaders/            study classes missing from public neuralfetch 0.5.0
```

## Versions

universal-brain 8bb91c7 (0.1.1) · neuroai 830d162 (neuralset, neuralfetch, neuraltrain, neuralbench 0.5.0) · Python 3.12 · torch 2.15.

## Licence

MIT. Datasets keep their own licences and access terms; none are redistributed. Llama-3.2-3B (stimulus features) is under the Llama 3.2 Community License.
