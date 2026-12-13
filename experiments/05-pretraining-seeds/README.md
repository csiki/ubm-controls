# 05 · Pretraining-seed variance

Status: **spec only**. Same code as experiment 01 (`--seed`).

## Claim tested

"Joint training never costs a device anything" (EEG +0.5, fMRI −0.3, fNIRS +0.7, all non-significant; paper Fig. 4e). The intervals cover finetuning seeds and tasks, not pretraining seeds: each configuration was pretrained once (model card: "one pretraining seed per configuration").

## Design

Repeat each arm of experiments 01 and 03 with seeds 33, 34, 35. Optionally repeat the paper's 5-device vs single-device ablation on the obtainable corpus (iEEG ≈22 %, fNIRS ≈20 % as used; see `docs/data.md`). Report the across-seed SD of each device's NeuralBench score and the A − B interval including pretraining-seed variance.

## Reading the result

Pretraining-seed SD of the same size as the reported gaps (0.3–0.7 points) means those gaps carry no information. A gap that survives seed variance is real.

## Compute

≈30 H100-h per additional EEG+MEG and MEG-only pair; ≈40 per EEG+iEEG and iEEG-only pair; evaluation as in 01 and 03 per seed.
