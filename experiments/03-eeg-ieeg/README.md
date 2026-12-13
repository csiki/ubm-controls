# 03 · Does EEG alone explain the iEEG gain?

Status: **spec only**. Same code as experiment 01 (`--devices eeg ieeg`).

## Claim tested

Joint training adds +1.4 NeuralBench-iEEG points over iEEG alone (paper, Fig. 4e; significant). DIVER-1 (arXiv 2512.19097) found the opposite sign for EEG+iEEG joint training. Unlike the MEG gain, this one has no published positive precedent.

## Design

| Arm | Devices | Windows per step |
|---|---|---|
| A | EEG + iEEG | `joint-share`: 1,024 × 0.59 → 600 |
| B | iEEG | `fifth`: 204 |
| C (optional) | EEG + iEEG with EEG reduced to the iEEG hours | 600 |

Base size, 90,000 steps, stimulus targets, 3 pretraining seeds if budget allows (see 05). Evaluate on NeuralBench-iEEG, AP-FT, 3 finetuning seeds; statistic A − B as in experiment 01.

## Reading the result

A − B ≈ +1.4: EEG explains the iEEG gain. A − B ≈ 0: the gain needs other devices or is seed noise. A − B < 0: agrees with DIVER-1.

## Data

Only ≈21 % of UBM's 61.1k iEEG hours trace to public datasets (≈13k h: SWEC 9,328 h, RAM 1,338 h, AJILE12 ≈1,320 h, smaller open sets ≈0.7k h). ≈48k h are not attributable to any named public source. Both arms use the same reduced iEEG corpus, so A − B stays valid; absolute scores do not compare with the paper. iEEG loaders: public neuralfetch covers most named studies (check `python -m ubm_controls.fetch list --devices ieeg`); write missing ones in `src/ubm_controls/loaders/` as for EEG/MEG.

| Dataset | Hours | Raw | Access | URL |
|---|---|---|---|---|
| SWEC (Carzaniga2025Foundation) | 9,328 | 4.8 TB | open | https://huggingface.co/datasets/NeuroTec/SWEC_iEEG_Dataset |
| RAM (Herrema2024*, 12 sets) | 1,338 | 1.95 TB | open | https://openneuro.org/datasets/ds004789 (and ds004809, ds005059, …) |
| AJILE12 (Peterson2022Ajile12) | ≈1,320 | 0.85 TB | open | https://dandiarchive.org/dandiset/000055 |
| IEEG.org (Litt2019, Wagenaar2015) | unknown | unknown | account | https://www.ieeg.org |

## Compute and storage

Pretraining ≈30 H100-h for A, ≈9 for B per seed. iEEG cache at 500 Hz float16 ≈3–4 TB; EEG cache ≈2.6 TB. Evaluation: NeuralBench-iEEG ≈30–420 H100-h per model (full), ≈2–6 (Lite).
