# 04 · Does scaling belong to the joint model?

Status: **spec only**. Same code as experiment 01 (`--size`).

## Claim tested

"The joint approach scales": validation loss follows a power law of compute up to 308M and loss predicts NeuralBench score (paper, Fig. 4a–b, 5 sizes, one run each, joint model only). No single-device scaling curve is shown, while single-device scaling is published for iEEG (DIVER-1, up to 1.83B) and fMRI (Lane 2025).

## Design

For each device in {EEG, MEG} (iEEG optional), pretrain xtiny, tiny, small and base (large optional) on that device alone, `fifth` batch, 90,000 steps; and the same sizes jointly on the same devices (`joint-share`). Fit NeuralBench score and validation loss against size per arm.

## Reading the result

Single-device slopes equal to the joint slope: scaling is a property of masked pretraining at this data scale, not of unification. A steeper joint slope supports the claim.

## Compute

One run per size at the paper's rate: xtiny 1.6, tiny 4, small 13, base 46, large 134 H100-h at 1,024 windows per step, scaled by windows per step / 1,024. EEG-only, MEG-only (204 each) and EEG+MEG (448), xtiny to base: ≈55 H100-h. Small sizes are dataloader-bound (8 workers per GPU in the paper's config), so CPU count limits them. Evaluation: Lite suites, ≈5–25 H100-h per model and device.

## Data

As experiment 01 (EEG, MEG) and 03 (iEEG).
