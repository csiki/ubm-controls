# Experiments

Only 01 is set up; 02–06 are specs to be set up from.

| # | Claim in the paper | Experiment | Status | Cost (≈) |
|---|---|---|---|---|
| [01](01-eeg-meg/) | MEG +2.9 from joint training | EEG+MEG vs MEG-only pretraining | ready | 30 H100-h + eval |
| [02](02-size-matched-baselines/) | first on every device | finetune size-matched public checkpoints | spec | ≈30 H100-h (Lite) to 11k (full) |
| [03](03-eeg-ieeg/) | iEEG +1.4 from joint training | EEG+iEEG vs iEEG-only pretraining | spec | 40 H100-h + eval |
| [04](04-single-device-scaling/) | the joint approach scales | single-device vs joint scaling curves | spec | ≈55 H100-h (EEG, MEG, xtiny–base) + eval |
| [05](05-pretraining-seeds/) | joint training never costs a device | 3 pretraining seeds per arm | spec | 30–40 H100-h per pair |
| [06](06-non-brain-controls/) | devices help each other | replace EEG by surrogate or non-brain data | spec | 20 H100-h per arm + eval |

Order by information per H100-hour: 01, 05 (seeds for 01), 02 Lite, 03, 06 X1, 04.
