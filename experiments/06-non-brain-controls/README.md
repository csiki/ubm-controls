# 06 · Is the second device's help brain-specific?

Status: **spec only**. Needs a new tokenizer per data type.

## Question

If EEG helps MEG (experiment 01), is that because EEG records the same sources, or because any large multichannel time series regularizes the encoder? Replace EEG in arm A of experiment 01 by an equal number of windows of other data and compare NeuralBench-MEG scores.

## Arms, by expected similarity to MEG

| Arm | Data | Preserves | Source |
|---|---|---|---|
| X1 | EEG with randomized Fourier phases (per window, same phases across channels) | power spectra and cross-spectra, sensor positions | the cached EEG |
| X2 | Simulated M/EEG: neural mass models projected through MNE forward models onto real sensor layouts | volume conduction, sensor geometry, oscillations | The Virtual Brain, MNE |
| X3 | 12-lead ECG, high-density EMG (64–256 ch) | physiological artifacts present in MEG | PTB-XL, MIMIC-IV-ECG, Hyser HD-EMG |
| X4 | Dense seismic arrays, fibre-optic distributed acoustic sensing | propagating waves on a sensor geometry, broadband noise | EarthScope/IRIS nodal arrays, PubDAS |
| X5 | Traffic, weather, ocean sensor networks | generic spatial correlation only; slow time scales | PEMS-BAY, METR-LA, ERA5, NOAA NDBC |

## Reading the result

MEG + X ≈ MEG + EEG: the gain is generic (data volume, regularization). MEG + X ≈ MEG alone: the gain needs brain-like data. X1 is the cheapest and sharpest first arm.

## Implementation notes

- Each data type gets its own tokenizer (copy the EEG device section of `universal_brain/configs/eeg.yaml`): 200 Hz, 8 s windows, 64 channels per window, 0.5 s patches.
- Sensor positions: map onto a head-sized surface or use UBM's unknown-position code (`unknown_position: true` in `defaults.yaml`).
- Match the EEG pool's windows per step (≈296 of 448) and total hours (≈40k) to isolate the data type.
- X1 needs no download: implement the surrogate as a batch transform on cached EEG windows.

## Compute

≈20 H100-h per arm (same as arm A of experiment 01) plus NeuralBench-MEG evaluation.
