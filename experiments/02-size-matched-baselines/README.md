# 02 · Size-matched baselines

Status: **spec only**. No pretraining; finetuning public checkpoints on NeuralBench.

## Claim tested

"First on every device of NeuralBench, ahead of 60 models" (paper, abstract and Fig. 3). UBM-large (308M encoder, 113.1k h, 590 H100-h) was compared on EEG, MEG and fNIRS against small checkpoints: NeuroRVQ 5.9M, REVE-Base 69M, MEG-XL ≈20M, BrainOmni-Base 43M, GeoNIRS-Base 6.5M. Larger public variants of these families exist and were not run. On iEEG (Brant 506M) and fMRI (CortexMAE-ReadyNeuro 303M) the paper did include large baselines.

## Design

Finetune each model below with NeuralBench's protocol (AP-FT, 3 seeds, default hyperparameters) on its device benchmark; compare with UBM-large's published per-task scores (NeuralBench leaderboards) and with the paper's baseline variant of the same family.

| Model | Device | Params | Weights | Licence | NeuralBench support |
|---|---|---|---|---|---|
| REVE-Large | EEG, MEG | 390M | https://huggingface.co/brain-bzh/reve-large | REVE Responsible Use | copy `models/reve.yaml`, change the checkpoint name |
| ST-EEGFormer-Large | EEG | 302M | https://huggingface.co/braindecode/STEEGFormer-large | MIT | copy `models/steegformer.yaml`, change the checkpoint name |
| MVPFormer-M | iEEG | 1.24B | https://huggingface.co/braindecode/mvpformer-m-pretrained | Apache-2.0 (card) | copy `models/mvpformer.yaml`, change the checkpoint name |
| Brain-OF-Large | EEG, MEG, fMRI | 331M (150M active) | https://huggingface.co/han-ning/Brain-OF-Large | CC BY-NC 4.0 | loader in `neuraltrain/models/brainof.py`; YAMLs use Base |
| GeoNIRS-Large | fNIRS | 30M | https://huggingface.co/braindecode/geonirs-large-pretrained | none stated | `variant: large` in `neuraltrain/models/fnirs.py` |

Not available: LaBraM-Huge (369M), DIVER-1 above 50.6M (paper trains to 1.83B), Brain-OF Huge (1.7B) and Giant (9B) (empty HF repos), BrainWave.

Papers: REVE arXiv 2510.21585 · ST-EEGFormer openreview 5Xwm8e6vbh · MVPFormer arXiv 2506.20354 · Brain-OF arXiv 2602.23410 · GeoNIRS arXiv 2610.17845.

## Reading the result

A size-matched single-device checkpoint that ties or beats UBM-large on a device benchmark (NeuralBench score within ≈0.7 points, the paper's spread across finetuning seeds, Section B.7.4) removes "first on every device" as evidence for unification on that device.

## Data and compute

Data: the NeuralBench primary datasets of each device (`neuralbench <device> all --download`). EEG needs the TUH form (TUAB, TUAR, TUEV), FACED (Synapse login) and Levy2026 (Hugging Face); MEG needs the HCP click-through and the Donders DUA (MOUS, Armeni); iEEG: Woolnough2022 (DABI DUA), Szalardy2024 not public; fNIRS: 2 tasks unavailable. fMRI benchmark raw data is 141 TB: leave it out.

| Device | ≈300M model, full benchmark | ≈1.2B | Lite suite | Raw / cache |
|---|---|---|---|---|
| EEG | 260–900 H100-h | 1.0–3.6k | ≈2–6 | 3.8 / 5.7 TB |
| MEG | 340–1,200 | 1.4–4.8k | ≈2–6 | 6.9 / 1.4 TB |
| iEEG | 420–1,500 | 1.7–6.0k | ≈2–6 | 1.1 / 1.6 TB |
| fNIRS | 1–3 | 4–12 | none | 0.3 / 0.01 TB |

Full-benchmark costs scale the NeuralBench documentation's per-model maximum by model size (see [compute.md](../../docs/compute.md)). Start with the Lite suites (≈15–40 H100-h for the five models), then run the full benchmark on devices where a model comes within 2 points.

## Procedure outline for an agent

1. Add one YAML per model under `neuralbench/models/` (copy the family's YAML, set the large checkpoint); verify with `neuralbench <device> <task> -m <model> --debug`.
2. Run Lite: `neuralbench <device> lite -m <model> -w lpft_no-agg_attentive`.
3. Run full where warranted; collect scores with `--plot-cached`.
4. Write `results.md`: per device, UBM-large vs the size-matched model, with seed spread.
