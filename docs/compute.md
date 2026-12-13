# Compute and disk

## Pretraining

Paper: UBM-large, 396,000 steps × 1,024 windows on 8 H100 ≈ 590 GPU-h (Table S6). Ablation and scaling runs use 90,000 steps. The rates below scale that run by FLOPs per window; they assume the paper's throughput.

| Size | Encoder params | H100-h per 90k steps at 1,024 windows/step |
|---|---|---|
| xtiny | 1.6M | 1.6 |
| tiny | 5.3M | 4 |
| small | 21M | 13 |
| base | 85M | 46 |
| large | 308M | 134 |

Cost scales with windows per step: base EEG+MEG at 448 ≈ 20 H100-h, MEG-only at 204 ≈ 9.

- One RTX A6000 at base size: 142 windows/s measured (≈0.25 of the paper's per-H100 rate).
- xtiny to small are dataloader-bound; the paper's config uses 8 loader workers and 24 CPU cores per GPU. Plan ≥16 cores per GPU.
- Base fits 128 windows per 80 GB GPU. On 48 GB use `--accumulate` so that micro-batches stay ≤56 windows.

## Preprocessing

EEG and MEG: band-pass 0.1–75 Hz, notch 50/60 Hz, 200 Hz, robust scaling, clipping at ±20, one float16 memmap per recording (neuralset presets `eeg_200hz`, `meg_200hz`). CPU-bound: ≈2–5 days for ≈42k h on 8 cores, hours on 100+ cores. Stimulus features (Llama-3.2-3B, w2v-BERT 2.0, DINOv2-L) run on GPU once per stimulus.

## Disk

| Item | Size |
|---|---|
| Raw EEG + MEG downloads | ≈23 TB with PEERS (9.6 TB), ≈13 TB without |
| Float16 caches, EEG + MEG | ≈3.1 TB with PEERS (1.7 TB), ≈1.5 TB without |
| Peak during `fetch --delete-raw` | caches + the study in flight (TUH ≈1.6 TB) |
| Run folder, base | ≈2 GB with step checkpoints |

Measured on two EEG recordings (not used by UBM; would need a chunked store in neuralset): byte-shuffled zstd stores float16 caches 1.3–1.4× smaller; int12 + delta + zstd 2.1–2.4× smaller at 0.3 % RMSE.

## Evaluation (NeuralBench, AP-FT, 3 finetuning seeds)

| Device | Full benchmark, GPU-h per model | Lite suite, GPU-h per model |
|---|---|---|
| EEG | 39–258 | ≈2–6 |
| MEG | 15–342 | ≈2–6 |
| iEEG | 30–423 | ≈2–6 |
| fMRI | 9.5–570 | ≈2–6 |
| fNIRS | 0.5–0.9 | no Lite suite |

Full: range over foundation models, NeuralBench documentation (run_benchmark compute table). Lite: 42–118 min per model and seed (paper, Section A.1.3) × 3 seeds. GPU type not stated in either source. The dummy model adds little.

NeuralBench runs experiments in-process one after another without Slurm; `ubm_controls.evaluate` starts one queue per GPU.
