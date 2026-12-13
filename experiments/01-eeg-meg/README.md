# 01 · Does EEG alone explain the MEG gain?

Status: **ready to run**. Tested end to end on two small studies; not yet run at full scale.

## Claim tested

Paper, Fig. 4e: the base model pretrained jointly on EEG, MEG, iEEG, fMRI and fNIRS scores +2.9 NeuralBench-MEG points above the same model pretrained on MEG alone (90,000 steps, AP-FT, one pretraining seed). The paper reads this as devices helping each other. It has no EEG+MEG-only run, while its corpus holds 42.3k h of EEG against 1.6k h of MEG, and EEG→MEG transfer is published (BrainOmni, arXiv 2505.18185).

## Design

Two runs with the same code, recipe and data; only the device set differs.

| Arm | Devices | Windows per step | Rationale |
|---|---|---|---|
| A | EEG + MEG | 448 (`joint-share`) | EEG ≈296 and MEG ≈152 per step, as in the 5-device run (EEG 29 %, MEG 15 % of 1,024) |
| B | MEG | 204 (`fifth`) | the paper's single-device ablation |

Shared: base size (85M encoder), extended corpus, fused stimulus targets (Llama-3.2-3B, w2v-BERT 2.0, DINOv2-L), 90,000 steps, one-cycle LR, seed 33, checkpoint at the best validation loss on brain tokens.

Evaluation: NeuralBench-MEG v1.0, 24 tasks, AP-FT (`lpft_no-agg_attentive`), 3 finetuning seeds. Statistic: mean over tasks of the normalized score difference A − B (0 = dummy, 100 = perfect), with a 95 % bootstrap interval over tasks resampled within categories and over finetuning seeds (paper, Section A.4). `ubm_controls.compare` computes it.

## Reading the result

| A − B | Meaning |
|---|---|
| ≈ +2.9 or more, interval excludes 0 | EEG explains the paper's MEG gain; iEEG, fMRI and fNIRS add nothing measurable for MEG |
| between 0 and +2.9 | EEG explains part; the rest is other devices or pretraining-seed noise (experiment 05) |
| ≈ 0 | EEG does not help MEG under this recipe; the paper's gain needs other devices |

Only A − B is the result. Absolute scores do not compare with the paper's: the corpora differ (below).

## Data

| Device | Hours loaded | Of paper | Missing |
|---|---|---|---|
| EEG | ≈32k | ≈76 % | PEERS (9k h, 9.6 TB raw; skipped by default, see below), JapanEEG and SEED (application), 2 stimulus studies without loaders, 2 unidentified, ≈13 studies counted in the paper but not named |
| MEG | ≈1.3k | ≈80 % | ≈13 studies counted in the paper but not named |

PEERS must be downloaded whole before caching (its timelines are read from the raw files). With a volume of ≥12 TB add `--with-peers` to `fetch run`; EEG then reaches ≈41k h.

Manual access, start first: TUH EEG form (1–2 days), HCP ConnectomeDB keys, THINGS image password, TDBRAIN DUA, Gifford2026 video password, Hugging Face token with Llama 3.2 access; for full evaluation only: Donders DUA (MOUS, Armeni). Details: [docs/data.md](../../docs/data.md).

## Compute and disk

| Step | 8×H100 | 1×A6000 (48 GB) |
|---|---|---|
| Arm A pretraining | ≈20 GPU-h (≈5 h on 4 GPUs) | ≈2–3.5 days |
| Arm B pretraining | ≈9 GPU-h (≈2.5 h on 4 GPUs) | ≈1–1.5 days |
| NeuralBench-MEG Lite, both arms + dummy | ≈4–12 GPU-h | ≈1–2 days |
| NeuralBench-MEG full, both arms + dummy | ≈30–700 GPU-h | 1–4 weeks |

| Disk | Size |
|---|---|
| Float16 caches without / with PEERS | ≈1.5 / ≈3.1 TB |
| Raw in flight during `fetch --delete-raw` | ≤1.6 TB (TUH; PEERS 9.6 TB) |
| NeuralBench-MEG raw, Lite / full | ≈1–1.5 / up to 6.9 TB (paper Fig. S2a) |

A 4 TB volume holds pretraining without PEERS and the Lite evaluation. For the full evaluation, delete the pretraining caches after training and evaluate in task batches (`--tasks`), or use ≥8 TB.

## Procedure

```bash
source scripts/env.sh && bash scripts/setup.sh    # WS=/path to change the data volume (default /workspace)
source .venv/bin/activate
hf auth login                                     # token with access to meta-llama/Llama-3.2-3B

# 1. smoke test: two small studies, xtiny model, 60 steps (run folders in $UNIVERSAL_BRAIN_DIR/smoke)
python -m ubm_controls.smoke download
python -m ubm_controls.smoke prepare
torchrun --standalone --nproc_per_node 2 -m ubm_controls.smoke train

# 2. data, per study: download, cache, delete raw (days); rerunning skips finished studies
python -m ubm_controls.fetch list --devices eeg meg
nohup python -m ubm_controls.fetch run --devices eeg meg --delete-raw > fetch.log 2>&1 &
# when fetch.log ends: list studies to resolve or record
grep -P "\t(MANUAL|download-failed|prepare-failed|raw-kept|error)\t" $UNIVERSAL_BRAIN_DIR/fetch_status.tsv

# 3. cache check: both must end without "Sent N items" lines (N > 0 means missing caches)
python -m ubm_controls.run prepare --devices eeg meg 2>&1 | grep "Sent .* items"
python -m ubm_controls.run prepare --devices meg 2>&1 | grep "Sent .* items"

# 4. train both arms at once on 8 GPUs (rerun the same command to resume from last.ckpt)
CUDA_VISIBLE_DEVICES=0,1,2,3 nohup torchrun --standalone --nproc_per_node 4 \
  -m ubm_controls.run train --devices eeg meg --gpus 4 > train_A.log 2>&1 &
CUDA_VISIBLE_DEVICES=4,5,6,7 nohup torchrun --standalone --nproc_per_node 4 \
  -m ubm_controls.run train --devices meg --gpus 4 > train_B.log 2>&1 &
# on one 48 GB GPU instead (same windows per step, accumulated):
#   python -m ubm_controls.run train --devices eeg meg --gpus 1 --accumulate 8
#   python -m ubm_controls.run train --devices meg --gpus 1 --accumulate 4

# 5. evaluate (Lite first) and compare
A=$UNIVERSAL_BRAIN_DIR/runs/eeg+meg-extended_balanced-base-stim_fused_20hz_shared-b448-s33
B=$UNIVERSAL_BRAIN_DIR/runs/meg-extended_balanced-base-stim_fused_20hz_shared-b204-s33
python -m ubm_controls.evaluate --device meg --lite --download
python -m ubm_controls.evaluate --device meg --lite $A $B
python -m ubm_controls.compare $A $B --device meg --lite --out lite_scores.csv
python -m ubm_controls.evaluate --device meg --download
python -m ubm_controls.evaluate --device meg $A $B
python -m ubm_controls.compare $A $B --device meg --out scores.csv
```

`python -m ubm_controls.run config --devices eeg meg` prints the full run config.

## Done when

- Both runs reach step 90,000; each run folder holds `best.ckpt` and `config.yaml`.
- `$UNIVERSAL_BRAIN_DIR/eval_logs/status.tsv` shows exit code 0 for every task of both arms and the dummy.
- `experiments/01-eeg-meg/results.md` holds: the `compare` output (score per arm, A − B with interval), `scores.csv`, the studies loaded (`fetch_status.tsv`), and any deviation from this spec.
