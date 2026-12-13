# Differences from the paper's runs

| Item | Paper | Here | Effect |
|---|---|---|---|
| Study loaders | internal | public neuralfetch 0.5.0 + `ubm_controls.loaders` | corpus differs, see [data.md](data.md) |
| Corpus | 113.1k h, 526 studies | per device in [data.md](data.md); PEERS skipped unless `--with-peers` | absolute scores do not compare; arm differences do |
| Infrastructure | Slurm, 8 H100 per run | one node, torchrun, process pools for preprocessing | none expected |
| Windows per step, 2-device runs | no 2-device run | `joint-share` (EEG+MEG: 448) | design choice; alternatives 408 (two fifths) or 1,024 |
| Gradient accumulation | none | `--accumulate` on GPUs < 80 GB | residual-quantizer codebooks (updated during the first 1,000 steps) see smaller micro-batches |
| Pretraining seeds | 1 per configuration | 1; experiment 05 adds more | none |
| HCP fMRI sibling holdout | applied | skipped: no public loader for VanEssen2012HumanTask | fMRI evaluation only |
| LibriBrain100 Sherlock1 | raw recordings | serialised 250 Hz files (raw embargoed) without head position | MEG sensor positions get the unknown-position code for these ≈20 h |
