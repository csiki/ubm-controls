# Data

What UBM was pretrained on, what can be obtained, and how. Hours are training-split hours from the paper (Table S6) or estimates (≈) from dataset metadata. No list of studies with hours is published; the public configs (`universal_brain/configs/<device>.yaml`) name the studies of the released checkpoints.

## Coverage per device

| Device | Paper hours (studies) | Obtainable | Main gaps |
|---|---|---|---|
| EEG | 42.3k (108) | ≈41k (≈97 %); ≈32k without PEERS | JapanEEG 1.0k h and SEED (application), 2 stimulus studies without loaders, 2 unidentified; the public config names 95 of 108 studies |
| MEG | 1.6k (68) | ≈1.3k (≈80 %) | the public config names 55 of 68 studies |
| iEEG | 61.1k (207) | ≈13k (≈21 %) | ≈48k h not attributable to any named public source |
| fMRI | 6.5k (63) | ≈6.2k (≈96 %); ≈100 % with ADNI approval | ≈4.1k h need fMRIPrep with `--cifti-output 91k` |
| fNIRS | 1.5k (80) | ≈0.3k as used (≈20 %); ≈1.3k by reconverting source deposits | 42 private NEMAR copies |

## MEG (experiment 01)

| Pool | Studies | Hours (≈) | Loader | Access |
|---|---|---|---|---|
| stimulus | Bel2026PetitListen, Bel2026PetitRead, Hebart2023ThingsMeg | 200 | neuralfetch | open; THINGS images need the OSF password |
| stimulus | Ozdogan2025LibriBrain, Mantegna2026Libribrain100 | 104 | this repo | open (Hugging Face pnpl/LibriBrain, pnpl/LibriBrain2); part of LibriBrain2 BIDS embargoed |
| stimulus | Gwilliams2022Neural (MEG-MASC) | 22 | this repo | open (OSF ag3kj) |
| stimulus | Habersetzer2025Megscans | 18 | this repo | open (OpenNeuro ds006468) |
| no stimulus | WAND, Fadeev2024, HCP WM + StoryMath, Pirrung, Teichmann, Rassoulou, Rathee, NIMH ×5, Lin2025 | 375 | neuralfetch | open; HCP needs ConnectomeDB keys |
| no stimulus | 28 OpenNeuro datasets (Ds000117 … Ds008894), Liuzzi2021, LopezCaballero2024, Singer2023, Yoo2026, Fadeev2026, HCP rest | ≈575 | this repo | open; HCP rest needs ConnectomeDB keys |
| unknown | ≈13 studies counted in the paper, named nowhere | ≈320–400 | — | — |

## EEG (experiments 01, 03)

| Dataset (UBM ID) | Hours | Raw | Access | How |
|---|---|---|---|---|
| TUH EEG Corpus (Obeid2016Tueg) | ≈20k | 1.0–1.6 TB | signed form, free, 1–2 days | form at https://isip.piconepress.com/projects/nedc/html/tuh_eeg/, then rsync into `$NEURALSET_STUDY_FOLDER/Obeid2016Tueg/` |
| PEERS (Kahana2024Penn) | ≈9k | 9.6 TB | open | OpenNeuro ds004395 (this repo's loader); downloaded whole before caching, so `fetch` skips it unless `--with-peers` (≥12 TB volume) |
| PhysioNet/CinC 2018 (Ghassemi2018You) | ≈7.1k (unlabelled half) | 0.27 TB | open | PhysioNet S3 |
| HMC sleep (Alvarez2022Haaglanden) | 1,076 | 16 GB | open | PhysioNet S3 |
| Stieger2021Continuous | 644 | 377 GB | open | MOABB |
| NMT (Khan2022Nmt) | ≈625 | 13 GB | open | NEMAR nm000181 (this repo) |
| ≈85 smaller BCI, ERP and clinical sets | ≈2.5k | ≈1 TB | mostly open | neuralfetch / MOABB |
| JapanEEG (Sato2026Thousand) | 1,020 | ≈0.4–2 TB | application, ≈2 weeks | Harvard Dataverse doi:10.7910/DVN/5RM3OT; no loader |
| TDBRAIN (VanDijk2022Two) | ≈90 | ≈10 GB | ORCID login + DUA | brainclinics.com, manual |

## iEEG (experiment 03)

| Dataset | Hours | Raw | Access | URL |
|---|---|---|---|---|
| SWEC (Carzaniga2025Foundation) | 9,328 | 4.8 TB | open | https://huggingface.co/datasets/NeuroTec/SWEC_iEEG_Dataset |
| RAM (Herrema2024*, 12 OpenNeuro sets) | 1,338 | 1.95 TB | open | https://openneuro.org/datasets/ds004789 |
| AJILE12 | ≈1,320 | 846 GB | open | https://dandiarchive.org/dandiset/000055 |
| ≈20 smaller open sets | ≈0.7k | <1 TB | open | OpenNeuro, OSF, DANDI |
| IEEG.org (Litt2019, Wagenaar2015) | unknown | unknown | account + DUA | https://www.ieeg.org |

## Manual steps

Start these first; they gate the download.

| Step | Needed for | Time |
|---|---|---|
| TUH EEG form (TUEG, TUAB, TUAR, TUEV) | EEG pretraining, NeuralBench-EEG | 1–2 days |
| HCP ConnectomeDB account, Open Access terms, AWS keys | HCP MEG (3 studies), NeuralBench-MEG (5 tasks) | same day |
| THINGS images, password in `password_images.txt` at https://osf.io/jum2f/ | THINGS-MEG, THINGS-EEG stimulus features | minutes |
| Gifford2026Large videos (password) | one EEG stimulus study | per instructions printed by `fetch` |
| TDBRAIN DUA | one EEG study (≈90 h) | days |
| Donders repository DUA | MOUS, Armeni (NeuralBench-MEG, 4 tasks) | days |
| Hugging Face token with access to meta-llama/Llama-3.2-3B | text stimulus features | minutes |

## NeuralBench benchmark data

| Device | Raw | Cache | Access exceptions |
|---|---|---|---|
| EEG | 3.8 TB | 5.7 TB | TUH form; FACED (Synapse login) |
| MEG | 6.9 TB | 1.4 TB | HCP click-through; Donders DUA (MOUS, Armeni) |
| iEEG | 1.1 TB | 1.6 TB | Woolnough2022 (DABI DUA); Szalardy2024 not public |
| fMRI | 141 TB | 6.2 TB | HCP, NSD click-through; ADNI application |
| fNIRS | 0.32 TB | 0.01 TB | 2 tasks unavailable (private NEMAR copy, unknown source) |

Raw and cache sizes from paper Fig. S2a. Datasets shared with pretraining reuse its downloads when `DATA_DIR` is the study folder.

## Sources not reached

UBM per-study hours; the ≈13 unnamed MEG studies; 42 private NEMAR fNIRS copies; IEEG.org total hours; Wang2026Week and AiIsOutThere2026Example (iEEG); Revers2022Decoding and Wang2025PetitEeg (EEG); JapanEEG file listing; TUH corpus size.
