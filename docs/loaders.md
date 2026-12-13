# Study loaders

`universal-brain`'s configs name studies whose loader classes are not in public neuralfetch 0.5.0; `universal_brain.launch` skips them with a warning. `src/ubm_controls/loaders/` adds them. They register through the `neuralset.studies` entry point, so `neuralset.Study.catalog()` finds them once the package is installed.

Check what is still skipped:

```bash
python -m universal_brain.launch --devices eeg meg --dataset extended --stim fused --print > /dev/null
```

Remaining EEG gaps: Sato2026Thousand and Duan2013Differential (access by application), Broderick2018Electrophysiological and Grootswagers2024Mapping (stimulus loaders not written), Revers2022Decoding and Wang2025PetitEeg (datasets not identified). MEG: none.

## Tests

Each family was tested on one downloaded subject or run: timelines iterate, events load, `meg_200hz` / `eeg_200hz` give finite data on 8 s windows, sensor positions are non-zero. Stimulus studies also: word timing spot-checked against the audio, Llama-3.2-3B and w2v-BERT features finite on one window. Not run: the full pretraining chain on these classes, full-dataset downloads (no `_info` counts are set).

## MEG, no stimulus features

| Class | Dataset | Hours (≈) | Tested |
|---|---|---|---|
| 28 `DsXXXXXX` classes (Ds000117 … Ds008894) | OpenNeuro, same accession | ≈440 total | Ds000246, Ds003392, Ds005241 |
| Liuzzi2021Magnetoencephalographic | ds003568 | 21 | no |
| LopezCaballero2024Source | ds004837 | 21 | no |
| Singer2023SpatiotemporalMeg | ds004330 | 27 | no |
| Yoo2026Emotion | ds007640 | 16 | no |
| Fadeev2026Meg | ds008861 | 20 | yes |
| LarsonPrior2013AddingRest | HCP-YA (ConnectomeDB) | 28 | no (needs HCP keys) |

Downloads take root sidecars and `meg/` folders only (anonymous OpenNeuro S3), without empty-room, noise and MaxFilter calibration files.

## MEG, stimulus features

| Class | Dataset | Hours | Licence | Notes |
|---|---|---|---|---|
| Gwilliams2022Neural (MEG-MASC) | https://osf.io/ag3kj | 21.6 | CC0 | audio aligned to the sound channel `MISC 009`, residual lag ≤0.01 s; OSF downloads slow |
| Habersetzer2025Megscans | https://openneuro.org/datasets/ds006468 | ≈18 | CC0 | audio placed in 60 s parts by playback triggers (playback clock drifts 0.2 s per run otherwise); OLSA runs have words but no audio |
| Ozdogan2025LibriBrain | https://huggingface.co/datasets/pnpl/LibriBrain | 56.1 | CC BY-NC 4.0 | Sherlock3 sessions 10–12 have no matching chapter audio |
| Mantegna2026Libribrain100 | https://huggingface.co/datasets/pnpl/LibriBrain2 | ≈48 | CC BY-NC 4.0 | Sherlock1 raw data embargoed until after the 2026 PNPL competition: subjects 1–32 read from 250 Hz serialised files without head position (sensor positions get the unknown code); TheMoth, TIMIT, Sherlock8 have words but no audio |

Events follow neuralfetch's `Bel2026PetitListen`: `Audio` (wav path, for w2v-BERT), `Word`, `Sentence`, `Text` (for Llama via `AddAlignedTexts`), `Phoneme` (dropped by the config).

## EEG

| Class | Dataset | Hours (≈) | Notes |
|---|---|---|---|
| Kahana2024Penn (PEERS) | https://openneuro.org/datasets/ds004395 | 9,000 (9.6 TB) | fetched whole (`fetch --with-peers`); EGI channel names matched to electrodes.tsv |
| Khan2022Nmt | https://doi.org/10.82901/nemar.nm000181 | 625 | via nemar-py |
| Daly2020Neural | ds002721–ds002725 | 150 | five accessions |
| Zhang2024Chisco | ds005170 | 75 | |
| Kaya2018Large | https://doi.org/10.6084/m9.figshare.c.3917698 | 60 | |
| Grundler2009Task | https://huggingface.co/datasets/jalauer/Gruendler2009 | 25 | `.cnt` read as int32 |
| Cavanagh2019Erps | ds003522 | ≈30 | channel types `n/a` retyped EEG |
| Won2022Eeg | https://doi.org/10.6084/m9.figshare.c.5769449.v1 | ≈30 | MATLAB v7.3 |
| Mishra2021Dataset | ds003751 | ≈20 | 31 of 40 files truncated upstream; leading samples read |

## Known issues

- Split FIF recordings (Ds005241, Ds005261, Ds008017, Ds008725): each split is a timeline, as in UBM's config; reading split-01 also reads split-02, so split-02 data appear twice.
- Apart from `Bel2026PetitListenSmoke`, no class sets `_info`; `storage.py` uses estimated hours for them.
- `download(subjects=[...])` or `<CLASSNAME>_SUBJECTS=a,b,c` (comma-separated) fetches a subset, for tests; caching a study in batches is not supported.
- `smoke_samples.py` holds `Bel2026PetitListenSmoke` (2 runs of one subject) for the smoke test only.
