# Running an experiment with a coding agent

Hand an agent one `experiments/NN-*/README.md` and this file. It needs a Linux node with GPUs, shell access and the credentials in [data.md](data.md#manual-steps).

## Rules

1. Do not change the recipe. Every run config comes from `universal_brain.launch.build_config`; only the arguments of `ubm_controls.run` (devices, batch rule, seed, size) and infrastructure differ. Any other override is a deviation and goes into the experiment's `results.md`.
2. Both arms of a comparison use the same code commit, the same data and the same evaluation settings. If a study fails to load, it is dropped from every arm.
3. Never compare an arm with the paper's absolute numbers; compare arms with each other.
4. Report failures and skipped studies; do not hide them in averages.
5. Do not redistribute data. Downloads stay on the node.

## Procedure

Follow the experiment spec's procedure. Checks per step:

| Step | Check |
|---|---|
| Setup | `setup.sh` prints the GPU count and >250 study classes |
| Credentials | `hf auth whoami` succeeds; manual downloads sit where `python -m ubm_controls.fetch run --devices ... --only NAME` reports them missing |
| Smoke test | `smoke train` prints test losses for eeg, meg and stim; `$UNIVERSAL_BRAIN_DIR/smoke/*/best.ckpt` exists |
| Data | every study in `fetch_status.tsv` ends `cached` or `raw-deleted`; each `MANUAL`, `download-failed`, `prepare-failed` or `raw-kept` is resolved or recorded |
| Cache check | `run prepare` for each arm logs no `Sent N items` line with N > 0 |
| Training | `val/neuro_loss` decreases (W&B logs in the run folder; online with `WANDB_API_KEY`); a crashed run resumes from `last.ckpt` with the same command |
| Evaluation | `eval_logs/status.tsv` has exit code 0 for each task, arm and the dummy |
| Report | `results.md` holds the spec's "Done when" items |

## Known pitfalls

- exca caches failures. After fixing a cause, delete the failed entry under `$NEURALSET_PRESETS_CACHE_FOLDER` or `$UNIVERSAL_BRAIN_DIR/cache`, or the error is returned again.
- A study whose recording count differs from its class's `_info` raises "Dataset ... is corrupted": the download is incomplete, or the class needs updating.
- Timelines and caches are keyed by the study's path; do not move study folders after caching.
- Some neuralfetch studies have no automatic download (e.g. Romani2025Brainform, a MOABB set): `fetch` logs `download-failed` with the folder it expected; place the data there and rerun with `--only`.
- Text features need `sentencepiece` or `tiktoken` (installed by setup) and Llama weights (`hf auth login`).
- An extractor that never sees its event type (e.g. no images in a reduced corpus) raises "No ... found in segment"; with the full corpus this does not occur.
