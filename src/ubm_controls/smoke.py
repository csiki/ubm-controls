"""End-to-end smoke test on two small studies.

The EEG+MEG run config, reduced to Miltiadous2023Dice (EEG, 88 recordings) and
Bel2026PetitListenSmoke (MEG, one subject, 2 runs, audio and text stimuli), xtiny
model, 60 steps. Run folders go to ``$UNIVERSAL_BRAIN_DIR/smoke/``.

    python -m ubm_controls.smoke download
    python -m ubm_controls.smoke prepare
    torchrun --standalone --nproc_per_node 2 -m ubm_controls.smoke train   # or 1 GPU
"""

import argparse
import os
from pathlib import Path

from ubm_controls import run as ubm_run

STUDIES = {"eeg_miltiadous2023dice": "Miltiadous2023Dice",
           "meg_petitlisten": "Bel2026PetitListenSmoke"}


def config(gpus: int) -> dict:
    c = ubm_run.build(["eeg", "meg"], gpus=gpus, batch=8 * gpus, size="xtiny")
    steps = c["data"]["study"]["steps"]
    c["data"]["study"]["steps"] = {key: steps[key] for key in STUDIES}
    for key, name in STUDIES.items():
        c["data"]["study"]["steps"][key]["steps"]["study"]["name"] = name
    sampling = c["data"]["sampling"]
    sampling["subsets"] = {"eeg/extended": ["Miltiadous2023Dice"],
                           "meg/base": ["Bel2026PetitListenSmoke"]}
    sampling["subset_weights"] = {"eeg/extended": 14.19, "meg/base": 5.07}
    sampling.update({"train_samples": 40 * 8 * gpus, "val_samples": 64})
    c["data"]["num_workers"] = 2
    c.update({"n_epochs": 2, "max_steps": 60, "compile_model": False})
    c["callbacks"] = [cb for cb in c["callbacks"] if cb["name"] != "StepCheckpoint"]
    c["callbacks"].append({"name": "StepCheckpoint", "every_n_steps": 20})
    # no image stimuli in these two studies: the DINOv2 extractor would never learn
    # its missing-value shape (the full corpus has images), so it is left out here
    stim = c["brain_model_config"]["tokenizers"]["stim"]["extractor"]
    stim["extractors"] = [e for e in stim["extractors"] if e["name"] != "HuggingFaceImage"]
    folder = Path(c["infra"]["folder"])
    c["infra"]["folder"] = str(folder.parent.parent / "smoke" / folder.name)
    return c


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=("download", "prepare", "train"))
    args = parser.parse_args()
    if args.cmd == "download":
        import neuralset as ns

        for name in STUDIES.values():
            ns.Study.catalog()[name](path=os.environ["NEURALSET_STUDY_FOLDER"]).download()
        return
    c = config(int(os.getenv("WORLD_SIZE", "1")))
    if args.cmd == "prepare":
        ubm_run.experiment(c).data.prepare()
    else:
        xp = ubm_run.experiment(c)
        xp.infra._infra_method.method(xp)


if __name__ == "__main__":
    main()
