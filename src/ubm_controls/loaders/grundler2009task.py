"""Gründler et al. 2009 OCD flanker EEG (PRED+CT d008), from its Hugging Face mirror."""

import logging
import os
import re
import typing as tp

import mne
import numpy as np
import pandas as pd

from neuralfetch import download
from neuralfetch.utils import montage as montage_utils
from neuralset import utils as nutils
from neuralset.events import study

logger = logging.getLogger(__name__)

_FILE = re.compile(r"^(?P<pid>\d+)flankers(?P<ready>_ready)?\.cnt$")


class Grundler2009Task(study.Study):
    """Flanker task EEG of undergraduates with high or low obsessive-compulsive
    symptoms (Gründler et al. 2009, Neuropsychologia 47:1978-1987).

    Experimental Design:
        - Neuroscan SynAmps2, 64 EEG channels + 2 EOG + 1 EKG, 500 Hz (``.cnt``)
        - 46 participants (high / low OCI-R scores), one recording each
        - Letter flanker task (e.g. ``QQOQQ``), response mapping swapped
          between blocks
        - ~25 h (estimate in data_eeg.md); ~7.5 GB

    Download Requirements:
        - Open (PDDL-1.0, PRED+CT accession d008), from the Hugging Face mirror
          ``jalauer/Gruendler2009`` (the PRED+CT link is a OneDrive folder).
          ``download(subjects=["901", ...])`` (or ``GRUNDLER2009TASK_SUBJECTS``)
          restricts the download.

    Notes:
        - When both ``<pid>flankers.cnt`` and ``<pid>flankers_ready.cnt`` exist,
          the raw ``flankers.cnt`` is read.
        - Stimulus rows: the ``.cnt`` annotations (trigger codes, e.g. ``50``
          fixation), ``description`` = code.
        - Positions: MNE's ``colin27_1005`` template by channel name; EOG/EKG
          channels are retyped (not EEG).
        - The ``.cnt`` sample width is not auto-detected on some files (data
          size not divisible by the channel count): read as 32-bit then.
    """

    bibtex: tp.ClassVar[str] = """
    @article{grundler2009task,
        title={Task-related dissociation in ERN amplitude as a function of obsessive--compulsive symptoms},
        author={Gr{\\"u}ndler, Theo OJ and Cavanagh, James F and Figueroa, Christina M and Frank, Michael J and Allen, John JB},
        journal={Neuropsychologia},
        volume={47},
        number={8-9},
        pages={1978--1987},
        year={2009}
    }
    """
    url: tp.ClassVar[str] = "https://huggingface.co/datasets/jalauer/Gruendler2009"
    licence: tp.ClassVar[str] = "PDDL-1.0"
    description: tp.ClassVar[str] = (
        "64-channel flanker-task EEG of 46 undergraduates with high or low OC symptoms."
    )

    def _download(
        self, overwrite: bool = False, subjects: tp.Sequence[str] | None = None
    ) -> None:
        if subjects is None:
            env = os.environ.get("GRUNDLER2009TASK_SUBJECTS", "")
            subjects = [s.strip() for s in env.split(",") if s.strip()]
        include = ["*.md", "*.xlsx", "*.txt", "*.rtf"]
        include += [f"data/{s}flankers*" for s in subjects] if subjects else ["data/*"]
        download.Huggingface(
            org="jalauer", study="Gruendler2009", dset_dir=self.path, include=include
        ).download(overwrite=overwrite)

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        folder = self.path / "download" / "data"
        files = sorted(folder.glob("*.cnt"))
        if not files:
            raise FileNotFoundError(f"No .cnt file in {folder}")
        names = {f.name for f in files}
        for fpath in files:
            match = _FILE.match(fpath.name)
            if match is None:
                continue
            if match["ready"] and f"{match['pid']}flankers.cnt" in names:
                continue  # prefer the raw recording
            yield dict(subject=match["pid"], task="flankers", recording=fpath.stem)

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        fpath = self.path / "download" / "data" / f"{timeline['recording']}.cnt"
        raw = None
        # the header's sample width is inconsistent: auto-detection fails on
        # some files, whose data size matches 4-byte samples
        for data_format in ("auto", "int32", "int16"):
            try:
                with nutils.ignore_all():
                    raw = mne.io.read_raw_cnt(
                        fpath, data_format=data_format, preload=False, verbose="ERROR"
                    )
                break
            except RuntimeError:
                continue
        if raw is None:
            raise RuntimeError(f"Cannot read {fpath}")
        retype = {}
        for name in raw.ch_names:
            low = name.lower()
            if "eog" in low or low.startswith(("heo", "veo")):
                retype[name] = "eog"
            elif "ekg" in low or "ecg" in low:
                retype[name] = "ecg"
            elif low in ("trigger", "status"):
                retype[name] = "stim"
        if retype:
            raw.set_channel_types(retype, verbose="ERROR", on_unit_change="ignore")
        montage_utils.set_template_montage(
            raw, aliases={"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
        )
        return raw

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        raw = self._load_raw(timeline)
        ann = raw.annotations
        loader = study.SpecialLoader(method=self._load_raw, timeline=timeline)
        eeg = pd.DataFrame([dict(type="Eeg", start=0.0, filepath=loader.to_json())])
        if not len(ann):
            return eeg
        desc = [str(d) for d in ann.description]
        codes = pd.to_numeric(pd.Series(desc), errors="coerce")
        stim = pd.DataFrame(
            dict(
                type="Stimulus",
                start=np.asarray(ann.onset, float),
                duration=np.clip(np.asarray(ann.duration, float), 0, None),
                description=desc,
                code=codes.fillna(-100).astype("int64"),
            )
        )
        return pd.concat([eeg, stim], ignore_index=True)
