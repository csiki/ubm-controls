"""Won et al. 2022 RSVP and P300 speller EEG dataset (figshare collection 5769449)."""

import os
import typing as tp
from functools import lru_cache
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from neuralfetch import download
from neuralset.events import study

_COLLECTION = "5769449"
_SFREQ = 512.0


def _h5(fpath: str) -> tp.Any:
    import h5py

    return h5py.File(fpath, "r")


def _string(f: tp.Any, ref: tp.Any) -> str:
    return "".join(chr(int(c)) for c in np.asarray(f[ref]).ravel())


@lru_cache(maxsize=4)
def _montage(fpath: str) -> mne.channels.DigMontage:
    """Digitized positions (Polhemus, centimetres) with their fiducials."""
    with _h5(fpath) as f:
        labels = [_string(f, r) for r in f["senloc/labels"][:, 0]]
        pos = np.asarray(f["senloc/electrodes_pos"]).T * 1e-2  # (n, 3), cm -> m
    points = dict(zip(labels, pos))
    return mne.channels.make_dig_montage(
        ch_pos={k: v for k, v in points.items() if k not in ("LA", "RA", "Nasion")},
        nasion=points["Nasion"],
        lpa=points["LA"],
        rpa=points["RA"],
        coord_frame="unknown",
    )


class Won2022Eeg(study.Study):
    """EEG dataset for RSVP and P300 speller brain-computer interfaces
    (Won et al. 2022, Sci. Data 9:388).

    Experimental Design:
        - BioSemi ActiveTwo, 32 channels of the 10-20 system, 512 Hz, with
          per-participant Polhemus electrode digitization
        - 55 participants, one MATLAB v7.3 file each (~265 MB; 13.7 GB in total)
        - Blocks, one timeline each: ``rsvp`` (1 run), P300 speller ``train``
          (2 runs) and ``test`` (4 runs), resting state ``restopen`` and
          ``restclose`` (3 x ~2.3 min each)

    Download Requirements:
        - Open (CC0 on figshare), one article per participant.
          ``download(subjects=["s01", ...])`` (or ``WON2022EEG_SUBJECTS``)
          restricts the download.

    Notes:
        - Stimulus rows: onsets of the ``markers_target`` channel (1: target,
          2: non-target), ``code`` = marker value.
        - Positions: the participant's digitization (``senloc``), moved to MNE's
          head frame through its nasion / LA / RA fiducials.
        - The BIDS zip of the same collection (9.8 GB, one file) is not used.
    """

    bibtex: tp.ClassVar[str] = """
    @article{won2022eeg,
        title={EEG Dataset for RSVP and P300 Speller Brain-Computer Interfaces},
        author={Won, Kyungho and Kwon, Moonyoung and Ahn, Minkyu and Jun, Sung Chan},
        journal={Scientific Data},
        volume={9},
        pages={388},
        year={2022},
        doi={10.1038/s41597-022-01509-w}
    }
    """
    url: tp.ClassVar[str] = "https://doi.org/10.6084/m9.figshare.c.5769449.v1"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "32-channel EEG of 55 participants in RSVP and P300 speller BCI tasks and rest."
    )

    def _download(
        self, overwrite: bool = False, subjects: tp.Sequence[str] | None = None
    ) -> None:
        import requests

        if subjects is None:
            env = os.environ.get("WON2022EEG_SUBJECTS", "")
            subjects = [s.strip() for s in env.split(",") if s.strip()]
        r = requests.get(
            f"https://api.figshare.com/v2/collections/{_COLLECTION}/articles?page_size=1000",
            timeout=60,
        )
        r.raise_for_status()
        for article in r.json():
            files = requests.get(
                f"https://api.figshare.com/v2/articles/{article['id']}/files", timeout=60
            ).json()
            names = [f["name"] for f in files]
            if not any(n.endswith(".mat") for n in names):
                continue  # BIDS zip, questionnaire
            if subjects and not any(f"{s}.mat" in names for s in subjects):
                continue
            download.Figshare(
                study=str(article["id"]), dset_dir=self.path, include=["*.mat"]
            ).download(overwrite=overwrite)

    def _fpath(self, timeline: dict[str, tp.Any]) -> Path:
        return self.path / "download" / f"{timeline['subject']}.mat"

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        files = sorted((self.path / "download").glob("s*.mat"))
        if not files:
            raise FileNotFoundError(f"No s*.mat file in {self.path / 'download'}")
        for fpath in files:
            with _h5(str(fpath)) as f:
                yield dict(subject=fpath.stem, task="rsvp", run=1)
                for task in ("train", "test"):
                    for k in range(f[task].shape[0]):
                        yield dict(subject=fpath.stem, task=task, run=k + 1)
                for k in range(f["rest"].shape[0]):
                    for state in ("open", "close"):
                        yield dict(subject=fpath.stem, task=f"rest{state}", run=k + 1)

    def _block(self, f: tp.Any, timeline: dict[str, tp.Any]) -> tuple[tp.Any, str]:
        task, k = timeline["task"], int(timeline["run"]) - 1
        if task == "rsvp":
            return f["RSVP"], "data"
        if task.startswith("rest"):
            return f[f["rest"][k, 0]], task.removeprefix("rest")
        return f[f[task][k, 0]], "data"

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.RawArray:
        fpath = str(self._fpath(timeline))
        with _h5(fpath) as f:
            block, key = self._block(f, timeline)
            data = np.asarray(block[key], dtype=np.float64).T * 1e-6  # microvolts
            labels = [_string(f, r) for r in f["RSVP/chanlocs/labels"][:, 0]]
        info = mne.create_info(labels, _SFREQ, "eeg")
        raw = mne.io.RawArray(data, info, verbose="ERROR")
        raw.set_montage(_montage(fpath), on_missing="ignore", verbose="ERROR")
        return raw

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        loader = study.SpecialLoader(method=self._load_raw, timeline=timeline)
        eeg = pd.DataFrame([dict(type="Eeg", start=0.0, filepath=loader.to_json())])
        if timeline["task"].startswith("rest"):
            return eeg
        with _h5(str(self._fpath(timeline))) as f:
            block, _ = self._block(f, timeline)
            marker = np.asarray(block["markers_target"]).ravel().astype(int)
        onsets = np.flatnonzero((marker != 0) & (np.diff(marker, prepend=0) != 0))
        stim = pd.DataFrame(
            dict(
                type="Stimulus",
                start=onsets / _SFREQ,
                duration=0.0,
                code=marker[onsets],
                description=np.where(marker[onsets] == 1, "target", "nontarget"),
            )
        )
        return pd.concat([eeg, stim], ignore_index=True)
