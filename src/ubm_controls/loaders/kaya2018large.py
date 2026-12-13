"""Kaya et al. 2018 large motor-imagery EEG dataset (figshare collection 3917698)."""

import logging
import os
import re
import typing as tp
from functools import lru_cache
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.io import loadmat

from neuralfetch import download
from neuralfetch.utils import montage as montage_utils
from neuralset.events import study

logger = logging.getLogger(__name__)

_COLLECTION = "3917698"
#: e.g. ``HaLT-SubjectA-160223-6St-LRHandLegTongue.mat``,
#: ``5F-SubjectA-160408-5St-SGLHand-HFREQ.mat``
_NAME = re.compile(r"^(?P<paradigm>[^-]+)-Subject(?P<subject>[A-Z])-(?P<date>\d{6})-")


@lru_cache(maxsize=2)
def _load_mat(fpath: str) -> tp.Any:
    return loadmat(fpath, squeeze_me=True, struct_as_record=False)["o"]


class Kaya2018Large(study.Study):
    """Large EEG motor-imagery dataset for BCI (Kaya et al. 2018, Sci. Data).

    Experimental Design:
        - Nihon Kohden EEG-1200, 19 EEG channels of the 10-20 system plus A1/A2
          (and X5, the synchronisation channel), 200 Hz (1000 Hz for ``HFREQ``
          files)
        - 13 participants (A-M), 75 recordings of ~50 min
        - Paradigms: ``CLA`` (left/right hand imagery), ``HaLT`` (hands, legs,
          tongue), ``5F`` (five fingers), ``FREEFORM``, ``NoMT`` (no motor task)
        - ~60 h (paper)

    Download Requirements:
        - Open (CC0 on figshare); one figshare article per recording.
          ``download(names=["NoMT", "HaLT-SubjectA"])`` (or ``KAYA2018LARGE_NAMES``)
          restricts the download to files whose name starts with one of the strings.

    Notes:
        - Stimulus rows: changes of the ``marker`` channel (1-6 imagery classes,
          91 inter-session rest, 92 experiment end, 99 initial relaxation),
          ``code`` = marker value, ``duration`` = until the next change.
        - Positions: MNE's ``colin27_1005`` template by name (T3-T6 as T7/T8/P7/P8);
          X5 is typed ``stim`` (not EEG).
    """

    bibtex: tp.ClassVar[str] = """
    @article{kaya2018large,
        title={A large electroencephalographic motor imagery dataset for electroencephalographic brain computer interfaces},
        author={Kaya, Murat and Binli, Mustafa Kemal and Ozbay, Erkan and Yanar, Hilmi and Mishchenko, Yuriy},
        journal={Scientific Data},
        volume={5},
        pages={180211},
        year={2018},
        doi={10.1038/sdata.2018.211}
    }
    """
    url: tp.ClassVar[str] = "https://doi.org/10.6084/m9.figshare.c.3917698"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "19-channel motor-imagery EEG of 13 participants, 75 recordings of ~50 min."
    )

    def _download(
        self, overwrite: bool = False, names: tp.Sequence[str] | None = None
    ) -> None:
        import requests

        if names is None:
            env = os.environ.get("KAYA2018LARGE_NAMES", "")
            names = [n.strip() for n in env.split(",") if n.strip()]
        r = requests.get(
            f"https://api.figshare.com/v2/collections/{_COLLECTION}/articles?page_size=1000",
            timeout=60,
        )
        r.raise_for_status()
        for article in r.json():
            title = article["title"].removeprefix("Experiment ").strip()
            if not _NAME.match(title):
                continue  # scripts and description file
            if names and not any(title.startswith(n) for n in names):
                continue
            download.Figshare(
                study=str(article["id"]), dset_dir=self.path, include=["*.mat"]
            ).download(overwrite=overwrite)

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        files = sorted((self.path / "download").glob("*.mat"))
        if not files:
            raise FileNotFoundError(f"No .mat file in {self.path / 'download'}")
        for fpath in files:
            match = _NAME.match(fpath.name)
            if match is None:
                continue
            yield dict(
                subject=match["subject"],
                session=match["date"],
                task=match["paradigm"],
                recording=fpath.stem,
            )

    def _fpath(self, timeline: dict[str, tp.Any]) -> Path:
        return self.path / "download" / f"{timeline['recording']}.mat"

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.RawArray:
        o = _load_mat(str(self._fpath(timeline)))
        names = [str(n) for n in o.chnames]
        types = ["stim" if n == "X5" else "eeg" for n in names]
        info = mne.create_info(names, float(o.sampFreq), types)
        data = np.asarray(o.data, dtype=np.float64).T
        data[np.array(types) == "eeg"] *= 1e-6  # microvolts
        raw = mne.io.RawArray(data, info, verbose="ERROR")
        montage_utils.set_template_montage(
            raw, aliases={"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
        )
        return raw

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        o = _load_mat(str(self._fpath(timeline)))
        sfreq = float(o.sampFreq)
        marker = np.asarray(o.marker).astype(int)
        change = np.flatnonzero(np.diff(marker, prepend=marker[0] - 1) != 0)
        stops = np.append(change[1:], len(marker))
        codes = marker[change]
        keep = codes != 0
        stim = pd.DataFrame(
            dict(
                type="Stimulus",
                start=change[keep] / sfreq,
                duration=(stops - change)[keep] / sfreq,
                code=codes[keep],
                description=[str(c) for c in codes[keep]],
            )
        )
        loader = study.SpecialLoader(method=self._load_raw, timeline=timeline)
        eeg = pd.DataFrame([dict(type="Eeg", start=0.0, filepath=loader.to_json())])
        return pd.concat([eeg, stim], ignore_index=True)
