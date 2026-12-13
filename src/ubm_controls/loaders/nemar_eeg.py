"""EEG datasets of UBM's ``eeg.yaml`` (extended pool) read from their NEMAR BIDS
conversion."""

import typing as tp
from pathlib import Path

from neuralfetch import download

from ._common import TolerantBidsEeg, subjects_from_env


class Khan2022Nmt(TolerantBidsEeg):
    """NMT scalp EEG: clinical routine EEG of normal and abnormal recordings from
    Pakistan (Khan et al. 2022), read from NEMAR's BIDS conversion (nm000181).

    Experimental Design:
        - 19 EEG channels of the 10-20 system plus A1/A2, EDF, 200 Hz
        - 2,417 recordings (2,052 BIDS participant folders on NEMAR), task ``clinical``
        - ~625 h (paper); 13.4 GB (Zenodo ``NMT.zip``)

    Download Requirements:
        - Open, CC BY-SA 4.0 (NEMAR) / CC-BY-4.0 (Zenodo record 10909103).
          ``download(subjects=["0001", ...])`` or ``KHAN2022NMT_SUBJECTS`` restricts
          the download to some participants (``nemar-py``).

    Notes:
        - Positions: MNE's ``colin27_1005`` template by channel name (T3/T4/T5/T6
          as T7/T8/P7/P8); no digitization is released.
        - The normal/abnormal label of the Zenodo release is not in the NEMAR
          conversion's ``participants.tsv`` and is not emitted; no events.
    """

    bibtex: tp.ClassVar[str] = """
    @article{khan2022nmt,
        title={The NMT scalp EEG dataset: an open-source annotated dataset of healthy and pathological EEG recordings for predictive modeling},
        author={Khan, Hassan Aqeel and others},
        journal={Frontiers in Neuroscience},
        year={2022},
        doi={10.3389/fnins.2021.755817}
    }
    """
    url: tp.ClassVar[str] = "https://doi.org/10.82901/nemar.nm000181"
    licence: tp.ClassVar[str] = "CC-BY-SA-4.0"
    description: tp.ClassVar[str] = (
        "2,417 clinical 10-20 EEG recordings, normal and abnormal (NMT)."
    )
    NEMAR_DATASET_ID: tp.ClassVar[str] = "nm000181"
    NEMAR_VERSION: tp.ClassVar[str | None] = "1.0.0"
    requirements: tp.ClassVar[tuple[str, ...]] = ("mne-bids>=0.19", "nemar-py>=0.3.1")

    def _download(
        self, overwrite: bool = False, subjects: tp.Sequence[str] | None = None
    ) -> None:
        if subjects is None:
            subjects = subjects_from_env("KHAN2022NMT_SUBJECTS")
        if not subjects:
            download.Nemar(
                study=self.NEMAR_DATASET_ID,
                dset_dir=self.path,
                version=self.NEMAR_VERSION,
            ).download(overwrite=overwrite)
            return
        import nemar  # type: ignore[import-not-found]

        target = Path(self.path) / "download" / self.NEMAR_DATASET_ID
        target.mkdir(parents=True, exist_ok=True)
        nemar.download(
            dataset=self.NEMAR_DATASET_ID,
            tag=self.NEMAR_VERSION,
            target_dir=target,
            subject=[str(s).removeprefix("sub-") for s in subjects],
            trust_existing=not overwrite,
        )
