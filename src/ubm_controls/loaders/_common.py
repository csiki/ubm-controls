"""Shared pieces of the ubm_controls.loaders studies: an OpenNeuro S3 download restricted to
one BIDS datatype (and optionally to some subjects), and MNE-BIDS study bases that
tolerate the sidecar and events quirks of community OpenNeuro deposits.

Not a study module (leading underscore): neuralset's study scan skips it.
"""

import json
import logging
import os
import re
import typing as tp
from pathlib import Path, PurePosixPath

import mne
import numpy as np
import pandas as pd

from neuralfetch import download
from neuralfetch.bids import BidsEeg, BidsMeg
from neuralfetch.utils import montage as montage_utils
from neuralset import utils as nutils
from neuralset.events import study

logger = logging.getLogger(__name__)

#: Entity fragments of recordings without a participant in the scanner (empty
#: room, noise) or of MaxFilter auxiliaries; matched case-insensitively on the
#: dataset-relative path.
NOISE_PATTERNS: tuple[str, ...] = (
    "sub-emptyroom",
    "task-noise",
    "task-emptyroom",
    "task-empty",
    "acq-crosstalk",
    "acq-calibration",
)

#: Event columns that must not collide with timeline keys (Study._load_one raises
#: when an events column and a timeline key disagree).
_RESERVED_COLUMNS = (
    "subject",
    "session",
    "task",
    "run",
    "acquisition",
    "file_split",
    "split",
    "extension",
    "bids_root",
    "site",
    "timeline",
    "study",
    "index",
    "Index",
)


class OpenneuroS3(download.S3):
    """Anonymous download of one OpenNeuro dataset from its public S3 mirror
    (``s3://openneuro.org/<accession>``), restricted to:

    - the root files (``dataset_description.json``, ``participants.tsv``,
      ``task-*_<suffix>.json`` ...);
    - the folders ``sub-*/[ses-*/]<datatype>/`` of the given ``datatypes``,
      without ``derivatives/``, ``sourcedata/``, ``anat/`` or any other modality;
    - optionally the given ``subjects`` (BIDS labels without ``sub-``, or
      ``<label>/ses-<session>`` for one session of a participant), so that
      very large deposits (PEERS: 9.6 TB) can be fetched in parts. Re-running
      with more subjects skips the files already on disk.

    Files whose path matches one of ``skip_patterns`` (case-insensitive substring)
    are not downloaded, by default the empty-room / noise recordings and MaxFilter
    calibration files (:data:`NOISE_PATTERNS`).

    Unlike :class:`neuralfetch.download.Openneuro`, an interrupted or extended
    download resumes in place (existing files are skipped).
    """

    bucket: str = "openneuro.org"
    datatypes: list[str] = ["meg"]
    subjects: list[str] = []
    skip_patterns: list[str] = list(NOISE_PATTERNS)
    #: dataset-relative path prefixes downloaded as well (e.g. ``stimuli/``)
    extra_prefixes: list[str] = []

    def model_post_init(self, log__: tp.Any) -> None:
        if not self.prefix:
            self.prefix = f"{self.study}/"
        super().model_post_init(log__)

    def _selection_marker(self) -> str:
        return json.dumps(
            {
                "datatypes": sorted(self.datatypes),
                "subjects": sorted(self.subjects),
                "skip": sorted(self.skip_patterns),
                "extra": sorted(self.extra_prefixes),
            }
        )

    def _selects(self, relpath: tp.Any) -> bool:
        rel = str(relpath).strip("/")
        parts = PurePosixPath(rel).parts
        if not parts:
            return False
        lowered = rel.lower()
        if any(p.lower() in lowered for p in self.skip_patterns):
            return False
        if len(parts) == 1:  # root sidecars
            return not parts[0].startswith(".")
        if any(rel.startswith(p) for p in self.extra_prefixes):
            return True
        if not parts[0].startswith("sub-"):
            return False
        if self.subjects:
            # "<label>" selects a participant, "<label>/ses-<x>" one of its sessions
            subject = parts[0].removeprefix("sub-")
            session = f"{subject}/{parts[1]}" if len(parts) > 2 else None
            if subject not in self.subjects and session not in self.subjects:
                return False
        inner = parts[1:]
        if inner and inner[0].startswith("ses-"):
            inner = inner[1:]
        return len(inner) >= 2 and inner[0] in self.datatypes


def subjects_from_env(name: str) -> list[str]:
    """Subjects listed (comma-separated) in the environment variable ``name``."""
    value = os.environ.get(name, "")
    return [s.strip().removeprefix("sub-") for s in value.split(",") if s.strip()]


class _OpenneuroS3Mixin:
    """``_download`` from the OpenNeuro S3 mirror, one datatype only.

    ``download(subjects=[...])`` restricts the download to some participants
    (also read from the ``<CLASSNAME>_SUBJECTS`` environment variable, comma
    separated, when not passed); a later call with more subjects completes it.
    Datasets split over several accessions (``dataset_names``) land in one folder
    per accession under ``download/``.
    """

    path: Path
    dataset_name: tp.ClassVar[str]
    dataset_names: tp.ClassVar[tuple[str, ...]] = ()
    BIDS_DATATYPE: tp.ClassVar[str]
    nworkers: tp.ClassVar[int] = 8
    #: dataset-relative prefixes downloaded beside the recordings (stimuli)
    EXTRA_PREFIXES: tp.ClassVar[tuple[str, ...]] = ()

    def _download(
        self, overwrite: bool = False, subjects: tp.Sequence[str] | None = None
    ) -> None:
        if subjects is None:
            subjects = subjects_from_env(f"{type(self).__name__.upper()}_SUBJECTS")
        names = self.dataset_names or (self.dataset_name,)
        for name in names:
            kwargs: dict[str, tp.Any] = {}
            if len(names) > 1:
                (self.path / "download").mkdir(parents=True, exist_ok=True)
                kwargs["output_dir"] = self.path / "download" / name
            dl = OpenneuroS3(
                study=name,
                dset_dir=self.path,
                datatypes=[self.BIDS_DATATYPE],
                subjects=[str(s).removeprefix("sub-") for s in subjects],
                nworkers=self.nworkers,
                extra_prefixes=list(self.EXTRA_PREFIXES),
                **kwargs,
            )
            dl.download(overwrite=overwrite)


#: Shortest recording kept (s): UBM's ``min_recording`` (0.1 Hz highpass FIR).
MIN_SECONDS = 33.0


def _eeglab_samples(fpath: Path) -> tuple[int, int, float]:
    """``(samples on disk, samples announced, sfreq)`` of an EEGLAB ``.set``
    whose data sit in a separate float32 ``.fdt`` file (samples on disk ==
    announced otherwise, or when the header is unreadable: -1)."""
    fdt = fpath.with_suffix(".fdt")
    try:
        with nutils.ignore_all():
            raw = mne.io.read_raw_eeglab(fpath, preload=False, verbose="ERROR")
    except Exception:  # noqa: BLE001
        return -1, -1, 0.0
    n_ch, n_times, sfreq = len(raw.ch_names), raw.n_times, raw.info["sfreq"]
    if not fdt.exists():
        return n_times, n_times, sfreq
    return min(n_times, fdt.stat().st_size // (4 * n_ch)), n_times, sfreq


def read_truncated_eeglab(fpath: Path) -> mne.io.BaseRaw:
    """The complete samples of an EEGLAB recording whose ``.fdt`` was uploaded
    truncated (31 of 40 DENS recordings on OpenNeuro): EEGLAB stores the
    channels of each sample contiguously (float32, microvolts), so the file's
    first ``size // (4 * n_channels)`` samples are intact."""
    with nutils.ignore_all():
        header = mne.io.read_raw_eeglab(fpath, preload=False, verbose="ERROR")
    n_ch = len(header.ch_names)
    n_avail, _, _ = _eeglab_samples(fpath)
    data = np.fromfile(fpath.with_suffix(".fdt"), dtype="<f4", count=n_avail * n_ch)
    data = data.reshape(n_avail, n_ch).T.astype(np.float64) * 1e-6
    raw = mne.io.RawArray(data, header.info, verbose="ERROR")
    return raw


def _is_noise(path: str | Path) -> bool:
    lowered = str(path).lower()
    return any(p in lowered for p in NOISE_PATTERNS)


class _TolerantBidsMixin:
    """Overrides shared by the MEG and EEG bases below (left of the BIDS base).

    - Recordings of an empty room / noise, MaxFilter auxiliaries and files under
      ``derivatives`` are not timelines; neither are files a partial download
      did not fetch.
    - The device row starts at ``"auto"`` (``first_samp / sfreq``), so FIF files
      with ``first_samp > 0`` load; BIDS onsets are shifted onto that axis.
    - ``events.tsv`` rows become ``Stimulus`` rows with numeric onsets and
      non-negative durations; rows without an onset are dropped, columns that
      would collide with timeline keys are dropped and other object columns are
      cast to strings (parquet cache). An unreadable events file only drops the
      stimuli, with a warning.
    - ``read_raw_bids`` failures (sidecars disagreeing with the file, malformed
      ``participants.tsv`` ...) fall back to ``mne.io.read_raw`` with the
      channel types and bad channels of ``channels.tsv``.
    """

    path: Path
    BIDS_SUFFIX: tp.ClassVar[str]
    #: extra case-insensitive path fragments to skip, per study
    SKIPPED: tp.ClassVar[tuple[str, ...]] = ()
    #: ``events.tsv`` onsets and durations in samples, not seconds (DENS)
    EVENTS_IN_SAMPLES: tp.ClassVar[bool] = False

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for tl in super().iter_timelines():  # type: ignore[misc]
            fpath = Path(self._get_bids_path(tl).fpath)  # type: ignore[attr-defined]
            rel = str(fpath)
            if _is_noise(rel) or "derivatives" in fpath.parts:
                continue
            if any(s.lower() in rel.lower() for s in self.SKIPPED):
                continue
            if not fpath.exists():
                continue
            if fpath.suffix == ".set":
                n_avail, n_times, sfreq = _eeglab_samples(fpath)
                if n_avail < n_times:
                    logger.warning(
                        "Truncated EEGLAB data %s: %d of %d samples", fpath, n_avail, n_times
                    )
                if n_avail < 0 or n_avail < MIN_SECONDS * sfreq:
                    continue
            yield tl

    # -- raw ---------------------------------------------------------------

    def _plain_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        bp = self._get_bids_path(timeline)  # type: ignore[attr-defined]
        fpath = Path(bp.fpath)
        kwargs: dict[str, tp.Any] = {}
        if fpath.suffix == ".fif":
            kwargs["allow_maxshield"] = True
        elif fpath.suffix == ".ds":
            kwargs["clean_names"] = True
        with nutils.ignore_all():
            raw = mne.io.read_raw(fpath, verbose="ERROR", **kwargs)
        self._apply_channels_tsv(raw, fpath)
        return raw

    def _apply_channels_tsv(self, raw: mne.io.BaseRaw, fpath: Path) -> None:
        """Channel types (never of MEG sensors) and bad channels of the recording's
        ``channels.tsv``, matched by name."""
        stem = fpath.name[: -len(fpath.suffix)].removesuffix("_" + self.BIDS_SUFFIX)
        channels_tsv = fpath.parent / (stem + "_channels.tsv")
        if channels_tsv.exists():
            try:
                ch_df = pd.read_csv(channels_tsv, sep="\t")
                ch_set = set(raw.ch_names)
                type_map = self._BIDS_CH_TYPE_MAP  # type: ignore[attr-defined]
                mapping = {
                    str(n): type_map[str(t).upper()]
                    for n, t in zip(ch_df["name"], ch_df["type"])
                    if str(n) in ch_set and str(t).upper() in type_map
                }
                # never retype MEG sensors from a sidecar
                meg = set(mne.pick_types(raw.info, meg=True, ref_meg=True, exclude=[]))
                mapping = {
                    k: v
                    for k, v in mapping.items()
                    if raw.ch_names.index(k) not in meg
                }
                if mapping:
                    raw.set_channel_types(mapping, verbose="ERROR", on_unit_change="ignore")
                if "status" in ch_df:
                    bad = ch_df["name"][ch_df["status"].astype(str).str.lower() == "bad"]
                    raw.info["bads"] = [str(n) for n in bad if str(n) in ch_set]
            except Exception as error:  # noqa: BLE001
                logger.warning("Ignoring %s: %s", channels_tsv, error)

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        fpath = Path(self._get_bids_path(timeline).fpath)  # type: ignore[attr-defined]
        if fpath.suffix == ".set":
            n_avail, n_times, _ = _eeglab_samples(fpath)
            if 0 <= n_avail < n_times:
                raw = read_truncated_eeglab(fpath)
                self._apply_channels_tsv(raw, fpath)
                return self._fix_raw(raw, timeline)
        try:
            raw = super()._load_raw(timeline)  # type: ignore[misc]
        except Exception as error:  # noqa: BLE001  (any sidecar parsing failure)
            logger.warning(
                "%s: read_raw_bids failed for %s (%s); reading the file alone",
                type(self).__name__,
                timeline,
                error,
            )
            raw = self._plain_raw(timeline)
        return self._fix_raw(raw, timeline)

    def _fix_raw(
        self, raw: mne.io.BaseRaw, timeline: dict[str, tp.Any]
    ) -> mne.io.BaseRaw:
        return raw

    # -- events --------------------------------------------------------------

    def _find_events_tsv(self, data_fpath: Path) -> Path | None:
        """The BIDS sidecar, else one whose name differs only in case (DENS:
        ``task-Emotion_eeg.set`` beside ``task-emotion_events.tsv``)."""
        found = super()._find_events_tsv(data_fpath)  # type: ignore[misc]
        if found is not None:
            return found
        stem = re.sub(r"_[a-zA-Z]+$", "", data_fpath.name.split(".")[0]).lower()
        for candidate in data_fpath.parent.glob("*_events.tsv"):
            if candidate.name.lower() == stem + "_events.tsv":
                return candidate
        return None

    def _first_time(self, fpath: Path) -> float:
        try:
            return self._raw_first_time(fpath)  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            return 0.0

    def _clean_bids_events(self, events_tsv: Path) -> pd.DataFrame:
        df = nutils.read_bids_events(events_tsv)
        df = df.loc[:, ~df.columns.duplicated()]
        if "trial_type" in df.columns and "description" in df.columns:
            df = df.rename(columns={"description": "event_description"})
        rename = {"onset": "start", "trial_type": "description", "stim_file": "filepath"}
        df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
        if df.empty or "start" not in df:
            return pd.DataFrame()
        df = df.drop(columns=[c for c in _RESERVED_COLUMNS if c in df.columns])
        df["start"] = pd.to_numeric(df["start"], errors="coerce")
        df = df.loc[np.isfinite(df["start"].astype(float))].copy()
        if "duration" in df:
            dur = pd.to_numeric(df["duration"], errors="coerce").fillna(0.0)
            df["duration"] = dur.clip(lower=0.0)
        else:
            df["duration"] = 0.0
        if "description" in df:
            df["description"] = df["description"].map(_label)
        if "filepath" in df:  # stimulus files are not downloaded
            df = df.rename(columns={"filepath": "stim_file"})
        for col in df.columns:
            if col in ("start", "duration", "type"):
                continue
            if df[col].dtype == object:
                df[col] = df[col].map(_label)
        if "code" in df:
            code = pd.to_numeric(df["code"], errors="coerce")
            if code.notna().all() and (code == code.round()).all():
                df["code"] = code.astype("int64")
            else:
                df = df.rename(columns={"code": "code_raw"})
        df["type"] = "Stimulus"
        return df.reset_index(drop=True)

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        bp = self._get_bids_path(timeline)  # type: ignore[attr-defined]
        fpath = Path(bp.fpath)
        if not fpath.exists():
            raise FileNotFoundError(f"File {fpath} not found.")
        device_row = pd.DataFrame(
            [
                dict(
                    type=self.device,  # type: ignore[attr-defined]
                    start="auto",
                    filepath=self._device_filepath(timeline, fpath),  # type: ignore[attr-defined]
                )
            ]
        )
        events_tsv = self._find_events_tsv(fpath)  # type: ignore[attr-defined]
        if events_tsv is None:
            return device_row
        try:
            stim = self._clean_bids_events(events_tsv)
        except Exception as error:  # noqa: BLE001
            logger.warning("Ignoring unreadable %s: %s", events_tsv, error)
            return device_row
        if stim.empty:
            return device_row
        if self.EVENTS_IN_SAMPLES:
            sfreq = self._load_raw(timeline).info["sfreq"]
            stim["start"] = stim["start"] / sfreq
            stim["duration"] = stim["duration"] / sfreq
        stim["start"] = stim["start"] + self._first_time(fpath)
        return pd.concat([device_row, stim], ignore_index=True)


def _label(value: tp.Any) -> tp.Any:
    """String form of a categorical value: ``11.0`` -> ``"11"``, NaN -> ``""``."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


class TolerantBidsMeg(_TolerantBidsMixin, BidsMeg, register=False):
    """BIDS MEG base: :class:`_TolerantBidsMixin` plus, for KIT recordings, the
    head digitization and ``dev_head_t`` of the BIDS marker / head-shape sidecars
    (:func:`neuralfetch.utils.montage.set_kit_digitization`)."""

    ON_CH_MISMATCH: tp.ClassVar[str] = "warn"

    def _fix_raw(
        self, raw: mne.io.BaseRaw, timeline: dict[str, tp.Any]
    ) -> mne.io.BaseRaw:
        fpath = Path(self._get_bids_path(timeline).fpath)
        if fpath.suffix.lower() in (".con", ".sqd") and np.allclose(
            raw.info["dev_head_t"]["trans"], np.eye(4)
        ):
            montage_utils.set_kit_digitization(raw, fpath)
        return raw


#: Standard montages tried, by channel-name overlap, for EEG recordings without
#: positions.
_CANDIDATE_MONTAGES = (
    "GSN-HydroCel-129",
    "GSN-HydroCel-128",
    "GSN-HydroCel-257",
    "GSN-HydroCel-256",
    "GSN-HydroCel-65_1.0",
    "GSN-HydroCel-64_1.0",
    "GSN-HydroCel-32",
    "biosemi256",
    "biosemi128",
    "biosemi64",
    "biosemi32",
    "biosemi16",
    "easycap-M1",
    "easycap-M10",
    "EGI_256",
)


#: Old 10-20 names absent from ``colin27_1005`` -> their 10-10 names.
_OLD_1020 = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


def has_eeg_positions(raw: mne.io.BaseRaw) -> bool:
    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    if not len(picks):
        return False
    locs = np.array([raw.info["chs"][i]["loc"][:3] for i in picks])
    ok = np.isfinite(locs).all(axis=1) & (np.abs(locs).sum(axis=1) > 0)
    return bool(ok.mean() >= 0.5)


_UNIT_METERS = {"m": 1.0, "cm": 1e-2, "mm": 1e-3}


def _norm_name(name: str) -> str:
    """Channel name without the ``EEG `` prefix or ``-REF`` suffix, lower case."""
    name = re.sub(r"^eeg[ _]", "", name.strip(), flags=re.I)
    return re.sub(r"[-_ ](ref|le|ar)$", "", name, flags=re.I).lower()


def apply_bids_electrodes(raw: mne.io.BaseRaw, fpath: Path) -> bool:
    """Set the EEG positions of ``raw`` from the BIDS ``*_electrodes.tsv`` /
    ``*_coordsystem.json`` beside ``fpath`` when ``read_raw_bids`` could not
    (channel names of the file differing from the sidecar's, e.g. ``EEG E1`` vs
    ``E1`` in PEERS EDF files). Names are matched without ``EEG `` prefixes or
    ``-REF`` suffixes, case-insensitively. With the anatomical landmarks of the
    coordinate system, MNE moves the positions to its head frame through them;
    without, positions of a ``CapTrak`` system are taken as head-frame ones and
    other systems are left out. Returns whether positions were set."""
    folder = fpath.parent
    prefix = fpath.name.split("_task-")[0]
    tables = sorted(folder.glob(f"{prefix}*_electrodes.tsv")) or sorted(
        folder.glob("*_electrodes.tsv")
    )
    if not tables:
        return False
    table = tables[0]
    coords = sorted(folder.glob(table.name.replace("_electrodes.tsv", "_coordsystem.json")))
    coords = coords or sorted(folder.glob("*_coordsystem.json"))
    meta: dict[str, tp.Any] = {}
    if coords:
        try:
            meta = json.loads(coords[0].read_text("utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            meta = {}
    try:
        df = pd.read_csv(table, sep="\t", encoding="utf-8-sig")
        xyz = df[["x", "y", "z"]].apply(pd.to_numeric, errors="coerce")
    except Exception:  # noqa: BLE001
        return False
    unit = _UNIT_METERS.get(str(meta.get("EEGCoordinateUnits", "m")), 1.0)
    by_name = {
        _norm_name(str(n)): row.to_numpy(float) * unit
        for n, (_, row) in zip(df["name"], xyz.iterrows())
        if np.isfinite(row.to_numpy(float)).all()
    }
    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    ch_pos = {
        raw.ch_names[i]: by_name[_norm_name(raw.ch_names[i])]
        for i in picks
        if _norm_name(raw.ch_names[i]) in by_name
    }
    if len(ch_pos) < 0.5 * max(len(picks), 1):
        return False
    landmarks = {k.lower(): v for k, v in (meta.get("AnatomicalLandmarkCoordinates") or {}).items()}
    lm_unit = _UNIT_METERS.get(
        str(meta.get("AnatomicalLandmarkCoordinateUnits", meta.get("EEGCoordinateUnits", "m"))), 1.0
    )
    nas = next((landmarks[k] for k in ("nas", "nasion", "nz") if k in landmarks), None)
    lpa, rpa = landmarks.get("lpa"), landmarks.get("rpa")
    if nas is not None and lpa is not None and rpa is not None:
        montage = mne.channels.make_dig_montage(
            ch_pos=ch_pos,
            nasion=np.asarray(nas, float) * lm_unit,
            lpa=np.asarray(lpa, float) * lm_unit,
            rpa=np.asarray(rpa, float) * lm_unit,
            coord_frame="unknown",
        )
    elif str(meta.get("EEGCoordinateSystem", "")).lower() == "captrak":
        montage = mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame="head")
    else:
        return False
    raw.set_montage(montage, on_missing="ignore", verbose="ERROR")
    return True


def ensure_eeg_montage(raw: mne.io.BaseRaw) -> str:
    """Give ``raw``'s EEG channels positions when the file and sidecars carry none.

    Names matching the 10-05 system take MNE's realistic ``colin27_1005`` template
    (:func:`neuralfetch.utils.montage.set_template_montage`); otherwise the standard
    montage (EGI HydroCel, BioSemi, EasyCap numbered) sharing most channel names is
    used. Returns the montage applied (``"recording"`` when positions were present,
    ``""`` when none matched)."""
    if has_eeg_positions(raw):
        return "recording"
    names = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True, exclude=[])]
    if not names:
        return ""
    lower = {n.lower() for n in names}
    colin = mne.channels.make_standard_montage("colin27_1005").ch_names
    known = {c.lower() for c in colin} | {"cb1", "cb2"} | {a.lower() for a in _OLD_1020}
    overlap = len(lower & known)
    best, best_n = "", 0
    for candidate in _CANDIDATE_MONTAGES:
        try:
            chs = mne.channels.make_standard_montage(candidate).ch_names
        except ValueError:
            continue
        n = len(lower & {c.lower() for c in chs})
        if n > best_n:
            best, best_n = candidate, n
    if overlap >= best_n and overlap >= 0.5 * len(names):
        montage_utils.set_template_montage(raw, aliases=_OLD_1020)
        return "colin27_1005"
    if best and best_n >= 0.5 * len(names):
        raw.set_montage(best, match_case=False, on_missing="ignore", verbose="ERROR")
        return best
    return ""


class TolerantBidsEeg(_TolerantBidsMixin, BidsEeg, register=False):
    """BIDS EEG base: :class:`_TolerantBidsMixin` plus a standard montage for
    recordings that ship no electrode positions (:func:`ensure_eeg_montage`).
    Channels typed as EEG by MNE but named as auxiliaries (``EOG``, ``ECG``,
    ``EMG``, ``Status``, ...) are retyped so that ``picks=[eeg]`` skips them."""

    ON_CH_MISMATCH: tp.ClassVar[str] = "warn"
    _AUX = re.compile(r"^(h?eog|v?eog|[hv]eog.*|eog.*|ecg.*|ekg.*|emg.*|status|trig.*|stim.*|resp.*|gsr.*|misc.*|x\d*|y\d*|z\d*|acc.*|aux.*|photo.*|audio.*|sound.*|button.*)$", re.I)

    def _fix_raw(
        self, raw: mne.io.BaseRaw, timeline: dict[str, tp.Any]
    ) -> mne.io.BaseRaw:
        retype: dict[str, str] = {}
        if not len(mne.pick_types(raw.info, eeg=True, exclude=[])):
            # channels.tsv typed "n/a" or "MISC": read_raw_bids leaves no EEG
            # channel; scalp channels are those not named as auxiliaries
            misc = [
                raw.ch_names[i]
                for i in mne.pick_types(raw.info, misc=True, exclude=[])
                if not self._AUX.match(raw.ch_names[i].strip())
            ]
            if misc:
                raw.set_channel_types(
                    dict.fromkeys(misc, "eeg"), verbose="ERROR", on_unit_change="ignore"
                )
        for i in mne.pick_types(raw.info, eeg=True, exclude=[]):
            name = raw.ch_names[i]
            if self._AUX.match(name.strip()):
                low = name.lower()
                kind = (
                    "eog"
                    if "eog" in low
                    else "ecg"
                    if ("ecg" in low or "ekg" in low)
                    else "emg"
                    if "emg" in low
                    else "stim"
                    if low.startswith(("status", "trig", "stim"))
                    else "misc"
                )
                retype[name] = kind
        if retype:
            raw.set_channel_types(retype, verbose="ERROR", on_unit_change="ignore")
        if not has_eeg_positions(raw):
            apply_bids_electrodes(raw, Path(self._get_bids_path(timeline).fpath))
        ensure_eeg_montage(raw)
        return raw


def make_classes(
    datasets: dict[str, dict[str, tp.Any]],
    base: type,
    module: str,
    namespace: dict[str, tp.Any],
    modality: str,
) -> tuple[str, ...]:
    """Define one study class per entry of ``datasets`` in ``namespace`` (the
    module's globals), named after its key; each entry holds ``dataset``
    (accession), ``title`` and optionally ``licence``, ``doi``, ``bibtex``,
    ``description``, ``notes``, ``skipped`` (path fragments)."""
    for name, meta in datasets.items():
        dataset = meta.get("dataset", name.lower())
        url = meta.get("url", f"https://openneuro.org/datasets/{dataset}")
        notes = meta.get("notes", "")
        doc = (
            f"{meta['title']} (OpenNeuro {dataset}): {modality} recordings and BIDS "
            "events as Stimulus rows, without stimulus features."
            + (f"\n\nNotes:\n    - {notes}\n" if notes else "")
        )
        bibtex = meta.get("bibtex") or (
            f"@misc{{{dataset},\n  title={{{meta['title']}}},\n  publisher={{OpenNeuro}},\n"
            + (f"  doi={{{meta['doi']}}},\n" if meta.get("doi") else "")
            + f"  url={{{url}}}\n}}"
        )
        attrs: dict[str, tp.Any] = {
            "__module__": module,
            "__qualname__": name,
            "__doc__": doc,
            "__annotations__": {
                "dataset_name": tp.ClassVar[str],
                "url": tp.ClassVar[str],
                "licence": tp.ClassVar[str],
                "description": tp.ClassVar[str],
                "bibtex": tp.ClassVar[str],
                "SKIPPED": tp.ClassVar[tuple[str, ...]],
            },
            "dataset_name": dataset,
            "url": url,
            "licence": meta.get("licence", "CC0-1.0"),
            "description": meta.get(
                "description", f"{modality} recordings: {meta['title']}"
            ),
            "bibtex": bibtex,
            "SKIPPED": tuple(meta.get("skipped", ())),
        }
        if "info" in meta:
            attrs["__annotations__"]["_info"] = tp.ClassVar[study.StudyInfo]
            attrs["_info"] = meta["info"]
        namespace[name] = type(name, (base,), attrs)
    return tuple(datasets)
