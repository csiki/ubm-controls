"""LibriBrain (Özdogan et al. 2025) and LibriBrain100 (Mantegna et al. 2026):
deep single-subject Elekta MEG of English audiobooks, podcasts and sentences
(Hugging Face ``pnpl/LibriBrain`` and ``pnpl/LibriBrain2``)."""

import logging
import os
import re
import typing as tp
from functools import lru_cache
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from neuralfetch.utils.data import add_sentences
from neuralset import utils as nutils
from neuralset.events import study

from . import _speech

logger = logging.getLogger(__name__)

#: raw recording of one run: plain (MNE split chain ``_meg-1.fif`` ...) or the
#: first BIDS split
_RAW = re.compile(
    r"^sub-(?P<subject>[^_]+)_ses-(?P<session>[^_]+)_task-(?P<task>[^_]+)"
    r"_run-(?P<run>[^_]+)_(?P<split>split-01_)?meg\.fif$"
)
_SERIALISED = re.compile(
    r"^sub-(?P<subject>[^_]+)_ses-(?P<session>[^_]+)_task-(?P<task>[^_]+)"
    r"_run-(?P<run>[^_]+)_proc-[^_]+(?:_desc-(?P<desc>[^_]+))?_meg\.h5$"
)
_CHAPTER = re.compile(r"-CH(\d+)-")


@lru_cache(maxsize=4)
def _repo_files(repo: str) -> tuple[tuple[str, int], ...]:
    from huggingface_hub import HfApi

    return tuple(
        (f.path, int(f.size))
        for f in HfApi().list_repo_tree(repo, repo_type="dataset", recursive=True)
        if getattr(f, "size", None) is not None
    )


class _LibriBrainBase(study.Study, register=False):
    """One timeline per run (``subject``, ``session``, ``task``, ``run``: BIDS
    labels), read from ``download/<Book>/`` (each book folder a BIDS dataset).

    Events from the run's ``events.tsv`` (``timemeg`` onsets on the raw file's
    first-sample axis, shifted by ``first_samp / sfreq`` like ``start="auto"``):
        - ``Word`` (``kind == "word"``; ``text``, ``language`` = english,
          ``sequence_id`` = book/session/sentence index), ``Sentence`` per
          sentence (neuralfetch ``add_sentences``), one ``Text`` of the run's
          words, ``Phoneme`` (``kind == "phoneme"``);
        - ``Audio``: audiobook chapters, one wav per session
          (``stimuli/audio/*_<chapter>_doyle_64kb.wav``; chapter from
          ``SH<book>-CH<chapter>`` segment names, else the session number), in
          60 s parts placed through the ``timechapter`` -> ``timemeg`` map of the
          words and phones, then shifted by the median lag between the parts'
          envelopes and their words (the wavs, decoded from LibriVox mp3s, run
          ~0.1 s ahead of the alignment); per-utterance wavs when deposited
          (MOCHA-TIMIT), at ``timemeg - timesentence``.
        - No Audio for The Moth (podcast audio not redistributed; OpenNeuro
          ds003020's copies differ from the presented edit by 0.5-1 s, varying
          within a story: ``LEBEL_AUDIO`` / ``download(lebel_audio=True)`` keep
          them available but off), TIMIT (LDC licence) or Sherlock8 (no wav
          deposited): those runs carry words only.
    ``timemeg`` matches the ``STI101`` segment triggers (code 20) within 1-2 ms
    once shifted by ``first_samp / sfreq`` (checked on Sherlock2 ses-3 and TheMoth
    ses-30).
    """

    HF_REPO: tp.ClassVar[str]
    BOOKS: tp.ClassVar[tuple[str, ...]]
    #: The Moth audio from OpenNeuro ds003020: off by 0.5-1 s, varying within a
    #: story (a different edit of the podcasts), so not used by default
    LEBEL_AUDIO: tp.ClassVar[bool] = False
    #: books read from the serialised h5 derivatives (no raw BIDS released)
    SERIALISED_BOOKS: tp.ClassVar[tuple[str, ...]] = ()

    # -- download ------------------------------------------------------------

    def _download(
        self,
        overwrite: bool = False,
        runs: tp.Sequence[str] | None = None,
        lebel_audio: bool = False,
    ) -> None:
        """``runs``: entries ``"<Book>"``, ``"<Book>/ses-<s>"`` or
        ``"<Book>/sub-<x>"`` (or env ``<CLASSNAME>_RUNS``, comma separated)."""
        from huggingface_hub import hf_hub_download

        if runs is None:
            env = os.environ.get(f"{type(self).__name__.upper()}_RUNS", "")
            runs = [r.strip() for r in env.split(",") if r.strip()]
        dl = self.path / "download"
        files = dict(_repo_files(self.HF_REPO))

        def wanted(path: str) -> bool:
            book = path.split("/")[0]
            if book not in self.BOOKS + self.SERIALISED_BOOKS:
                return False
            if not runs:
                return True
            name = path.split("/")[-1]
            for sel in runs:
                b, _, rest = sel.partition("/")
                if b != book:
                    continue
                if not rest or f"/{rest}/" in path or f"_{rest}_" in f"_{name}":
                    return True
            return False

        chosen: list[str] = []
        for path in files:
            parts = path.split("/")
            book, name = parts[0], parts[-1]
            if book not in self.BOOKS + self.SERIALISED_BOOKS or name.startswith("."):
                continue
            if len(parts) == 2:  # book-level BIDS sidecars
                chosen.append(path)
                continue
            if book in self.SERIALISED_BOOKS:
                if ("/derivatives/serialised" in path or "/derivatives/events/" in path) and wanted(path):
                    chosen.append(path)
                continue
            if "/derivatives/" in path or "/stimuli/" in path:
                continue  # audio: below, by chapter
            if "/meg/" not in path or not wanted(path) or "acq-" in name:
                continue
            if name.endswith(".fif"):
                base = re.sub(r"(_split-\d+)?_meg(-\d+)?\.fif$", "", path)
                has_plain = f"{base}_meg.fif" in files
                if has_plain and "_split-" in name:
                    continue  # same data as the plain MNE split chain
                if not has_plain and "_split-" not in name:
                    continue
            chosen.append(path)
        for path in chosen:
            if overwrite or not (dl / path).exists():
                hf_hub_download(self.HF_REPO, path, repo_type="dataset", local_dir=dl)
        # stimulus audio of the downloaded runs
        for timeline in self.iter_timelines():
            for rel in self._audio_needed(timeline):
                if rel in files and (overwrite or not (dl / rel).exists()):
                    hf_hub_download(self.HF_REPO, rel, repo_type="dataset", local_dir=dl)
            if lebel_audio and timeline["task"] == "TheMoth":
                for story in self._podcast_stories(timeline):
                    dest = dl / "TheMoth" / "stimuli_ds003020" / f"{story}.wav"
                    if not dest.exists():
                        url = f"https://s3.amazonaws.com/openneuro.org/ds003020/stimuli/{story}.wav"
                        try:
                            _speech.fetch(url, dest)
                        except RuntimeError:
                            logger.warning("No ds003020 audio for %s", story)

    # -- timelines -----------------------------------------------------------

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        dl = self.path / "download"
        found = False
        for book in self.BOOKS:
            for fpath in sorted((dl / book).glob("sub-*/ses-*/meg/*_meg.fif")):
                match = _RAW.match(fpath.name)
                if match is None:
                    continue
                plain = fpath.with_name(fpath.name.replace("_split-01_meg", "_meg"))
                if match["split"] and plain.exists():
                    continue
                found = True
                yield {k: match[k] for k in ("subject", "session", "task", "run")}
        for book in self.SERIALISED_BOOKS:
            for fpath in sorted((dl / book / "derivatives").glob("serialised*/*_meg.h5")):
                match = _SERIALISED.match(fpath.name)
                if match is None:
                    continue
                found = True
                yield {k: match[k] for k in ("subject", "session", "task", "run")}
        if not found:
            raise FileNotFoundError(f"No LibriBrain recording under {dl}")

    def _rec(self, tl: dict[str, tp.Any]) -> str:
        return f"sub-{tl['subject']}_ses-{tl['session']}_task-{tl['task']}_run-{tl['run']}"

    def _book(self, tl: dict[str, tp.Any]) -> Path:
        return self.path / "download" / str(tl["task"])

    def _raw_path(self, tl: dict[str, tp.Any]) -> Path | None:
        folder = self._book(tl) / f"sub-{tl['subject']}" / f"ses-{tl['session']}" / "meg"
        for name in (f"{self._rec(tl)}_meg.fif", f"{self._rec(tl)}_split-01_meg.fif"):
            if (folder / name).exists():
                return folder / name
        return None

    def _h5_path(self, tl: dict[str, tp.Any]) -> Path:
        der = self._book(tl) / "derivatives"
        found = sorted(der.glob(f"serialised*/{self._rec(tl)}_proc-*_meg.h5"))
        if not found:
            raise FileNotFoundError(f"No serialised h5 for {tl}")
        return found[0]

    def _events_path(self, tl: dict[str, tp.Any]) -> Path:
        raw = self._raw_path(tl)
        if raw is not None:
            tsv = raw.parent / f"{self._rec(tl)}_events.tsv"
            if tsv.exists():
                return tsv
        return self._book(tl) / "derivatives" / "events" / f"{self._rec(tl)}_events.tsv"

    # -- raw -----------------------------------------------------------------

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        path = self._raw_path(timeline)
        if path is not None:
            with nutils.ignore_all():
                return mne.io.read_raw_fif(path, allow_maxshield=True, verbose="ERROR")
        return self._load_serialised(timeline)

    def _load_serialised(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        """Serialised derivative (bads, head position, SSS, notch, 0.1-125 Hz
        band-pass, 250 Hz): sensor geometry of a raw LibriBrain FIF of the same
        system (device frame) and no ``dev_head_t`` (UBM's unknown-position
        code), as the h5 files carry no geometry."""
        import h5py

        with h5py.File(self._h5_path(timeline), "r") as f:
            data = np.asarray(f["data"], dtype=np.float64)
            names = [n.strip() for n in str(f.attrs["channel_names"]).split(",")]
            sfreq = float(f.attrs["sample_frequency"])
        template = self._template_info()
        picks = [template.ch_names.index(n) for n in names]
        info = mne.pick_info(template, picks)
        with info._unlock():
            info["sfreq"] = sfreq
            info["dev_head_t"] = None
            info["bads"] = []
            info["lowpass"] = min(info["lowpass"], sfreq / 2)
        return mne.io.RawArray(data, info, verbose="ERROR")

    def _template_info(self) -> mne.Info:
        dl = self.path / "download"
        for fpath in sorted(dl.glob("*/sub-*/ses-*/meg/*_meg.fif")):
            with nutils.ignore_all():
                return mne.io.read_info(fpath, verbose="ERROR")
        here = Path(__file__).with_name("libribrain_info.fif")
        if here.exists():
            return mne.io.read_info(here, verbose="ERROR")
        raise FileNotFoundError(
            "Serialised LibriBrain runs need the sensor geometry of one raw FIF: "
            "download one raw run (e.g. runs=['TheMoth/ses-30'])"
        )

    def _first_time(self, timeline: dict[str, tp.Any]) -> float:
        path = self._raw_path(timeline)
        if path is None:
            return 0.0
        with nutils.ignore_all():
            info = mne.io.read_info(path, verbose="ERROR")
            raw = mne.io.read_raw_fif(path, allow_maxshield=True, preload=False, verbose="ERROR")
        return float(raw.first_samp / info["sfreq"])

    # -- events --------------------------------------------------------------

    def _read_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        df = pd.read_csv(self._events_path(timeline), sep="\t")
        return df.drop_duplicates()

    def _audio_needed(self, timeline: dict[str, tp.Any]) -> list[str]:
        """Repository paths of the audio files of a run."""
        try:
            df = self._read_events(timeline)
        except FileNotFoundError:
            return []
        book = str(timeline["task"])
        out = set()
        if "timechapter" in df:
            out.update(self._chapter_wavs(book, self._chapter(timeline, df)))
        for seg in df.get("wavile", pd.Series(dtype=str)).dropna().astype(str):
            if seg.startswith("stimuli/audio/"):
                out.add(f"{book}/{seg}")
        return sorted(out)

    @staticmethod
    def _chapter(timeline: dict[str, tp.Any], df: pd.DataFrame) -> int:
        """Audiobook chapter of a run: from ``SH<b>-CH<c>-<n>.wav`` segment names
        when given, else the session number (one chapter per session; the wav
        numbering matches the sessions: Sherlock9 0-12, the others from 1)."""
        found = df.wavile.astype(str).str.extract(_CHAPTER, expand=False).dropna()
        if len(found):
            return int(found.astype(int).mode().iloc[0])
        return int(timeline["session"])

    def _chapter_wavs(self, book: str, chapter: int) -> list[str]:
        files = dict(_repo_files(self.HF_REPO))
        return [
            p for p in files
            if p.startswith(f"{book}/stimuli/audio/") and f"_{chapter:02d}_doyle" in p
        ]

    def _podcast_stories(self, timeline: dict[str, tp.Any]) -> list[str]:
        df = self._read_events(timeline)
        return sorted(
            {
                Path(s).parent.name
                for s in df.get("wavile", pd.Series(dtype=str)).dropna().astype(str)
                if s.startswith("stimuli/") and Path(s).parent.name != "audio"
            }
        )

    def _audio_rows(
        self, timeline: dict[str, tp.Any], df: pd.DataFrame, shift: float
    ) -> list[dict[str, tp.Any]]:
        dl = self.path / "download"
        book = str(timeline["task"])
        rows: list[dict[str, tp.Any]] = []
        timed = df.loc[df.kind.isin(["word", "phoneme"])]
        if "timechapter" in df:
            chapter = self._chapter(timeline, df)
            local = sorted((dl / book / "stimuli" / "audio").glob(f"*_{chapter:02d}_doyle*.wav"))
            if timed.empty or not local:
                return rows
            stop = float((timed.timechapter + timed.duration).max())
            if stop > _speech.wav_duration(str(local[0])) + 1.0:
                logger.warning(
                    "%s: words reach %.0f s of chapter %d, beyond %s: no Audio",
                    timeline, stop, chapter, local[0].name,
                )
                return rows
            # anchors: every word/phone on both clocks (segments are triggered
            # separately, so this follows any drift of the playback clock)
            tmap = _speech.TimeMap(timed.timechapter.to_numpy(), timed.timemeg.to_numpy() + shift)
            pieces = _speech.audio_pieces(local[0], tmap, chapter=int(chapter))
            # the chapter wavs (decoded from LibriVox mp3) run ~0.1 s ahead of
            # the alignment's chapter clock: align them on the words
            words = timed.loc[timed.kind == "word"]
            words = pd.DataFrame(
                dict(type="Word", start=words.timemeg + shift, duration=words.duration)
            )
            lag = _speech.refine_audio_lag(pieces, words)
            for piece in pieces:
                piece["start"] += lag
                piece["audio_lag_correction"] = lag
            rows += pieces
            return rows
        if "timepodcast" in df and self.LEBEL_AUDIO:
            for story in self._podcast_stories(timeline):
                wav = dl / "TheMoth" / "stimuli_ds003020" / f"{story}.wav"
                sel = timed.loc[timed.wavile.astype(str).str.contains(f"/{story}/")]
                if wav.exists() and not sel.empty:
                    tmap = _speech.TimeMap(sel.timepodcast.to_numpy(), sel.timemeg.to_numpy() + shift)
                    rows += _speech.audio_pieces(wav, tmap, story=story)
            return rows
        if "timesentence" in df:
            for seg, sel in timed.groupby("wavile"):
                wav = dl / book / str(seg)
                if wav.exists():
                    start = float(np.median(sel.timemeg - sel.timesentence)) + shift
                    rows.append(_speech.audio_row(wav, start, segment_file=str(seg)))
        return rows

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        df = self._read_events(timeline)
        shift = self._first_time(timeline)
        book = str(timeline["task"])
        rows: list[dict[str, tp.Any]] = []
        for _, row in df.loc[df.kind.isin(["word", "phoneme"])].iterrows():
            is_word = row.kind == "word"
            sent = row.get("sentenceidx")
            rows.append(
                dict(
                    type="Word" if is_word else "Phoneme",
                    start=float(row.timemeg) + shift,
                    duration=float(row.duration),
                    text=str(row.segment),
                    language="english",
                    sequence_id=f"{book}_{timeline['session']}_{int(sent) if pd.notna(sent) else -1}",
                )
            )
        events = pd.DataFrame(rows)
        words = events.loc[events.type == "Word"].sort_values("start", kind="stable")
        events = pd.concat([events.loc[events.type != "Word"], add_sentences(words)])
        events = events.drop(columns=["stop", "split"], errors="ignore")
        text = _speech.text_row(" ".join(words.text), words, "english")
        extra = self._audio_rows(timeline, df, shift) + ([text] if text else [])
        events = _speech.finalize(pd.concat([events, pd.DataFrame(extra)], ignore_index=True))
        loader = study.SpecialLoader(method=self._load_raw, timeline=timeline)
        is_raw = self._raw_path(timeline) is not None
        meg = dict(type="Meg", start="auto" if is_raw else 0.0, filepath=loader.to_json())
        return pd.concat([pd.DataFrame([meg]), events], ignore_index=True)


class Ozdogan2025LibriBrain(_LibriBrainBase):
    """LibriBrain: over 50 hours of within-subject MEG (Özdogan et al., NeurIPS
    2025 Datasets & Benchmarks), Hugging Face ``pnpl/LibriBrain``.

    Experimental Design:
        - MEGIN/Elekta TRIUX 306-channel MEG, 1000 Hz, one participant (``sub-0``)
        - Seven Sherlock Holmes audiobooks (LibriVox, English), ``Sherlock1`` ..
          ``Sherlock7`` (BIDS ``task``), one chapter per session
        - 56.1 h, 156 runs (raw BIDS) ; 552 GB in the repository

    Download Requirements:
        - Open (CC-BY-NC-4.0). Raw FIFs, ``events.tsv`` and the chapter wavs of
          the downloaded runs; ``download(runs=["Sherlock3/ses-4"])`` (or
          ``OZDOGAN2025LIBRIBRAIN_RUNS``) restricts it. Each run ships both as an
          MNE split chain (``_meg.fif``, ``_meg-1.fif``) and as BIDS splits
          (``_split-01``): only the MNE chain is downloaded. Derivatives and the
          ``acq-long`` recordings are not downloaded.

    Notes:
        - See :class:`_LibriBrainBase` for events. meg.yaml holds out Sherlock3
          sessions 4 and 9 (Armeni2022Ten's sessions).
    """

    bibtex: tp.ClassVar[str] = """
    @inproceedings{ozdogan2025libribrain,
        title={LibriBrain: Over 50 Hours of Within-Subject MEG to Improve Speech Decoding Methods at Scale},
        author={{\\"O}zdogan, Miran and others},
        booktitle={Advances in Neural Information Processing Systems (Datasets and Benchmarks Track)},
        year={2025},
        note={arXiv:2506.02098}
    }
    """
    url: tp.ClassVar[str] = "https://huggingface.co/datasets/pnpl/LibriBrain"
    licence: tp.ClassVar[str] = "CC-BY-NC-4.0"
    description: tp.ClassVar[str] = (
        "56 h of MEG of one participant listening to seven Sherlock Holmes audiobooks."
    )
    HF_REPO: tp.ClassVar[str] = "pnpl/LibriBrain"
    BOOKS: tp.ClassVar[tuple[str, ...]] = tuple(f"Sherlock{k}" for k in range(1, 8))


class Mantegna2026Libribrain100(_LibriBrainBase):
    """LibriBrain100's new data (Mantegna et al. 2026), Hugging Face
    ``pnpl/LibriBrain2``; with :class:`Ozdogan2025LibriBrain` it forms LibriBrain100.

    Experimental Design:
        - MEGIN/Elekta TRIUX 306-channel MEG, 1000 Hz
        - ``sub-0``: Sherlock8, Sherlock9 (audiobooks), TheMoth (30 podcast
          stories, Tang et al.'s set), TIMIT (6300 sentences), MOCHA-TIMIT
          (raw BIDS)
        - Sherlock1 sessions 11-12 of 32 more participants (``sub-1`` ..
          ``sub-32``): serialised derivatives only, since the Sherlock1 BIDS are
          embargoed until after the 2026 PNPL competition; ``sub-1`` .. ``sub-12``
          full runs, ``sub-13`` and above only their first half/quarter
          (``serialised_competition``)
        - 104.2 h with LibriBrain; 239 GB in the repository

    Download Requirements:
        - Open (CC-BY-NC-4.0); ``download(runs=["TheMoth/ses-30",
          "Sherlock1/sub-1_ses-11"])`` (or ``MANTEGNA2026LIBRIBRAIN100_RUNS``).

    Notes:
        - No Audio for The Moth, TIMIT (LDC licence) or Sherlock8 (no wav
          deposited); those runs carry words only and the audio extractor gives
          zeros.
        - Serialised Sherlock1 runs: 250 Hz SSS-processed data without head
          position: sensors of a raw LibriBrain FIF, no ``dev_head_t``
          (MegChannelPositions gives the unknown-recording code, zeros, with
          UBM's config); needs one raw run downloaded for the sensor geometry.
        - meg.yaml holds out TheMoth session 30 (Lebel2023Natural's test story).
    """

    bibtex: tp.ClassVar[str] = """
    @misc{mantegna2026libribrain100,
        title={LibriBrain100},
        author={Mantegna, Francesco and others},
        year={2026},
        note={arXiv:2608.25204},
        url={https://huggingface.co/datasets/pnpl/LibriBrain2}
    }
    """
    url: tp.ClassVar[str] = "https://huggingface.co/datasets/pnpl/LibriBrain2"
    licence: tp.ClassVar[str] = "CC-BY-NC-4.0"
    description: tp.ClassVar[str] = (
        "LibriBrain100 additions: audiobooks, podcasts and sentences (sub-0) and Sherlock1 of 32 participants."
    )
    HF_REPO: tp.ClassVar[str] = "pnpl/LibriBrain2"
    BOOKS: tp.ClassVar[tuple[str, ...]] = (
        "Sherlock8",
        "Sherlock9",
        "TheMoth",
        "TIMIT",
        "MOCHATIMIT",
    )
    SERIALISED_BOOKS: tp.ClassVar[tuple[str, ...]] = ("Sherlock1",)
