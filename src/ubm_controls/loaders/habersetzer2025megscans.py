"""MEG-SCANS (Habersetzer & Meyer 2025): German audiobooks and OLSA sentences,
OpenNeuro ds006468."""

import logging
import typing as tp
from pathlib import Path

import numpy as np
import pandas as pd

from neuralfetch.utils.textgrid import read_tiers_lenient

from . import _speech
from ._common import TolerantBidsMeg, _OpenneuroS3Mixin

logger = logging.getLogger(__name__)


def _tier(path: Path, name: str) -> list[tuple[float, float, str]]:
    for tier, entries in read_tiers_lenient(path):
        if tier == name:
            return entries
    raise ValueError(f"No tier {name!r} in {path}")


class Habersetzer2025Megscans(_OpenneuroS3Mixin, TolerantBidsMeg):
    """MEG-SCANS: Stories, Chirps And Noisy Sentences (Habersetzer & Meyer,
    Sci. Data 2025), OpenNeuro ds006468.

    Experimental Design:
        - Elekta/MEGIN TRIUX 306-channel MEG, 1000 Hz (raw FIFs; the MaxFiltered
          derivatives are not downloaded)
        - 24 German-speaking participants, one session
        - Tasks: ``audiobook1`` / ``audiobook2`` (2 runs each of ~10 min, sub-01
          only ``audiobook1``, pilot audio), ``olsa`` (120 Oldenburg matrix
          sentences in noise, 20-95 % intelligibility), ``noise`` (empty room,
          skipped)
        - ~18 h (OpenNeuro size / 6 GB per h); 108 GB of MEG

    Download Requirements:
        - Open (CC0). Downloads ``sub-*/meg`` and ``stimuli/audiobooks`` (wav,
          TextGrid, txt) and ``stimuli/olsa/sentences`` (TextGrid, txt);
          ``download(subjects=["01", ...])`` restricts the MEG.

    Events:
        - Audiobook runs: ``Audio`` rows covering the run's ``stim_file`` wav in
          60 s parts (``offset`` into the file), placed by the ``audiobook 1s``
          triggers (one per second of audio, on the playback clock, which runs
          ~5e-4 off the MEG clock: 0.2 s over a run) plus the playback latency
          found by matching the wav envelope with the MEG audio channel
          ``MISC001`` (0.11 s and 0.20 s on sub-02's audiobook1 runs;
          ``audio_match`` holds the envelope correlation); Word/Phoneme times are
          mapped the same way,
          ``Word`` rows from the wav's TextGrid ``words`` tier shifted by that
          onset, one ``Text`` (the run's ``.txt``), ``Phoneme`` rows from the
          ``phones`` tier; ``language`` = german.
        - OLSA runs: ``Word``/``Phoneme`` rows from each sentence's TextGrid
          shifted by its onset, one ``Sentence`` per trial and a ``Text`` of all
          sentences; no ``Audio``: the deposited ``olsa/sentences/*.wav`` files
          are 64 Hz envelopes, not audio.
        - Chirps and other BIDS rows: ``Stimulus``.

    Notes:
        - Onsets are relative to the first sample; rows are shifted by
          ``first_samp / sfreq`` like the ``Meg`` row (``start="auto"``).
    """

    bibtex: tp.ClassVar[str] = """
    @article{habersetzer2025megscans,
        title={MEG-SCANS: a comprehensive magnetoencephalography speech dataset with Stories, Chirps And Noisy Sentences},
        author={Habersetzer, Till and Meyer, Bernd T.},
        journal={Scientific Data},
        year={2025},
        doi={10.1038/s41597-025-06397-4}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds006468"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "MEG of 24 German speakers listening to audiobooks and noisy OLSA sentences."
    )
    dataset_name: tp.ClassVar[str] = "ds006468"
    EXTRA_PREFIXES: tp.ClassVar[tuple[str, ...]] = (
        "stimuli/audiobooks/",
        "stimuli/olsa/sentences/",
    )
    LANGUAGE: tp.ClassVar[str] = "german"
    #: MEG channel recording the left audio output (README)
    AUDIO_CHANNEL: tp.ClassVar[str] = "MISC001"

    def _stimuli(self) -> Path:
        return self._bids_root() / "stimuli"

    def _time_map(
        self, timeline: dict[str, tp.Any], wav: Path, triggers: "pd.Series"
    ) -> tuple["_speech.TimeMap", float]:
        """Wav time -> MEG time (``first_samp`` axis). The ``audiobook 1s``
        triggers follow the playback clock (one per second of audio, spaced
        ~1.0005 s on the MEG clock): trigger ``k`` anchors wav second ``k``. The
        playback latency (constant per run, 0.1-0.2 s) is the median lag best
        matching the wav envelope with the MEG audio channel ``MISC001`` over
        five 60 s windows. Returns the map and the median envelope correlation
        (NaN: no audio channel, latency 0)."""
        import soundfile

        trig = np.sort(triggers.to_numpy(float))
        tmap = _speech.TimeMap(np.arange(len(trig), dtype=float), trig)
        raw = self._load_raw(timeline)
        if self.AUDIO_CHANNEL not in raw.ch_names:
            return tmap, float("nan")
        rate = 100
        sfreq = raw.info["sfreq"]
        mic = _speech.envelope(raw.get_data(picks=[self.AUDIO_CHANNEL])[0], sfreq, rate)
        data, sr = soundfile.read(str(wav), always_2d=True)
        env = _speech.envelope(data.mean(axis=1), sr, rate)
        total = len(env) / rate
        lags, corrs = [], []
        for t0 in np.linspace(0, max(total - 60, 0), 5):
            a = int(t0 * rate)
            offset = int(round((float(tmap(t0)) - raw.first_samp / sfreq) * rate))
            lag, corr = _speech.best_lag(mic, env[a : a + 60 * rate], offset, max_lag=rate // 2)
            if corr > 0.3:
                lags.append(lag / rate)
                corrs.append(corr)
        if not lags:
            logger.warning("No audio-channel match for %s: trigger timing only", wav)
            return tmap, float("nan")
        return tmap.shifted(float(np.median(lags))), float(np.median(corrs))

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        base = super()._load_timeline_events(timeline)
        meg, bids = base.iloc[:1], base.iloc[1:].copy()
        if bids.empty:
            return base
        # bids starts are already shifted onto the first_samp axis
        desc = bids["description"].astype(str)
        rows: list[dict[str, tp.Any]] = []
        task = str(timeline["task"])
        if task.startswith("audiobook"):
            trig = bids.loc[desc.str.startswith("audiobook")]
            stim_file = str(trig.stim_file.iloc[0])
            wav = self._stimuli() / stim_file
            tmap, corr = self._time_map(timeline, wav, trig.start)
            rows += _speech.audio_pieces(wav, tmap, stim_file=stim_file, audio_match=corr)
            grid = wav.with_suffix(".TextGrid")
            for kind, tier in (("Word", "words"), ("Phoneme", "phones")):
                for start, stop, label in _tier(grid, tier):
                    on, off = tmap([start, stop])
                    rows.append(
                        dict(type=kind, start=float(on), duration=float(off - on),
                             text=label, language=self.LANGUAGE)
                    )
            events = pd.DataFrame(rows)
            words = events.loc[events.type == "Word"]
            txt = wav.with_suffix(".txt")
            text = txt.read_text("utf8") if txt.exists() else " ".join(words.text)
            events = pd.concat(
                [events, pd.DataFrame([_speech.text_row(text, words, self.LANGUAGE)])]
            )
            other = bids.loc[~desc.str.startswith("audiobook")]
        elif task == "olsa":
            trials = bids.loc[desc.str.startswith("olsa")]
            sentences = []
            for k, (_, trial) in enumerate(trials.iterrows()):
                grid = self._stimuli() / Path(str(trial.stim_file)).with_suffix(".TextGrid")
                if not grid.exists():
                    logger.warning("Missing %s", grid)
                    continue
                sentence = " ".join(str(trial.get("sentence", "")).split())
                words = [
                    dict(type="Word", start=trial.start + s, duration=e - s, text=lbl,
                         language=self.LANGUAGE, sequence_id=k, sentence=sentence,
                         snr=trial.get("SNR"), intelligibility=trial.get("intelligibility"))
                    for s, e, lbl in _tier(grid, "words")
                ]
                rows += words
                rows += [
                    dict(type="Phoneme", start=trial.start + s, duration=e - s, text=lbl,
                         language=self.LANGUAGE, sequence_id=k)
                    for s, e, lbl in _tier(grid, "phones")
                ]
                if words and sentence:
                    first, last = words[0], words[-1]
                    rows.append(
                        dict(type="Sentence", start=first["start"],
                             duration=last["start"] + last["duration"] - first["start"],
                             text=sentence, language=self.LANGUAGE, sequence_id=k)
                    )
                    sentences.append(sentence)
            events = pd.DataFrame(rows)
            words = events.loc[events.type == "Word"]
            text = _speech.text_row(" ".join(sentences), words, self.LANGUAGE)
            if text is not None:
                events = pd.concat([events, pd.DataFrame([text])])
            other = bids.loc[~desc.str.startswith("olsa")]
        else:
            return base
        events = pd.concat([events, other], ignore_index=True)
        events = _speech.finalize(events)
        return pd.concat([meg, events], ignore_index=True)
