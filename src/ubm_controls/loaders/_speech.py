"""Helpers of the speech studies (stimulus events for UBM's fused stimulus
extractors): Audio rows with a wav ``filepath`` (w2v-BERT), Word rows (heard
words, ``text``, ``language``) and Text rows spanning them (Llama-3.2-3B through
``AddAlignedTexts``), as neuralfetch's ``Bel2026PetitListen`` emits them.

Not a study module (leading underscore): neuralset's study scan skips it.
"""

import json
import logging
import time
import typing as tp
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@lru_cache(maxsize=4096)
def wav_duration(path: str) -> float:
    """Duration (s) of an audio file, from its header."""
    import soundfile

    info = soundfile.info(path)
    return float(info.frames) / float(info.samplerate)


def audio_row(path: Path, start: float, **extra: tp.Any) -> dict[str, tp.Any]:
    return dict(
        type="Audio",
        start=float(start),
        duration=wav_duration(str(path)),
        filepath=str(path),
        modality="heard",
        **extra,
    )


def text_row(
    text: str, words: pd.DataFrame, language: str, **extra: tp.Any
) -> dict[str, tp.Any] | None:
    """One Text over the span of ``words`` (rows with start/duration)."""
    text = " ".join(str(text).split())
    if words.empty or not text:
        return None
    start = float(words.start.min())
    stop = float((words.start + words.duration).max())
    return dict(
        type="Text",
        start=start,
        duration=max(stop - start, 1e-3),
        text=text,
        language=language,
        modality="heard",
        **extra,
    )


def finalize(events: pd.DataFrame) -> pd.DataFrame:
    """Sort, mark text rows as heard, drop empty words."""
    events = events.reset_index(drop=True)
    is_word = events.type == "Word"
    keep = ~is_word | events.text.astype(str).str.strip().astype(bool)
    events = events.loc[keep].copy()
    text_types = events.type.isin(["Word", "Sentence", "Text", "Phoneme"])
    if "modality" not in events:
        events["modality"] = None
    events.loc[text_types, "modality"] = "heard"
    events["duration"] = events["duration"].astype(float).clip(lower=0.0)
    return events.sort_values("start", kind="stable").reset_index(drop=True)


def osf_walk(node: str) -> list[tuple[str, int, str]]:
    """``(path, size, download url)`` of every file of an OSF node's storage."""

    def get(url: str) -> dict[str, tp.Any]:
        error: Exception | None = None
        for attempt in range(6):
            try:
                with urllib.request.urlopen(url, timeout=120) as response:
                    return json.load(response)
            except Exception as exc:  # noqa: BLE001
                error = exc
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"OSF listing failed for {url}") from error

    out: list[tuple[str, int, str]] = []
    stack = [f"https://api.osf.io/v2/nodes/{node}/files/osfstorage/?page[size]=100"]
    while stack:
        url: str | None = stack.pop()
        while url:
            data = get(url)
            for item in data["data"]:
                attrs = item["attributes"]
                if attrs["kind"] == "folder":
                    stack.append(item["relationships"]["files"]["links"]["related"]["href"])
                else:
                    out.append(
                        (
                            attrs["materialized_path"].lstrip("/"),
                            int(attrs["size"] or 0),
                            item["links"]["download"],
                        )
                    )
            url = data["links"].get("next")
    return out


def fetch(url: str, dest: Path, size: int | None = None) -> None:
    """Download ``url`` to ``dest`` (atomic; skipped when present with ``size``)."""
    if dest.exists() and (size is None or dest.stat().st_size == size):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=300) as response, tmp.open("wb") as fh:
                while chunk := response.read(1 << 22):
                    fh.write(chunk)
            if size is not None and tmp.stat().st_size != size:
                raise OSError(f"size {tmp.stat().st_size} != {size}")
            tmp.replace(dest)
            return
        except Exception as exc:  # noqa: BLE001
            logger.warning("Retrying %s (%s)", url, exc)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url}")


def _read_piece(audio: tp.Any) -> tuple[np.ndarray, int]:
    """Samples of an Audio row (its ``offset`` / ``duration`` part of the file)."""
    import soundfile

    sr = soundfile.info(str(audio.filepath)).samplerate
    offset = getattr(audio, "offset", 0.0)
    offset = 0.0 if offset is None or not np.isfinite(offset) else float(offset)
    data, sr = soundfile.read(
        str(audio.filepath), start=int(offset * sr), frames=int(audio.duration * sr),
        always_2d=True,
    )
    return data, sr


def word_audio_contrast(
    events: pd.DataFrame, n: int = 200, seed: int = 0
) -> dict[str, float]:
    """Spot check of word/audio alignment: mean RMS of the audio within word
    spans vs between words (silences), over ``n`` random words of the first
    Audio row's span. Aligned words give a ratio well above 1."""

    audio = events.loc[events.type == "Audio"].iloc[0]
    data, sr = _read_piece(audio)
    signal = np.abs(data.mean(axis=1))
    words = events.loc[
        (events.type == "Word")
        & (events.start >= audio.start)
        & (events.start + events.duration <= audio.start + audio.duration)
    ].sort_values("start")
    if len(words) < 5:
        return {"n_words": float(len(words))}
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(words) - 1, size=min(n, len(words) - 1), replace=False))
    inside, gaps = [], []
    for i in idx:
        w, nxt = words.iloc[i], words.iloc[i + 1]
        a = int((w.start - audio.start) * sr)
        b = int((w.start + w.duration - audio.start) * sr)
        inside.append(signal[a:b].mean() if b > a else np.nan)
        gap = nxt.start - (w.start + w.duration)
        if gap > 0.15:
            c = b + int(0.03 * sr)
            d = int((nxt.start - audio.start) * sr) - int(0.03 * sr)
            gaps.append(signal[c:d].mean())
    out = {
        "n_words": float(len(idx)),
        "word_rms": float(np.nanmean(inside)),
        "gap_rms": float(np.nanmean(gaps)) if gaps else float("nan"),
        "n_gaps": float(len(gaps)),
    }
    out["ratio"] = out["word_rms"] / out["gap_rms"] if gaps else float("nan")
    return out


def word_audio_lag(events: pd.DataFrame, max_lag: float = 2.0) -> float:
    """Lag (s) maximizing the correlation between the audio envelope and the
    word indicator (1 within Word spans) over the first Audio row: ~0 when word
    onsets are aligned with the audio, ``Audio.start`` included."""

    audio = events.loc[events.type == "Audio"].iloc[0]
    data, sr = _read_piece(audio)
    rate = 100
    step = int(sr // rate)
    env = np.abs(data.mean(axis=1))
    env = env[: len(env) // step * step].reshape(-1, step).mean(axis=1)
    ind = np.zeros_like(env)
    words = events.loc[events.type == "Word"]
    for _, w in words.iterrows():
        a = int(round((w.start - audio.start) * rate))
        b = int(round((w.start + w.duration - audio.start) * rate))
        if b > 0 and a < len(ind):
            ind[max(a, 0) : min(b, len(ind))] = 1.0
    env = (env - env.mean()) / (env.std() + 1e-12)
    ind = (ind - ind.mean()) / (ind.std() + 1e-12)
    lags = np.arange(-int(max_lag * rate), int(max_lag * rate) + 1)
    corr = [
        np.mean(env[max(0, -k) : len(env) - max(0, k)] * ind[max(0, k) : len(ind) - max(0, -k)])
        for k in lags
    ]
    return float(lags[int(np.argmax(corr))] / rate)


def envelope(signal: np.ndarray, sfreq: float, rate: int = 100) -> np.ndarray:
    """Mean absolute amplitude in bins of ``1 / rate`` s."""
    step = max(int(round(sfreq / rate)), 1)
    x = np.abs(np.asarray(signal, dtype=np.float64))
    return x[: len(x) // step * step].reshape(-1, step).mean(axis=1)


def best_lag(
    reference: np.ndarray, probe: np.ndarray, offset: int, max_lag: int
) -> tuple[int, float]:
    """Shift ``k`` (bins, within ``max_lag``) maximizing the correlation of
    ``reference[offset + k + i]`` with ``probe[i]``; returns ``(k, corr)``."""
    best = (0, -np.inf)
    n = len(probe)
    zp = (probe - probe.mean()) / (probe.std() + 1e-12)
    for k in range(-max_lag, max_lag + 1):
        a = offset + k
        lo, hi = max(a, 0), min(a + n, len(reference))
        if hi - lo < n // 2:
            continue
        seg = reference[lo:hi]
        p = zp[lo - a : hi - a]
        corr = float(np.mean((seg - seg.mean()) / (seg.std() + 1e-12) * p))
        if corr > best[1]:
            best = (k, corr)
    return best


class TimeMap:
    """Stimulus-file time -> recording time: linear interpolation between
    anchors ``(file_time, recording_time)``, extrapolated with the least-squares
    line of all anchors; absorbs a playback clock running slightly off its
    nominal rate (MEG-SCANS: ~5e-4, 0.2 s over a 10 min audiobook)."""

    def __init__(self, file_times: tp.Sequence[float], rec_times: tp.Sequence[float]) -> None:
        order = np.argsort(np.asarray(file_times, float))
        self.x = np.asarray(file_times, float)[order]
        self.y = np.asarray(rec_times, float)[order]
        if len(self.x) >= 2 and np.ptp(self.x) > 0:
            self.slope, self.intercept = np.polyfit(self.x, self.y, 1)
        else:
            self.slope, self.intercept = 1.0, float(self.y[0] - self.x[0])

    def __call__(self, t: tp.Any) -> tp.Any:
        t = np.asarray(t, float)
        line = self.intercept + self.slope * t
        if len(self.x) < 2:
            return line
        inside = (t >= self.x[0]) & (t <= self.x[-1])
        return np.where(inside, np.interp(t, self.x, self.y), line)

    def shifted(self, delta: float) -> "TimeMap":
        return TimeMap(self.x, self.y + delta)


def audio_pieces(
    path: Path, time_map: TimeMap, piece: float = 60.0, **extra: tp.Any
) -> list[dict[str, tp.Any]]:
    """Audio rows covering the wav in ``piece``-second parts (``offset`` into
    the file), each starting at its mapped recording time: the drift of
    ``time_map`` within a part stays below ``piece * |slope - 1| / 2``."""
    import soundfile

    info = soundfile.info(str(path))
    total = float(info.frames) / info.samplerate
    rows = []
    for t in np.arange(0.0, total, piece):
        rows.append(
            dict(
                type="Audio",
                start=float(time_map(t)),
                duration=float(min(piece, total - t)),
                offset=float(t),
                frequency=float(info.samplerate),
                filepath=str(path),
                modality="heard",
                **extra,
            )
        )
    return rows


def refine_audio_lag(
    audio_rows: list[dict[str, tp.Any]],
    words: pd.DataFrame,
    min_ratio: float = 2.0,
    max_lag: float = 0.5,
) -> float:
    """Median, over Audio rows with clear speech (word/gap RMS ratio above
    ``min_ratio``), of the lag between their envelope and the indicator of the
    ``words`` inside them (:func:`word_audio_lag`); 0 when no row qualifies.
    Adding it to the rows' ``start`` aligns the audio with the words."""
    lags = []
    for row in audio_rows:
        inside = words.loc[
            (words.start >= row["start"]) & (words.start < row["start"] + row["duration"])
        ]
        if len(inside) < 20:
            continue
        sub = pd.concat([pd.DataFrame([row]), inside], ignore_index=True)
        if word_audio_contrast(sub).get("ratio", 0.0) < min_ratio:
            continue
        lags.append(word_audio_lag(sub, max_lag))
    return float(np.median(lags)) if lags else 0.0


def align_to_channel(
    raw: tp.Any,
    audio_rows: list[dict[str, tp.Any]],
    channel: str,
    max_lag: float = 0.3,
    min_corr: float = 0.3,
) -> list[tuple[float, float]]:
    """Shift each Audio row (in place) by the lag best matching its wav
    envelope with the recording's audio channel ``channel`` (MEG clock,
    ``start`` on the ``first_samp`` axis), when the envelope correlation
    exceeds ``min_corr``; records ``audio_channel_lag`` / ``audio_channel_corr``.
    Returns ``(lag, corr)`` per row."""
    if channel not in raw.ch_names:
        return []
    rate = 100
    sfreq = raw.info["sfreq"]
    mic = envelope(raw.get_data(picks=[channel])[0], sfreq, rate)
    out = []
    for row in audio_rows:
        data, sr = _read_piece(pd.Series(row))
        env = envelope(data.mean(axis=1), sr, rate)
        offset = int(round((row["start"] - raw.first_samp / sfreq) * rate))
        lag, corr = best_lag(mic, env, offset, max_lag=int(max_lag * rate))
        lag_s = lag / rate if corr >= min_corr else 0.0
        row["start"] += lag_s
        row["audio_channel_lag"] = lag_s
        row["audio_channel_corr"] = corr
        out.append((lag_s, corr))
    return out
