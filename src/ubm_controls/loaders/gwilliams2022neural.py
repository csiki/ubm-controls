"""MEG-MASC (Gwilliams et al. 2023): KIT MEG of English story listening (OSF ag3kj)."""

import ast
import logging
import os
import re
import typing as tp
from pathlib import Path

import mne
import pandas as pd

from neuralfetch.utils import montage as montage_utils
from neuralfetch.utils.data import add_sentences
from neuralset import utils as nutils
from neuralset.events import study

from . import _speech

logger = logging.getLogger(__name__)

#: OSF nodes of the release: the project and its parts 2-3 (part 4 holds only
#: defaced T1 images).
_NODES = ("ag3kj", "h2tzn", "u5327")
_MEG = re.compile(r"^sub-(?P<sub>\d+)/ses-(?P<ses>\d+)/meg/sub-\d+_ses-\d+_task-(?P<task>\d+)_meg\.con$")


class Gwilliams2022Neural(study.Study):
    """MEG-MASC: MEG responses to four naturalistic English stories (Gwilliams,
    King, Marantz, Poeppel; Sci. Data 2023), each split into ~3 min sound files.

    Experimental Design:
        - KIT/Yokogawa 208-channel axial-gradiometer MEG, 1000 Hz
        - 27 participants, 2 sessions each, 4 stories per session (``task-0`` ..
          ``task-3``: lw1, cable_spool_fort, easy_money, the_black_willow)
        - Synthesized speech (several voices and speech rates), with word lists
          inserted between sentences
        - 21.6 h; ~107 GB on OSF (project ag3kj and parts h2tzn, u5327)

    Download Requirements:
        - Open (CC0). ``download(subjects=["01", ...])`` (or
          ``GWILLIAMS2022NEURAL_SUBJECTS``) restricts the MEG download; stimuli
          and root sidecars always come along. Defaced T1s are not downloaded.

    Events (from the dict-valued ``trial_type`` of ``events.tsv``):
        - ``Audio``: one per sound file (``stimuli/audio/<story>_<sound_id>.wav``)
          at its ``sound`` event, shifted by the lag (within 0.3 s) best matching
          the wav envelope with the sound recorded on ``MISC 009`` (-0.02 to
          -0.09 s on sub-01 ses-0 story 0; ``audio_channel_lag``), duration from
          the wav
        - ``Word``: pronounced words, ``text`` = word, ``language`` = english,
          with ``sequence_id``, ``condition`` (sentence / word_list), ``voice``,
          ``speech_rate``
        - ``Phoneme``: phones (dropped by UBM's ``drop_phonemes``)
        - ``Sentence``: one per ``sequence_id`` (neuralfetch ``add_sentences``)
        - ``Text``: per sound file, ``stimuli/text_with_wordlists/<story>_produced_<id>.txt``
    Timelines are ``subject`` (``int`` label as str), ``session`` and ``story``
    (``int``), matching the timeline strings of UBM's ``meg.yaml`` query.

    Notes:
        - KIT ``dev_head_t`` and head digitization come from the BIDS
          ``markers.mrk`` / ``acq-ELP`` / ``acq-HSP`` sidecars
          (:func:`neuralfetch.utils.montage.set_kit_digitization`).
        - meg.yaml drops subject 20 (marker fit rotated 55-60 degrees).
    """

    bibtex: tp.ClassVar[str] = """
    @article{gwilliams2023introducing,
        title={Introducing MEG-MASC a high-quality magneto-encephalography dataset for evaluating natural speech processing},
        author={Gwilliams, Laura and Flick, Graham and Marantz, Alec and Pylkk{\\"a}nen, Liina and Poeppel, David and King, Jean-R{\\'e}mi},
        journal={Scientific Data},
        volume={10},
        pages={862},
        year={2023},
        doi={10.1038/s41597-023-02752-5}
    }
    @article{gwilliams2022neural,
        title={Neural dynamics of phoneme sequences reveal position-invariant code for content and order},
        author={Gwilliams, Laura and King, Jean-Remi and Marantz, Alec and Poeppel, David},
        journal={Nature Communications},
        volume={13},
        number={1},
        pages={6606},
        year={2022},
        doi={10.1038/s41467-022-34326-1}
    }
    """
    url: tp.ClassVar[str] = "https://osf.io/ag3kj"
    #: KIT channel recording the presented sound
    AUDIO_CHANNEL: tp.ClassVar[str] = "MISC 009"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "KIT MEG of 27 participants listening to 4 English stories, 2 sessions (MEG-MASC)."
    )

    def _download(
        self, overwrite: bool = False, subjects: tp.Sequence[str] | None = None
    ) -> None:
        if subjects is None:
            env = os.environ.get("GWILLIAMS2022NEURAL_SUBJECTS", "")
            subjects = [s.strip() for s in env.split(",") if s.strip()]
        wanted = {f"sub-{int(str(s).removeprefix('sub-')):02d}" for s in subjects}
        dl = self.path / "download"
        for node in _NODES:
            for rel, size, url in _speech.osf_walk(node):
                parts = rel.split("/")
                if parts[-1].startswith("."):
                    continue
                if parts[0].startswith("sub-"):
                    if "meg" not in parts or (wanted and parts[0] not in wanted):
                        continue
                elif parts[0] != "stimuli" and len(parts) > 1:
                    continue
                dest = dl / rel
                if overwrite and dest.exists():
                    dest.unlink()
                _speech.fetch(url, dest, size)

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        root = self.path / "download"
        files = sorted(root.glob("sub-*/ses-*/meg/*_meg.con"))
        if not files:
            raise FileNotFoundError(f"No KIT .con file under {root}")
        for fpath in files:
            match = _MEG.match(str(fpath.relative_to(root)))
            if match is None:
                continue
            yield dict(
                subject=str(int(match["sub"])),
                session=int(match["ses"]),
                story=int(match["task"]),
            )

    def _fpath(self, timeline: dict[str, tp.Any]) -> Path:
        sub, ses, task = int(timeline["subject"]), timeline["session"], timeline["story"]
        return (
            self.path
            / "download"
            / f"sub-{sub:02d}/ses-{ses}/meg/sub-{sub:02d}_ses-{ses}_task-{task}_meg.con"
        )

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        fpath = self._fpath(timeline)
        with nutils.ignore_all():
            raw = mne.io.read_raw_kit(fpath, preload=False, verbose="ERROR")
        montage_utils.set_kit_digitization(raw, fpath)
        return raw

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        fpath = self._fpath(timeline)
        tsv = Path(str(fpath).replace("_meg.con", "_events.tsv"))
        df = pd.read_csv(tsv, sep="\t")
        stim = self.path / "download" / "stimuli"
        rows: list[dict[str, tp.Any]] = []
        for onset, duration, trial_type in zip(df.onset, df.duration, df.trial_type):
            info = ast.literal_eval(trial_type)
            kind = info.get("kind")
            common = dict(
                story_name=info.get("story"),
                sound_id=int(float(info.get("sound_id", -1))),
            )
            if kind == "sound":
                wav = stim / "audio" / f"{info['story']}_{common['sound_id']}.wav"
                rows.append(_speech.audio_row(wav, onset, **common))
            elif kind == "word":
                if float(info.get("pronounced", 1.0)) != 1.0:
                    continue
                rows.append(
                    dict(
                        type="Word",
                        start=float(onset),
                        duration=float(duration),
                        text=str(info["word"]),
                        language="english",
                        sequence_id=f"{info['story']}_{int(float(info.get('sequence_id', -1)))}",
                        condition=info.get("condition"),
                        voice=info.get("voice"),
                        speech_rate=float(info.get("speech_rate", float("nan"))),
                        word_index=int(float(info.get("word_index", -1))),
                        **common,
                    )
                )
            elif kind == "phoneme":
                rows.append(
                    dict(
                        type="Phoneme",
                        start=float(onset),
                        duration=float(duration),
                        text=str(info.get("phoneme", "")),
                        language="english",
                        **common,
                    )
                )
        audio = [r for r in rows if r["type"] == "Audio"]
        _speech.align_to_channel(self._load_raw(timeline), audio, self.AUDIO_CHANNEL)
        events = pd.DataFrame(rows)
        words = events.loc[events.type == "Word"].sort_values("start", kind="stable")
        events = pd.concat([events.loc[events.type != "Word"], add_sentences(words)])
        texts = []
        for (story, sound_id), seg in words.groupby(["story_name", "sound_id"]):
            txt = stim / "text_with_wordlists" / f"{story}_produced_{sound_id}.txt"
            text = txt.read_text("utf8") if txt.exists() else " ".join(seg.text)
            row = _speech.text_row(text, seg, "english", story_name=story, sound_id=sound_id)
            if row is not None:
                texts.append(row)
        events = pd.concat([events, pd.DataFrame(texts)], ignore_index=True)
        events = _speech.finalize(events.drop(columns=["stop", "split"], errors="ignore"))
        loader = study.SpecialLoader(method=self._load_raw, timeline=timeline)
        meg = pd.DataFrame([dict(type="Meg", start="auto", filepath=loader.to_json())])
        return pd.concat([meg, events], ignore_index=True)
