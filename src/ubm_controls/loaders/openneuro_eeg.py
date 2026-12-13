"""OpenNeuro EEG datasets of UBM's EEG pretraining config (``eeg.yaml``, extended
pool, without stimulus features) that public neuralfetch 0.5.0 does not define.

Each study reads the BIDS ``eeg`` recordings and the rows of their ``events.tsv``
as ``Stimulus`` rows. Downloads take the root sidecars and the
``sub-*/[ses-*/]eeg/`` folders from OpenNeuro's public S3 mirror
(:class:`ubm_controls.loaders._common.OpenneuroS3`); ``download(subjects=[...])`` (or the
``<CLASSNAME>_SUBJECTS`` environment variable) restricts it to some participants,
and a later call with more subjects completes it in place.

Positions: the BIDS ``electrodes.tsv`` when present (applied by
``read_raw_bids``), else the standard montage matching the channel names
(:func:`ubm_controls.loaders._common.ensure_eeg_montage`).
"""

import typing as tp

from neuralset.events import study

from ._common import TolerantBidsEeg, _OpenneuroS3Mixin


class _OpenneuroEeg(_OpenneuroS3Mixin, TolerantBidsEeg, register=False):
    dataset_name: tp.ClassVar[str]


class Kahana2024Penn(_OpenneuroEeg):
    """Penn Electrophysiology of Encoding and Retrieval Study (PEERS), scalp EEG
    during free recall (OpenNeuro ds004395).

    Experimental Design:
        - 128-channel EGI Geodesic Sensor Net (EDF) or 128-channel BioSemi
          (BDF) scalp EEG, recorded at 500 Hz (EGI) or 2048 Hz (BioSemi)
        - 364 participants on OpenNeuro, 6483 sessions (>7000 sessions in total)
        - Tasks: ``ltpFR`` (delayed free recall, experiments 1-3), ``ltpFR2``
          (experiment 4) and ``VFFR`` (verbal fluency / final free recall)
        - 9.58 TB (OpenNeuro 2.0.0); UBM's config comment: ~9k h

    Download Requirements:
        - Open (CC0), from the OpenNeuro S3 mirror. The full deposit is 9.6 TB:
          download a subset with ``download(subjects=["LTP063", ...])`` or the
          ``KAHANA2024PENN_SUBJECTS`` environment variable; rerunning with more
          subjects completes the download.

    Notes:
        - Word presentation and recall events of ``events.tsv`` are Stimulus rows
          (``description`` = ``trial_type``); no word or audio features.
        - Electrode positions from ``electrodes.tsv`` (5693 of 6483 recordings);
          the others take the HydroCel-129 / BioSemi-128 template by channel name.
        - ``sub-LTP077/ses-8`` and similar sessions are a few MB: very short
          recordings are kept here and dropped by UBM's ``min_recording``.
    """

    bibtex: tp.ClassVar[str] = """
    @article{kahana2024penn,
        title={The Penn Electrophysiology of Encoding and Retrieval Study},
        author={Kahana, Michael J and others},
        journal={Journal of Experimental Psychology: Learning, Memory, and Cognition},
        year={2024},
        doi={10.1037/xlm0001319}
    }
    @misc{peers2024openneuro,
        title={Penn Electrophysiology of Encoding and Retrieval Study (PEERS)},
        author={Kahana, Michael J. and Rudoler, Joseph H. and Lohnas, Lynn J. and others},
        publisher={OpenNeuro},
        doi={10.18112/openneuro.ds004395.v2.0.0},
        year={2024}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds004395"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "128-channel scalp EEG of 364 participants in ~6.5k free-recall sessions (PEERS)."
    )
    dataset_name: tp.ClassVar[str] = "ds004395"
    nworkers: tp.ClassVar[int] = 16


class Cavanagh2019Erps(_OpenneuroEeg):
    """Three-stimulus auditory oddball and rest in acute and chronic mild traumatic
    brain injury (OpenNeuro ds003522).

    Experimental Design:
        - 64-channel Brain Products EEG (EEGLAB ``.set``), 500 Hz
        - 96 participants (sub-acute mTBI and controls), up to 3 sessions
        - Task ``ThreeStimAuditoryOddball`` (with eyes-open/closed rest at start)
        - 27.2 GB

    Notes:
        - Positions from ``electrodes.tsv``; oddball trial codes as Stimulus rows.
    """

    bibtex: tp.ClassVar[str] = """
    @article{cavanagh2019erps,
        title={ERPs predict symptomatic distress and recovery in sub-acute mild traumatic brain injury},
        author={Cavanagh, James F and others},
        journal={Neuropsychologia},
        year={2019}
    }
    @misc{cavanagh2021ds003522,
        title={EEG: Three-Stim Auditory Oddball and Rest in Acute and Chronic TBI},
        author={Cavanagh, James F and Quinn, Davin},
        publisher={OpenNeuro},
        doi={10.18112/openneuro.ds003522.v1.1.0}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds003522"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "64-channel EEG of 96 participants (mild TBI and controls) in a three-stimulus auditory oddball."
    )
    dataset_name: tp.ClassVar[str] = "ds003522"


class Mishra2021Dataset(_OpenneuroEeg):
    """Dataset on Emotion with Naturalistic Stimuli (DENS), OpenNeuro ds003751.

    Experimental Design:
        - 128-channel EGI HydroCel EEG (EEGLAB ``.set``), 250 Hz
        - 40 participants watching emotional film clips, one recording each
        - 5.1 GB

    Notes:
        - No ``electrodes.tsv``/``channels.tsv``: positions from the
          GSN-HydroCel-128/129 template by channel name.
        - 31 of 40 ``.fdt`` files are truncated upstream (OpenNeuro 1.0.6, same
          sizes on S3 and GraphQL): their complete leading samples are read
          (:func:`ubm_controls.loaders._common.read_truncated_eeglab`), recordings shorter
          than 33 s (mit054, mit067, mit072) are skipped. 9 recordings are whole.
        - ``events.tsv`` onsets and durations are in samples (250 Hz) and are
          converted to seconds; ``events.tsv`` is named ``task-emotion`` beside
          ``task-Emotion`` data. Clip events as Stimulus rows; no video features.
    """

    bibtex: tp.ClassVar[str] = """
    @misc{mishra2021dens,
        title={Dataset on Emotion with Naturalistic Stimuli (DENS)},
        author={Mishra, Sudhakar and Asif, Md. and Tiwary, Uma Shanker},
        publisher={OpenNeuro},
        doi={10.18112/openneuro.ds003751.v1.0.2},
        year={2021}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds003751"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "128-channel EEG of 40 participants watching emotional film clips (DENS)."
    )
    dataset_name: tp.ClassVar[str] = "ds003751"
    EVENTS_IN_SAMPLES: tp.ClassVar[bool] = True


class Daly2020Neural(_OpenneuroEeg):
    """Neural and physiological data from participants listening to affective music
    (Daly et al. 2020): five OpenNeuro deposits, one folder each under
    ``download/`` (``ds002721`` ... ``ds002725``).

    Experimental Design:
        - 19-channel (10-20) EEG in EDF, 1000 Hz
        - ds002721: affective music listening, 31 participants, 6 runs
        - ds002722 / ds002723 / ds002724: affective brain-computer music interface
          calibration (19), testing (8) and training (10 participants, 3 sessions)
        - ds002725: joint EEG-fMRI during music listening, 21 participants
          (EEG recorded inside the scanner; only the ``eeg`` folders are downloaded)
        - 3.6 + 6.1 + 2.8 + 7.6 + 7.6 GB of EEG

    Notes:
        - Subjects are prefixed with the accession (``ds002721_01``), as
          neuralfetch does for multi-root BIDS collections; ``site`` holds the
          accession.
        - ds002725 EEG carries MRI gradient artefacts unless cleaned upstream.
        - Positions from the 10-05 template by channel name (no electrodes.tsv).
    """

    bibtex: tp.ClassVar[str] = """
    @article{daly2020neural,
        title={Neural and physiological data from participants listening to affective music},
        author={Daly, Ian and Nicolaou, Nicoletta and Williams, Duncan and others},
        journal={Scientific Data},
        year={2020},
        doi={10.1038/s41597-020-0507-6}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds002721"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "19-channel EEG of affective music listening and music BCI sessions (5 deposits)."
    )
    dataset_name: tp.ClassVar[str] = "ds002721"
    dataset_names: tp.ClassVar[tuple[str, ...]] = (
        "ds002721",
        "ds002722",
        "ds002723",
        "ds002724",
        "ds002725",
    )


class Zhang2024Chisco(_OpenneuroEeg):
    """Chisco: Chinese imagined speech corpus (OpenNeuro ds005170).

    Experimental Design:
        - 125-channel EEG in EDF (no BIDS sidecars), 500 Hz
        - 5 participants, >900 min each; imagined reading of 6681 Chinese sentences
        - Task ``imagine``, 225 runs over several sessions
        - 97.4 GB of EEG (deposit total 281 GB, the rest not downloaded)

    Notes:
        - No ``channels.tsv``/``electrodes.tsv``: channel types and positions come
          from the EDF channel names (10-05 template).
        - Text stimuli are not emitted (config: no stimulus features).
    """

    bibtex: tp.ClassVar[str] = """
    @article{zhang2024chisco,
        title={Chisco: an EEG-based BCI dataset for decoding of imagined speech},
        author={Zhang, Zihan and Zhao, Yi and Bao, Yu and others},
        journal={Scientific Data},
        year={2024},
        doi={10.1038/s41597-024-04114-1}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds005170"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "EEG of 5 participants imagining reading 6681 Chinese sentences (Chisco)."
    )
    dataset_name: tp.ClassVar[str] = "ds005170"


__all__ = [
    "Kahana2024Penn",
    "Cavanagh2019Erps",
    "Mishra2021Dataset",
    "Daly2020Neural",
    "Zhang2024Chisco",
]
_ = study  # StudyInfo for future measured _info
