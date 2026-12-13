"""OpenNeuro MEG datasets of UBM's MEG pretraining config (``meg.yaml``) that
public neuralfetch 0.5.0 does not define.

Generic classes, one per accession (``Ds000117`` ...), read from one root folder
holding every dataset folder (UBM's ``OPENNEURO_MEG_DIR``), and named classes
(``Liuzzi2021Magnetoencephalographic`` ...) read from the study folder. Events are
the ``Meg`` recording and the rows of its BIDS ``events.tsv`` as ``Stimulus`` rows,
without stimulus features.

Downloads take the dataset's root sidecars and ``sub-*/[ses-*/]meg/`` folders from
the public S3 mirror of OpenNeuro, without anatomy, derivatives, other modalities,
empty-room / noise recordings or MaxFilter calibration files
(:class:`ubm_controls.loaders._common.OpenneuroS3`). Pass ``download(subjects=[...])`` for a
subset.

Timeline keys are those of neuralfetch's ``BidsMeg`` (``acquisition``,
``extension``, ``file_split``, ``run``, ``session``, ``subject``, ``task``) so that
the timeline strings of ``meg.yaml``'s ``drop_unextractable`` steps match.
Recordings with ``first_samp > 0`` (Neuromag) start at ``"auto"``; MaxShield FIFs
load with ``allow_maxshield`` (the ``meg_200hz`` preset applies SSS); CTF loads
with ``clean_names``; KIT gets its head digitization from the BIDS sidecars.
"""

import typing as tp


from ._common import TolerantBidsMeg, _OpenneuroS3Mixin, make_classes


class _OpenneuroMeg(_OpenneuroS3Mixin, TolerantBidsMeg, register=False):
    """One OpenNeuro MEG dataset; see the module docstring."""

    dataset_name: tp.ClassVar[str]


#: Class name -> OpenNeuro metadata (dataset_description.json of the S3 mirror,
#: 2026-12-13). MEG sizes are of ``sub-*/meg`` only, from the S3 listing.
DATASETS: dict[str, dict[str, tp.Any]] = {
    "Ds000117": {
        "title": "Multisubject, multimodal face processing",
        "doi": "10.18112/openneuro.ds000117.v2.0.0",
        "notes": "Elekta 306 ch, 16 subjects x 6 runs; 84.7 GB MEG. fMRI/anat not downloaded.",
    },
    "Ds000246": {
        "title": "MEG-BIDS Brainstorm data sample",
        "doi": "10.18112/openneuro.ds000246.v1.0.1",
        "notes": "CTF 275 ch, 1 subject, 2 AEF runs; 2.4 GB.",
    },
    "Ds000247": {
        "title": "OMEGA resting state sample",
        "notes": "CTF 275 ch, 5 subjects resting state; 11 GB.",
    },
    "Ds002312": {
        "title": "OcularLDT",
        "doi": "10.18112/openneuro.ds002312.v1.0.0",
        "notes": "KIT data converted to FIF, 19 subjects; 36.6 GB; eyetrack folders not downloaded.",
    },
    "Ds002550": {
        "title": "Differential brain mechanisms of selection and maintenance of information during working memory (MEG data)",
        "doi": "10.18112/openneuro.ds002550.v1.0.1",
        "notes": "CTF, 22 subjects, 377 runs; 179.6 GB.",
    },
    "Ds002712": {
        "title": "Numbers and Letters",
        "doi": "10.18112/openneuro.ds002712.v1.0.1",
        "notes": "Elekta, 25 subjects, 82 runs; 109 GB (derivatives, 224 GB, not downloaded).",
    },
    "Ds002761": {
        "title": "memoryreplay",
        "doi": "10.18112/openneuro.ds002761.v1.1.2",
        "notes": "CTF, 25 subjects, 249 runs; 219 GB.",
    },
    "Ds002908": {
        "title": "Human MEG recordings during sequential conflict task",
        "doi": "10.18112/openneuro.ds002908.v1.0.0",
        "notes": "CTF, 13 subjects, 53 recordings; 62.6 GB.",
    },
    "Ds003352": {
        "title": "ColorSpirals",
        "doi": "10.18112/openneuro.ds003352.v1.0.0",
        "notes": "Elekta, 18 subjects, 138 runs; 230 GB.",
    },
    "Ds003392": {
        "title": "NeuroSpin hMT+ Localizer DATA (MEG & aMRI)",
        "doi": "10.18112/openneuro.ds003392.v1.0.4",
        "notes": "Elekta, 11 subjects; 10.8 GB.",
    },
    "Ds003483": {
        "title": "Logical reasoning study",
        "doi": "10.18112/openneuro.ds003483.v1.0.2",
        "notes": "Elekta, 21 subjects, 41 runs; 26.3 GB.",
    },
    "Ds003694": {
        "title": "MEGMEM",
        "doi": "10.18112/openneuro.ds003694.v1.0.0",
        "notes": "Elekta, 28 subjects, 132 runs; 234.6 GB.",
    },
    "Ds003703": {
        "title": "Frequency Tagging of Syntactic Structure or Lexical Properties",
        "doi": "10.18112/openneuro.ds003703.v1.0.0",
        "notes": "Elekta, 34 subjects, 102 runs; 99 GB.",
    },
    "Ds003922": {
        "title": "Multisensory Correlation Detector",
        "doi": "10.18112/openneuro.ds003922.v1.0.1",
        "notes": "Elekta, 13 subjects, 143 runs; 81 GB.",
    },
    "Ds004012": {
        "title": "BRAR_NQ",
        "doi": "10.18112/openneuro.ds004012.v1.0.0",
        "notes": "Elekta, 30 subjects, 294 recordings; 84 GB.",
    },
    "Ds004107": {
        "title": "MIND DATA",
        "doi": "10.18112/openneuro.ds004107.v1.0.0",
        "notes": "Elekta, 8 subjects; 83 GB.",
    },
    "Ds004276": {
        "title": "Auditory single word recognition in MEG",
        "doi": "10.18112/openneuro.ds004276.v1.1.0",
        "notes": "KIT converted to FIF, 19 subjects; 16 GB.",
    },
    "Ds005241": {
        "title": "NeuroMorph: A High-Temporal Resolution MEG Dataset for Morpheme-Based Linguistic Analysis",
        "doi": "10.18112/openneuro.ds005241.v1.1.0",
        "notes": "FIF with split files (each split is a timeline, as in neuralfetch's BidsMeg); 151 GB.",
    },
    "Ds005261": {
        "title": "Gloups_MEG",
        "doi": "10.18112/openneuro.ds005261.v3.0.0",
        "notes": "FIF with split files; 147 GB MEG.",
    },
    "Ds006012": {
        "title": "A geometric shape regularity effect in the human brain: MEG dataset",
        "doi": "10.18112/openneuro.ds006012.v1.0.1",
        "notes": "Elekta, 21 subjects; 76 GB.",
    },
    "Ds006334": {
        "title": "Neocortical and Hippocampal Theta Oscillations Track Audiovisual Integration and Replay of Speech Memories",
        "doi": "10.18112/openneuro.ds006334.v1.0.0",
        "notes": "Elekta, 30 subjects; 176 GB.",
    },
    "Ds006629": {
        "title": "SINGSING",
        "doi": "10.18112/openneuro.ds006629.v1.0.1",
        "notes": "FIF, 19 subjects; the in-subject task-noise empty-room runs are skipped (not downloaded).",
    },
    "Ds006720": {
        "title": "Alpha power indexes working memory load for durations",
        "doi": "10.18112/openneuro.ds006720.v1.0.0",
        "notes": "Elekta, 24 subjects; 146 GB.",
    },
    "Ds007870": {
        "title": "Appleseed Audiobook MEG",
        "doi": "10.18112/openneuro.ds007870.v1.3.4",
        "notes": "KIT converted to FIF, 13 subjects; 35 GB.",
    },
    "Ds008017": {
        "title": "Learning regularities in noise (ASRT MEG)",
        "doi": "10.18112/openneuro.ds008017.v1.0.0",
        "notes": "Elekta FIF with split files, 15 subjects; 241 GB.",
    },
    "Ds008462": {
        "title": "Elena Resting-State MEG Pilot Dataset",
        "doi": "10.18112/openneuro.ds008462.v1.1.3",
        "notes": "CTF, 38 subjects, 40 runs; 26 GB.",
    },
    "Ds008725": {
        "title": "Memtrain MEG",
        "doi": "10.18112/openneuro.ds008725.v1.0.2",
        "notes": "FIF with split files, 31 subjects; 354 GB.",
    },
    "Ds008894": {
        "title": "Attentional bias to death-related stimuli: Modeling cortical dynamics underlying suicide risk",
        "doi": "10.18112/openneuro.ds008894.v1.0.0",
        "notes": "CTF, 43 subjects; 54 GB.",
    },
}

STUDIES = make_classes(DATASETS, _OpenneuroMeg, __name__, globals(), "MEG")


class Liuzzi2021Magnetoencephalographic(_OpenneuroMeg):
    """Mood induction in MDD and healthy adolescents (OpenNeuro ds003568): MEG
    recordings during a mood-induction gambling task (``mmi3``) and rest.

    Experimental Design:
        - CTF 275-channel MEG (NIMH), 1200 Hz
        - 49 adolescents (major depressive disorder and healthy volunteers)
        - Tasks: ``mmi3`` (mood-induction gambling, 2 runs) and ``rest``
        - 132 GB of MEG (``anat/`` not downloaded)

    Notes:
        - BIDS events are kept as Stimulus rows; no stimulus features.
    """

    bibtex: tp.ClassVar[str] = """
    @article{liuzzi2022magnetoencephalographic,
        title={Magnetoencephalographic correlates of mood and reward dynamics in human adolescents},
        author={Liuzzi, Lucrezia and Chang, Katharine and Keren, Hanna and others},
        journal={Cerebral Cortex},
        year={2022},
        doi={10.1093/cercor/bhab417}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds003568"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "CTF MEG of 49 adolescents with or without depression during mood induction and rest."
    )
    dataset_name: tp.ClassVar[str] = "ds003568"


class LopezCaballero2024Source(_OpenneuroMeg):
    """Pitch and duration mismatch negativity in first-episode psychosis
    (OpenNeuro ds004837).

    Experimental Design:
        - Elekta Neuromag 306-channel MEG
        - 60 participants (first-episode psychosis and healthy controls)
        - Task ``attnmod``: passive auditory oddball (pitch and duration deviants),
          2 runs per session
        - 127.5 GB of MEG (``anat/`` not downloaded)
    """

    bibtex: tp.ClassVar[str] = """
    @misc{lopezcaballero2024meg,
        title={Magnetoencephalographic (MEG) Pitch and Duration Mismatch Negativity (MMN) in First-Episode Psychosis},
        author={L{\\'o}pez-Caballero, Fran and Curtis, Mark and Coffman, Brian and others},
        publisher={OpenNeuro},
        doi={10.18112/openneuro.ds004837.v1.0.2},
        year={2024}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds004837"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "MEG mismatch negativity to pitch and duration deviants in first-episode psychosis."
    )
    dataset_name: tp.ClassVar[str] = "ds004837"


class Singer2023SpatiotemporalMeg(_OpenneuroMeg):
    """Object recognition for natural images and line drawings, MEG part
    (OpenNeuro ds004330).

    Experimental Design:
        - Elekta Neuromag 306-channel MEG
        - 30 participants, 2 sessions, 270 runs (task ``main``)
        - Stimuli: photographs, drawings and sketches of 48 objects
        - 165 GB of MEG

    Notes:
        - Image stimuli are not emitted (no stimulus files on OpenNeuro); BIDS events
          are Stimulus rows.
    """

    bibtex: tp.ClassVar[str] = """
    @article{singer2023spatiotemporal,
        title={The spatiotemporal neural dynamics of object recognition for natural images and line drawings},
        author={Singer, Johannes JD and Cichy, Radoslaw M and Hebart, Martin N},
        journal={Journal of Neuroscience},
        year={2023},
        note={OpenNeuro ds004330, doi:10.18112/openneuro.ds004330.v1.0.0}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds004330"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "MEG of 30 participants viewing photographs, drawings and sketches of objects."
    )
    dataset_name: tp.ClassVar[str] = "ds004330"


class Yoo2026Emotion(_OpenneuroMeg):
    """Emotion recognition with validated video stimuli (OpenNeuro ds007640).

    Experimental Design:
        - FIF MEG, 23 participants
        - Tasks ``HAHV``, ``HALV``, ``LAHV``, ``LALV``: video blocks of each
          arousal / valence quadrant
        - 95 GB of MEG (``beh/`` not downloaded)
    """

    bibtex: tp.ClassVar[str] = """
    @misc{yoo2026emotion,
        title={Dataset of emotion recognition using validated video stimuli with large-scale behavioral survey and MEG recordings},
        author={Yoo, Moon-A and Kim, Dong-Uk and Choi, Soo-In},
        publisher={OpenNeuro},
        doi={10.18112/openneuro.ds007640.v1.0.1},
        year={2026}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds007640"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "MEG of 23 participants watching emotional videos of four arousal/valence classes."
    )
    dataset_name: tp.ClassVar[str] = "ds007640"


class Fadeev2026Meg(_OpenneuroMeg):
    """Attended and ignored speech-like sounds, MEG+EEG (OpenNeuro ds008861).

    Experimental Design:
        - Elekta Neuromag 306-channel MEG with simultaneous EEG in the FIF files
        - 30 participants, session ``vowels``, tasks ``attended`` and ``ignored``
        - 78 GB of MEG (``anat/`` not downloaded)

    Notes:
        - The ``Meg`` row reads the FIF with its EEG channels; ``meg_200hz`` picks
          ``mag``/``grad`` only.
    """

    bibtex: tp.ClassVar[str] = """
    @misc{fadeev2026meg,
        title={MEG+EEG and Structural MRI Dataset: Attended and Ignored Speech-Like Sounds},
        publisher={OpenNeuro},
        doi={10.18112/openneuro.ds008861.v1.0.1},
        year={2026}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds008861"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "MEG+EEG of 30 participants hearing attended and ignored speech-like sounds."
    )
    dataset_name: tp.ClassVar[str] = "ds008861"
