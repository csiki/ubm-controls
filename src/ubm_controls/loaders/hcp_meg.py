"""HCP-MEG resting state, the HCP paradigm public neuralfetch 0.5.0 leaves out
(UBM ``meg.yaml``: ``hcprest``)."""

import typing as tp

from neuralfetch.studies.larsonprior2013adding import _LarsonPrior2013AddingBase


class LarsonPrior2013AddingRest(_LarsonPrior2013AddingBase):
    """HCP-MEG resting state: eyes-open fixation, three runs per participant.

    Resting-state MEG from the WU-Minn Human Connectome Project Young Adult cohort,
    loaded like neuralfetch's ``LarsonPrior2013Adding*`` task classes (raw 4D
    scans, ``dev_head_t`` from the run's coil localization).

    Experimental Design:
        - MEG recordings (4D Neuroimaging MAGNES 3600, 248 magnetometers and
          23 reference channels, 2034.51 Hz), with ECG, EOG and EMG
        - Up to 95 participants (HCP S1200 MEG release)
        - 1 session, 3 runs (scans 3-5, ``Restin``) of ~6 min, eyes open on a
          fixation cross

    Download Requirements:
        - Manual: accept the WU-Minn HCP Open Access Data Use Terms on
          ConnectomeDB and download ``<subject>/unprocessed/MEG/{3,4,5}-Restin/4D/``
          (``c,rfDC`` and ``config``) yourself, e.g. from HCP's S3 bucket with the
          AWS keys ConnectomeDB issues; ``download()`` raises an error listing the
          files and the folder layout under ``download/``

    Notes:
        - No stimulus events: Meg rows only.
        - Unprocessed 4D data; HCP bad channels / segments and ICA are not
          applied. No head-shape digitization is released.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("HCP-MEG Rest",)
    description: tp.ClassVar[str] = (
        "Resting-state MEG (3 runs of ~6 min) from HCP Young Adult participants."
    )

    _KIND: tp.ClassVar[str] = "Restin"
    _RUNS: tp.ClassVar[tuple[int, ...]] = (3, 4, 5)
    _LOCK: tp.ClassVar[str | None] = None
