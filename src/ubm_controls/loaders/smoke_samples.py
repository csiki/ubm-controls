"""Two-run sample of Bel2026PetitListen for the pipeline smoke test (train/val
split by timeline needs at least two recordings)."""

import typing as tp

from neuralfetch import download
from neuralfetch.studies.bel2026petit import CHAPTER_PATHS, Bel2026PetitListen
from neuralset.events import study

_RUNS = ("01", "02")


class Bel2026PetitListenSmoke(Bel2026PetitListen):
    """Bel2026PetitListen, subject 26, runs 01 and 02 only."""

    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=2, num_subjects=1, num_events_in_query=3500,
        event_types_in_query={"Audio", "Meg", "Sentence", "Text", "Word"},
        data_shape=(306, 617000), frequency=1000.0)

    def _download(self, overwrite: bool = False) -> None:
        include = ["participants.tsv", "dataset_description.json"]
        for run in _RUNS:
            r = int(run)
            include += [
                f"sub-26/ses-01/meg/sub-26_ses-01_task-listen_run-{run}*",
                f"sourcedata/task-listen_run-{run}_extra_info.tsv",
                f"sourcedata/stimuli/txt_laser/run{r}.txt",
                f"sourcedata/stimuli/audio/{CHAPTER_PATHS[r - 1]}",
            ]
        download.Openneuro(folder="", study="ds007523", dset_dir=self.path,
                           include=include).download(overwrite=overwrite)

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for run in _RUNS:
            yield dict(subject="26", session="01", task=self.task, run=run)
