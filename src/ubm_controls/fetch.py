"""Download, cache and (optionally) delete the raw data of each study of a run,
one study at a time, so that the raw corpus (≈20+ TB) never has to fit on disk.

    python -m ubm_controls.fetch list --devices eeg meg
    python -m ubm_controls.fetch run --devices eeg meg [--only NAME ...] [--skip NAME ...]
                                      [--delete-raw] [--with-peers] [--force]

For each study: ``Study.download()`` (studies needing a manual step print their
instructions and are skipped), then the timeline and extractor caches of its
chains (``ubm_controls.run prepare --study NAME``, so the cache keys are the run's),
then, with ``--delete-raw``, its raw folder is moved to ``<study>.deleted`` and
removed once a reload from cache succeeds. Status per study goes to
``$UNIVERSAL_BRAIN_DIR/fetch_status.tsv``; studies already ``cached`` or
``raw-deleted`` there are skipped unless ``--force``.

PEERS (Kahana2024Penn, ≈9k h, 9.6 TB raw) is skipped unless ``--with-peers``: it
must be downloaded whole before caching (its timelines are built from the raw
files), so it needs a volume of ≥12 TB.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

from ubm_controls import run as ubm_run


def studies(devices: list[str]) -> list[tuple[str, str, str]]:
    """``(pool, name, path)`` of every study of the run."""
    config = ubm_run.build(devices, gpus=1, batch=8)
    subsets = config["data"]["sampling"].get("subsets", {})
    import neuralset as ns

    catalog = ns.Study.catalog()
    out = []
    for chain in config["data"]["study"]["steps"].values():
        stack = [chain]
        while stack:
            node = stack.pop()
            if isinstance(node, dict):
                if "path" in node and node.get("name") in catalog:
                    pool = next((p for p, names in subsets.items()
                                 if node["name"] in names), "?")
                    out.append((pool, node["name"], str(node["path"])))
                stack.extend(v for k, v in node.items() if k != "infra")
            elif isinstance(node, list):
                stack.extend(node)
    return sorted(set(out))


#: words of the errors that studies raise when their data need a manual step
MANUAL_HINTS = ("manual", "by hand", "password", "agreement", "not available", "dua",
                "account", "login", "credential")


def _status_file() -> Path:
    from universal_brain import config_utils

    return Path(config_utils.UNIVERSAL_BRAIN_DIR) / "fetch_status.tsv"


def _log(name: str, stage: str, detail: str = "") -> None:
    line = f"{time.strftime('%F %T')}\t{name}\t{stage}\t{detail}"
    print(line, flush=True)
    with _status_file().open("a") as f:
        f.write(line.replace("\n", " ")[:2000] + "\n")


def _done() -> set[str]:
    """Studies whose last status is ``cached`` or ``raw-deleted``."""
    last: dict[str, str] = {}
    if _status_file().exists():
        for line in _status_file().read_text().splitlines():
            parts = line.split("\t")
            if len(parts) >= 3:
                last[parts[1]] = parts[2]
    return {name for name, stage in last.items() if stage in ("cached", "raw-deleted")}


def _du(path: Path) -> str:
    out = subprocess.run(["du", "-sh", str(path)], capture_output=True, text=True)
    return out.stdout.split("\t")[0] if out.returncode == 0 else "?"


def run_one(devices: list[str], name: str, path: str, delete_raw: bool) -> None:
    import neuralset as ns

    cls = ns.Study.catalog()[name]
    study = cls(path=path)
    Path(study.path).parent.mkdir(parents=True, exist_ok=True)
    try:
        study.download()
        _log(name, "downloaded", _du(study.path))
    except (NotImplementedError, RuntimeError) as error:
        manual = isinstance(error, NotImplementedError) or any(
            word in str(error).lower() for word in MANUAL_HINTS)
        _log(name, "MANUAL" if manual else "download-failed", str(error)[:1500])
        return
    except Exception as error:  # noqa: BLE001
        _log(name, "download-failed", repr(error)[:500])
        return
    cmd = [sys.executable, "-m", "ubm_controls.run", "prepare", "--devices", *devices,
           "--gpus", "1", "--batch", "8", "--study", name]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode:
        _log(name, "prepare-failed", proc.stderr[-1500:])
        return
    _log(name, "cached")
    if delete_raw:
        raw = Path(study.path)
        moved = raw.with_name(raw.name + ".deleted")
        raw.rename(moved)
        check = subprocess.run(cmd, capture_output=True, text=True)  # must hit cache
        if check.returncode:
            moved.rename(raw)
            _log(name, "raw-kept", "reload without raw failed: " + check.stderr[-800:])
            return
        shutil.rmtree(moved)
        _log(name, "raw-deleted")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=("list", "run"))
    parser.add_argument("--devices", nargs="+", required=True, choices=tuple(ubm_run.SHARES))
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--skip", nargs="*", default=[])
    parser.add_argument("--delete-raw", action="store_true")
    parser.add_argument("--with-peers", action="store_true",
                        help="include Kahana2024Penn (9.6 TB raw, fetched whole)")
    parser.add_argument("--force", action="store_true", help="redo finished studies")
    args = parser.parse_args()
    items = studies(args.devices)
    skip = set(args.skip) | (set() if args.with_peers else {"Kahana2024Penn"})
    if args.only:
        items = [i for i in items if i[1] in args.only]
    items = [i for i in items if i[1] not in skip]
    if args.cmd == "list":
        for pool, name, path in items:
            print(f"{pool}\t{name}\t{path}")
        print(f"{len(items)} studies", file=sys.stderr)
        return
    _status_file().parent.mkdir(parents=True, exist_ok=True)
    done = set() if args.force else _done()
    for _, name, path in items:
        if name in done:
            print(f"{name}: done, skipped (--force to redo)", flush=True)
            continue
        try:
            run_one(args.devices, name, path, args.delete_raw)
        except Exception:  # noqa: BLE001
            _log(name, "error", traceback.format_exc()[-1500:])
        free = shutil.disk_usage(os.getenv("NEURALSET_STUDY_FOLDER", "/")).free / 1e12
        if free < 0.3:
            _log(name, "STOP", f"only {free:.2f} TB free")
            break


if __name__ == "__main__":
    main()
