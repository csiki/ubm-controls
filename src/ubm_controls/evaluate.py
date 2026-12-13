"""NeuralBench evaluation of pretraining runs, one task queue per GPU.

The paper's ablations use AP-FT (``lpft_no-agg_attentive``): an attentive probe
for 3 epochs, then full finetuning, 3 finetuning seeds, on the primary dataset of
each task of the device benchmark. NeuralBench runs in-process without Slurm, one
experiment after another, so this script starts one queue per GPU.

    python -m ubm_controls.evaluate --device meg --download [--lite]   # data only
    python -m ubm_controls.evaluate --device meg [--lite] RUN [RUN ...]

Per-task exit codes go to ``$UNIVERSAL_BRAIN_DIR/eval_logs/status.tsv``; scores to
NeuralBench's SAVE_DIR. Collect them with ``ubm_controls.compare``.
"""

import argparse
import itertools
import os
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

NB = Path(__import__("neuralbench").__file__).parent
WRAPPER = "lpft_no-agg_attentive"  # AP-FT


def tasks(device: str, lite: bool) -> list[str]:
    """Task names of the device benchmark, ``task:dataset`` for its Lite suite."""
    if lite:
        suite = NB / "defaults" / "suites" / f"{device}_lite.yaml"
        return [f"{e['task']}:{e['dataset']}" for e in yaml.safe_load(suite.read_text())["evals"]]
    return sorted(p.name for p in (NB / "tasks" / device).iterdir()
                  if p.is_dir() and not p.name.startswith("_"))


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", help="run folders (best.ckpt + config.yaml)")
    parser.add_argument("--device", default="meg")
    parser.add_argument("--lite", action="store_true")
    parser.add_argument("--gpus", type=int, default=torch.cuda.device_count())
    parser.add_argument("--tasks", help="comma-separated subset of tasks (default: all)")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    task_list = args.tasks.split(",") if args.tasks else tasks(args.device, args.lite)
    base = [sys.executable, "-m", "neuralbench.cli", args.device]
    model = f"universal_brain_{args.device}"
    if args.download:
        subprocess.run([*base, *task_list, "-m", model, "--download"],
                       check=True)
        return
    if not args.runs:
        parser.error("give run folders, or --download")
    # (command, label) per job; the Dummy model's scores are the 0 of the normalized
    # score (ubm_controls.compare)
    jobs = [([*base, task, "-m", model, "--checkpoint", str(Path(run).resolve()),
              "-w", WRAPPER], f"{task}\t{run}")
            for run, task in itertools.product(args.runs, task_list)]
    jobs += [([*base, task, "-m", "dummy"], f"{task}\tdummy") for task in task_list]
    logs = Path(os.environ.get("UNIVERSAL_BRAIN_DIR", ".")) / "eval_logs"
    logs.mkdir(parents=True, exist_ok=True)
    status = logs / "status.tsv"
    procs = []
    n = max(1, args.gpus)
    for gpu in range(n):
        queue = jobs[gpu::n]
        if not queue:
            continue
        # each job's exit code is recorded; a failed task does not stop the queue
        script = "\n".join(
            f"{shlex.join(cmd)}; printf '%s\\t%s\\n' \"$?\" {shlex.quote(label)} "
            f">> {shlex.quote(str(status))}"
            for cmd, label in queue)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
        with open(logs / f"gpu{gpu}.log", "a") as log:
            procs.append(subprocess.Popen(["bash", "-c", script], env=env, stdout=log,
                                          stderr=subprocess.STDOUT))
    for p in procs:
        p.wait()
    failed = [line for line in status.read_text().splitlines() if not line.startswith("0\t")]
    print(f"{len(jobs)} jobs; {len(failed)} failed: see {status} (exit code, task, run)")


if __name__ == "__main__":
    main()
