"""Universal Brain Model pretraining runs on one node, without Slurm.

The run config comes from ``universal_brain.launch.build_config``, i.e. the
paper's recipe (extended corpus, fused stimulus targets, 90,000 steps, one-cycle
LR, the ablation grid's overrides). Only the infrastructure is adapted: local
processes instead of Slurm, local folders, W&B offline unless a key is set.

    python -m ubm_controls.run config  --devices eeg meg --gpus 4
    python -m ubm_controls.run prepare --devices eeg meg [--study NAME]
    torchrun --standalone --nproc_per_node 4 -m ubm_controls.run train --devices eeg meg --gpus 4
    python -m ubm_controls.run train --devices eeg meg --gpus 1 --accumulate 8   # one 48 GB GPU

Batch (windows per step), ``--batch``:
  joint-share  the devices' share of the 5-device run's 1,024 windows (paper's
               sampling shares: EEG 29 %, MEG 15 %, iEEG 30 %, fMRI 17 %, fNIRS 9 %),
               rounded down to a multiple of 8; EEG+MEG: 448. Default for 2+ devices.
  fifth        204, the paper's single-device ablation. Default for 1 device.
  joint        1,024.
  <int>        any number.
The batch must split over GPUs x accumulation steps (204: 1, 2, 3, 4, 6 or 12 GPUs).
"""

import argparse
import logging
import os
import sys
import typing as tp
from pathlib import Path

import yaml

LOGGER = logging.getLogger("ubm_controls")

STEPS_PER_EPOCH = 3000  # defaults.yaml: train_samples = 3000 x batch
JOINT_BATCH = 1024
SHARES = {"eeg": 0.29, "meg": 0.15, "ieeg": 0.30, "fmri": 0.17, "fnirs": 0.09}  # Table S5
ABLATION_OVERRIDES = {  # configs/grids/ablations.yaml
    "patience": None,
    "callbacks.StepCheckpoint": {"every_n_steps": 1500},
}


def batch_size(devices: tp.Sequence[str], batch: str | int | None) -> int:
    """Global windows per step for ``devices`` under the ``batch`` rule."""
    if batch is None:
        batch = "joint-share" if len(devices) > 1 else "fifth"
    if isinstance(batch, int) or str(batch).isdigit():
        return int(batch)
    if batch == "joint":
        return JOINT_BATCH
    if batch == "fifth":
        return 204
    if batch == "joint-share":
        return int(JOINT_BATCH * sum(SHARES[d] for d in devices)) // 8 * 8
    raise ValueError(f"unknown batch rule {batch!r}")


def _cpus() -> int:
    return int(os.getenv("UBM_CPUS") or max(1, (os.cpu_count() or 2) - 2))


def _localize(node: tp.Any, max_jobs: int) -> None:
    """Data-side infra (timelines, extractors, stimulus models): Slurm/auto ->
    a local process pool of at most ``max_jobs`` workers."""
    if isinstance(node, dict):
        if node.get("cluster") in ("auto", "slurm", "local"):
            node["cluster"] = "processpool"
            node["max_jobs"] = max_jobs
            for key in ("slurm_partition", "slurm_qos", "slurm_account",
                        "slurm_constraint", "slurm_setup"):
                node.pop(key, None)
        for value in node.values():
            _localize(value, max_jobs)
    elif isinstance(node, list):
        for value in node:
            _localize(value, max_jobs)


def build(devices: tp.Sequence[str], gpus: int, batch: str | int | None = None,
          seed: int | None = None, size: str = "base", stim: str | None = "fused",
          dataset: str = "extended", extra: tp.Mapping[str, tp.Any] | None = None,
          accumulate: int = 1) -> dict:
    """Run config of ``devices`` on ``gpus`` local GPUs, each step accumulated
    over ``accumulate`` micro-batches (same windows per optimizer step)."""
    from universal_brain import config_utils, launch

    global_batch = batch_size(devices, batch)
    if global_batch % (gpus * accumulate):
        raise ValueError(f"batch {global_batch} does not split over {gpus} GPUs "
                         f"x {accumulate} accumulation steps")
    overrides = dict(ABLATION_OVERRIDES)
    overrides.update({
        # per-GPU windows per optimizer step; neuraltrain divides it by accumulate
        "data.batch_size": global_batch // gpus,
        "accumulate_grad_batches": accumulate,
        "data.sampling.train_samples": STEPS_PER_EPOCH * global_batch,
    })
    if seed is not None:
        overrides["seed"] = seed
    config = launch.build_config(list(devices), dataset=dataset, size=size, stim=stim,
                                 group="ubm_controls", overrides=overrides)
    name = f"{config['wandb_config']['name']}-b{global_batch}-s{config['seed']}"
    folder = Path(config_utils.UNIVERSAL_BRAIN_DIR) / "runs" / name
    config["infra"] = {
        "folder": str(folder), "cluster": None, "nodes": 1, "gpus_per_node": gpus,
        "mode": "retry", "cpus_per_task": _cpus(),
    }
    _localize(config["data"], max_jobs=_cpus())
    _localize(config["brain_model_config"], max_jobs=_cpus())
    config["data"]["num_workers"] = int(os.getenv("UBM_LOADER_WORKERS", "8"))
    config["wandb_config"].update({
        "name": name, "host": os.getenv("WANDB_HOST") or None,
        "entity": os.getenv("WANDB_ENTITY") or None,
        "project": os.getenv("WANDB_PROJECT", "ubm-controls"),
        "offline": not os.getenv("WANDB_API_KEY"),
    })
    return config_utils.merge(config, extra or {})


def loaded_studies(chain: tp.Any) -> set[str]:
    """Names of the studies a chain loads (nodes with a data ``path``), not the
    NeuralBench siblings its holdout steps only mention."""
    import neuralset as ns

    catalog = ns.Study.catalog()
    names, stack = set(), [chain]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if "path" in node and node.get("name") in catalog:
                names.add(node["name"])
            stack.extend(v for k, v in node.items() if k != "infra")
        elif isinstance(node, list):
            stack.extend(node)
    return names


def experiment(config: dict) -> tp.Any:
    from neuraltrain.pretrain.main import PretrainingExperiment

    return PretrainingExperiment(**config)


def _config_from(args: argparse.Namespace) -> dict:
    return build(args.devices, args.gpus, args.batch, args.seed, args.size,
                 None if args.no_stim else "fused", args.dataset, args.override,
                 args.accumulate)


def cmd_config(args: argparse.Namespace) -> None:
    config = _config_from(args)
    yaml.safe_dump(config, sys.stdout, sort_keys=False, width=100)
    data, infra = config["data"], config["infra"]
    print(f"# {config['wandb_config']['name']}: {infra['gpus_per_node']} GPUs x "
          f"{data['batch_size'] // config['accumulate_grad_batches']} windows x "
          f"{config['accumulate_grad_batches']} accumulation, {config['n_epochs']} epochs x "
          f"{STEPS_PER_EPOCH} steps; folder {infra['folder']}", file=sys.stderr)


def cmd_prepare(args: argparse.Namespace) -> None:
    config = _config_from(args)
    if args.study:  # one study at a time: download, cache, delete raw
        steps = config["data"]["study"]["steps"]
        keep = {k: v for k, v in steps.items() if args.study in loaded_studies(v)}
        if not keep:
            raise SystemExit(f"no study chain loads {args.study}")
        config["data"]["study"]["steps"] = keep
        config["data"]["sampling"].pop("subsets", None)
        config["data"]["sampling"].pop("subset_weights", None)
    experiment(config).data.prepare()


def cmd_train(args: argparse.Namespace) -> None:
    xp = experiment(_config_from(args))
    # the undecorated method: every torchrun rank runs it, no exca job wrapping
    xp.infra._infra_method.method(xp)


def add_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--devices", nargs="+", required=True, choices=tuple(SHARES))
    p.add_argument("--gpus", type=int, default=int(os.getenv("WORLD_SIZE", "1")),
                   help="GPUs of the run (default: torchrun's WORLD_SIZE, else 1)")
    p.add_argument("--accumulate", type=int, default=1,
                   help="micro-batches per optimizer step (GPUs < 80 GB)")
    p.add_argument("--batch", help="joint-share | fifth | joint | <int>")
    p.add_argument("--seed", type=int, help="pretraining seed (paper: 33)")
    p.add_argument("--size", default="base", help="xtiny | tiny | small | base | large")
    p.add_argument("--dataset", default="extended", choices=("base", "extended"))
    p.add_argument("--no-stim", action="store_true", help="no stimulus targets")
    p.add_argument("--override", type=yaml.safe_load, default={},
                   help='YAML mapping of dotted overrides, e.g. "{max_steps: 50}"')


def main(argv: tp.Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("config", "prepare", "train"):
        p = sub.add_parser(name)
        add_run_args(p)
        if name == "prepare":
            p.add_argument("--study", help="only the chains loading this study")
    args = parser.parse_args(argv)
    {"config": cmd_config, "prepare": cmd_prepare, "train": cmd_train}[args.cmd](args)


if __name__ == "__main__":
    main()
