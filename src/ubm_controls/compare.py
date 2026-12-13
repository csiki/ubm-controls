"""Paired comparison of two pretraining runs on a NeuralBench device benchmark.

Reads the cached NeuralBench results of both runs (``ubm_controls.evaluate``,
AP-FT) and of the Dummy model, normalizes each task's headline metric between the
Dummy score (0) and a perfect score (1), as NeuralBench does, and reports the
mean over tasks per run and the paired difference A − B with a 95 % bootstrap
interval: tasks resampled within categories, then finetuning seeds within tasks
(paper, Section A.4).

    python -m ubm_controls.compare RUN_A RUN_B [--device meg] [--lite] [--out results.csv]
"""

import argparse
import os
import typing as tp
from pathlib import Path

import numpy as np
import pandas as pd

from ubm_controls.evaluate import WRAPPER, tasks

# NeuralBench draws plots while collecting results, from threads: no GUI backend
os.environ.setdefault("MPLBACKEND", "Agg")


def normalized_scores(device: str, task_list: list[str], run: str) -> pd.DataFrame:
    """Per task and finetuning seed: the run's score normalized by the Dummy floor."""
    from neuralbench.aggregator import BenchmarkAggregator
    from neuralbench.cli import run_benchmark
    from neuralbench.plots.normalized_summary import compute_normalized_long
    from neuralbench.plots.tables import build_results_df

    results = run_benchmark(device, task_list, model=f"universal_brain_{device}",
                            checkpoint=str(Path(run).resolve()),
                            downstream_wrapper=WRAPPER, plot_cached=True)
    results += run_benchmark(device, task_list, model="dummy", plot_cached=True)
    mapping = BenchmarkAggregator.model_fields["loss_to_metric_mapping"].default
    df = build_results_df(results, mapping)
    norm = compute_normalized_long(df, ceiling="perfect", clip=True)
    norm = norm[~norm.model_name.str.startswith(("Dummy", "Chance"))]
    if norm.model_name.nunique() != 1:
        raise ValueError(f"expected one model in {run}, got {norm.model_name.unique()}")
    return norm[["task_name", "category", "seed", "norm_score"]]


def bootstrap_diff(a: pd.DataFrame, b: pd.DataFrame, n: int = 10_000,
                   rng: np.random.Generator | None = None) -> tuple[float, float, float]:
    """Mean over tasks of A − B (×100) and its 95 % interval. Finetuning seeds are
    shared by both runs, so each task's difference is paired by seed."""
    rng = rng or np.random.default_rng(0)
    paired = a.merge(b, on=["task_name", "category", "seed"], suffixes=("_a", "_b"))
    paired["diff"] = paired.norm_score_a - paired.norm_score_b
    per_task = paired.groupby("task_name")["diff"].apply(np.asarray)
    category = paired.drop_duplicates("task_name").set_index("task_name").category
    by_cat: dict[str, list[str]] = {}
    for task in per_task.index:
        by_cat.setdefault(str(category[task]), []).append(task)
    point = 100 * float(np.mean([d.mean() for d in per_task]))
    draws = np.empty(n)
    for i in range(n):
        means = [rng.choice(per_task[t], len(per_task[t])).mean()
                 for members in by_cat.values()
                 for t in rng.choice(members, size=len(members), replace=True)]
        draws[i] = 100 * np.mean(means)
    low, high = np.percentile(draws, [2.5, 97.5])
    return point, float(low), float(high)


def main(argv: tp.Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_a")
    parser.add_argument("run_b")
    parser.add_argument("--device", default="meg")
    parser.add_argument("--lite", action="store_true")
    parser.add_argument("--tasks", help="comma-separated subset of tasks (default: all)")
    parser.add_argument("--out", help="CSV of per-task, per-seed scores of both runs")
    args = parser.parse_args(argv)
    task_list = args.tasks.split(",") if args.tasks else tasks(args.device, args.lite)
    a = normalized_scores(args.device, task_list, args.run_a)
    b = normalized_scores(args.device, task_list, args.run_b)
    if args.out:
        pd.concat([a.assign(run="A"), b.assign(run="B")]).to_csv(args.out, index=False)
    point, low, high = bootstrap_diff(a, b)
    print(f"tasks scored: A {a.task_name.nunique()}, B {b.task_name.nunique()} "
          "(the difference uses tasks and seeds scored in both)")
    print(f"score A {100 * a.groupby('task_name').norm_score.mean().mean():.1f}, "
          f"B {100 * b.groupby('task_name').norm_score.mean().mean():.1f} "
          "(mean over tasks, 0 = dummy, 100 = perfect)")
    print(f"A - B = {point:+.2f} [{low:+.2f}, {high:+.2f}] (95 % bootstrap)")


if __name__ == "__main__":
    main()
