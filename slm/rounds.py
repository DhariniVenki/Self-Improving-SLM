"""Names and bookkeeping for the multi-round experiments (ReST-EM style).

Round k of run R (R is B or C) is called R_r{k}. Its training set is built
from samples of the previous round's model (round 1: the base model, run A)
and lives in R_r{k}/data; its model is always a new LoRA on the base model.
Repeats with other training seeds are R_r{k}_seed{s}, as in the fixes.

Run C uses the same samples and caps as B; the only difference is that it
keeps failing samples too, so B and C still differ only in the filter.
"""
from __future__ import annotations

from .selftrain import distinct_counts


def round_run(run: str, k: int) -> str:
    return f"{run}_r{k}"


def sample_source(run: str, k: int) -> str:
    """The run whose model generates the samples for round k."""
    return "A" if k == 1 else round_run(run, k - 1)


def seed_run(run: str, seed: int) -> str:
    return run if seed == 0 else f"{run}_seed{seed}"


def repeats(run: str, seeds: list[int]) -> list[str]:
    return [run] + [seed_run(run, s) for s in seeds]


def all_rounds(cfg: dict) -> list[tuple[str, int, str]]:
    """(run, round, filter) in the order they must be trained: round by round."""
    r = cfg["rounds"]
    return [(run, k, filt) for k in range(1, r["n_rounds"] + 1) for run, filt in r["runs"].items()]


def choose_round(heldout: dict[int, float]) -> int:
    """Round with the best heldout pass@1; ties go to the earlier round."""
    return max(sorted(heldout), key=lambda k: (heldout[k], -k))


def diversity(records: list[dict]) -> dict:
    """How varied a model's sampled solutions are (sampled on train).

    Self-training on its own outputs can narrow what a model writes. We track
    the distinct passing programs per solved problem (after normalizing away
    comments and formatting) and how many problems get any passing sample.
    """
    by_task: dict[int, int] = {}
    for r in records:
        by_task[r["task_id"]] = by_task.get(r["task_id"], 0) + 1
    k = max(by_task.values())
    distinct = distinct_counts(records, only_passing=True)
    solved = [n for n in distinct.values() if n > 0]
    return {
        "samples_per_problem": k,
        "problems": len(by_task),
        "problems_solved": len(solved),
        "distinct_passing_per_solved_problem": sum(solved) / len(solved) if solved else 0.0,
        "distinct_passing_total": sum(solved),
    }
