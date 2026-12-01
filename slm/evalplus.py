"""Score programs on MBPP+ (EvalPlus), which adds many tests to MBPP problems.

Our sandbox checks each program on the 3 MBPP tests. Passing those can still
be wrong: the tests are few and weak. MBPP+ (Liu et al., 2023) has about 100
times more tests for 378 MBPP problems, so a program that passes our tests
but fails MBPP+ is a false positive of our filter. We use it in two places:

    evaluation     greedy programs on test: how many of our passes hold up
    training data  examples kept for B and C: how many are actually correct

MBPP+'s `test` field is one script that defines its inputs and expected
outputs and calls the solution's function by name. We only use problems whose
function name matches the one in our MBPP tests, so the model (which sees our
test in its prompt) wrote the function MBPP+ calls.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from .prompts import extract_code
from .sandbox import run_many

_CALL = re.compile(r"assertion\(\s*(\w+)\(")


def entry_point(test: str) -> str | None:
    m = _CALL.search(test)
    return m.group(1) if m else None


def _imports(value) -> str:
    if isinstance(value, str):
        value = ast.literal_eval(value) if value.strip() else []
    return "\n".join(value or [])


def load_mbppplus(cfg: dict) -> list[dict]:
    from datasets import load_dataset

    ep = cfg["evalplus"]
    ds = load_dataset(ep["dataset"], revision=ep["revision"], split="test")
    return [{"task_id": int(ex["task_id"]), "test": ex["test"], "imports": _imports(ex["test_imports"])}
            for ex in ds]


def match(plus: list[dict], problems: dict[int, dict]) -> tuple[dict[int, dict], list[int]]:
    """MBPP+ problems usable with our prompts, keyed by task_id, and the ids left out."""
    usable, skipped = {}, []
    for p in plus:
        ours = problems.get(p["task_id"])
        name = entry_point(p["test"])
        if ours is None or name is None or not any(re.search(rf"\b{name}\s*\(", t) for t in ours["test_list"]):
            skipped.append(p["task_id"])
            continue
        usable[p["task_id"]] = {**p, "setup": "\n".join(x for x in (p["imports"], ours["test_setup_code"]) if x)}
    return usable, sorted(skipped)


def programs_from_records(records: list[dict]) -> list[dict]:
    """Programs from evaluate.py records (one per sample)."""
    return [{"task_id": r["task_id"], "sample_idx": r["sample_idx"], "code": r["code"],
             "base_passed": bool(r["passed"])} for r in records]


def programs_from_examples(examples: list[dict]) -> list[dict]:
    """Programs from a training set (build_dataset.py's train.jsonl).

    base_passed is whether the sample passed our tests; references count as passing.
    """
    return [{"task_id": e["task_id"], "sample_idx": e["sample_idx"], "code": extract_code(e["response"]),
             "base_passed": e["status"] in ("pass", "reference")} for e in examples]


def score(programs: list[dict], usable: dict[int, dict], cfg: dict) -> list[dict]:
    """Run each program on its problem's MBPP+ tests. Programs on other problems are dropped."""
    ep = cfg["evalplus"]
    todo = [p for p in programs if p["task_id"] in usable]
    jobs = [{"code": p["code"], "tests": [usable[p["task_id"]]["test"]], "setup": usable[p["task_id"]]["setup"]}
            for p in todo]
    results = run_many(jobs, timeout_s=ep["timeout_s"], memory_mb=ep["memory_mb"],
                       workers=cfg["sandbox"]["workers"])
    return [{**{k: p[k] for k in ("task_id", "sample_idx", "base_passed")},
             "plus_status": r["status"], "plus_passed": r["passed"], "plus_error": r["error"]}
            for p, r in zip(todo, results)]


def summarize(records: list[dict]) -> dict:
    n = len(records)
    base = sum(r["base_passed"] for r in records)
    plus = sum(r["base_passed"] and r["plus_passed"] for r in records)
    return {
        "n_programs": n,
        "n_problems": len({r["task_id"] for r in records}),
        "base_pass": base,
        # Correct by MBPP+ means passing both our tests and MBPP+'s.
        "plus_pass": plus,
        "base_pass_plus_fail": base - plus,
        "base_pass_rate": base / n if n else 0.0,
        "plus_pass_rate": plus / n if n else 0.0,
        # Of the programs our tests accept, the share MBPP+ rejects.
        "false_positive_share": (base - plus) / base if base else 0.0,
    }


def save(records: list[dict], summary: dict, out_dir: str | Path, meta: dict) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "records.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    (out_dir / "summary.json").write_text(json.dumps({**meta, **summary}, indent=2))
