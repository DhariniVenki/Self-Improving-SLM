"""Choose the rounds to report and build the final tables (notebooks/final_experiments_colab.ipynb).

    # After every round is scored on heldout: choose a round per run, without looking at test
    python scripts/final_report.py select

    # After the repeats, EvalPlus and LiveCodeBench: all final numbers
    python scripts/final_report.py report

Writes to <output_dir>/final/: selection.json, report.json, report.md.
Missing pieces (e.g. LiveCodeBench not run yet) are reported as missing, so
the report can be rebuilt as results come in.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from slm.analysis import (gain_recovered, group_difference, holm, load_run, mcnemar,  # noqa: E402
                          passed_by_task, status_shares)
from slm.config import load_config  # noqa: E402
from slm.rounds import choose_round, diversity, repeats, round_run  # noqa: E402


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def read_jsonl(path: Path) -> list[dict] | None:
    if not path.exists():
        return None
    with open(path) as f:
        return [json.loads(line) for line in f]


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}"


def select(cfg: dict, out: Path) -> None:
    root = cfg["output_dir"]
    n = cfg["rounds"]["n_rounds"]
    result = {"chosen": {}, "heldout": {}}
    for run in cfg["rounds"]["runs"]:
        scores = {}
        for k in range(1, n + 1):
            got = load_run(root, round_run(run, k), "heldout")
            if got is None:
                sys.exit(f"{round_run(run, k)} has no heldout results yet.")
            scores[k] = got[0]["pass@1"]
        k = choose_round(scores)
        result["chosen"][run] = round_run(run, k)
        result["heldout"][run] = {round_run(run, i): s for i, s in scores.items()}
        print(f"{run}: " + ", ".join(f"round {i} {pct(s)}" for i, s in scores.items()) + f"  -> round {k}")
    result["context"] = {r: (load_run(root, r, "heldout") or [{"pass@1": None}])[0]["pass@1"] for r in ("A", "D")}
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(json.dumps(result, indent=2))


def rounds_table(cfg: dict, root: Path) -> tuple[list[dict], list[str]]:
    k_samples = cfg["rounds"]["sample_k"]
    rows = []
    sources = [("A", 0, "A")] + [(run, k, round_run(run, k)) for run in cfg["rounds"]["runs"]
                                for k in range(1, cfg["rounds"]["n_rounds"] + 1)]
    for run, k, name in sources:
        row = {"run": run, "round": k, "name": name}
        data = read_json(root / name / "data" / "stats.json")
        if data:
            row.update(n_examples=data["n_examples"], problems_with_examples=data["problems_with_examples"],
                       share_not_passing=data["share_not_passing"])
        data_plus = read_json(root / name / "data" / "evalplus" / "summary.json")
        if data_plus:
            # Of the examples on MBPP+ problems that passed our tests, the share MBPP+ rejects.
            row["data_false_positive_share"] = data_plus["false_positive_share"]
            row["data_plus_correct_share"] = data_plus["plus_pass_rate"]
        sample = read_jsonl(root / name / "train" / f"sample{k_samples}" / "records.jsonl")
        summ = read_json(root / name / "train" / f"sample{k_samples}" / "summary.json")
        if sample and summ:
            row.update(train_sample_pass1=summ["pass@1"], train_pass_at_k=summ[f"pass@{k_samples}"],
                       **diversity(sample))
        for split in ("heldout", "test"):
            got = load_run(root, name, split)
            if got:
                row[f"{split}_pass@1"] = got[0]["pass@1"]
                row[f"{split}_shown_pass_hidden_fail"] = got[0]["shown_pass_hidden_fail"]
        plus = read_json(root / name / "test" / "greedy" / "evalplus" / "summary.json")
        if plus:
            row["test_plus_pass_rate"] = plus["plus_pass_rate"]
            row["test_base_pass_rate_on_plus"] = plus["base_pass_rate"]
        lcb = read_json(root / name / "livecodebench" / "greedy" / "summary.json")
        if lcb:
            row["livecodebench_pass@1"] = lcb["pass@1"]
        rows.append(row)

    lines = ["### Rounds (seed 0)", "",
             "Round 0 is the base model. Train columns: the model's own 32 samples per training problem, "
             "which become the next round's data. Data columns: the training set of this round.", "",
             "| Model | Examples | Data not passing | Data wrong by MBPP+ | Train pass@1 | Train pass@32 "
             "| Solved | Distinct per solved | Heldout | Test | Test MBPP+ | LiveCodeBench |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['name']} | {r.get('n_examples', '-')} | {pct(r.get('share_not_passing'))} "
                     f"| {pct(r.get('data_false_positive_share'))} | {pct(r.get('train_sample_pass1'))} "
                     f"| {pct(r.get('train_pass_at_k'))} | {r.get('problems_solved', '-')} "
                     f"| {r.get('distinct_passing_per_solved_problem', 0):.2f} | {pct(r.get('heldout_pass@1'))} "
                     f"| {pct(r.get('test_pass@1'))} | {pct(r.get('test_plus_pass_rate'))} "
                     f"| {pct(r.get('livecodebench_pass@1'))} |")
    return rows, lines + [""]


def final_groups(cfg: dict, chosen: dict[str, str]) -> dict[str, list[str]]:
    seeds = cfg["rounds"]["repeat_seeds"]
    groups = {"A": ["A"] + [f"A_repeat{s}" for s in seeds], "D": repeats("D", seeds)}
    for run, name in chosen.items():
        groups[run] = repeats(name, seeds)
    return groups


def comparisons(cfg: dict, root: Path, groups: dict[str, list[str]]) -> tuple[dict, list[str]]:
    pairs = [("A", "B"), ("A", "C"), ("A", "D"), ("C", "B"), ("D", "B")]
    result, lines = {}, []
    for split in ("test", "heldout"):
        data, missing = {}, []
        for g, runs in groups.items():
            got = [load_run(root, r, split) for r in runs]
            missing += [r for r, x in zip(runs, got) if x is None]
            data[g] = {"scores": [x[0]["pass@1"] for x in got if x],
                       "passed": [passed_by_task(x[1]) for x in got if x],
                       "shown_pass_hidden_fail": [x[0]["shown_pass_hidden_fail"] for x in got if x],
                       "status": [status_shares(x[1]) for x in got if x]}
        if missing:
            lines += [f"### {split}: missing {', '.join(missing)}", ""]
            continue
        mean = {g: sum(d["scores"]) / len(d["scores"]) for g, d in data.items()}
        lines += [f"### Final comparison on {split} (3 repeats each)", "",
                  "| Run | Models | Repeats | Mean pass@1 | Shown pass, hidden fail |", "|---|---|---|---|---|"]
        for g, d in data.items():
            each = ", ".join(pct(s) for s in d["scores"])
            lines.append(f"| {g} | {groups[g][0]} | {each} | {pct(mean[g])} "
                         f"| {sum(d['shown_pass_hidden_fail']) / len(d['scores']):.1f} |")
        lines.append("")

        tests = []
        for a, b in pairs:
            for i in range(len(groups[a])):
                tests.append(mcnemar(data[a]["passed"][i], data[b]["passed"][i]))
        for t, p in zip(tests, holm([t["p_value"] for t in tests])):
            t["p_value_holm"] = p
        rows, per = [], len(groups["A"])
        for j, (a, b) in enumerate(pairs):
            diff = group_difference(data[a]["passed"], data[b]["passed"])
            pt = tests[j * per:(j + 1) * per]
            rows.append({"first": a, "second": b, **diff, "mcnemar_by_repeat": pt})
            lines.append(f"- {b} minus {a}: {100 * diff['difference']:+.1f} points "
                         f"[{100 * diff['ci95'][0]:+.1f}, {100 * diff['ci95'][1]:+.1f}]; McNemar p per repeat "
                         f"(Holm over all {len(tests)}): " + ", ".join(f"{t['p_value_holm']:.3f}" for t in pt))
        gain = gain_recovered(mean["A"], mean["B"], mean["D"])
        lines.append(f"- Share of D's gain over A recovered by B: {'n/a (D does not beat A)' if gain is None else pct(gain) + '%'}")
        lines.append("")

        statuses = {g: {s: sum(x[s] for x in d["status"]) / len(d["status"]) for s in d["status"][0]}
                    for g, d in data.items()}
        names = list(next(iter(statuses.values())))
        lines += ["Failure types (share of problems, mean over repeats):", "",
                  "| Run | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for g, st in statuses.items():
            lines.append(f"| {g} | " + " | ".join(pct(st[s]) for s in names) + " |")
        lines.append("")
        result[split] = {"scores": {g: d["scores"] for g, d in data.items()}, "mean": mean,
                         "comparisons": rows, "gain_recovered_B": gain, "status_shares": statuses}
    return result, lines


def evalplus_table(root: Path, groups: dict[str, list[str]]) -> tuple[dict, list[str]]:
    out, lines = {}, ["### MBPP+ on test (greedy programs, problems MBPP+ covers)", "",
                      "| Run | Pass ours | Pass MBPP+ too | Pass ours, fail MBPP+ | False-positive share |",
                      "|---|---|---|---|---|"]
    for g, runs in groups.items():
        got = [read_json(root / r / "test" / "greedy" / "evalplus" / "summary.json") for r in runs]
        if not all(got):
            lines.append(f"| {g} | missing | | | |")
            continue
        m = lambda key: sum(x[key] for x in got) / len(got)
        out[g] = {k: m(k) for k in ("base_pass_rate", "plus_pass_rate", "base_pass_plus_fail", "false_positive_share")}
        out[g]["n_problems"] = got[0]["n_problems"]
        lines.append(f"| {g} | {pct(out[g]['base_pass_rate'])} | {pct(out[g]['plus_pass_rate'])} "
                     f"| {out[g]['base_pass_plus_fail']:.1f} | {pct(out[g]['false_positive_share'])} |")
    if out:
        lines.append(f"\nMean over 3 repeats; {next(iter(out.values()))['n_problems']} test problems.")
    return out, lines + [""]


def livecodebench_table(root: Path, groups: dict[str, list[str]]) -> tuple[dict, list[str]]:
    out, passed = {}, {}
    lines = ["### LiveCodeBench (problems released after the model, seed 0)", "",
             "| Run | Model | pass@1 | Easy | Medium | Hard | vs A: only A / only run, McNemar p |",
             "|---|---|---|---|---|---|---|"]
    for g, runs in groups.items():
        d = root / runs[0] / "livecodebench" / "greedy"
        summ, recs = read_json(d / "summary.json"), read_jsonl(d / "records.jsonl")
        if not summ or not recs:
            lines.append(f"| {g} | {runs[0]} | missing | | | | |")
            continue
        passed[g] = {r["question_id"]: bool(r["passed"]) for r in recs}
        out[g] = {"pass@1": summ["pass@1"], "n_problems": summ["n_problems"],
                  "by_difficulty": {k: v["pass@1"] for k, v in summ["by_difficulty"].items()}}
    for g, o in out.items():
        diff = o["by_difficulty"]
        vs = ""
        if g != "A" and "A" in passed:
            t = mcnemar(passed["A"], passed[g])
            o["mcnemar_vs_A"] = t
            vs = f"{t['only_first']} / {t['only_second']}, p={t['p_value']:.3f}"
        lines.append(f"| {g} | {groups[g][0]} | {pct(o['pass@1'])} | {pct(diff.get('easy'))} "
                     f"| {pct(diff.get('medium'))} | {pct(diff.get('hard'))} | {vs} |")
    if out:
        lines.append(f"\n{next(iter(out.values()))['n_problems']} problems.")
    return out, lines + [""]


def report(cfg: dict, out: Path) -> None:
    root = Path(cfg["output_dir"])
    selection = read_json(out / "selection.json")
    if selection is None:
        sys.exit("Run `final_report.py select` first.")
    chosen = selection["chosen"]
    groups = final_groups(cfg, chosen)

    lines = ["# Final results", "",
             "Chosen on heldout: " + ", ".join(f"{r} = {n}" for r, n in chosen.items()) +
             ". Heldout was used to choose rounds, so test is the split to quote.", ""]
    rows, l1 = rounds_table(cfg, root)
    comp, l2 = comparisons(cfg, root, groups)
    plus, l3 = evalplus_table(root, groups)
    lcb, l4 = livecodebench_table(root, groups)
    lines += l1 + l2 + l3 + l4
    result = {"selection": selection, "groups": groups, "rounds": rows, "comparisons": comp,
              "evalplus": plus, "livecodebench": lcb}
    (out / "report.json").write_text(json.dumps(result, indent=2))
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["select", "report"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config, args.output_dir)
    out = Path(cfg["output_dir"]) / "final"
    select(cfg, out) if args.step == "select" else report(cfg, out)


if __name__ == "__main__":
    main()
