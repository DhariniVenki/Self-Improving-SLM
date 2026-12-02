"""Tables for the extra experiments (notebooks/extra_experiments_colab.ipynb).

    python scripts/extra_report.py --output-dir <results folder>

Three parts, all decided before any of them was run:

    1. Precise scoring: the final 0.5B models (A, and the 3 repeats of the
       chosen B, the chosen C and D) answer each test problem n times; a
       problem's score is the share of answers that pass. Compared with a
       paired bootstrap CI and a sign-flip permutation test, Holm-corrected.
    2. Yardstick: the 1.5B base model (A15) next to the 0.5B runs, and the
       share of the 0.5B -> 1.5B gap that self-training closes.
    3. Self-training at 1.5B: one round of B, C, D on the 1.5B model (A15,
       B15, C15, D15), with the same data rules and repeats as at 0.5B.

Writes <output_dir>/final/extra.{json,md}. Missing pieces are reported as
missing, so it can be rerun as results come in.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from slm.analysis import (gain_recovered, group_difference, holm, load_run, mcnemar,  # noqa: E402
                          passed_by_task, rate_by_task, sign_flip_p)
from slm.config import load_config  # noqa: E402
from slm.rounds import repeats  # noqa: E402

PAIRS = [("A", "B"), ("A", "C"), ("A", "D"), ("C", "B"), ("D", "B")]


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}"


def groups_small(cfg: dict, root: Path) -> dict[str, list[str]]:
    seeds = cfg["rounds"]["repeat_seeds"]
    chosen = read_json(root / "final" / "selection.json")
    if chosen is None:
        sys.exit("final/selection.json is missing; run the final experiments first.")
    chosen = chosen["chosen"]
    return {"A": ["A"], "B": repeats(chosen["B"], seeds), "C": repeats(chosen["C"], seeds),
            "D": repeats("D", seeds)}


def groups_big(cfg: dict) -> dict[str, list[str]]:
    tag, seeds = cfg["bigger"]["tag"], cfg["rounds"]["repeat_seeds"]
    return {"A": [f"A{tag}"], **{g: repeats(f"{g}{tag}", seeds) for g in ("B", "C", "D")}}


def compare(root: Path, groups: dict[str, list[str]], split: str, mode: str, title: str) -> tuple[dict, list[str]]:
    """Mean pass@1 per group and the five paired comparisons, from per-problem rates."""
    rates, scores, missing = {}, {}, []
    for g, runs in groups.items():
        got = [load_run(root, r, split, mode) for r in runs]
        missing += [r for r, x in zip(runs, got) if x is None]
        rates[g] = [rate_by_task(x[1]) for x in got if x]
        scores[g] = [x[0]["pass@1"] for x in got if x]
    if missing:
        return {"missing": missing}, [f"### {title}: missing {', '.join(missing)}", ""]

    mean = {g: sum(s) / len(s) for g, s in scores.items()}
    lines = [f"### {title}", "", "| Run | Models | Repeats | Mean pass@1 |", "|---|---|---|---|"]
    for g, s in scores.items():
        lines.append(f"| {g} | {groups[g][0]} | {', '.join(pct(x) for x in s)} | {pct(mean[g])} |")
    lines.append("")

    rows = []
    for a, b in PAIRS:
        diff = group_difference(rates[a], rates[b])
        rows.append({"first": a, "second": b, **diff, "p_value": sign_flip_p(rates[a], rates[b])})
    for r, p in zip(rows, holm([r["p_value"] for r in rows])):
        r["p_value_holm"] = p
    for r in rows:
        lines.append(f"- {r['second']} minus {r['first']}: {100 * r['difference']:+.1f} points "
                     f"[{100 * r['ci95'][0]:+.1f}, {100 * r['ci95'][1]:+.1f}]; "
                     f"sign-flip p = {r['p_value']:.4f} (Holm over {len(rows)}: {r['p_value_holm']:.4f})")
    gain = gain_recovered(mean["A"], mean["B"], mean["D"])
    lines += [f"- Share of D's gain over A recovered by B: "
              f"{'n/a (D does not beat A)' if gain is None else pct(gain) + '%'}", ""]
    return {"scores": scores, "mean": mean, "comparisons": rows, "gain_recovered_B": gain}, lines


def mcnemar_lines(root: Path, groups: dict[str, list[str]]) -> tuple[list, list[str]]:
    """Greedy McNemar tests per repeat, as in final_report.py, for the 1.5B runs."""
    passed = {g: [load_run(root, r, "test") for r in runs] for g, runs in groups.items()}
    if any(x is None for xs in passed.values() for x in xs):
        return [], []
    passed = {g: [passed_by_task(x[1]) for x in xs] for g, xs in passed.items()}
    tests = []
    for a, b in PAIRS:
        for i in range(max(len(passed[a]), len(passed[b]))):
            t = mcnemar(passed[a][min(i, len(passed[a]) - 1)], passed[b][min(i, len(passed[b]) - 1)])
            tests.append({"first": a, "second": b, "repeat": i, **t})
    for t, p in zip(tests, holm([t["p_value"] for t in tests])):
        t["p_value_holm"] = p
    lines = []
    for a, b in PAIRS:
        ps = [t["p_value_holm"] for t in tests if t["first"] == a and t["second"] == b]
        lines.append(f"- {b} vs {a}, greedy McNemar p per repeat (Holm over {len(tests)}): "
                     + ", ".join(f"{p:.3f}" for p in ps))
    return tests, lines + [""]


def side_numbers(root: Path, runs: list[str]) -> dict:
    """Mean greedy test, MBPP+ and seed-0 LiveCodeBench numbers for a group."""
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else None
    greedy = [read_json(root / r / "test" / "greedy" / "summary.json") for r in runs]
    plus = [read_json(root / r / "test" / "greedy" / "evalplus" / "summary.json") for r in runs]
    lcb = read_json(root / runs[0] / "livecodebench" / "greedy" / "summary.json")
    return {"greedy": mean([g and g["pass@1"] for g in greedy]),
            "mbpp_plus": mean([p and p["plus_pass_rate"] for p in plus]),
            "false_positive_share": mean([p and p["false_positive_share"] for p in plus]),
            "livecodebench": lcb and lcb["pass@1"]}


def yardstick(root: Path, small: dict, big: dict, sampled: dict) -> tuple[dict, list[str]]:
    # Greedy numbers use all of A's greedy repeats, as in final/report.md; only A was sampled.
    seeds = sorted({int(r.rsplit("seed", 1)[1]) for r in small["D"] if "_seed" in r})
    greedy_runs = {**small, "A": small["A"] + [f"A_repeat{s}" for s in seeds]}
    rows = {f"{g} (0.5B)": side_numbers(root, greedy_runs[g]) for g in ("A", "B", "D")}
    rows["A15 (1.5B base)"] = side_numbers(root, big["A"])
    sampled_mean = sampled.get("mean", {})
    a15 = load_run(root, big["A"][0], "test", sampled.get("mode", ""))
    for g in ("A", "B", "D"):
        rows[f"{g} (0.5B)"]["sampled"] = sampled_mean.get(g)
    rows["A15 (1.5B base)"]["sampled"] = a15[0]["pass@1"] if a15 else None

    lines = ["### Yardstick: the 1.5B base model", "",
             "| Model | Test greedy | Test sampled | MBPP+ (test) | False-positive share | LiveCodeBench |",
             "|---|---|---|---|---|---|"]
    for name, r in rows.items():
        lines.append(f"| {name} | {pct(r['greedy'])} | {pct(r['sampled'])} | {pct(r['mbpp_plus'])} "
                     f"| {pct(r['false_positive_share'])} | {pct(r['livecodebench'])} |")
    lines.append("")
    a, b, d, a15 = (rows[k] for k in ("A (0.5B)", "B (0.5B)", "D (0.5B)", "A15 (1.5B base)"))
    gap = {}
    for key in ("greedy", "sampled"):
        if None not in (a[key], b[key], a15[key]):
            gap[key] = {"B": gain_recovered(a[key], b[key], a15[key]), "D": gain_recovered(a[key], d[key], a15[key])}
            lines.append(f"- Share of the 0.5B -> 1.5B gap ({key}) closed by B: "
                         f"{pct(gap[key]['B']) + '%' if gap[key]['B'] is not None else 'n/a'}, "
                         f"by D: {pct(gap[key]['D']) + '%' if gap[key]['D'] is not None else 'n/a'}")
    return {"rows": rows, "gap_closed": gap}, lines + [""]


def big_data(root: Path, cfg: dict) -> tuple[dict, list[str]]:
    tag, k = cfg["bigger"]["tag"], cfg["rounds"]["sample_k"]
    out = {}
    lines = ["### 1.5B training data (from the 1.5B base model's 32 samples per training problem)", "",
             "| Run | Examples | Problems with examples | Data not passing | Data wrong by MBPP+ |",
             "|---|---|---|---|---|"]
    for g in ("B", "C"):
        s = read_json(root / f"{g}{tag}" / "data" / "stats.json")
        p = read_json(root / f"{g}{tag}" / "data" / "evalplus" / "summary.json")
        if not s:
            lines.append(f"| {g}{tag} | missing | | | |")
            continue
        wrong = 1 - p["plus_pass"] / p["base_pass"] if p and p["base_pass"] else None
        out[g] = {"n_examples": s["n_examples"], "problems_with_examples": s["problems_with_examples"],
                  "share_not_passing": s["share_not_passing"], "wrong_by_mbpp_plus": wrong}
        lines.append(f"| {g}{tag} | {s['n_examples']} | {s['problems_with_examples']} "
                     f"| {pct(s['share_not_passing'])} | {pct(wrong)} |")
    a15, a = (read_json(root / r / "train" / f"sample{k}" / "summary.json") for r in (f"A{tag}", "A"))
    if a15:
        out["A_train"] = {"pass@1": a15["pass@1"], f"pass@{k}": a15.get(f"pass@{k}")}
        small = f" (0.5B base: {pct(a['pass@1'])} and {pct(a.get(f'pass@{k}'))})" if a else ""
        lines.append(f"\nA{tag} on train: pass@1 {pct(a15['pass@1'])}, "
                     f"pass@{k} {pct(a15.get(f'pass@{k}'))}{small}.")
    return out, lines + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config, args.output_dir)
    root = Path(cfg["output_dir"])
    mode = f"sample{cfg['sampled_eval']['n']}"
    small, big = groups_small(cfg, root), groups_big(cfg)

    lines = ["# Extra experiments", "",
             f"Sampled scores: {cfg['sampled_eval']['n']} answers per test problem at temperature "
             f"{cfg['generation']['sample']['temperature']}; a problem's score is the share that pass. "
             "Models were retrained from the same data and seeds for sampling, so their greedy scores "
             "come from earlier copies of the same recipe.", "",
             "## 1. Precise scoring at 0.5B", ""]
    s_small, l = compare(root, small, "test", mode, "Test, sampled (0.5B)")
    s_small["mode"] = mode
    lines += l + ["## 2. Yardstick", ""]
    yard, l = yardstick(root, small, big, s_small)
    lines += l + ["## 3. Self-training at 1.5B (round 1, 3 repeats of B, C, D)", ""]
    data, l = big_data(root, cfg)
    lines += l
    g_big, l = compare(root, big, "test", "greedy", "Test, greedy (1.5B)")
    lines += l
    tests, l = mcnemar_lines(root, big)
    lines += l
    s_big, l = compare(root, big, "test", mode, "Test, sampled (1.5B)")
    lines += l
    h_big, l = compare(root, big, "heldout", "greedy", "Heldout, greedy (1.5B)")
    lines += l
    side = {g: side_numbers(root, runs) for g, runs in big.items()}
    lines += ["### 1.5B: MBPP+ and LiveCodeBench", "",
              "| Run | MBPP+ (test) | False-positive share | LiveCodeBench (seed 0) |", "|---|---|---|---|"]
    for g, r in side.items():
        lines.append(f"| {big[g][0]} | {pct(r['mbpp_plus'])} | {pct(r['false_positive_share'])} | {pct(r['livecodebench'])} |")
    lines.append("")

    def b_minus_a(res):
        rows = res.get("comparisons") or []
        return next((r["difference"] for r in rows if r["first"] == "A" and r["second"] == "B"), None)
    lines += ["## Does self-training help more at 1.5B?", "",
              "| | B minus A, greedy | B minus A, sampled |", "|---|---|---|"]
    greedy_small = read_json(root / "final" / "report.json")
    g_small = None
    if greedy_small:
        g_small = next((r["difference"] for r in greedy_small["comparisons"]["test"]["comparisons"]
                        if r["first"] == "A" and r["second"] == "B"), None)
    fmt = lambda x: "n/a" if x is None else f"{100 * x:+.1f}"
    lines.append(f"| 0.5B | {fmt(g_small)} | {fmt(b_minus_a(s_small))} |")
    lines.append(f"| 1.5B | {fmt(b_minus_a(g_big))} | {fmt(b_minus_a(s_big))} |")
    lines.append("")

    result = {"groups": {"0.5B": small, "1.5B": big}, "sampled_0.5B": s_small, "yardstick": yard,
              "data_1.5B": data, "greedy_1.5B": g_big, "mcnemar_1.5B": tests, "sampled_1.5B": s_big,
              "heldout_1.5B": h_big, "side_1.5B": side}
    out = root / "final"
    out.mkdir(parents=True, exist_ok=True)
    (out / "extra.json").write_text(json.dumps(result, indent=2))
    (out / "extra.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
