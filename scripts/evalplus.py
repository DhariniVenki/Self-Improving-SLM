"""Score saved programs on MBPP+ (EvalPlus) extra tests. CPU only.

    # Greedy programs of some runs on test
    python scripts/evalplus.py A/test/greedy B_r1/test/greedy

    # A training set: how many of its examples are correct by MBPP+
    python scripts/evalplus.py B_r1/data C_r1/data

Each argument is a folder under output_dir holding records.jsonl (from
evaluate.py) or train.jsonl (from build_dataset.py). Results go to
<folder>/evalplus/{records.jsonl,summary.json}; existing ones are skipped
unless --overwrite. Downloads MBPP+ (a few MB) the first time.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from slm.config import load_config  # noqa: E402
from slm.data import load_mbpp  # noqa: E402
from slm.evalplus import (load_mbppplus, match, programs_from_examples, programs_from_records,  # noqa: E402
                          save, score, summarize)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+", help="Folders under output_dir, e.g. A/test/greedy or B_r1/data.")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config, args.output_dir)
    root = Path(cfg["output_dir"])
    todo = [s for s in args.sources if args.overwrite or not (root / s / "evalplus" / "summary.json").exists()]
    if not todo:
        print("All already scored; use --overwrite to redo them.")
        return

    usable, skipped = match(load_mbppplus(cfg), load_mbpp(cfg))
    print(f"MBPP+: {len(usable)} problems usable, {len(skipped)} left out (no MBPP match or a different function name)")
    for src in todo:
        d = root / src
        if (d / "records.jsonl").exists():
            with open(d / "records.jsonl") as f:
                programs = programs_from_records([json.loads(line) for line in f])
        elif (d / "train.jsonl").exists():
            with open(d / "train.jsonl") as f:
                programs = programs_from_examples([json.loads(line) for line in f])
        else:
            sys.exit(f"{d} has neither records.jsonl nor train.jsonl.")
        t0 = time.time()
        records = score(programs, usable, cfg)
        summary = summarize(records)
        meta = {"source": src, "dataset": cfg["evalplus"]["dataset"], "revision": cfg["evalplus"]["revision"],
                "n_programs_in_source": len(programs), "skipped_mbppplus_ids": skipped,
                "seconds": round(time.time() - t0, 1)}
        save(records, summary, d / "evalplus", meta)
        print(f"{src}: {summary['n_programs']} programs on {summary['n_problems']} MBPP+ problems; "
              f"pass ours {summary['base_pass']}, pass MBPP+ too {summary['plus_pass']}, "
              f"false positives {summary['base_pass_plus_fail']} ({100 * summary['false_positive_share']:.1f}%) "
              f"[{meta['seconds']}s]")


if __name__ == "__main__":
    main()
