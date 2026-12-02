import unittest

from slm.analysis import rate_by_task, sign_flip_p
from slm.evalplus import entry_point, match, programs_from_examples, summarize
from slm.rounds import all_rounds, choose_round, diversity, repeats, round_run, sample_source, seed_run

CFG = {"rounds": {"n_rounds": 3, "runs": {"B": "pass", "C": "none"}}}


def rec(task_id, idx, code, passed=True):
    return {"task_id": task_id, "sample_idx": idx, "code": code, "passed": passed}


class RoundsTest(unittest.TestCase):
    def test_names(self):
        self.assertEqual(round_run("B", 2), "B_r2")
        self.assertEqual(sample_source("B", 1), "A")
        self.assertEqual(sample_source("C", 3), "C_r2")
        self.assertEqual(seed_run("B_r2", 0), "B_r2")
        self.assertEqual(repeats("B_r2", [1, 2]), ["B_r2", "B_r2_seed1", "B_r2_seed2"])

    def test_rounds_in_training_order(self):
        order = all_rounds(CFG)
        self.assertEqual([(r, k) for r, k, _ in order][:3], [("B", 1), ("C", 1), ("B", 2)])
        # Every round comes after the round it samples from.
        seen = {"A"}
        for run, k, _ in order:
            self.assertIn(sample_source(run, k), seen)
            seen.add(round_run(run, k))

    def test_choose_round_prefers_earlier_on_ties(self):
        self.assertEqual(choose_round({1: 0.50, 2: 0.52, 3: 0.52}), 2)
        self.assertEqual(choose_round({1: 0.50, 2: 0.48, 3: 0.49}), 1)

    def test_diversity(self):
        records = [rec(1, 0, "def f(): return 1"), rec(1, 1, "def f():\n    return 1"),
                   rec(1, 2, "def f(): return 2"), rec(2, 0, "x", passed=False),
                   rec(2, 1, "y", passed=False), rec(2, 2, "z", passed=False)]
        d = diversity(records)
        self.assertEqual(d["samples_per_problem"], 3)
        self.assertEqual(d["problems_solved"], 1)
        self.assertEqual(d["distinct_passing_per_solved_problem"], 2.0)


PLUS_TEST = "import numpy as np\ninputs = [[1]]\nresults = [2]\nfor i, (inp, exp) in enumerate(zip(inputs, results)):\n    assertion(add_one(*inp), exp, 0)\n"


class EvalPlusTest(unittest.TestCase):
    def test_entry_point(self):
        self.assertEqual(entry_point(PLUS_TEST), "add_one")
        self.assertIsNone(entry_point("print(1)"))

    def test_match_requires_same_function_name(self):
        problems = {1: {"test_list": ["assert add_one(1) == 2"], "test_setup_code": ""},
                    2: {"test_list": ["assert plus1(1) == 2"], "test_setup_code": "import math"}}
        plus = [{"task_id": 1, "test": PLUS_TEST, "imports": "import math"},
                {"task_id": 2, "test": PLUS_TEST, "imports": ""},
                {"task_id": 3, "test": PLUS_TEST, "imports": ""}]
        usable, skipped = match(plus, problems)
        self.assertEqual(list(usable), [1])
        self.assertEqual(usable[1]["setup"], "import math")
        self.assertEqual(skipped, [2, 3])

    def test_programs_from_examples(self):
        ex = [{"task_id": 1, "sample_idx": 3, "status": "wrong_answer", "response": "```python\nx = 1\n```"}]
        p = programs_from_examples(ex)[0]
        self.assertEqual(p["code"], "x = 1")
        self.assertFalse(p["base_passed"])

    def test_summarize(self):
        recs = [{"task_id": 1, "sample_idx": 0, "base_passed": True, "plus_passed": True},
                {"task_id": 2, "sample_idx": 0, "base_passed": True, "plus_passed": False},
                {"task_id": 3, "sample_idx": 0, "base_passed": False, "plus_passed": True}]
        s = summarize(recs)
        self.assertEqual((s["base_pass"], s["plus_pass"], s["base_pass_plus_fail"]), (2, 1, 1))
        self.assertAlmostEqual(s["false_positive_share"], 0.5)


class SampledTest(unittest.TestCase):
    def test_rate_by_task(self):
        recs = [{"task_id": 1, "passed": True}, {"task_id": 1, "passed": False},
                {"task_id": 2, "passed": False}]
        self.assertEqual(rate_by_task(recs), {1: 0.5, 2: 0.0})

    def test_sign_flip_p(self):
        a = [{t: 0.2 for t in range(100)}]
        better = [{t: 0.6 for t in range(100)}]
        self.assertLess(sign_flip_p(a, better, n_perm=2000), 0.01)
        self.assertEqual(sign_flip_p(a, a), 1.0)
        # Half the problems up, half down by the same amount: no evidence either way.
        mixed = [{t: 0.4 if t % 2 else 0.0 for t in range(100)}]
        self.assertGreater(sign_flip_p(a, mixed, n_perm=2000), 0.5)


if __name__ == "__main__":
    unittest.main()
