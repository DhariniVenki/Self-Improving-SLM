# Self-Improving-SLM

STAT 453 project, Group 17. Can Qwen2.5-Coder-0.5B-Instruct get better at
Python by training only on its own solutions that pass unit tests?

| Run | Trained on | Purpose |
|---|---|---|
| A | nothing | baseline |
| B | its own solutions that **pass** the tests | the main idea |
| C | its own solutions, pass or fail | does the test filter matter? |
| D | human-written MBPP solutions | standard fine-tuning, for comparison |

All runs are scored the same way: greedy decoding on the 500 MBPP test problems.

## Layout

```
configs/default.yaml   every setting (model, splits, sampling, sandbox limits)
data/splits.json       fixed problem ids: train 314, heldout 150, test 500
slm/data.py            MBPP loading and splits
slm/prompts.py         prompt template and code extraction (fixed after Run A)
slm/sandbox.py         runs a program against its tests, labels the failure type
slm/generate.py        generation with vLLM (GPU) or Hugging Face
slm/evaluate.py        generate, run, summarize, save per-problem results
slm/selftrain.py       training sets: filter, deduplicate, cap per problem
slm/train.py           LoRA fine-tuning from the base model, merged for vLLM
slm/livecodebench.py   LiveCodeBench problems released after the model, and their sandbox
slm/analysis.py        McNemar's test, bootstrap CIs, gain recovered, failure types
scripts/               command-line entry points (below)
results/               run outputs, committed for later analysis
notebooks/             Colab notebooks: Run A; Round 0 and Run D; Round 1 (B, C); LiveCodeBench
tests/                 unit tests (no GPU or model needed)
```

## Quick start (Colab)

Open `notebooks/run_a_colab.ipynb` in Colab with a GPU runtime. It mounts
Drive, installs dependencies, checks the model and runs Run A. Results are
written to Drive while running (so a disconnect loses nothing), and the last
cell copies them into `results/` and pushes them to GitHub. That cell needs
a `GITHUB_TOKEN` secret in Colab's Secrets panel.

## Commands

```bash
pip install -r requirements.txt

# Unit tests (no GPU or model needed)
python -m unittest discover tests

# Task 3: make the splits (already committed in data/splits.json)
python scripts/make_splits.py --check-references

# Task 2: check the model loads and writes code (10 MBPP 'prompt' problems)
python scripts/check_model.py

# Task 9: Run A on the test and heldout splits, plus pass@8 (finding 5)
python scripts/evaluate.py --run A --splits test heldout --pass-at-k 8 \
    --output-dir /content/drive/MyDrive/self-improving-slm

# Tasks 10-13: 8 samples per training problem from the base model
python scripts/evaluate.py --run A --splits train --pass-at-k 8

# Task 14 and 20-21: training sets for Runs B and C round 1, and Run D
python scripts/build_dataset.py --run B_round1 --source A/train/sample8 --filter pass
python scripts/build_dataset.py --run C_round1 --source A/train/sample8 --filter none
python scripts/build_dataset.py --run D --source reference

# Tasks 16-19: LoRA fine-tuning, then evaluate the merged model
python scripts/train.py --run D --model-dir /content/models
python scripts/evaluate.py --run D --model /content/models/D/merged --splits test heldout

# Tasks 26-30: McNemar's tests, bootstrap CIs, share of D's gain B recovers,
# failure types, results table (Markdown and LaTeX) and figures.
# Runs without results yet are skipped, so rerun it as runs finish.
python scripts/analyze.py --split test
python scripts/analyze.py --split heldout
# Round 0 statistics (tasks 12-14, 20-21), Run D's tuning grid and training cost
python scripts/round0_report.py

# Task 25: LiveCodeBench, problems released after the model (Oct 2024 on)
python scripts/livecodebench.py --run A

# Diagnostic: where the gap to the published MBPP score (52.4%) comes from
python scripts/compare_published.py
```

Results land in `results/<run>/<split>/<greedy|sample8>/` and are committed
to the repo: `summary.json` (pass@1, failure counts) and `records.jsonl`
(one line per sample with code, status and per-test results, for McNemar's
test later). `--output-dir` writes somewhere else instead, such as Drive.

## Protocol decisions

- **Training data format:** the same prompt as evaluation, and the code in a
  single ```` ```python ```` block as the response. Loss is on the response
  (and the end-of-turn token) only. Every run trains from the base model.
- **Deduplication:** two solutions are duplicates if they are the same
  program apart from comments and formatting (`ast.unparse`). The first 4
  distinct ones (in sample order) are kept per problem. Run C keeps failing
  solutions too, but not empty ones.
- **Hyperparameters** are tuned once, with Run D on heldout, and reused for
  B and C so the runs differ only in their training data.

- **Prompt shows 1 test; the sandbox checks all 3.** `passed_shown` in each
  record says whether the shown test passed, and `shown_pass_hidden_fail`
  in the summary counts solutions that pass the shown test but fail a
  hidden one.
- **Extraction:** the first ```` ```python ```` block, else the text after an
  unclosed fence, else the whole completion. Top-level `assert` lines are
  removed, because the model often copies the prompt's test under its
  function and only our tests should decide pass/fail.
- **Failure types:** `pass`, `no_code`, `syntax`, `runtime`, `wrong_answer`,
  `timeout`.
- **Sandbox:** one subprocess per program in a temporary folder, a 5-second
  CPU-time limit (wall-clock backstop 17 s), 1 GB memory and 10 MB file
  limits. `if __name__ == "__main__":` blocks don't run. MBPP's
  `test_setup_code` runs after the solution, since it uses the solution's
  classes. The isolation boundary is the throwaway Colab VM.
- **Splits:** train+validation (464) → 314 train / 150 heldout (seed 0).
  The heldout set was 60 at first, but that gives a ±12.6-point 95%
  confidence interval, too wide to choose hyperparameters with; 150 gives
  about ±8. The 500 test problems are only for evaluation. The 10 `prompt`
  problems are only for smoke tests. Each result stores a fingerprint of
  its split, so results from an older split are redone, not reused.
- **Missing imports in tests:** task 596's tests use `sys` without
  importing it; any standard-library module a test uses without importing
  is added to its setup code. No hidden test calls a helper that the shown
  test doesn't reveal.
- **Reference solutions:** 961/964 pass their own tests. The failures are
  listed in `data/reference_failures.json`; drop them from Run D's data.
- **Setup code is shown in the prompt** (prompt version 2). Three problems
  (367 in test, 596 and 927 in train) build test inputs in setup code,
  e.g. a tree made of `Node` objects; without seeing it the model can't
  know the interface. Results store `prompt_version` and older ones are redone.
- **Greedy decoding on vLLM is not perfectly repeatable.** Two identical
  greedy runs on the test set gave the same completion for 382/500
  problems and flipped pass/fail on 9 (1.8%). Treat differences under about
  2 points between runs as noise, use McNemar's test on per-problem
  results, and for final numbers average a few repeated evaluations.
- **Published scores:** the Qwen2.5-Coder report gives 52.4% on MBPP for
  this model, measured with EvalPlus on cleaned-up problems. Our protocol
  is stricter (original problems and tests, one test shown).
  `scripts/compare_published.py` measures how much each difference
  matters; results are in `results/A_compare/`.
- **Self-training fixes** (`self-training-fixes` branch,
  `notebooks/self_training_fixes_colab.ipynb`). 72% of Run B's examples came
  from problems greedy already solves, and 135 of 314 train problems had no
  passing sample. The notebook tries 32 samples per problem, fewer examples
  from solved problems, and a lower learning rate. The 6 candidates, listed in
  `configs/default.yaml`, are compared on heldout only; the chosen one is saved
  in `results/fixes/selection.json` before it is scored on test, then compared
  with A and B over 3 repeats each. Chosen: `B32_weighted_lr0.0005` (now on main).
- **Final experiments** (`notebooks/final_experiments_colab.ipynb`). Three
  rounds each of B and C with the chosen fix (`rounds:` in the config). Round k
  samples from round k-1's model and trains a new LoRA on the base model; C uses
  the same samples and caps as B but keeps failing ones. One round per run is
  chosen on heldout (`scripts/final_report.py select`), then the chosen rounds
  and D get 2 more training seeds. `scripts/evalplus.py` scores test programs
  and training sets on MBPP+'s extra tests (224 test and 97 train problems are
  covered), and LiveCodeBench scores A, D and every round. All tables are
  in `results/final/report.md`.
- **Extra experiments** (`notebooks/extra_experiments_colab.ipynb`), fixed in
  the config (`sampled_eval:`, `bigger:`) before being run. (1) The final 0.5B
  models answer each test problem 10 times, for a less noisy pass@1, compared
  with a paired bootstrap and a sign-flip permutation test. (2) The 1.5B base
  model of the same family (`A15`) as a yardstick. (3) One round of B, C and D
  on the 1.5B model (`B15`, `C15`, `D15`, 3 seeds each, per-step batch 1 with
  16 accumulation steps and gradient checkpointing). Tables in
  `results/final/extra.md` (`scripts/extra_report.py`).
