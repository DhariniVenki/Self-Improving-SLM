# Final results

Chosen on heldout: B = B_r1, C = C_r2. Heldout was used to choose rounds, so test is the split to quote.

### Rounds (seed 0)

Round 0 is the base model. Train columns: the model's own 32 samples per training problem, which become the next round's data. Data columns: the training set of this round.

| Model | Examples | Data not passing | Data wrong by MBPP+ | Train pass@1 | Train pass@32 | Solved | Distinct per solved | Heldout | Test | Test MBPP+ | LiveCodeBench |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | - | n/a | n/a | 31.6 | 67.8 | 213 | 9.24 | 48.0 | 33.6 | 34.8 | 0.3 |
| B_r1 | 400 | 0.0 | 30.2 | 50.6 | 71.7 | 225 | 7.60 | 49.3 | 34.8 | 36.2 | 1.5 |
| B_r2 | 345 | 0.0 | 34.5 | 59.1 | 72.6 | 228 | 4.91 | 46.7 | 36.0 | 37.6 | 2.7 |
| B_r3 | 274 | 0.0 | 22.0 | 61.5 | 72.9 | 229 | 4.01 | 46.0 | 37.2 | 37.6 | 2.7 |
| C_r1 | 938 | 83.2 | 19.6 | 33.4 | 59.2 | 186 | 6.52 | 40.0 | 32.6 | 33.9 | 0.9 |
| C_r2 | 944 | 82.7 | 23.0 | 33.7 | 53.5 | 168 | 5.57 | 42.7 | 29.8 | 31.2 | 2.7 |
| C_r3 | 916 | 84.5 | 27.1 | 31.3 | 45.5 | 143 | 4.50 | 38.7 | 30.6 | 30.8 | 2.1 |

### Final comparison on test (3 repeats each)

| Run | Models | Repeats | Mean pass@1 | Shown pass, hidden fail |
|---|---|---|---|---|
| A | A | 33.6, 33.0, 32.8 | 33.1 | 38.3 |
| D | D | 37.2, 36.4, 37.4 | 37.0 | 39.7 |
| B | B_r1 | 34.8, 35.0, 33.8 | 34.5 | 41.7 |
| C | C_r2 | 29.8, 31.2, 31.4 | 30.8 | 39.0 |

- B minus A: +1.4 points [-1.1, +3.9]; McNemar p per repeat (Holm over all 15): 1.000, 1.000, 1.000
- C minus A: -2.3 points [-4.9, +0.2]; McNemar p per repeat (Holm over all 15): 0.257, 1.000, 1.000
- D minus A: +3.9 points [+0.4, +7.4]; McNemar p per repeat (Holm over all 15): 1.000, 1.000, 0.386
- B minus C: +3.7 points [+1.2, +6.2]; McNemar p per repeat (Holm over all 15): 0.046, 0.443, 1.000
- B minus D: -2.5 points [-5.8, +0.9]; McNemar p per repeat (Holm over all 15): 1.000, 1.000, 1.000
- Share of D's gain over A recovered by B: 36.2%

Failure types (share of problems, mean over repeats):

| Run | pass | no_code | syntax | runtime | wrong_answer | timeout |
|---|---|---|---|---|---|---|
| A | 33.1 | 0.0 | 0.1 | 11.0 | 55.3 | 0.4 |
| D | 37.0 | 0.0 | 0.5 | 9.1 | 52.9 | 0.5 |
| B | 34.5 | 0.0 | 0.9 | 8.9 | 55.6 | 0.1 |
| C | 30.8 | 0.0 | 0.2 | 11.7 | 56.8 | 0.5 |

### Final comparison on heldout (3 repeats each)

| Run | Models | Repeats | Mean pass@1 | Shown pass, hidden fail |
|---|---|---|---|---|
| A | A | 48.0, 47.3, 48.0 | 47.8 | 10.3 |
| D | D | 44.7, 42.0, 46.0 | 44.2 | 14.0 |
| B | B_r1 | 49.3, 48.0, 48.0 | 48.4 | 9.0 |
| C | C_r2 | 42.7, 40.7, 43.3 | 42.2 | 10.3 |

- B minus A: +0.7 points [-3.6, +5.1]; McNemar p per repeat (Holm over all 15): 1.000, 1.000, 1.000
- C minus A: -5.6 points [-10.4, -0.9]; McNemar p per repeat (Holm over all 15): 0.922, 0.621, 1.000
- D minus A: -3.6 points [-9.8, +2.4]; McNemar p per repeat (Holm over all 15): 1.000, 1.000, 1.000
- B minus C: +6.2 points [+1.1, +11.8]; McNemar p per repeat (Holm over all 15): 0.831, 0.731, 1.000
- B minus D: +4.2 points [-2.0, +10.7]; McNemar p per repeat (Holm over all 15): 1.000, 1.000, 1.000
- Share of D's gain over A recovered by B: n/a (D does not beat A)

Failure types (share of problems, mean over repeats):

| Run | pass | no_code | syntax | runtime | wrong_answer | timeout |
|---|---|---|---|---|---|---|
| A | 47.8 | 0.0 | 0.0 | 8.0 | 44.2 | 0.0 |
| D | 44.2 | 0.0 | 0.7 | 6.0 | 49.1 | 0.0 |
| B | 48.4 | 0.0 | 0.2 | 7.6 | 43.6 | 0.2 |
| C | 42.2 | 0.0 | 0.0 | 5.8 | 52.0 | 0.0 |

### MBPP+ on test (greedy programs, problems MBPP+ covers)

| Run | Pass ours | Pass MBPP+ too | Pass ours, fail MBPP+ | False-positive share |
|---|---|---|---|---|
| A | 42.7 | 34.4 | 18.3 | 19.4 |
| D | 45.2 | 34.5 | 23.7 | 23.7 |
| B | 42.4 | 35.1 | 16.0 | 17.1 |
| C | 40.0 | 32.3 | 17.0 | 19.2 |

Mean over 3 repeats; 221 test problems.

### LiveCodeBench (problems released after the model, seed 0)

| Run | Model | pass@1 | Easy | Medium | Hard | vs A: only A / only run, McNemar p |
|---|---|---|---|---|---|---|
| A | A | 0.3 | 1.2 | 0.0 | 0.0 |  |
| D | D | 1.5 | 6.0 | 0.0 | 0.0 | 0 / 4, p=0.125 |
| B | B_r1 | 1.5 | 6.0 | 0.0 | 0.0 | 0 / 4, p=0.125 |
| C | C_r2 | 2.7 | 9.5 | 0.0 | 0.7 | 0 / 8, p=0.008 |

339 problems.
