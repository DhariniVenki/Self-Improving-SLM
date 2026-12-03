# Extra experiments

Sampled scores: 10 answers per test problem at temperature 0.8; a problem's score is the share that pass. Models were retrained from the same data and seeds for sampling, so their greedy scores come from earlier copies of the same recipe.

## 1. Precise scoring at 0.5B

### Test, sampled (0.5B)

| Run | Models | Repeats | Mean pass@1 |
|---|---|---|---|
| A | A | 30.6 | 30.6 |
| B | B_r1 | 35.1, 36.3, 35.9 | 35.8 |
| C | C_r2 | 31.0, 31.5, 31.5 | 31.3 |
| D | D | 32.0, 31.5, 33.2 | 32.3 |

- B minus A: +5.2 points [+3.8, +6.6]; sign-flip p = 0.0001 (Holm over 5: 0.0005)
- C minus A: +0.8 points [-0.6, +2.2]; sign-flip p = 0.2828 (Holm over 5: 0.2828)
- D minus A: +1.7 points [-0.4, +3.8]; sign-flip p = 0.1140 (Holm over 5: 0.2280)
- B minus C: +4.4 points [+2.9, +6.0]; sign-flip p = 0.0001 (Holm over 5: 0.0005)
- B minus D: +3.5 points [+1.4, +5.8]; sign-flip p = 0.0021 (Holm over 5: 0.0063)
- Share of D's gain over A recovered by B: 307.9%

## 2. Yardstick

### Yardstick: the 1.5B base model

| Model | Test greedy | Test sampled | MBPP+ (test) | False-positive share | LiveCodeBench |
|---|---|---|---|---|---|
| A (0.5B) | 33.1 | 30.6 | 34.4 | 19.4 | 0.3 |
| B (0.5B) | 34.5 | 35.8 | 35.1 | 17.1 | 1.5 |
| D (0.5B) | 37.0 | 32.3 | 34.5 | 23.7 | 1.5 |
| A15 (1.5B base) | 49.2 | 49.5 | 49.8 | 16.0 | 5.9 |

- Share of the 0.5B -> 1.5B gap (greedy) closed by B: 8.7%, by D: 24.1%
- Share of the 0.5B -> 1.5B gap (sampled) closed by B: 27.6%, by D: 9.0%

## 3. Self-training at 1.5B (round 1, 3 repeats of B, C, D)

### 1.5B training data (from the 1.5B base model's 32 samples per training problem)

| Run | Examples | Problems with examples | Data not passing | Data wrong by MBPP+ |
|---|---|---|---|---|
| B15 | 474 | 260 | 0.0 | 32.6 |
| C15 | 749 | 314 | 70.4 | 23.6 |

A15 on train: pass@1 50.7, pass@32 82.8 (0.5B base: 31.6 and 67.8).

### Test, greedy (1.5B)

| Run | Models | Repeats | Mean pass@1 |
|---|---|---|---|
| A | A15 | 49.2 | 49.2 |
| B | B15 | 57.8, 57.6, 57.4 | 57.6 |
| C | C15 | 50.6, 52.0, 50.2 | 50.9 |
| D | D15 | 53.6, 52.4, 52.2 | 52.7 |

- B minus A: +8.4 points [+5.5, +11.5]; sign-flip p = 0.0001 (Holm over 5: 0.0005)
- C minus A: +1.7 points [-0.7, +4.2]; sign-flip p = 0.1886 (Holm over 5: 0.1886)
- D minus A: +3.5 points [-0.4, +7.6]; sign-flip p = 0.0849 (Holm over 5: 0.1698)
- B minus C: +6.7 points [+4.1, +9.3]; sign-flip p = 0.0001 (Holm over 5: 0.0005)
- B minus D: +4.9 points [+1.5, +8.2]; sign-flip p = 0.0048 (Holm over 5: 0.0144)
- Share of D's gain over A recovered by B: 237.7%

- B vs A, greedy McNemar p per repeat (Holm over 15): 0.000, 0.000, 0.000
- C vs A, greedy McNemar p per repeat (Holm over 15): 0.854, 0.462, 0.854
- D vs A, greedy McNemar p per repeat (Holm over 15): 0.398, 0.711, 0.711
- B vs C, greedy McNemar p per repeat (Holm over 15): 0.000, 0.009, 0.000
- B vs D, greedy McNemar p per repeat (Holm over 15): 0.398, 0.108, 0.150

### Test, sampled (1.5B)

| Run | Models | Repeats | Mean pass@1 |
|---|---|---|---|
| A | A15 | 49.5 | 49.5 |
| B | B15 | 56.1, 55.8, 55.8 | 55.9 |
| C | C15 | 49.7, 49.7, 49.7 | 49.7 |
| D | D15 | 49.9, 48.8, 49.4 | 49.3 |

- B minus A: +6.4 points [+4.9, +8.0]; sign-flip p = 0.0001 (Holm over 5: 0.0005)
- C minus A: +0.3 points [-0.9, +1.4]; sign-flip p = 0.6836 (Holm over 5: 1.0000)
- D minus A: -0.1 points [-2.3, +2.1]; sign-flip p = 0.9114 (Holm over 5: 1.0000)
- B minus C: +6.2 points [+4.6, +7.9]; sign-flip p = 0.0001 (Holm over 5: 0.0005)
- B minus D: +6.6 points [+4.2, +8.9]; sign-flip p = 0.0001 (Holm over 5: 0.0005)
- Share of D's gain over A recovered by B: n/a (D does not beat A)

### Heldout, greedy (1.5B)

| Run | Models | Repeats | Mean pass@1 |
|---|---|---|---|
| A | A15 | 63.3 | 63.3 |
| B | B15 | 64.7, 62.7, 65.3 | 64.2 |
| C | C15 | 62.0, 60.7, 60.0 | 60.9 |
| D | D15 | 63.3, 60.7, 62.0 | 62.0 |

- B minus A: +0.9 points [-4.7, +6.4]; sign-flip p = 0.8160 (Holm over 5: 1.0000)
- C minus A: -2.4 points [-6.9, +1.8]; sign-flip p = 0.3199 (Holm over 5: 1.0000)
- D minus A: -1.3 points [-8.9, +6.2]; sign-flip p = 0.7734 (Holm over 5: 1.0000)
- B minus C: +3.3 points [-0.2, +7.1]; sign-flip p = 0.0974 (Holm over 5: 0.4870)
- B minus D: +2.2 points [-3.8, +8.4]; sign-flip p = 0.5309 (Holm over 5: 1.0000)
- Share of D's gain over A recovered by B: n/a (D does not beat A)

### 1.5B: MBPP+ and LiveCodeBench

| Run | MBPP+ (test) | False-positive share | LiveCodeBench (seed 0) |
|---|---|---|---|
| A15 | 49.8 | 16.0 | 5.9 |
| B15 | 56.3 | 17.1 | 7.7 |
| C15 | 50.4 | 15.2 | 5.9 |
| D15 | 48.3 | 21.4 | 6.2 |

## Does self-training help more at 1.5B?

| | B minus A, greedy | B minus A, sampled |
|---|---|---|
| 0.5B | +1.4 | +5.2 |
| 1.5B | +8.4 | +6.4 |
