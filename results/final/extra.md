# Extra experiments

Sampled scores: 10 answers per test problem at temperature 0.8; a problem's score is the share that pass. Models were retrained from the same data and seeds for sampling, so their greedy scores come from earlier copies of the same recipe.

## 1. Precise scoring at 0.5B

### Test, sampled (0.5B)

| Run | Models | Repeats | Mean pass@1 |
|---|---|---|---|
| A | A | 31.0 | 31.0 |
| B | B_r1 | 35.3, 34.4, 35.3 | 35.0 |
| C | C_r2 | 31.9, 31.1, 31.6 | 31.5 |
| D | D | 33.3, 31.0, 33.2 | 32.5 |

- B minus A: +4.0 points [+2.6, +5.4]; sign-flip p = 0.0001 (Holm over 5: 0.0005)
- C minus A: +0.5 points [-1.0, +1.9]; sign-flip p = 0.5242 (Holm over 5: 0.5242)
- D minus A: +1.5 points [-0.6, +3.5]; sign-flip p = 0.1672 (Holm over 5: 0.3344)
- B minus C: +3.5 points [+1.9, +5.0]; sign-flip p = 0.0001 (Holm over 5: 0.0005)
- B minus D: +2.5 points [+0.4, +4.7]; sign-flip p = 0.0237 (Holm over 5: 0.0711)
- Share of D's gain over A recovered by B: 270.5%

## 2. Yardstick

### Yardstick: the 1.5B base model

| Model | Test greedy | Test sampled | MBPP+ (test) | False-positive share | LiveCodeBench |
|---|---|---|---|---|---|
| A (0.5B) | 33.1 | 31.0 | 34.4 | 19.4 | 0.3 |
| B (0.5B) | 34.5 | 35.0 | 35.1 | 17.1 | 1.5 |
| D (0.5B) | 37.0 | 32.5 | 34.5 | 23.7 | 1.5 |
| A15 (1.5B base) | 49.6 | 48.7 | 50.2 | 15.9 | 5.9 |

- Share of the 0.5B -> 1.5B gap (greedy) closed by B: 8.5%, by D: 23.5%
- Share of the 0.5B -> 1.5B gap (sampled) closed by B: 22.5%, by D: 8.3%

## 3. Self-training at 1.5B (round 1, 3 repeats of B, C, D)

### 1.5B training data (from the 1.5B base model's 32 samples per training problem)

| Run | Examples | Problems with examples | Data not passing | Data wrong by MBPP+ |
|---|---|---|---|---|
| B15 | 482 | 267 | 0.0 | 34.7 |
| C15 | 743 | 314 | 68.2 | 29.8 |

A15 on train: pass@1 51.0, pass@32 85.0 (0.5B base: 31.6 and 67.8).

### Test, greedy (1.5B)

| Run | Models | Repeats | Mean pass@1 |
|---|---|---|---|
| A | A15 | 49.6 | 49.6 |
| B | B15 | 55.8, 57.8, 55.2 | 56.3 |
| C | C15 | 48.2, 50.2, 50.4 | 49.6 |
| D | D15 | 54.6, 55.4, 55.2 | 55.1 |

- B minus A: +6.7 points [+3.9, +9.5]; sign-flip p = 0.0001 (Holm over 5: 0.0005)
- C minus A: -0.0 points [-2.5, +2.5]; sign-flip p = 1.0000 (Holm over 5: 1.0000)
- D minus A: +5.5 points [+1.7, +9.4]; sign-flip p = 0.0057 (Holm over 5: 0.0171)
- B minus C: +6.7 points [+4.2, +9.1]; sign-flip p = 0.0001 (Holm over 5: 0.0005)
- B minus D: +1.2 points [-2.0, +4.4]; sign-flip p = 0.4973 (Holm over 5: 0.9945)
- Share of D's gain over A recovered by B: 122.0%

- B vs A, greedy McNemar p per repeat (Holm over 15): 0.002, 0.000, 0.008
- C vs A, greedy McNemar p per repeat (Holm over 15): 1.000, 1.000, 1.000
- D vs A, greedy McNemar p per repeat (Holm over 15): 0.201, 0.113, 0.113
- B vs C, greedy McNemar p per repeat (Holm over 15): 0.000, 0.000, 0.037
- B vs D, greedy McNemar p per repeat (Holm over 15): 1.000, 1.000, 1.000

### Test, sampled (1.5B)

| Run | Models | Repeats | Mean pass@1 |
|---|---|---|---|
| A | A15 | 48.7 | 48.7 |
| B | B15 | 55.1, 55.0, 54.7 | 54.9 |
| C | C15 | 49.7, 50.6, 50.4 | 50.2 |
| D | D15 | 49.7, 50.2, 49.2 | 49.7 |

- B minus A: +6.3 points [+4.7, +7.8]; sign-flip p = 0.0001 (Holm over 5: 0.0005)
- C minus A: +1.6 points [+0.3, +2.9]; sign-flip p = 0.0179 (Holm over 5: 0.0358)
- D minus A: +1.0 points [-1.1, +3.2]; sign-flip p = 0.3633 (Holm over 5: 0.3633)
- B minus C: +4.7 points [+3.3, +6.1]; sign-flip p = 0.0001 (Holm over 5: 0.0005)
- B minus D: +5.2 points [+3.0, +7.5]; sign-flip p = 0.0001 (Holm over 5: 0.0005)
- Share of D's gain over A recovered by B: 609.1%

### Heldout, greedy (1.5B)

| Run | Models | Repeats | Mean pass@1 |
|---|---|---|---|
| A | A15 | 60.7 | 60.7 |
| B | B15 | 66.7, 65.3, 68.0 | 66.7 |
| C | C15 | 62.0, 63.3, 64.0 | 63.1 |
| D | D15 | 64.7, 63.3, 64.7 | 64.2 |

- B minus A: +6.0 points [+1.3, +10.9]; sign-flip p = 0.0176 (Holm over 5: 0.0880)
- C minus A: +2.4 points [-2.2, +7.1]; sign-flip p = 0.3638 (Holm over 5: 1.0000)
- D minus A: +3.6 points [-3.3, +10.7]; sign-flip p = 0.3592 (Holm over 5: 1.0000)
- B minus C: +3.6 points [-0.7, +8.0]; sign-flip p = 0.1296 (Holm over 5: 0.5183)
- B minus D: +2.4 points [-3.6, +8.7]; sign-flip p = 0.4814 (Holm over 5: 1.0000)
- Share of D's gain over A recovered by B: 168.8%

### 1.5B: MBPP+ and LiveCodeBench

| Run | MBPP+ (test) | False-positive share | LiveCodeBench (seed 0) |
|---|---|---|---|
| A15 | 50.2 | 15.9 | 5.9 |
| B15 | 53.8 | 17.4 | 7.1 |
| C15 | 51.1 | 14.8 | 8.0 |
| D15 | 51.1 | 22.8 | 5.3 |

## Does self-training help more at 1.5B?

| | B minus A, greedy | B minus A, sampled |
|---|---|---|
| 0.5B | +1.4 | +4.0 |
| 1.5B | +6.7 | +6.3 |
