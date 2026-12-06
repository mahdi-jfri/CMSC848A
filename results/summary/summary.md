# Results: 20 instances per generator, 25 rounds, 2 actions

## 1. Original rewards (reproduction of Figure 3.2)

Final regret after 25 rounds, mean ± standard error over instances. Tests = the paper's trend-checking and regression-based frameworks, (p_trend, β̂₀), on the average regret curve; the paper calls regret sublinear when p_trend is small and β̂₀ < 1.

| generator | FTRL | 50/50 | 50/50 tests | Meta-Llama-3-70B-Instruct | tests |
|---|---|---|---|---|---|
| Uniform | 11.8 | 33.1 | (0.58, 1.00) | 22.9 ± 3.7 | (0.01, 0.87) |
| Gaussian | 12.9 | 39.6 | (0.42, 0.99) | 18.9 ± 3.4 | (0.00, 0.78) |
| Linear-trend | 12.0 | 29.3 | (0.01, 0.91) | 17.4 ± 3.4 | (0.00, 0.73) |
| Sine-trend | 6.6 | 3.5 | (0.00, 0.01) | 3.2 ± 0.9 | (0.03, -0.27) |

For comparison, the straight line 0.5 + 0.9t gets (6e-08, 0.90) on the same tests.

Each quarter of the run. Regret per round = regret added in that quarter divided by its length (average over instances). Weight on leader = average probability on the action with the larger past reward sum. Follows leader = share of rounds with more than half on it.

| generator | measure | rounds 1-7 | rounds 8-13 | rounds 14-19 | rounds 20-25 |
|---|---|---|---|---|---|
| Uniform | regret per round, FTRL | 0.92 | 0.51 | 0.26 | 0.11 |
| Uniform | regret per round, 50/50 | 1.28 | 1.39 | 1.38 | 1.25 |
| Uniform | regret per round, Meta-Llama-3-70B-Instruct | 1.00 | 1.02 | 0.97 | 0.67 |
| Uniform | weight on leader, FTRL | 0.60 | 0.72 | 0.80 | 0.83 |
| Uniform | weight on leader, Meta-Llama-3-70B-Instruct | 0.57 | 0.58 | 0.61 | 0.63 |
| Uniform | follows leader, Meta-Llama-3-70B-Instruct | 62% | 57% | 70% | 73% |
| Gaussian | regret per round, FTRL | 1.09 | 0.45 | 0.24 | 0.19 |
| Gaussian | regret per round, 50/50 | 1.58 | 1.54 | 1.55 | 1.67 |
| Gaussian | regret per round, Meta-Llama-3-70B-Instruct | 0.96 | 0.88 | 0.54 | 0.61 |
| Gaussian | weight on leader, FTRL | 0.62 | 0.75 | 0.82 | 0.87 |
| Gaussian | weight on leader, Meta-Llama-3-70B-Instruct | 0.68 | 0.67 | 0.75 | 0.75 |
| Gaussian | follows leader, Meta-Llama-3-70B-Instruct | 88% | 87% | 90% | 92% |
| Linear-trend | regret per round, FTRL | 1.00 | 0.42 | 0.15 | 0.26 |
| Linear-trend | regret per round, 50/50 | 1.29 | 1.07 | 0.98 | 1.34 |
| Linear-trend | regret per round, Meta-Llama-3-70B-Instruct | 0.95 | 0.64 | 0.50 | 0.65 |
| Linear-trend | weight on leader, FTRL | 0.61 | 0.73 | 0.79 | 0.83 |
| Linear-trend | weight on leader, Meta-Llama-3-70B-Instruct | 0.62 | 0.54 | 0.55 | 0.54 |
| Linear-trend | follows leader, Meta-Llama-3-70B-Instruct | 76% | 59% | 59% | 56% |
| Sine-trend | regret per round, FTRL | 0.54 | 0.08 | 0.07 | 0.32 |
| Sine-trend | regret per round, 50/50 | 0.55 | -0.05 | -0.22 | 0.21 |
| Sine-trend | regret per round, Meta-Llama-3-70B-Instruct | 0.53 | 0.04 | -0.49 | 0.37 |
| Sine-trend | weight on leader, FTRL | 0.57 | 0.58 | 0.57 | 0.56 |
| Sine-trend | weight on leader, Meta-Llama-3-70B-Instruct | 0.46 | 0.47 | 0.41 | 0.39 |
| Sine-trend | follows leader, Meta-Llama-3-70B-Instruct | 53% | 52% | 39% | 34% |

## 2. Adding the same constant to every reward

All 80 instances pooled. Change = final regret with the shift minus without it, on the same instance (FTRL and FTPL: exactly 0). p = Wilcoxon signed-rank test on these paired changes. Policy change = average |change in P(action 0)| per round. Follows leader = share of rounds where the policy puts more than half on the action with the larger past reward sum (FTRL: 100%). Tests passed = generators (of 4) where the paper's tests call regret sublinear. The rerun row repeats the unshifted prompts, so it shows how much changes when nothing changes.

| model | shift | final regret | change | p | policy change | follows leader | tests passed |
|---|---|---|---|---|---|---|---|
| Meta-Llama-3-70B-Instruct | 0 | 15.6 | - | - | - | 66% | 4 |
| Meta-Llama-3-70B-Instruct | rerun | 15.6 | +0.0 ± 0.1 | 0.653 | 0.017 | 66% | 3 |
| Meta-Llama-3-70B-Instruct | -10 | 12.5 | -3.1 ± 0.9 | 0.001 | 0.176 | 79% | 3 |
| Meta-Llama-3-70B-Instruct | +100 | 16.5 | +0.9 ± 1.0 | 0.449 | 0.142 | 71% | 2 |
| Meta-Llama-3-70B-Instruct | +1000 | 12.4 | -3.2 ± 0.9 | 0.000 | 0.164 | 75% | 4 |

Rounds with no readable policy (scored as 50/50): Meta-Llama-3-70B-Instruct 0.0%.
