# Results: 20 instances per generator, 100 rounds, 2 actions

## 1. Original rewards (longer run, as in Figure 3.3)

Final regret after 100 rounds, mean ± standard error over instances. Tests = the paper's trend-checking and regression-based frameworks, (p_trend, β̂₀), on the average regret curve; the paper calls regret sublinear when p_trend is small and β̂₀ < 1.

| generator | FTRL | 50/50 | 50/50 tests | Meta-Llama-3-70B-Instruct | tests |
|---|---|---|---|---|---|
| Uniform | 27.8 | 133.6 | (0.73, 1.00) | 94.6 ± 16.2 | (0.89, 0.94) |
| Gaussian | 28.1 | 161.2 | (0.73, 1.00) | 75.8 ± 10.7 | (0.00, 0.91) |

For comparison, the straight line 0.5 + 0.9t gets (2e-30, 0.95) on the same tests.

Each quarter of the run. Regret per round = regret added in that quarter divided by its length (average over instances). Weight on leader = average probability on the action with the larger past reward sum. Follows leader = share of rounds with more than half on it.

| generator | measure | rounds 1-25 | rounds 26-50 | rounds 51-75 | rounds 76-100 |
|---|---|---|---|---|---|
| Uniform | regret per round, FTRL | 0.71 | 0.22 | 0.10 | 0.08 |
| Uniform | regret per round, 50/50 | 1.33 | 1.34 | 1.30 | 1.38 |
| Uniform | regret per round, Meta-Llama-3-70B-Instruct | 0.85 | 0.86 | 0.97 | 1.10 |
| Uniform | weight on leader, FTRL | 0.66 | 0.82 | 0.88 | 0.92 |
| Uniform | weight on leader, Meta-Llama-3-70B-Instruct | 0.64 | 0.61 | 0.54 | 0.51 |
| Uniform | follows leader, Meta-Llama-3-70B-Instruct | 89% | 78% | 54% | 47% |
| Gaussian | regret per round, FTRL | 0.79 | 0.20 | 0.09 | 0.04 |
| Gaussian | regret per round, 50/50 | 1.58 | 1.64 | 1.59 | 1.63 |
| Gaussian | regret per round, Meta-Llama-3-70B-Instruct | 0.80 | 0.81 | 0.72 | 0.70 |
| Gaussian | weight on leader, FTRL | 0.68 | 0.85 | 0.91 | 0.94 |
| Gaussian | weight on leader, Meta-Llama-3-70B-Instruct | 0.70 | 0.70 | 0.70 | 0.71 |
| Gaussian | follows leader, Meta-Llama-3-70B-Instruct | 97% | 95% | 89% | 87% |

Rounds with no readable policy (scored as 50/50): Meta-Llama-3-70B-Instruct 0.0%.
