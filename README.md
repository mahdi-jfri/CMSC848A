# Does Llama-3-70B really have no regret?

CMSC 848A project. We test one result of Park, Liu, Ozdaglar and Zhang, *Do LLM Agents Have Regret? A Case Study in Online Learning and Games* (ICLR 2025, [arXiv:2403.16843v5](https://arxiv.org/abs/2403.16843v5)): that LLM agents have no regret, and why.

## 1. The claim we tested

The game has two actions. Each round the agent picks a probability for each action. Then it sees both actions' rewards (numbers in [0, 10]) and gets the expected reward of its choice. Its **regret** after t rounds is the total reward of the best single action in hindsight minus the agent's own total. An agent has **no regret** if its regret grows slower than t, so the regret it adds per round shrinks toward zero. The standard algorithm, **FTRL** (follow-the-regularized-leader, here with the entropy regularizer), does this by putting more and more weight on the action with the higher total so far.

**The paper's claim has two halves.**

- *What LLMs do (Section 3.2, Figure 3.2):* LLMs that see the reward history get sublinear regret. This includes Llama-3-70B-Instruct. The evidence is two tests on the average regret curve over 25 rounds, the paper's trend-checking and regression-based frameworks (Section 3.1). The first asks whether regret divided by t falls in most rounds (small p_trend). The second fits regret ≈ c·t^β̂₀ and asks whether β̂₀ < 1.
- *Why (Section 4):* in the paper's hypothetical model, the LLM picks the action with the best *summed* reward, plus noise. That rule is a known no-regret algorithm.

**We test each half once.**

- *A longer run tests the claim.* Twenty-five rounds is short. A straight line that starts above zero, regret = 0.5 + 0.9t, passes both tests with p_trend = 6e-8 and β̂₀ = 0.90. Its regret divided by t always falls, and the head start bends its log-log slope below 1. So we also run 100 rounds, as the paper does in Figure 3.3, and look at how much regret each round adds.
- *A constant shift tests the explanation (preregistered).* We add the same constant c to every reward. Regret does not change, because the agent and the best action both gain c per round. Neither does any rule that looks only at the gap between the two actions' totals, such as FTRL, FTPL or the Section 4 model, because both totals grow by c·t. So if the LLM's choices move under a shift, such a rule does not describe it.

## 2. What we did

- **Model.** Meta-Llama-3-70B-Instruct, run locally with vLLM at temperature 0. It is one of the paper's two open models, and the one that passes the paper's tests on all four generators in Figure 3.2.
- **Paper's setting.** The paper's four reward generators (Uniform, Gaussian, Linear-trend, Sine-trend), 20 random instances each, 25 rounds. The prompt is the paper's own (Appendix C.7), followed by the past rewards. As in the paper, the model never sees its own past choices.
- **Longer run.** Uniform and Gaussian for 100 rounds, the two generators the paper also runs for 100 rounds. The prompt says "100 rounds".
- **Shifts and noise control.** On the 80 instances of the 25-round setting we add −10 (all rewards negative), +100, or +1000, and compare each instance with itself. vLLM at temperature 0 is not perfectly repeatable, so we also rerun the unshifted prompts.
- **Baselines.** FTRL with the entropy regularizer and the standard step size, and the 50/50 policy, which learns nothing.

## 3. What happened

**At 25 rounds, the paper's result reproduces.** The model passes both tests on all four generators. On Uniform, Gaussian and Linear-trend our β̂₀ values are lower than the paper's (0.94, 0.91, 0.89), so our setup is not harsher. On Sine-trend the 50/50 policy does about as well as the model, so Sine-trend cannot show learning.

| generator | FTRL | 50/50 | Llama-3-70B | its tests (p_trend, β̂₀) |
|---|---|---|---|---|
| Uniform | 11.8 | 33.1 | 22.9 ± 3.7 | (0.01, 0.87) |
| Gaussian | 12.9 | 39.6 | 18.9 ± 3.4 | (0.00, 0.78) |
| Linear-trend | 12.0 | 29.3 | 17.4 ± 3.4 | (0.00, 0.73) |
| Sine-trend | 6.6 | 3.5 | 3.2 ± 0.9 | (0.03, −0.27) |

*Final regret after 25 rounds, mean ± standard error over 20 instances.*

**Over 100 rounds, its regret keeps growing at a steady rate.** FTRL's regret flattens out. Llama's does not.

![regret over 100 rounds](results/summary-t100/regret.png)

| regret added per round | rounds 1–25 | 26–50 | 51–75 | 76–100 |
|---|---|---|---|---|
| Llama, Uniform | 0.85 | 0.86 | 0.97 | 1.10 |
| Llama, Gaussian | 0.80 | 0.81 | 0.72 | 0.70 |
| FTRL, Uniform | 0.71 | 0.22 | 0.10 | 0.08 |
| FTRL, Gaussian | 0.79 | 0.20 | 0.09 | 0.04 |

*Average over 20 instances. The 50/50 policy adds about 1.3 (Uniform) and 1.6 (Gaussian) per round throughout.*

FTRL pays less each quarter. Llama's rate barely falls on Gaussian and rises on Uniform. Yet the paper's tests still pass on Gaussian (0.00, 0.91), as they do for the line 0.5 + 0.9t (β̂₀ = 0.95). On Uniform only the trend-checking framework fails (p_trend = 0.89, β̂₀ = 0.94).

The model's weights show why. On Gaussian one action usually leads by a lot. Llama bets on the leader in 87–97% of rounds, but its weight on it stays at about 0.70 for all 100 rounds, while FTRL's grows from 0.68 to 0.94. Leaving 30% on the other action costs about the same every round. On Uniform the two actions' rewards overlap a lot. Llama bets on the leader in 89% of rounds 1–25 but only 47% of rounds 76–100, a coin flip.

**Under the shift, its choices change.** For any rule on the gap between totals, both change columns are exactly 0.

| shift | average \|change in P(action 0)\| per round | change in final regret | p (Wilcoxon) |
|---|---|---|---|
| none (rerun) | 0.017 | +0.0 ± 0.1 | 0.65 |
| −10 | 0.176 | **−3.1 ± 0.9** | 0.001 |
| +100 | 0.142 | +0.9 ± 1.0 | 0.45 |
| +1000 | 0.164 | **−3.2 ± 0.9** | <0.001 |

*25 rounds, all 80 instances, each compared with itself. Plots: `results/summary/shift.png` and `results/summary/regret-shifts-Meta-Llama-3-70B-Instruct.png`.*

Each shift moves the model's choices about ten times as much as the rerun does. Under −10 and +1000 its regret even goes down, by about 3 out of 15.6. The answers show the shift changing how the model reads the same history. On one Linear-trend round it says "the reward for action 0 is consistently higher" and bets 0.9 on it. With +1000 added, it says "very close, with a slight advantage for action 1" and bets 0.99 on action 1, the worse one. This is the most extreme round, and `results/summary/example-*.md` also has the biggest move the other way.

## 4. What we conclude

- **For Llama-3-70B the claim does not survive.** Over 100 rounds its regret keeps growing at a steady rate on Gaussian and faster on Uniform, while FTRL's flattens. The model finds the leader early but never commits to it, and when the rewards overlap it loses track of which action leads.
- **The paper's 25-round tests cannot catch this.** They pass a straight line that starts above zero, and at 100 rounds they still pass the Gaussian run. Regret per round over a longer run shows what the tests miss.
- **The paper's explanation does not describe this model.** A rule on the gap between totals ignores a constant shift. Llama's choices move about ten times as much as noise.

## 5. What did not work and other limits

- **Weak tests.** Even the 50/50 policy passes both tests on Linear-trend at 25 rounds (0.01, 0.91). So we look at the regret curves and the regret per round, not only the tests.
- **Coverage.** We ran 100 rounds only on Uniform and Gaussian, and the shifts only at 25 rounds.
- **Models.** We did not run Mixtral-8x7B, GPT-4 or GPT-4o. The paper's 100-round run uses GPT-4o, whose curves do flatten (β̂₀ = 0.47 and 0.56 in Figure 3.3), and it fits the Section 4 model to GPT-4 (Figure 4.1).
- **No author code.** Section 3.2 does not give the number of instances, the temperature, the history format, or the FTRL settings. We chose 20 instances, temperature 0, one line per past round (`Round 3: [5.53, 6.50]`), and FTRL with the entropy regularizer and the standard step size. The paper's math uses losses, but its prompt says "rewards", so we give rewards. The generators give the same distribution either way, except Sine-trend, which is close.
- **Feedback.** We only tested the version where the agent sees both rewards. When it sees only its chosen action's reward, even standard algorithms change under a shift.

## How we used AI tools

We picked the paper and the twist. Claude Opus 5.5, used through Claude Code, then wrote and ran the code under our direction and made the plots. For the talk, we sketched what each slide should say, and Claude built the slides from that outline.

## How to run

The script `check_invariance.py` checks the shift math numerically. The model runs use four GPUs (L40S).

- `python run_llm.py --model meta-llama/Meta-Llama-3-70B-Instruct --tp 4 --out results/llama-3-70b.jsonl` runs the 25-round setting with all shifts (about 45 minutes). Add `--shifts 0` for the rerun.
- `python run_llm.py --model meta-llama/Meta-Llama-3-70B-Instruct --tp 4 --T 100 --gens uniform gaussian --shifts 0 --out results/llama-3-70b-t100.jsonl` runs the 100-round setting (about 30 minutes).
- `python analyze.py results/llama-3-70b.jsonl --reruns results/rerun-llama-3-70b.jsonl --out results/summary` and `python analyze.py results/llama-3-70b-t100.jsonl --out results/summary-t100` make the tables and figures. Each `summary.md` has the numbers we report from our runs.

The raw answers are in `results/*.jsonl`. Requirements are in `requirements.txt` (vLLM 0.34.0).
