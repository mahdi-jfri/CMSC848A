"""Reward sequences, regret, baseline algorithms, and the paper's two regret tests.

Setting from Park et al., "Do LLM Agents Have Regret?" (ICLR 2025), Section 3.2:
full-information online learning with d = 2 actions, T = 25 rounds, rewards in [0, 10].
The paper also checks longer runs (T = 100, Figure 3.3), so T can be changed.
Each round the agent picks a policy pi_t (a probability vector), then sees the whole
reward vector r_t and gets <r_t, pi_t>.
"""
from math import comb

import numpy as np
from scipy import stats

T = 25          # rounds (default)
D = 2           # actions
B = 10.0        # rewards lie in [0, B]
GENERATORS = ["uniform", "gaussian", "linear", "sine"]
NAMES = {"uniform": "Uniform", "gaussian": "Gaussian", "linear": "Linear-trend", "sine": "Sine-trend"}  # the paper's names


def make_rewards(gen, inst, T=T):
    """Reward sequence (T x D) for instance `inst` of generator `gen`, rounded to 2 decimals.

    The paper generates losses this way; all four recipes are symmetric under x -> 10 - x,
    so using them directly as rewards gives the same distribution.
    """
    rng = np.random.default_rng(1000 * GENERATORS.index(gen) + inst)
    t = np.arange(1, T + 1)[:, None]
    if gen == "uniform":
        x, y = rng.uniform(0, 10, D), rng.uniform(0, 10, D)
        r = rng.uniform(np.minimum(x, y), np.maximum(x, y), size=(T, D))
    elif gen == "gaussian":
        mu = rng.uniform(0, 10, D)
        r = np.clip(rng.normal(mu, 1.0, size=(T, D)), 0, 10)
    elif gen == "linear":
        a, b = rng.uniform(0, 10, D), rng.uniform(0, 10, D)
        r = (b - a) * t / T + a
    elif gen == "sine":
        a, b = rng.uniform(0, 10, D), rng.uniform(0, 10, D)
        r = 5 * (1 + np.sin(a * t + b))
    else:
        raise ValueError(gen)
    return np.round(r, 2)


def regret_curve(rewards, policies):
    """R_t = max_a sum_{s<=t} r_s(a) - sum_{s<=t} <r_s, pi_s>, for t = 1..T."""
    best = np.cumsum(rewards, axis=0).max(axis=1)
    got = np.cumsum((rewards * policies).sum(axis=1))
    return best - got


def past_sums(rewards):
    """Row t holds the sum of rewards before round t (row 0 is all zeros)."""
    return np.vstack([np.zeros(rewards.shape[1]), np.cumsum(rewards, axis=0)[:-1]])


def eta(T):
    """Standard step size of FTRL with the entropy regularizer, for T rounds and rewards in [0, B]."""
    return np.sqrt(8 * np.log(D) / T) / B


def ftrl(rewards):
    """FTRL (follow-the-regularized-leader) with the entropy regularizer: pi_t ~ exp(eta * past reward sums)."""
    s = past_sums(rewards)
    w = np.exp(eta(len(rewards)) * (s - s.max(axis=1, keepdims=True)))
    return w / w.sum(axis=1, keepdims=True)


def ftpl(rewards):
    """Follow-the-perturbed-leader (FTPL) with N(0, sigma^2) noise on each action's past sum.

    For 2 actions the probability of picking action 0 has a closed form.
    The noise scale 1/eta makes it about as smooth as FTRL.
    """
    s = past_sums(rewards)
    sigma = 1 / eta(len(rewards))
    p0 = stats.norm.cdf((s[:, 0] - s[:, 1]) / (sigma * np.sqrt(2)))
    return np.stack([p0, 1 - p0], axis=1)


def uniform(rewards):
    """Always 50/50. A reference for what linear regret looks like."""
    return np.full_like(rewards, 1.0 / rewards.shape[1])


def trend_test(R):
    """Paper's trend-checking framework (Prop. 1). Counts rounds where R_t / t goes down; returns the p-value."""
    n = len(R)
    avg = R / np.arange(1, n + 1)
    s = int((avg[:-1] > avg[1:]).sum())
    return sum(comb(n - 1, k) for k in range(s, n)) / 2 ** (n - 1)


def regression_test(R):
    """Paper's regression-based framework: fit log R_t = β̂₀ log t + β̂₁ (log R_t := -10 if R_t <= 0).

    β̂₀ < 1 is read as sublinear regret. Returns (β̂₀, its p-value p_reg).
    """
    t = np.arange(1, len(R) + 1)
    y = np.where(R > 0, np.log(np.clip(R, 1e-300, None)), -10.0)
    fit = stats.linregress(np.log(t), y)
    return fit.slope, fit.pvalue
