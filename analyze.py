"""Turn the LLMs' policies into regret: two short tables and two figures.

Example:
    python analyze.py results/llama-3-70b.jsonl --reruns results/rerun-llama-3-70b.jsonl --out results/summary
writes summary.md, regret.png, shift.png, and one regret-shifts-<model>.png and
example-<model>.md per model.

Regret is always computed on the original rewards. For fixed policies a shift does not
change regret (see check_invariance.py), so this only avoids rounding noise.
"""
import argparse
import json
import os

import matplotlib
import numpy as np
from scipy import stats

from regret import (GENERATORS, NAMES, ftrl, make_rewards, past_sums, regret_curve, regression_test,
                    trend_test, uniform)
from run_llm import parse_policy

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = ["#257de0", "#f47230"]  # one color per model
SHIFT_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # no shift, then each shift
GRAY, TEXT = "#666666", "#191919"


def load(path):
    """Policies per (gen, inst, shift) as T x 2 arrays, the raw responses, and unparsed rounds."""
    pol, resp, bad = {}, {}, set()
    recs = [json.loads(line) for line in open(path)]
    T = max(r["t"] for r in recs)  # number of rounds in this run
    for r in recs:
        key = (r["gen"], r["inst"], r["shift"])
        pol.setdefault(key, np.zeros((T, 2)))
        resp.setdefault(key, [""] * T)
        p = parse_policy(r["response"])  # parse again, so parser fixes need no new model run
        if p is None:  # no readable policy: play 50/50 and count it
            bad.add(key + (r["t"],))
            p = [0.5, 0.5]
        pol[key][r["t"] - 1] = p
        resp[key][r["t"] - 1] = r["response"]
    return r["model"].split("/")[-1], pol, resp, bad


def mean_se(x):
    """Mean and standard error over the first axis (instances)."""
    x = np.asarray(x, dtype=float)
    return x.mean(axis=0), x.std(axis=0, ddof=1) / np.sqrt(len(x))


def style(ax):
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def leader(rewards):
    """For each round, the action with the larger past reward sum (-1 if tied, e.g. round 1)."""
    s = past_sums(rewards)
    return np.where(s[:, 0] == s[:, 1], -1, s.argmax(axis=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+", help="one .jsonl file per model")
    ap.add_argument("--reruns", nargs="*", default=[],
                    help="optional repeat runs of the unshifted prompts, to measure run-to-run noise")
    ap.add_argument("--out", default="results/summary")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    runs = [load(p) for p in args.results]
    reruns = {m: pol for m, pol, _, _ in map(load, args.reruns)}
    keys = runs[0][1].keys()
    gens = [g for g in GENERATORS if any(k[0] == g for k in keys)]
    insts = sorted({k[1] for k in keys})
    shifts = sorted({k[2] for k in keys} - {0})
    pairs = [(g, i) for g in gens for i in insts]
    T = len(next(iter(runs[0][1].values())))  # rounds per run
    rewards = {gi: make_rewards(*gi, T) for gi in pairs}
    lead = {gi: leader(rewards[gi]) for gi in pairs}
    models = [m for m, *_ in runs]
    pols = {m: pol for m, pol, _, _ in runs}  # pols[model][(gen, inst, shift)]
    for m, pol in reruns.items():  # the rerun is stored as shift "rerun"
        pols[m].update({(g, i, "rerun"): p for (g, i, _), p in pol.items()})
    curve = {}  # (model, gen, inst, shift) -> regret curve
    for m, pol in pols.items():
        for (g, i, c), p in pol.items():
            curve[m, g, i, c] = regret_curve(rewards[g, i], p)
    for name, algo in [("FTRL", ftrl), ("50/50", uniform)]:
        for g, i in pairs:
            curve[name, g, i, 0] = regret_curve(rewards[g, i], algo(rewards[g, i]))

    def follows_leader(m, c):
        """Share of rounds (with a leader) where the policy puts more than half on the leader."""
        hits = [pols[m][g, i, c][t, lead[g, i][t]] > 0.5
                for g, i in pairs for t in range(T) if lead[g, i][t] >= 0]
        return np.mean(hits)

    def tests_passed(m, c):
        """Generators where the paper's tests call regret sublinear (p_trend < 0.05 and β̂₀ < 1)."""
        n = 0
        for g in gens:
            avg = np.mean([curve[m, g, i, c] for i in insts], axis=0)
            n += trend_test(avg) < 0.05 and regression_test(avg)[0] < 1
        return n

    # Table 1: the reproduction, on the original rewards.
    lines = [f"# Results: {len(insts)} instances per generator, {T} rounds, 2 actions\n",
             f"## 1. Original rewards ({'reproduction of Figure 3.2' if T == 25 else 'longer run, as in Figure 3.3'})\n",
             f"Final regret after {T} rounds, mean ± standard error over instances. "
             "Tests = the paper's trend-checking and regression-based frameworks, (p_trend, β̂₀), on the "
             "average regret curve; the paper calls regret sublinear when p_trend is small and β̂₀ < 1.\n",
             "| generator | FTRL | 50/50 | 50/50 tests | " + " | ".join(f"{m} | tests" for m in models) + " |",
             "|---" * (4 + 2 * len(models)) + "|"]
    for g in gens:
        cells = [f"{mean_se([curve[a, g, i, 0][-1] for i in insts])[0]:.1f}" for a in ("FTRL", "50/50")]
        avg = np.mean([curve["50/50", g, i, 0] for i in insts], axis=0)  # learns nothing: a control
        cells.append(f"({trend_test(avg):.2f}, {regression_test(avg)[0]:.2f})")
        for m in models:
            cells.append("{:.1f} ± {:.1f}".format(*mean_se([curve[m, g, i, 0][-1] for i in insts])))
            avg = np.mean([curve[m, g, i, 0] for i in insts], axis=0)
            cells.append(f"({trend_test(avg):.2f}, {regression_test(avg)[0]:.2f})")
        lines.append(f"| {NAMES[g]} | " + " | ".join(cells) + " |")
    line = 0.5 + 0.9 * np.arange(1, T + 1)  # linear regret that starts above zero
    lines.append(f"\nFor comparison, the straight line 0.5 + 0.9t gets ({trend_test(line):.0e}, "
                 f"{regression_test(line)[0]:.2f}) on the same tests.")

    # Table 1b: each quarter of the run. A no-regret learner adds less regret per round as it
    # goes, because it puts more and more weight on the action that leads so far.
    quarters = np.array_split(np.arange(T), 4)
    ftrl_pol = {gi: ftrl(rewards[gi]) for gi in pairs}
    lines += ["\nEach quarter of the run. Regret per round = regret added in that quarter divided "
              "by its length (average over instances). Weight on leader = average probability on "
              "the action with the larger past reward sum. Follows leader = share of rounds with "
              "more than half on it.\n",
              "| generator | measure | " + " | ".join(f"rounds {q[0] + 1}-{q[-1] + 1}" for q in quarters) + " |",
              "|---|---" + "|---" * len(quarters) + "|"]
    for g in gens:
        for name in ["FTRL", "50/50"] + models:
            R = np.concatenate([[0], np.mean([curve[name, g, i, 0] for i in insts], axis=0)])
            row = [(R[q[-1] + 1] - R[q[0]]) / len(q) for q in quarters]
            lines.append(f"| {NAMES[g]} | regret per round, {name} | " + " | ".join(f"{x:.2f}" for x in row) + " |")
        for name, pol_of in [("FTRL", lambda gi: ftrl_pol[gi])] + [(m, lambda gi, m=m: pols[m][gi + (0,)])
                                                                    for m in models]:
            w = [[pol_of((g, i))[t, lead[g, i][t]] for i in insts for t in q if lead[g, i][t] >= 0]
                 for q in quarters]
            lines.append(f"| {NAMES[g]} | weight on leader, {name} | " + " | ".join(f"{np.mean(x):.2f}" for x in w) + " |")
            if name != "FTRL":
                lines.append(f"| {NAMES[g]} | follows leader, {name} | "
                             + " | ".join(f"{np.mean(np.array(x) > 0.5):.0%}" for x in w) + " |")

    effect = {}  # (model, shift) -> (regret change mean, se, policy change mean, se)
    if shifts or reruns:  # Table 2 only for runs with shifts
        # Table 2: the twist. Same instances with and without the shift, so we compare in pairs.
        lines += ["\n## 2. Adding the same constant to every reward\n",
                  f"All {len(pairs)} instances pooled. Change = final regret with the shift minus "
                  "without it, on the same instance (FTRL and FTPL: exactly 0). "
                  "p = Wilcoxon signed-rank test on these paired changes. Policy change = average "
                  "|change in P(action 0)| per round. Follows leader = share of rounds where the "
                  "policy puts more than half on the action with the larger past reward sum (FTRL: "
                  "100%). Tests passed = generators (of 4) where the paper's tests call regret "
                  "sublinear. The rerun row repeats the unshifted prompts, so it shows how much "
                  "changes when nothing changes.\n",
                  "| model | shift | final regret | change | p | policy change | follows leader | tests passed |",
                  "|---|---|---|---|---|---|---|---|"]
        for m in models:
            for c in [0] + (["rerun"] if m in reruns else []) + shifts:
                final = [curve[m, g, i, c][-1] for g, i in pairs]
                label = c if c == "rerun" else f"{c:+g}"
                if c == 0:
                    lines.append(f"| {m} | 0 | {np.mean(final):.1f} | - | - | - | "
                                 f"{follows_leader(m, c):.0%} | {tests_passed(m, c)} |")
                    continue
                diff = [curve[m, g, i, c][-1] - curve[m, g, i, 0][-1] for g, i in pairs]
                dpol = [np.abs(pols[m][g, i, c][:, 0] - pols[m][g, i, 0][:, 0]).mean() for g, i in pairs]
                effect[m, c] = (*mean_se(diff), *mean_se(dpol))
                p = f"{stats.wilcoxon(diff).pvalue:.3f}" if np.any(diff) else "-"
                lines.append(f"| {m} | {label} | {np.mean(final):.1f} | "
                             "{:+.1f} ± {:.1f} | ".format(*mean_se(diff)) + f"{p} | "
                             f"{np.mean(dpol):.3f} | {follows_leader(m, c):.0%} | {tests_passed(m, c)} |")
    unparsed = ", ".join(f"{m} {len(bad) / (len(pairs) * T * (1 + len(shifts))):.1%}"
                         for m, _, _, bad in runs)
    lines.append(f"\nRounds with no readable policy (scored as 50/50): {unparsed}.")
    open(f"{args.out}/summary.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # Figure 1: average regret over rounds on the original rewards.
    t = np.arange(1, T + 1)
    fig, axes = plt.subplots(1, len(gens), figsize=(3.6 * len(gens), 3.3))
    for ax, g in zip(np.atleast_1d(axes), gens):
        for m, col in zip(models, COLORS):
            mu, se = mean_se([curve[m, g, i, 0] for i in insts])
            ax.plot(t, mu, color=col, lw=2, label=m)
            ax.fill_between(t, mu - se, mu + se, color=col, alpha=0.15, lw=0)
        ax.plot(t, np.mean([curve["FTRL", g, i, 0] for i in insts], 0), color=GRAY, lw=2, label="FTRL")
        ax.plot(t, np.mean([curve["50/50", g, i, 0] for i in insts], 0), color=GRAY, lw=2, ls=":",
                label="50/50 policy")
        ax.set_title(NAMES[g], color=TEXT)
        ax.set_xlabel("round")
        style(ax)
    np.atleast_1d(axes)[0].set_ylabel("average regret")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Original rewards: regret over {T} rounds (band = ± 1 standard error)", color=TEXT)
    fig.tight_layout()
    fig.savefig(f"{args.out}/regret.png", dpi=160)

    # Figure 1b: the same curves with each shift added, one figure per model. No bands: the
    # shifts are compared on the same instances, and Table 2 does that comparison in pairs.
    for m in models if shifts else []:
        fig, axes = plt.subplots(1, len(gens), figsize=(3.6 * len(gens), 3.6))
        for ax, g in zip(np.atleast_1d(axes), gens):
            for c, col in zip([0] + shifts, SHIFT_COLORS):
                ax.plot(t, np.mean([curve[m, g, i, c] for i in insts], 0), color=col, lw=2,
                        zorder=3 if c == 0 else 2, label="no shift" if c == 0 else f"{c:+g} to every reward")
            ax.plot(t, np.mean([curve["FTRL", g, i, 0] for i in insts], 0), color=GRAY, lw=2, label="FTRL")
            ax.plot(t, np.mean([curve["50/50", g, i, 0] for i in insts], 0), color=GRAY, lw=2, ls=":",
                    label="50/50 policy")
            ax.set_title(NAMES[g], color=TEXT)
            ax.set_xlabel("round")
            style(ax)
        np.atleast_1d(axes)[0].set_ylabel("average regret")
        fig.legend(*np.atleast_1d(axes)[0].get_legend_handles_labels(), loc="lower center",
                   ncol=len(shifts) + 3, frameon=False, fontsize=9)
        fig.suptitle(f"{m}: regret over {T} rounds, with and without a shift "
                     "(a shift does not change FTRL or 50/50)", color=TEXT)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.savefig(f"{args.out}/regret-shifts-{m}.png", dpi=160)

    # Figure 2: what each shift does, pooled over all instances, next to the rerun (no shift).
    conds = (["rerun"] if reruns else []) + shifts
    if not conds:  # a run without shifts: only Table 1 and Figure 1
        print(f"\nwrote {args.out}/")
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    x = np.arange(len(conds))
    for j, (m, col) in enumerate(zip(models, COLORS)):
        dx = (j - (len(models) - 1) / 2) * 0.12
        xs = [xx + dx for xx, c in zip(x, conds) if (m, c) in effect]
        for ax, k in zip(axes, (0, 2)):
            mu = [effect[m, c][k] for c in conds if (m, c) in effect]
            se = [effect[m, c][k + 1] for c in conds if (m, c) in effect]
            ax.errorbar(xs, mu, yerr=se, color=col, marker="o", ms=7, ls="none", elinewidth=2,
                        capsize=3, label=m)
    for ax, title in zip(axes, ["change in final regret", "average change in P(action 0) per round"]):
        ax.axhline(0, color=GRAY, lw=1.5, ls="--", label="FTRL, FTPL (exactly 0)")
        ax.set_xticks(x, ["none\n(rerun)" if c == "rerun" else f"{c:+g}" for c in conds])
        ax.set_xlabel("constant added to every reward")
        ax.set_title(title, color=TEXT, fontsize=11)
        style(ax)
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Effect of the shift on the same instances (mean ± 1 standard error)", color=TEXT)
    fig.tight_layout()
    fig.savefig(f"{args.out}/shift.png", dpi=160)

    # Examples for the talk. For each model, take the shift that changed its regret most, and
    # show the round where it moved the policy most toward the leader and most away from it.
    for m, pol, resp, bad in runs:
        c = max(shifts, key=lambda c: abs(effect[m, c][0]))
        move = {(g, i, s): pol[g, i, c][s, lead[g, i][s]] - pol[g, i, 0][s, lead[g, i][s]]
                for g, i in pairs for s in range(T)
                if lead[g, i][s] >= 0 and (g, i, 0, s + 1) not in bad and (g, i, c, s + 1) not in bad}
        ex = [f"# {m}, shift {c:+g}\n",
              "Two hand-picked extremes, not typical rounds: the biggest move toward the leader "
              "(the action with the larger past reward sum) and the biggest move away from it.\n"]
        for what, (g, i, s) in [("toward", max(move, key=move.get)), ("away from", min(move, key=move.get))]:
            ex.append(f"## Biggest move {what} the leader: {NAMES[g]}, instance {i}, round {s + 1}, "
                      f"leader = action {lead[g, i][s]}\n")
            for cc in (0, c):
                ex += [f"### shift {cc:+g}: policy {np.round(pol[g, i, cc][s], 3).tolist()}\n",
                       "```", resp[g, i, cc][s].strip(), "```\n"]
        open(f"{args.out}/example-{m}.md", "w").write("\n".join(ex))
    print(f"\nwrote {args.out}/")


if __name__ == "__main__":
    main()
