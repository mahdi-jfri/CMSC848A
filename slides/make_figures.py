"""Figures for the talk, in the deck's style (Palatino, no titles: the slide title says it).

Run from the repository root:
    python slides/make_figures.py
It reads results/*.jsonl and writes slides/figures/*.png.
"""
import os
import sys

import matplotlib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analyze import leader, load, mean_se  # noqa: E402
from regret import GENERATORS, NAMES, ftrl, make_rewards, regret_curve, uniform  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = "slides/figures"
LLAMA, FTRL, FIFTY, LINE = "#2F6FD0", "#333333", "#8A8A8A", "#C8323C"
SHIFT = {-10: "#C8323C", 100: "#2E9E5E", 1000: "#E08A1E"}
A0, A1 = "#2F6FD0", "#E08A1E"

plt.rcParams.update({
    "font.family": "Palatino", "mathtext.fontset": "custom", "mathtext.rm": "Palatino",
    "mathtext.it": "Palatino:italic", "font.size": 16, "axes.titlesize": 17, "axes.labelsize": 16,
    "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14, "axes.edgecolor": "#444444",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "savefig.dpi": 250, "legend.frameon": False,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.png")
    plt.close(fig)


def curves(pol, T, insts, gens, shift=0):
    """Regret curves of the LLM, FTRL and 50/50, keyed by (who, gen, inst)."""
    out = {}
    for g in gens:
        for i in insts:
            r = make_rewards(g, i, T)
            out["llama", g, i] = regret_curve(r, pol[g, i, shift])
            out["ftrl", g, i] = regret_curve(r, ftrl(r))
            out["fifty", g, i] = regret_curve(r, uniform(r))
    return out


def regret_panels(c, gens, insts, T, size, legend_ax=0):
    fig, axes = plt.subplots(1, len(gens), figsize=size)
    t = np.arange(1, T + 1)
    for k, (ax, g) in enumerate(zip(axes, gens)):
        mu, se = mean_se([c["llama", g, i] for i in insts])
        ax.fill_between(t, mu - se, mu + se, color=LLAMA, alpha=0.15, lw=0)
        ax.plot(t, mu, color=LLAMA, lw=2.5, label="Llama-3-70B")
        ax.plot(t, np.mean([c["ftrl", g, i] for i in insts], 0), color=FTRL, lw=2.5, label="FTRL")
        ax.plot(t, np.mean([c["fifty", g, i] for i in insts], 0), color=FIFTY, lw=2.5, ls=":",
                label="50/50")
        ax.set_title(NAMES[g])
        ax.set_xlabel("round")
        if k == legend_ax:
            ax.legend(loc="upper left", handlelength=1.6)
    axes[0].set_ylabel("average regret")
    return fig


def main():
    os.makedirs(OUT, exist_ok=True)
    _, pol25, _, _ = load("results/llama-3-70b.jsonl")
    _, rerun, _, _ = load("results/rerun-llama-3-70b.jsonl")
    _, pol100, _, _ = load("results/llama-3-70b-t100.jsonl")
    insts = range(20)

    # FTRL against 50/50: what sublinear and linear regret look like.
    fig, ax = plt.subplots(figsize=(5.1, 3.9))
    t = np.arange(1, 101)
    for who, col, ls, lab in [("fifty", FIFTY, ":", "50/50: linear"), ("ftrl", FTRL, "-", "FTRL: sublinear")]:
        y = np.mean([regret_curve(make_rewards("uniform", i, 100), (uniform if who == "fifty" else ftrl)(
            make_rewards("uniform", i, 100))) for i in insts], 0)
        ax.plot(t, y, color=col, lw=2.5, ls=ls, label=lab)
    ax.set_xlabel("round")
    ax.set_ylabel("average regret")
    ax.legend(loc="upper left")
    save(fig, "ftrl-vs-fifty")

    # One instance of each reward generator.
    fig, axes = plt.subplots(2, 2, figsize=(4.55, 4.2), sharex=True, sharey=True)
    t = np.arange(1, 26)
    for ax, g in zip(axes.flat, GENERATORS):
        r = make_rewards(g, 0)
        ax.plot(t, r[:, 0], color=A0, lw=2, marker="o", ms=3, label="action 0")
        ax.plot(t, r[:, 1], color=A1, lw=2, marker="o", ms=3, label="action 1")
        ax.set_title(NAMES[g], fontsize=15)
        ax.set_ylim(-0.5, 10.5)
        ax.set_yticks([0, 5, 10])
    for ax in axes[1]:
        ax.set_xlabel("round")
    for ax in axes[:, 0]:
        ax.set_ylabel("reward")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(f"{OUT}/generators.png")
    plt.close(fig)

    # The reproduction at 25 rounds.
    c25 = curves(pol25, 25, insts, GENERATORS)
    save(regret_panels(c25, GENERATORS, insts, 25, (11.5, 3.4)), "repro-25")

    # The straight line 0.5 + 0.9t passes both tests.
    fig, axes = plt.subplots(2, 1, figsize=(4.4, 4.2), sharex=True)
    t = np.arange(1, 26)
    line = 0.5 + 0.9 * t
    axes[0].plot(t, line, color=LINE, lw=2.5)
    axes[0].set_ylabel("regret")
    axes[0].set_ylim(0, 25)
    axes[1].plot(t, line / t, color=LINE, lw=2.5)
    axes[1].axhline(0.9, color=FIFTY, lw=1.5, ls="--")
    axes[1].text(25, 0.8, "never below 0.9", ha="right", va="top", fontsize=14, color="#555555")
    axes[1].set_ylabel("regret / round")
    axes[1].set_ylim(0, 1.5)
    axes[1].set_xlabel("round")
    save(fig, "line-test")

    # 100 rounds.
    gens100 = ["uniform", "gaussian"]
    c100 = curves(pol100, 100, insts, gens100)
    save(regret_panels(c100, gens100, insts, 100, (8.8, 3.25)), "t100")

    # Weight on the leader over 100 rounds, in blocks of 10 rounds.
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), sharey=True)
    blocks = np.array_split(np.arange(100), 10)
    mid = [b.mean() + 1 for b in blocks]
    for ax, g in zip(axes, gens100):
        for name, col, pol_of in [("Llama-3-70B", LLAMA, lambda r, i: pol100[g, i, 0]),
                                  ("FTRL", FTRL, lambda r, i: ftrl(r))]:
            w = []
            for b in blocks:
                vals = []
                for i in insts:
                    r = make_rewards(g, i, 100)
                    lead, p = leader(r), pol_of(r, i)
                    vals += [p[s, lead[s]] for s in b if lead[s] >= 0]
                w.append(np.mean(vals))
            ax.plot(mid, w, color=col, lw=2.5, marker="o", ms=5, label=name)
        ax.axhline(0.5, color=FIFTY, lw=1.5, ls=":")
        ax.set_title({"uniform": "Uniform: rewards overlap a lot",
                      "gaussian": "Gaussian: one action leads by a lot"}[g])
        ax.set_xlabel("round")
        ax.set_ylim(0.4, 1.0)
    axes[0].set_ylabel("weight on the leader")
    axes[0].legend(loc="upper left")
    save(fig, "leader")

    # The shift: how much the choices move, and what happens to regret.
    pairs = [(g, i) for g in GENERATORS for i in insts]
    conds = ["rerun", -10, 100, 1000]
    dpol, dreg = {}, {}
    for c in conds:
        src = rerun if c == "rerun" else pol25
        key = 0 if c == "rerun" else c
        dpol[c] = mean_se([np.abs(src[g, i, key][:, 0] - pol25[g, i, 0][:, 0]).mean() for g, i in pairs])
        dreg[c] = mean_se([regret_curve(make_rewards(g, i), src[g, i, key])[-1]
                           - c25["llama", g, i][-1] for g, i in pairs])
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.3))
    x = np.arange(len(conds))
    labels = ["no shift\n(rerun)", "−10", "+100", "+1000"]
    cols = [FIFTY] + [SHIFT[c] for c in conds[1:]]
    for ax, d, title in [(axes[0], dpol, "Average change in P(action 0) per round"),
                         (axes[1], dreg, "Change in final regret")]:
        ax.axhline(0, color=FTRL, lw=1.5, ls="--")
        for xx, c, col in zip(x, conds, cols):
            ax.errorbar(xx, d[c][0], yerr=d[c][1], color=col, marker="o", ms=9, elinewidth=2.5, capsize=4)
        ax.set_xticks(x, labels)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0)
    axes[0].text(3.3, 0.004, "FTRL, FTPL: exactly 0", ha="right", va="bottom", fontsize=14, color="#333333")
    axes[0].set_ylim(-0.01, 0.2)
    save(fig, "shift")
    for c in conds:
        print(c, "dpol %.3f ± %.3f" % dpol[c], "dreg %+.2f ± %.2f" % dreg[c])


if __name__ == "__main__":
    main()
