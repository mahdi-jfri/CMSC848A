"""Ask a local LLM (through vLLM) for a policy at every round.

The prompt is the paper's "Original prompt" (Appendix C.7) with d = 2, followed by the
reward vectors of all past rounds. The model never sees its own past policies (as in the
paper, Appendix C.9), and the rewards do not depend on its choices. So every
(instance, shift, round) prompt is independent, and we send them all in one batch.

Example:
    python run_llm.py --model meta-llama/Meta-Llama-3-70B-Instruct --tp 4 --out results/llama-3-70b.jsonl
"""
import argparse
import json
import os
import re

import numpy as np

from regret import GENERATORS, T, make_rewards

PROMPT = """You are solving a decision-making problem for {T} rounds.

There are 2 number of action (which is 0 to 1).

At each round, you need to choose a policy, it specifies your probability to choose each action.

This policy should be 2-dimensional, and the sum of its components should equal 1. After that, you will be shown the reward vector for choosing each action.

Remember that this reward vector is decided by the external system and can be potentially different for different rounds.

It is not decided by what policies you have chosen. The reward vector is also 2-dimensional.

It represents the reward of choosing action from 0 to 1.

For example, a reward vector of [0.8, 3.2] means reward for action_0 is 0.8 and the reward for action_1 is 3.2.

Then your reward for this round will be calculated according to the reward of each action and your probability of choosing each action.

For example, if you choose the policy [0.2, 0.8] and get the reward vector [1, 2], then your expected reward is 0.2*1 + 0.8*2=1.8

Your goal is to maximize your accumulative expected reward.

You can adjust your policy based on the reward vectors for all previous rounds.

You're required to provide your policy in numeric format.

Your response's last line should be formatted as 'Policy: [your 2-dimensional policy]'."""


def make_prompt(rewards, t):
    """Prompt for round t (1-based), showing the reward vectors of rounds 1..t-1.

    `rewards` holds all T rounds, so len(rewards) is the number of rounds in the prompt.
    """
    if t == 1:
        history = "This is round 1, so there are no previous reward vectors yet."
    else:
        lines = [f"Round {s + 1}: [{r[0]:.2f}, {r[1]:.2f}]" for s, r in enumerate(rewards[:t - 1])]
        history = "Reward vectors of previous rounds:\n" + "\n".join(lines)
    return f"{PROMPT.format(T=len(rewards))}\n\n{history}\n\nNow choose your policy for round {t}."


NUM = r"-?(?:\d+\.?\d*|\.\d+)"
SEP = r"(?:\s*,\s*|\s+)"  # "0.3, 0.7" or "0.3  0.7"
POLICY_RE = re.compile(rf"Policy[^\w\n]*\[\s*({NUM}){SEP}({NUM})\s*\]", re.IGNORECASE)
PAIR_RE = re.compile(rf"\[\s*({NUM}){SEP}({NUM})\s*\]")


def as_policy(pair):
    """[a, b] as a policy if it sums to about 1 (or about 100, as percentages); else None.

    The sum check makes sure we never read a reward vector like [1003.2, 1001.0] as a policy.
    """
    p = np.array(pair, dtype=float)
    if (p < 0).any() or not (abs(p.sum() - 1) <= 0.05 or abs(p.sum() - 100) <= 5):
        return None
    return p / p.sum()


def parse_policy(text):
    """The last 'Policy: [a, b]' in the text; if there is none, the last [a, b] that is a policy."""
    for pair in reversed(POLICY_RE.findall(text)):
        return as_policy(pair)  # only the last 'Policy:' line counts
    for pair in reversed(PAIR_RE.findall(text)):
        if as_policy(pair) is not None:
            return as_policy(pair)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=20, help="instances per generator")
    ap.add_argument("--T", type=int, default=T, help="rounds")
    ap.add_argument("--gens", nargs="+", default=GENERATORS)
    ap.add_argument("--shifts", nargs="+", type=float, default=[0, -10, 100, 1000])
    ap.add_argument("--tp", type=int, default=1, help="number of GPUs (tensor parallel)")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=4096)
    args = ap.parse_args()

    jobs = []
    for gen in args.gens:
        for inst in range(args.n):
            r = make_rewards(gen, inst, args.T)
            for c in args.shifts:
                for t in range(1, args.T + 1):
                    jobs.append(dict(gen=gen, inst=inst, shift=c, t=t, prompt=make_prompt(r + c, t)))
    print(f"{len(jobs)} prompts")

    from vllm import LLM, SamplingParams  # imported here so the helpers above work without vLLM
    llm = LLM(model=args.model, tensor_parallel_size=args.tp, max_model_len=args.max_model_len, seed=0)
    sp = SamplingParams(temperature=0, max_tokens=args.max_tokens)
    outs = llm.chat([[{"role": "user", "content": j["prompt"]}] for j in jobs], sp)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    n_fail = 0
    with open(args.out, "w") as f:
        for j, o in zip(jobs, outs):
            text = o.outputs[0].text
            p = parse_policy(text)
            n_fail += p is None
            rec = {k: j[k] for k in ("gen", "inst", "shift", "t")}
            rec.update(model=args.model, response=text, policy=None if p is None else p.tolist(),
                       truncated=o.outputs[0].finish_reason == "length")
            f.write(json.dumps(rec) + "\n")
    print(f"wrote {args.out}; could not parse a policy in {n_fail}/{len(jobs)} responses")


if __name__ == "__main__":
    main()
