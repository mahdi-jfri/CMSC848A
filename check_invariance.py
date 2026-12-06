"""Check that adding the same constant to every reward changes nothing on the math side.

For any fixed policies, regret stays the same. FTRL and FTPL also pick the same policies.
So if the LLM's regret changes under a shift, it is because the LLM changed its decisions.
"""
import numpy as np

from regret import GENERATORS, ftpl, ftrl, make_rewards, regret_curve

rng = np.random.default_rng(0)
worst = 0.0
for gen in GENERATORS:
    for inst in range(20):
        r = make_rewards(gen, inst)
        p = rng.dirichlet([1, 1], size=len(r))  # arbitrary fixed policies
        for c in [-100, 1000]:
            worst = max(worst,
                        abs(regret_curve(r + c, p) - regret_curve(r, p)).max(),
                        abs(ftrl(r + c) - ftrl(r)).max(),
                        abs(ftpl(r + c) - ftpl(r)).max())
print(f"largest change from a shift: {worst:.1e}")
assert worst < 1e-8
print("ok: regret, FTRL and FTPL do not change under a constant shift")
