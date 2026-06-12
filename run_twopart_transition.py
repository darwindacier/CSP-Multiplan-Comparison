"""
Paper 3 -- Q2 task T2-A: TWO-PART (fixed-plus-variable) transition costs over the
CLASSICAL MIL-STD-1235 plans.

Cost structure. The four-component model of the base paper charges a constant price
c_rej per reversion. A two-part cost in which BOTH parts are charged per reversion
event (c_rej = c_fix + c_var) is an identity: it equals the base model with
c_rej' = c_fix + c_var, already swept up to 1e5 in the paper (CSP-3 never wins and the
gap widens). The substantive two-part structure prices the DURATION of the disruption:

    cost per reversion = c_fix + c_var * u,

where u = (1-q^i)/(p' q^i) is the expected length of the 100%-screening spell the
reversion triggers (setup/stoppage c_fix, plus a per-unit disruption premium c_var on
top of the ordinary inspection cost while the line runs at 100%). c_var = 0 recovers
the base model, so the factorial below nests the published one. u and the transition
rate are exactly the quantities already validated against simulation (<1%), so the
extended ETC needs no new Monte Carlo validation.

Outputs: twopart_dominance.csv (one row per cell: ETC per plan, winner with explicit
tie handling, CSP-3 strict-win flag and gap) + console summary of (i) % winners,
(ii) whether CSP-3 ever strictly wins, (iii) the minimum CSP-3 gap and where.
"""
import itertools

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from csp_classic_plans import ClassicCSPModel

PLANS = ("CSP-1", "CSP-2", "CSP-3")
Q = 1000
C_INS, C_REW = 1.0, 20.0
TIE_TOL = 1.0          # same absolute tolerance as run_dominance_classic.py

# factorial: base axes of the paper + the two new transition-cost axes
P_PRIMES = [0.005, 0.01, 0.02, 0.05]
C_ESCS = [20.0, 50.0, 100.0]
C_FIXS = [0.0, 250.0, 500.0, 1000.0, 2000.0, 5000.0]
C_VARS = [0.0, 0.5, 1.0, 2.0, 5.0]


def etc_twopart(i, f, p_prime, plan, c_esc, c_fix, c_var):
    m = ClassicCSPModel(i, f, p_prime, plan, Q)
    p = m.p_prime
    qi = (1.0 - p) ** m.i
    u = (1.0 - qi) / (p * qi) if (p > 0.0 and qi > 1e-300) else 0.0
    trans_cost = (c_fix + c_var * u) * m.transition_rate
    return (C_INS * m.n_inspected + c_esc * m.n_escaped
            + trans_cost + C_REW * m.n_found)


def optimize_twopart(p_prime, plan, c_esc, c_fix, c_var,
                     i_max=500, f_bounds=(0.01, 1.0)):
    """Hybrid search as in csp_classic_plans.optimize_plan, with a coarse log-spaced
    grid on i refined +-3 around the incumbent (exhaustive i is 8x slower, same optima
    on spot checks)."""
    coarse = sorted(set(np.unique(np.round(
        np.logspace(0, np.log10(i_max), 50)).astype(int))))

    def best_over(i_values, incumbent):
        best_cost, best = incumbent
        for i in i_values:
            res = minimize_scalar(
                lambda f: etc_twopart(i, f, p_prime, plan, c_esc, c_fix, c_var),
                bounds=f_bounds, method="bounded")
            if res.success and res.fun < best_cost:
                best_cost, best = res.fun, (i, float(res.x))
        return best_cost, best

    best_cost, best = best_over(coarse, (float("inf"), (1, f_bounds[0])))
    i0 = best[0]
    refine = [i for i in range(max(1, i0 - 3), min(i_max, i0 + 3) + 1)]
    best_cost, best = best_over(refine, (best_cost, best))
    return best, best_cost


def main():
    rows = []
    cells = list(itertools.product(P_PRIMES, C_ESCS, C_FIXS, C_VARS))
    for n, (p, c_esc, c_fix, c_var) in enumerate(cells, 1):
        res = {}
        for plan in PLANS:
            (i_opt, f_opt), cost = optimize_twopart(p, plan, c_esc, c_fix, c_var)
            res[plan] = (i_opt, f_opt, cost)
        etcs = {pl: res[pl][2] for pl in PLANS}
        lo = min(etcs.values())
        argmin = min(etcs, key=etcs.get)
        within = [pl for pl in PLANS if etcs[pl] - lo < TIE_TOL]
        winner = argmin if len(within) == 1 else "TIE(" + "/".join(within) + ")"
        gap3 = etcs["CSP-3"] - min(etcs["CSP-1"], etcs["CSP-2"])
        rows.append({
            "p_prime": p, "c_esc": c_esc, "c_fix": c_fix, "c_var": c_var,
            **{f"etc_{pl}": etcs[pl] for pl in PLANS},
            **{f"i_{pl}": res[pl][0] for pl in PLANS},
            **{f"f_{pl}": round(res[pl][1], 4) for pl in PLANS},
            "winner": winner,
            "csp3_strict_win": gap3 < -TIE_TOL,
            "csp3_gap": gap3,
        })
        if n % 30 == 0:
            print(f"  {n}/{len(cells)} cells done")

    df = pd.DataFrame(rows)
    df.to_csv("twopart_dominance.csv", index=False)

    print("=" * 74)
    print(f"TWO-PART TRANSITION COSTS  --  {len(df)} cells "
          f"({len(P_PRIMES)}x{len(C_ESCS)}x{len(C_FIXS)}x{len(C_VARS)})")
    print("=" * 74)
    print(df["winner"].value_counts().to_string())
    n3 = int(df["csp3_strict_win"].sum())
    print(f"\nCSP-3 strict wins (beats both others by >{TIE_TOL}): {n3}/{len(df)}")
    worst = df.loc[df["csp3_gap"].idxmin()]
    print(f"Minimum CSP-3 gap: {worst['csp3_gap']:+.2f} at p'={worst['p_prime']}, "
          f"c_esc={worst['c_esc']}, c_fix={worst['c_fix']}, c_var={worst['c_var']}")

    # does the gap close or widen along the new axes?
    base = df[(df["c_fix"] == 0.0) & (df["c_var"] == 0.0)]["csp3_gap"].mean()
    hi_fix = df[df["c_fix"] == max(C_FIXS)]["csp3_gap"].mean()
    hi_var = df[df["c_var"] == max(C_VARS)]["csp3_gap"].mean()
    print(f"\nMean CSP-3 gap: base(c_fix=0,c_var=0)={base:.1f}  "
          f"c_fix={max(C_FIXS):.0f}: {hi_fix:.1f}  c_var={max(C_VARS):.0f}: {hi_var:.1f}")


if __name__ == "__main__":
    main()
