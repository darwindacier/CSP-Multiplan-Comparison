"""
Paper 3 -- Q2 task T3: EXPANDED honest factorial over the CLASSICAL plans.
Replaces analyze_dominance.py (which worked on the k-stage family and assigned the
fine-grid winner by argmin without a tie category).

- Grid: 7 x 6 x 5 = 210 cells with intermediate levels, strictly containing the
  4 x 3 x 3 = 36-cell base factorial of run_dominance_classic.py (consistency check
  against dominance_classic.csv on the shared cells is run at the end).
- Winner assignment handles ties explicitly BY SUBSET: a plan is the strict winner
  only if every other plan is more than TIE_TOL above it; otherwise the cell is
  labelled TIE(<plans within TIE_TOL of the minimum>). Never argmin.
- Robustness: +-10% perturbations of (c_esc, c_rej) (the 3x3 grid minus the centre =
  8 per cell) with two metrics: NOMINAL flips (the winner label changes) and REAL
  flips (no plan of the base optimal set remains in the perturbed optimal set --
  ties moving to a member of the same set are not real flips).

Outputs: dominance_v2.csv, robustness_v2.csv + console summary.
"""
import itertools

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from csp_classic_plans import ClassicCSPModel

PLANS = ("CSP-1", "CSP-2", "CSP-3")
Q, C_INS, C_REW = 1000, 1.0, 20.0
TIE_TOL = 1.0

P_PRIMES = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10]
C_ESCS = [10.0, 20.0, 35.0, 50.0, 75.0, 100.0]
C_REJS = [100.0, 250.0, 500.0, 1000.0, 2000.0]


def optimize(p_prime, plan, c_esc, c_rej, i_max=500, f_bounds=(0.01, 1.0)):
    """Coarse log-spaced grid on i refined +-3 (same scheme as the two-part study)."""
    coarse = sorted(set(np.unique(np.round(
        np.logspace(0, np.log10(i_max), 50)).astype(int))))

    def best_over(i_values, incumbent):
        best_cost, best = incumbent
        for i in i_values:
            res = minimize_scalar(
                lambda f: ClassicCSPModel(i, f, p_prime, plan, Q)
                .expected_total_cost(C_INS, c_esc, c_rej, C_REW),
                bounds=f_bounds, method="bounded")
            if res.success and res.fun < best_cost:
                best_cost, best = res.fun, (i, float(res.x))
        return best_cost, best

    best_cost, best = best_over(coarse, (float("inf"), (1, f_bounds[0])))
    refine = range(max(1, best[0] - 3), min(i_max, best[0] + 3) + 1)
    best_cost, best = best_over(refine, (best_cost, best))
    return best, best_cost


def winner_set(etcs):
    lo = min(etcs.values())
    return [pl for pl in PLANS if etcs[pl] - lo < TIE_TOL]


def label(ws):
    return ws[0] if len(ws) == 1 else "TIE(" + "/".join(ws) + ")"


def solve_cell(p, ce, cr):
    out = {}
    for plan in PLANS:
        (i_o, f_o), cost = optimize(p, plan, ce, cr)
        out[plan] = (i_o, f_o, cost)
    etcs = {pl: out[pl][2] for pl in PLANS}
    return out, etcs, winner_set(etcs)


def main():
    cells = list(itertools.product(P_PRIMES, C_ESCS, C_REJS))
    rows, rob_rows = [], []
    for n, (p, ce, cr) in enumerate(cells, 1):
        out, etcs, ws = solve_cell(p, ce, cr)
        rows.append({
            "p_prime": p, "c_esc": ce, "c_rej": cr,
            **{f"etc_{pl}": round(etcs[pl], 2) for pl in PLANS},
            **{f"i_{pl}": out[pl][0] for pl in PLANS},
            **{f"f_{pl}": round(out[pl][1], 4) for pl in PLANS},
            "winner": label(ws),
        })
        nominal = real = 0
        for dce, dcr in itertools.product((-0.1, 0.0, 0.1), repeat=2):
            if dce == 0.0 and dcr == 0.0:
                continue
            _, _, ws2 = solve_cell(p, ce * (1 + dce), cr * (1 + dcr))
            if label(ws2) != label(ws):
                nominal += 1
            if not set(ws) & set(ws2):
                real += 1
        rob_rows.append({"p_prime": p, "c_esc": ce, "c_rej": cr,
                         "base_winner": label(ws),
                         "nominal_flips": nominal, "real_flips": real,
                         "checks": 8})
        if n % 21 == 0:
            print(f"  {n}/{len(cells)} cells done", flush=True)

    df = pd.DataFrame(rows)
    dr = pd.DataFrame(rob_rows)
    df.to_csv("dominance_v2.csv", index=False)
    dr.to_csv("robustness_v2.csv", index=False)

    print("=" * 74)
    print(f"EXPANDED CLASSICAL FACTORIAL -- {len(df)} cells "
          f"({len(P_PRIMES)}x{len(C_ESCS)}x{len(C_REJS)})")
    print("=" * 74)
    print(df["winner"].value_counts().to_string())
    n = len(df)
    for pl in PLANS:
        c = (df["winner"] == pl).sum()
        print(f"{pl} strict: {c}/{n} ({100*c/n:.1f}%)")
    t = df["winner"].str.startswith("TIE").sum()
    print(f"ties: {t}/{n} ({100*t/n:.1f}%)")
    print("\nPenetration by c_rej:")
    for cr, grp in df.groupby("c_rej"):
        c2 = (grp["winner"] == "CSP-2").sum()
        tt = grp["winner"].str.startswith("TIE").sum()
        print(f"  c_rej={cr:.0f}: CSP-2 {c2}/{len(grp)}, ties {tt}/{len(grp)}")
    strict2 = df[df["winner"] == "CSP-2"]
    sav = 100 * (strict2["etc_CSP-1"] - strict2["etc_CSP-2"]) / strict2["etc_CSP-1"]
    print(f"\nCSP-2 savings vs CSP-1 (strict cells): "
          f"min {sav.min():.1f}% max {sav.max():.1f}% mean {sav.mean():.1f}%")
    print(f"\nRobustness (+-10%, 8 perturbations/cell over {len(dr)} cells):")
    print(f"  nominal stability: {100*(1 - dr.nominal_flips.sum()/(8*len(dr))):.1f}%")
    print(f"  real stability:    {100*(1 - dr.real_flips.sum()/(8*len(dr))):.1f}%")

    # consistency with the 36-cell base factorial
    try:
        base = pd.read_csv("dominance_classic.csv")
        merged = base.merge(df, on=["p_prime", "c_esc", "c_rej"],
                            suffixes=("_base", "_v2"))
        agree = sum((r.winner_base == r.winner_v2)
                    or (r.winner_base == "TIE"
                        and r.winner_v2 == "TIE(CSP-1/CSP-2/CSP-3)")
                    for r in merged.itertuples())
        print(f"\nConsistency with base factorial: {agree}/{len(merged)} "
              f"shared cells agree")
        if agree < len(merged):
            bad = merged[[(not ((r.winner_base == r.winner_v2)
                          or (r.winner_base == "TIE"
                              and r.winner_v2 == "TIE(CSP-1/CSP-2/CSP-3)")))
                          for r in merged.itertuples()]]
            print(bad[["p_prime", "c_esc", "c_rej",
                       "winner_base", "winner_v2"]].to_string(index=False))
    except FileNotFoundError:
        print("dominance_classic.csv not found; consistency check skipped")


if __name__ == "__main__":
    main()
