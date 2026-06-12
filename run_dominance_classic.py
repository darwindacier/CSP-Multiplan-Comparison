"""
Paper 3 -- Q2 task T3: economic dominance over the CLASSICAL MIL-STD-1235 plans
(csp_classic_plans.py). Ties (all three plans within tie_tol -> 100% inspection
collapse) are reported as a separate category, never as a plan "win".
Outputs: dominance_classic.csv  +  console summary (penetration, CSP-3 region, savings).
"""
import os
import numpy as np
import pandas as pd
from csp_classic_plans import compare_plans, optimize_plan, ClassicCSPModel

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
Q, CI, CW = 1000, 1.0, 20.0
P = [0.01, 0.02, 0.05, 0.10]
CE = [20, 50, 100]
CR = [100, 500, 1000]


def run():
    rows = []
    for p in P:
        for ce in CE:
            for cr in CR:
                r = compare_plans(p_prime=p, lot_size=Q, c_ins=CI, c_esc=ce,
                                  c_rej=cr, c_rew=CW)
                rows.append(dict(p_prime=p, c_esc=ce, c_rej=cr,
                                 etc1=round(r["CSP-1"]["etc"], 1),
                                 etc2=round(r["CSP-2"]["etc"], 1),
                                 etc3=round(r["CSP-3"]["etc"], 1),
                                 winner=r["winner"]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(SCRIPT_DIR, "dominance_classic.csv"), index=False)
    n = len(df)
    vc = df["winner"].value_counts().to_dict()
    print("=== CLASSICAL dominance (36 scenarios) ===")
    for nm in ("CSP-1", "CSP-2", "CSP-3", "TIE"):
        c = vc.get(nm, 0)
        print(f"  {nm}: {c}/{n} ({100*c/n:.1f}%)")
    nt = df[df["winner"] != "TIE"]
    sav = 100 * (nt["etc1"] - nt[["etc2", "etc3"]].min(axis=1)) / nt["etc1"]
    if len(sav):
        print(f"  winner savings vs CSP-1 (non-tie): min {sav.min():.1f}% "
              f"max {sav.max():.1f}% mean {sav.mean():.1f}%")
    print(f"  CSP-3 ever strictly best? {'YES' if vc.get('CSP-3',0)>0 else 'NO'}")

    # high-c_rej probe: does classical CSP-3 ever beat CSP-2?
    print("\n=== high-c_rej probe (classical), p'=0.02, c_esc=20 ===")
    for cr in [1000, 5000, 20000, 100000]:
        r = compare_plans(p_prime=0.02, lot_size=Q, c_ins=CI, c_esc=20, c_rej=cr, c_rew=CW)
        print(f"  c_rej={cr:>7}: CSP-1={r['CSP-1']['etc']:.1f} "
              f"CSP-2={r['CSP-2']['etc']:.1f} CSP-3={r['CSP-3']['etc']:.1f} -> {r['winner']}")
    return df


if __name__ == "__main__":
    run()
