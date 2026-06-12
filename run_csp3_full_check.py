"""
Definitional-fidelity check for CSP-3. The closed forms and factorials of the paper
use the burst-only reading of CSP-3 (burst of 4 after a sample defective; revert if
any is defective; otherwise resume plain sampling). The full Dodge & Torrey (1951)
rule additionally CONTINUES UNDER CSP-2 after a clean burst: the alert window stays
open and a second sample defective within i conforming sample units also reverts.

This script implements a walker parametrized by (burst B, window W):
    (0, 0) = CSP-1      (0, i) = CSP-2      (4, 0) = CSP-3 burst-only
    (4, i) = CSP-3F     (full Dodge-Torrey rule)
which yields validation BY REDUCTION at both ends: (0,i) must reproduce the validated
CSP-2 closed form and (4,0) the validated CSP-3 closed form.

Part A (i.i.d., 36 base cells): optimize CSP-3F by simulation and compare with the
closed-form optima of CSP-1/2/3. Expectation: the extra alert channel only adds
reversion triggers, so CSP-3F is weakly worse than burst-only CSP-3 and the negative
results hold a fortiori.
Part B (spotty, 24 cells): re-run the Markov-modulated factorial with FOUR plans.
Expectation: the alert channel also detects bad spells, so the deep-verification
region persists (or grows) under the full rule.

Outputs: csp3full_iid.csv, csp3full_spotty.csv + console summary.
"""
import itertools
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from csp_classic_plans import ClassicCSPModel
from run_spotty_markov import gen_arrays, P_BS, LEN_BS, C_ESCS, C_REJS

Q, C_INS, C_REW = 1000.0, 1.0, 20.0
TIE_TOL = 1.0
I_COARSE = [5, 10, 20, 40, 80, 160]
F_COARSE = [0.02, 0.05, 0.10, 0.20, 0.33, 0.50, 1.00]
N_COARSE, N_REFINE, N_FINAL, REPS = 400_000, 1_000_000, 2_000_000, 3

PLAN_BW = {"CSP-1": (0, False), "CSP-2": (0, True),
           "CSP-3": (4, False), "CSP-3F": (4, True)}   # (burst, window=i?)


def walk_bw(def_l, smp_l, n, i, f, burst, use_window):
    """Unit-by-unit walk; window length = i when use_window else 0."""
    W = i if use_window else 0
    mode = 0                      # 0 screen, 1 sample, 2 verify
    screen_count = 0
    alert = False
    sample_clear = 0
    verify_count = 0
    n_ins = n_esc = n_found = n_trans = 0
    for t in range(n):
        true_def = def_l[t]
        if mode == 0:
            n_ins += 1
            if true_def:
                n_found += 1
                screen_count = 0
            else:
                screen_count += 1
                if screen_count >= i:
                    mode = 1; alert = False; sample_clear = 0
        elif mode == 1:
            if smp_l[t] < f:
                n_ins += 1
                if true_def:
                    n_found += 1
                    if alert:
                        mode = 0; screen_count = 0; n_trans += 1; alert = False
                    elif burst > 0:
                        mode = 2; verify_count = 0
                    elif W > 0:
                        alert = True; sample_clear = 0
                    else:
                        mode = 0; screen_count = 0; n_trans += 1
                else:
                    if alert:
                        sample_clear += 1
                        if sample_clear >= W:
                            alert = False
            else:
                if true_def:
                    n_esc += 1
        else:
            n_ins += 1
            if true_def:
                n_found += 1
                mode = 0; screen_count = 0; n_trans += 1
            else:
                verify_count += 1
                if verify_count >= burst:
                    mode = 1
                    alert = W > 0
                    sample_clear = 0
    sc = Q / n
    return n_ins * sc, n_esc * sc, n_found * sc, n_trans * sc


def etc_of(m, c_esc, c_rej):
    return C_INS * m[0] + c_esc * m[1] + c_rej * m[3] + C_REW * m[2]


def optimize_sim(def_l, smp_l, plan, c_esc, c_rej):
    b, w = PLAN_BW[plan]
    best = (float("inf"), None, None)
    for i, f in itertools.product(I_COARSE, F_COARSE):
        v = etc_of(walk_bw(def_l, smp_l, N_COARSE, i, f, b, w), c_esc, c_rej)
        if v < best[0]:
            best = (v, i, f)
    i0, f0 = best[1], best[2]
    i_ref = sorted({max(1, int(round(i0 * m))) for m in (0.7, 1.0, 1.4)})
    f_ref = sorted({min(1.0, max(0.01, f0 * m)) for m in (0.8, 1.0, 1.25)})
    best = (float("inf"), i0, f0)
    for i, f in itertools.product(i_ref, f_ref):
        v = etc_of(walk_bw(def_l, smp_l, N_REFINE, i, f, b, w), c_esc, c_rej)
        if v < best[0]:
            best = (v, i, f)
    return best[1], best[2]


def optimize_closed(p, plan, c_esc, c_rej, i_max=500):
    coarse = sorted(set(np.unique(np.round(
        np.logspace(0, np.log10(i_max), 50)).astype(int))))

    def best_over(i_values, incumbent):
        best_cost, best = incumbent
        for i in i_values:
            res = minimize_scalar(
                lambda f: ClassicCSPModel(i, f, p, plan, Q)
                .expected_total_cost(C_INS, c_esc, c_rej, C_REW),
                bounds=(0.01, 1.0), method="bounded")
            if res.success and res.fun < best_cost:
                best_cost, best = res.fun, (i, float(res.x))
        return best_cost, best

    bc, b = best_over(coarse, (float("inf"), (1, 0.01)))
    bc, b = best_over(range(max(1, b[0] - 3), min(i_max, b[0] + 3) + 1), (bc, b))
    return b, bc


def validate():
    print("Validation by reduction (i.i.d. p'=0.05, i=10, f=0.10, 2M units):")
    rng = np.random.default_rng(31)
    n = 2_000_000
    d = (rng.random(n) < 0.05).tolist()
    s = rng.random(n).tolist()
    ok = True
    for plan, ref in (("CSP-2", "CSP-2"), ("CSP-3", "CSP-3")):
        b, w = PLAN_BW[plan]
        m = ClassicCSPModel(10, 0.10, 0.05, ref, Q)
        r = walk_bw(d, s, n, 10, 0.10, b, w)
        afi_s, aoq_s, ntr_s = r[0] / Q, r[1] / Q, r[3]
        good = (abs(m.afi - afi_s) < 0.01 and abs(m.aoq - aoq_s) < 0.005
                and (abs(m.transition_rate - ntr_s)
                     / max(m.transition_rate, 1e-9) < 0.06
                     or abs(m.transition_rate - ntr_s) < 0.1))
        ok &= good
        print(f"  ({b},{'i' if w else '0'}) vs {ref} closed form: "
              f"AFI {m.afi:.4f}/{afi_s:.4f}  Ntr {m.transition_rate:.3f}/{ntr_s:.3f}"
              f"  {'OK' if good else 'CHECK'}")
    if not ok:
        raise SystemExit("reduction validation FAILED")
    print("  -> parametrized walker reproduces both validated closed forms.\n")


def part_a():
    print("PART A -- i.i.d. base factorial (36 cells): CSP-3F vs closed-form optima")
    rows = []
    for p, ce, cr in itertools.product([0.01, 0.02, 0.05, 0.10],
                                       [20.0, 50.0, 100.0],
                                       [100.0, 500.0, 1000.0]):
        closed = {pl: optimize_closed(p, pl, ce, cr)[1]
                  for pl in ("CSP-1", "CSP-2", "CSP-3")}
        rng = np.random.default_rng(int(1e6 * p) + int(ce) * 7 + int(cr))
        d = (rng.random(N_REFINE) < p).tolist()
        s = rng.random(N_REFINE).tolist()
        i_o, f_o = optimize_sim(d, s, "CSP-3F", ce, cr)
        vals = []
        for r in range(REPS):
            rr = np.random.default_rng(555_000 + len(rows) * 10 + r)
            d2 = (rr.random(N_FINAL) < p).tolist()
            s2 = rr.random(N_FINAL).tolist()
            vals.append(etc_of(walk_bw(d2, s2, N_FINAL, i_o, f_o, 4, True), ce, cr))
        etc3f, se = float(np.mean(vals)), float(np.std(vals, ddof=1) / np.sqrt(REPS))
        rows.append({"p_prime": p, "c_esc": ce, "c_rej": cr,
                     **{f"etc_{k}": round(v, 2) for k, v in closed.items()},
                     "etc_CSP-3F": round(etc3f, 2), "se_CSP-3F": round(se, 3),
                     "i_3F": i_o, "f_3F": round(f_o, 3),
                     "gap3F_vs_CSP2": round(etc3f - closed["CSP-2"], 2),
                     "gap3F_vs_CSP3": round(etc3f - closed["CSP-3"], 2)})
    df = pd.DataFrame(rows)
    df.to_csv("csp3full_iid.csv", index=False)
    beats2 = (df["gap3F_vs_CSP2"] < -np.maximum(TIE_TOL, 2 * df["se_CSP-3F"])).sum()
    beats3 = (df["gap3F_vs_CSP3"] < -np.maximum(TIE_TOL, 2 * df["se_CSP-3F"])).sum()
    print(f"  CSP-3F beats CSP-2 beyond tolerance: {beats2}/36 cells")
    print(f"  CSP-3F beats burst-only CSP-3 beyond tolerance: {beats3}/36 cells")
    print(f"  gap3F_vs_CSP2: min {df['gap3F_vs_CSP2'].min():+.2f}  "
          f"median {df['gap3F_vs_CSP2'].median():+.2f}  "
          f"max {df['gap3F_vs_CSP2'].max():+.2f}")
    print(f"  gap3F_vs_CSP3: min {df['gap3F_vs_CSP3'].min():+.2f}  "
          f"median {df['gap3F_vs_CSP3'].median():+.2f}  "
          f"max {df['gap3F_vs_CSP3'].max():+.2f}\n")


def part_b():
    print("PART B -- spotty factorial (24 cells) with FOUR plans")
    plans = ("CSP-1", "CSP-2", "CSP-3", "CSP-3F")
    rows = []
    t0 = time.time()
    cells = list(itertools.product(P_BS, LEN_BS, C_ESCS, C_REJS))
    for ncell, (p_b, len_b, c_esc, c_rej) in enumerate(cells, 1):
        rng = np.random.default_rng(7_000 + ncell)          # same cells as original
        d_l, s_l, _ = gen_arrays(rng, N_REFINE, p_b, len_b)
        opt = {pl: optimize_sim(d_l, s_l, pl, c_esc, c_rej) for pl in plans}
        etcs = {pl: [] for pl in plans}
        for r in range(REPS):
            rr = np.random.default_rng(90_000 + 100 * ncell + r)
            d2, s2, _ = gen_arrays(rr, N_FINAL, p_b, len_b)
            for pl in plans:
                b, w = PLAN_BW[pl]
                i_o, f_o = opt[pl]
                etcs[pl].append(
                    etc_of(walk_bw(d2, s2, N_FINAL, i_o, f_o, b, w), c_esc, c_rej))
        mean = {pl: float(np.mean(etcs[pl])) for pl in plans}
        w0 = min(mean, key=mean.get)
        runner = min((pl for pl in plans if pl != w0), key=lambda pl: mean[pl])
        diffs = np.array(etcs[runner]) - np.array(etcs[w0])
        gap, se = float(diffs.mean()), float(diffs.std(ddof=1) / np.sqrt(REPS))
        thresh = max(TIE_TOL, 2.0 * se)
        if gap > thresh:
            winner = w0
        else:
            tied = sorted([w0] + [pl for pl in plans
                                  if pl != w0 and mean[pl] - mean[w0] <= thresh])
            winner = "TIE(" + "/".join(tied) + ")"
        rows.append({"p_B": p_b, "len_B": len_b, "c_esc": c_esc, "c_rej": c_rej,
                     **{f"etc_{pl}": round(mean[pl], 2) for pl in plans},
                     "winner": winner, "gap": round(gap, 2), "se": round(se, 3)})
        print(f"  [{ncell:2d}/24] p_B={p_b} len_B={len_b} c_esc={c_esc:.0f} "
              f"c_rej={c_rej:.0f} -> {winner} "
              f"(3={mean['CSP-3']:.0f} 3F={mean['CSP-3F']:.0f}, "
              f"{time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("csp3full_spotty.csv", index=False)
    print("\n  winner counts:")
    print(df["winner"].value_counts().to_string())
    deep = df["winner"].str.contains("CSP-3").sum()
    deep_strict = df["winner"].isin(["CSP-3", "CSP-3F"]).sum()
    print(f"  deep verification (CSP-3 or CSP-3F) in winner set: {deep}/24; "
          f"strict: {deep_strict}/24")


if __name__ == "__main__":
    validate()
    part_a()
    part_b()
