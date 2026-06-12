"""
First-order sensitivity of the dominance ranking to inspection errors.

Model: every inspected unit is misclassified independently -- a good unit is
flagged defective with probability alpha (Type I) and a defective unit passes
with probability beta (Type II). All plan dynamics (clearance counts, alerts,
bursts, reversions) are driven by the CLASSIFIED outcome, so during any
inspection phase the apparent-defect process is i.i.d. Bernoulli with

    p_app = p'(1-beta) + (1-p')alpha.

Hence the validated closed forms apply with p' -> p_app for the dynamics
(AFI, N_trans), while the cost accounting separates true and apparent events:

    ETC = c_ins*AFI*Q                                  (inspection)
        + c_esc*p'*[(1-AFI) + beta*AFI]*Q              (true escapes: missed or unsampled)
        + c_rej*N_trans(p_app)                         (reversions)
        + c_rew*p_app*AFI*Q                            (units flagged: true finds + false alarms)

Validation BY SIMULATION OF THIS RULE: a unit-by-unit walker with an explicit
classification stream must reproduce (a) the error-free closed forms when
alpha=beta=0 and (b) the formula above at nonzero (alpha, beta), within the
established tolerances, before the factorial is trusted.

Sweep: the 36-cell base factorial x alpha in {0, 0.005, 0.01, 0.02, 0.05}
x beta in {0, 0.05, 0.10, 0.20} (industrial misclassification rates are
typically 1-5%), plus a stress block alpha in {0.10, 0.20} to answer
"what Type-I rate would deep verification need?". Winners use the subset-tie
rule (delta = 1 cost unit). Output: inspection_error_dominance.csv.
"""
import itertools
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from csp_classic_plans import ClassicCSPModel

Q, C_INS, C_REW = 1000.0, 1.0, 20.0
TIE_TOL = 1.0
PLANS = ("CSP-1", "CSP-2", "CSP-3")
P_BASE = [0.01, 0.02, 0.05, 0.10]
CE_BASE = [20.0, 50.0, 100.0]
CR_BASE = [100.0, 500.0, 1000.0]
ALPHAS = [0.0, 0.005, 0.01, 0.02, 0.05]
BETAS = [0.0, 0.05, 0.10, 0.20]
ALPHAS_STRESS = [0.10, 0.20]
BETAS_STRESS = [0.0, 0.10]


def etc_err(i, f, p, plan, alpha, beta, c_esc, c_rej):
    p_app = p * (1.0 - beta) + (1.0 - p) * alpha
    m = ClassicCSPModel(i, f, p_app, plan, Q)
    afi = m.afi
    esc = p * ((1.0 - afi) + beta * afi) * Q
    rew = p_app * afi * Q
    return (C_INS * afi * Q + c_esc * esc
            + c_rej * m.transition_rate + C_REW * rew)


def optimize_err(p, plan, alpha, beta, c_esc, c_rej, i_max=500):
    coarse = sorted(set(np.unique(np.round(
        np.logspace(0, np.log10(i_max), 50)).astype(int))))

    def best_over(i_values, incumbent):
        best_cost, best = incumbent
        for i in i_values:
            res = minimize_scalar(
                lambda f: etc_err(i, f, p, plan, alpha, beta, c_esc, c_rej),
                bounds=(0.01, 1.0), method="bounded")
            if res.success and res.fun < best_cost:
                best_cost, best = res.fun, (i, float(res.x))
        return best_cost, best

    bc, b = best_over(coarse, (float("inf"), (1, 0.01)))
    bc, b = best_over(range(max(1, b[0] - 3), min(i_max, b[0] + 3) + 1), (bc, b))
    return b, bc


# ----------------------------------------------------------------------------
# Walker: unit-by-unit simulation of the exact rule with misclassification.
# Plans parametrized as (burst, window): CSP-1=(0,0), CSP-2=(0,i), CSP-3=(4,0).
# ----------------------------------------------------------------------------
PLAN_BW = {"CSP-1": (0, False), "CSP-2": (0, True), "CSP-3": (4, False)}


def walk_err(def_l, smp_l, cls_l, n, i, f, plan, alpha, beta):
    burst, use_window = PLAN_BW[plan]
    W = i if use_window else 0
    mode = 0                      # 0 screen, 1 sample, 2 verify
    screen_count = 0
    alert = False
    sample_clear = 0
    verify_count = 0
    n_ins = n_esc = n_rew = n_trans = 0

    def classify(t):
        if def_l[t]:
            return cls_l[t] < 1.0 - beta
        return cls_l[t] < alpha

    for t in range(n):
        if mode == 0:
            n_ins += 1
            if classify(t):
                n_rew += 1
                screen_count = 0
            else:
                if def_l[t]:
                    n_esc += 1
                screen_count += 1
                if screen_count >= i:
                    mode = 1; alert = False; sample_clear = 0
        elif mode == 1:
            if smp_l[t] < f:
                n_ins += 1
                if classify(t):
                    n_rew += 1
                    if alert:
                        mode = 0; screen_count = 0; n_trans += 1; alert = False
                    elif burst > 0:
                        mode = 2; verify_count = 0
                    elif W > 0:
                        alert = True; sample_clear = 0
                    else:
                        mode = 0; screen_count = 0; n_trans += 1
                else:
                    if def_l[t]:
                        n_esc += 1
                    if alert:
                        sample_clear += 1
                        if sample_clear >= W:
                            alert = False
            else:
                if def_l[t]:
                    n_esc += 1
        else:
            n_ins += 1
            if classify(t):
                n_rew += 1
                mode = 0; screen_count = 0; n_trans += 1
            else:
                if def_l[t]:
                    n_esc += 1
                verify_count += 1
                if verify_count >= burst:
                    mode = 1
    sc = Q / n
    return n_ins * sc, n_esc * sc, n_rew * sc, n_trans * sc


def validate():
    print("Validation of the misclassification walker (2M units each):")
    rng = np.random.default_rng(47)
    n = 2_000_000
    d = (rng.random(n) < 0.05).tolist()
    s = rng.random(n).tolist()
    c = rng.random(n).tolist()
    ok = True
    for alpha, beta in ((0.0, 0.0), (0.02, 0.10)):
        p_app = 0.05 * (1 - beta) + 0.95 * alpha
        for plan in PLANS:
            m = ClassicCSPModel(10, 0.10, p_app, plan, Q)
            afi_cf, ntr_cf = m.afi, m.transition_rate
            esc_cf = 0.05 * ((1 - afi_cf) + beta * afi_cf) * Q
            rew_cf = p_app * afi_cf * Q
            n_ins, n_esc, n_rew, n_tr = walk_err(d, s, c, n, 10, 0.10,
                                                 plan, alpha, beta)
            afi_s = n_ins / Q
            good = (abs(afi_cf - afi_s) < 0.01
                    and abs(esc_cf - n_esc) / max(esc_cf, 1.0) < 0.03
                    and abs(rew_cf - n_rew) / max(rew_cf, 1.0) < 0.03
                    and (abs(ntr_cf - n_tr) / max(ntr_cf, 1e-9) < 0.06
                         or abs(ntr_cf - n_tr) < 0.1))
            ok &= good
            print(f"  a={alpha} b={beta} {plan}: AFI {afi_cf:.4f}/{afi_s:.4f}  "
                  f"esc {esc_cf:.2f}/{n_esc:.2f}  rew {rew_cf:.2f}/{n_rew:.2f}  "
                  f"Ntr {ntr_cf:.3f}/{n_tr:.3f}  {'OK' if good else 'CHECK'}")
    if not ok:
        raise SystemExit("walker validation FAILED")
    print("  -> closed form with p_app reproduces the simulated rule.\n")


def sweep():
    combos = ([(a, b) for a, b in itertools.product(ALPHAS, BETAS)]
              + [(a, b) for a, b in itertools.product(ALPHAS_STRESS,
                                                      BETAS_STRESS)])
    rows = []
    t0 = time.time()
    for na, (alpha, beta) in enumerate(combos, 1):
        for p, ce, cr in itertools.product(P_BASE, CE_BASE, CR_BASE):
            etcs = {}
            opts = {}
            for plan in PLANS:
                (i_o, f_o), cost = optimize_err(p, plan, alpha, beta, ce, cr)
                etcs[plan] = cost
                opts[plan] = (i_o, f_o)
            lo = min(etcs.values())
            ws = [pl for pl in PLANS if etcs[pl] - lo <= TIE_TOL]
            winner = ws[0] if len(ws) == 1 else "TIE(" + "/".join(ws) + ")"
            rows.append({"alpha": alpha, "beta": beta, "p_prime": p,
                         "c_esc": ce, "c_rej": cr,
                         **{f"etc_{pl}": round(etcs[pl], 4) for pl in PLANS},
                         **{f"i_{pl}": opts[pl][0] for pl in PLANS},
                         **{f"f_{pl}": round(opts[pl][1], 4) for pl in PLANS},
                         "winner": winner,
                         "csp3_gap": round(etcs["CSP-3"]
                                           - min(etcs["CSP-1"], etcs["CSP-2"]), 4)})
        print(f"  [{na:2d}/{len(combos)}] alpha={alpha} beta={beta} done "
              f"({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("inspection_error_dominance.csv", index=False)

    print("\nSummary per (alpha, beta): winner counts over the 36 base cells")
    for (alpha, beta), grp in df.groupby(["alpha", "beta"]):
        vc = grp["winner"].value_counts()
        c2 = vc.get("CSP-2", 0)
        c3 = vc.get("CSP-3", 0)
        c1 = vc.get("CSP-1", 0)
        ties = 36 - c1 - c2 - c3
        best3 = grp["csp3_gap"].min()
        print(f"  a={alpha:<5} b={beta:<4}: CSP-2 {c2:2d}  CSP-3 {c3}  CSP-1 {c1}"
              f"  ties {ties:2d} | CSP-3 best gap {best3:+8.3f}")
    n3 = (df["winner"] == "CSP-3").sum()
    print(f"\n  CSP-3 strict wins TOTAL: {n3}/{len(df)} cells")
    print(f"  CSP-3 nominal advantage (gap<0) in {(df['csp3_gap'] < 0).sum()} cells; "
          f"max {-df['csp3_gap'].min():.4f}")


if __name__ == "__main__":
    validate()
    sweep()
