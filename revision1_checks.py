"""
Revision-1 reviewer checks (deterministic; no new simulation).

A. Tie-threshold sensitivity: re-derive winners on the 36-cell classical base grid
   and the 210-cell expanded grid at full precision (same optimizer as the published
   run, imported from run_dominance_v2), and on the 360-cell two-part factorial
   (from its CSV, full precision), under three tie rules:
       delta = 1 cost unit  (published subset-tie rule),
       delta = 0+           (pure argmin: strict winner by any positive margin),
       delta = 0.1% of the cell minimum (relative rule suggested by reviewers).
B. ANOVA reframed as variance decomposition (eta^2) of the k-stage factorial ETCs:
   the ETCs are deterministic outputs of closed-form optimization, so classical
   significance tests are not meaningful; report effect-size shares instead.
C. Goodness of fit of the logistic surface metamodel exactly as fitted in
   upgrade_q2_analysis.py (raw features, default regularization): accuracy,
   McFadden pseudo-R^2, AUC, leave-one-out accuracy.
D. Floor-residual decomposition for the collapse cells of Table 2 (ETC just above
   c_ins*Q + c_rew*p'*Q): the excess is the residual transition cost at i*=i_max.
"""
import itertools

import numpy as np
import pandas as pd

from csp_classic_plans import ClassicCSPModel
from run_dominance_v2 import optimize, Q, C_INS, C_REW, PLANS

P_BASE = [0.01, 0.02, 0.05, 0.10]
CE_BASE = [20.0, 50.0, 100.0]
CR_BASE = [100.0, 500.0, 1000.0]
P_V2 = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10]
CE_V2 = [10.0, 20.0, 35.0, 50.0, 75.0, 100.0]
CR_V2 = [100.0, 250.0, 500.0, 1000.0, 2000.0]


def winner_under(etcs, delta):
    lo = min(etcs.values())
    ws = [pl for pl in PLANS if etcs[pl] - lo <= delta]
    return ws


def classify(etcs):
    out = {}
    for name, delta in (("d1", 1.0), ("d0", 0.0),
                        ("drel", 0.001 * min(etcs.values()))):
        ws = winner_under(etcs, delta)
        out[name] = ws[0] if len(ws) == 1 else "TIE(" + "/".join(ws) + ")"
    return out


def solve_grid(ps, ces, crs, tag):
    rows = []
    for p, ce, cr in itertools.product(ps, ces, crs):
        etcs = {}
        for plan in PLANS:
            (_, _), cost = optimize(p, plan, ce, cr)
            etcs[plan] = cost
        rows.append({"p_prime": p, "c_esc": ce, "c_rej": cr,
                     **{f"etc_{pl}": etcs[pl] for pl in PLANS},
                     **classify(etcs)})
    df = pd.DataFrame(rows)
    df.to_csv(f"delta_sensitivity_{tag}.csv", index=False)
    return df


def summarize(df, tag, n):
    print(f"\n[{tag}] winners under the three tie rules ({n} cells):")
    for col, name in (("d1", "delta=1 (published)"), ("d0", "delta=0+ (argmin)"),
                      ("drel", "delta=0.1% relative")):
        vc = df[col].value_counts()
        strict3 = vc.get("CSP-3", 0)
        strict1 = vc.get("CSP-1", 0)
        print(f"  {name:24s}: CSP-2 strict {vc.get('CSP-2',0):3d} | "
              f"CSP-3 strict {strict3} | CSP-1 strict {strict1} | "
              f"ties {n - vc.get('CSP-2',0) - strict3 - strict1}")
    moved = df[df["d1"] != df["d0"]]
    if len(moved):
        margins = []
        for _, r in moved.iterrows():
            e = sorted([r[f"etc_{pl}"] for pl in PLANS])
            margins.append(e[1] - e[0])
        print(f"  cells whose label changes between delta=1 and delta=0: "
              f"{len(moved)}; winning margins {min(margins):.4f}"
              f"-{max(margins):.4f} cost units")


def part_a():
    print("A. TIE-THRESHOLD SENSITIVITY " + "=" * 40)
    base = solve_grid(P_BASE, CE_BASE, CR_BASE, "base36")
    summarize(base, "base 36, classical", 36)
    v2 = solve_grid(P_V2, CE_V2, CR_V2, "v2_210")
    summarize(v2, "expanded 210", 210)

    tp = pd.read_csv("twopart_dominance.csv")
    print(f"\n[two-part 360] from twopart_dominance.csv (full precision):")
    neg = tp[tp["csp3_gap"] < 0]
    print(f"  cells where CSP-3 is nominally cheapest (delta=0): {len(neg)}/360; "
          f"largest advantage {-tp['csp3_gap'].min():.4f} cost units "
          f"({100 * -tp['csp3_gap'].min() / tp.loc[tp['csp3_gap'].idxmin(), 'etc_CSP-3']:.4f}% of ETC)")
    rel = tp[tp["csp3_gap"] < -0.001 * tp[["etc_CSP-1", "etc_CSP-2", "etc_CSP-3"]].min(axis=1)]
    print(f"  cells where CSP-3 wins under the relative 0.1% rule: {len(rel)}/360")


def part_b():
    print("\nB. VARIANCE DECOMPOSITION (eta^2), k-stage factorial " + "=" * 16)
    d = pd.read_csv("dominance.csv")
    long = []
    for _, r in d.iterrows():
        for pl in PLANS:
            long.append({"plan": pl, "c_rej": r["c_rej"], "p": r["p_prime"],
                         "ce": r["c_esc"], "etc": r[f"{pl}_etc"]})
    L = pd.DataFrame(long)
    g = L["etc"].mean()
    ss_tot = ((L["etc"] - g) ** 2).sum()
    m_plan = L.groupby("plan")["etc"].mean()
    m_crej = L.groupby("c_rej")["etc"].mean()
    m_cell = L.groupby(["plan", "c_rej"])["etc"].mean()
    n_plan = L.groupby("plan").size()
    n_crej = L.groupby("c_rej").size()
    n_cell = L.groupby(["plan", "c_rej"]).size()
    ss_plan = (n_plan * (m_plan - g) ** 2).sum()
    ss_crej = (n_crej * (m_crej - g) ** 2).sum()
    ss_cell = (n_cell * (m_cell - g) ** 2).sum()
    ss_int = ss_cell - ss_plan - ss_crej
    ss_res = ss_tot - ss_cell
    print(f"  SS shares of total ETC variation (eta^2):")
    for name, ss in (("plan", ss_plan), ("c_rej", ss_crej),
                     ("plan x c_rej interaction", ss_int),
                     ("residual (p', c_esc within cells)", ss_res)):
        print(f"    {name:34s}: {100 * ss / ss_tot:7.3f}%")


def part_c():
    print("\nC. LOGISTIC METAMODEL GOODNESS OF FIT " + "=" * 30)
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    d = pd.read_csv("dominance.csv")
    X = d[["p_prime", "c_esc", "c_rej"]].values
    y = (d["winner"] == "CSP-2").astype(int).values
    clf = LogisticRegression(max_iter=1000).fit(X, y)
    p_hat = clf.predict_proba(X)[:, 1]
    acc = (clf.predict(X) == y).mean()
    eps = 1e-12
    ll = np.sum(y * np.log(p_hat + eps) + (1 - y) * np.log(1 - p_hat + eps))
    p0 = y.mean()
    ll0 = np.sum(y * np.log(p0) + (1 - y) * np.log(1 - p0))
    mcfadden = 1 - ll / ll0
    auc = roc_auc_score(y, p_hat)
    loo = []
    for k in range(len(y)):
        mask = np.arange(len(y)) != k
        c = LogisticRegression(max_iter=1000).fit(X[mask], y[mask])
        loo.append(c.predict(X[k:k + 1])[0] == y[k])
    print(f"  base rate P(CSP-2 wins) = {p0:.3f} ({y.sum()}/{len(y)})")
    print(f"  in-sample accuracy {acc:.3f} | McFadden pseudo-R2 {mcfadden:.3f} | "
          f"AUC {auc:.3f} | LOO-CV accuracy {np.mean(loo):.3f}")


def part_d():
    print("\nD. FLOOR-RESIDUAL DECOMPOSITION (collapse cells) " + "=" * 19)
    d = pd.read_csv("dominance.csv")
    rows = d[(d["p_prime"] == 0.02) & (d["c_esc"] == 100)]
    for _, r in rows.iterrows():
        floor = C_INS * Q + C_REW * r["p_prime"] * Q
        print(f"  p'=0.02 c_esc=100 c_rej={r['c_rej']:.0f}: CSP-2 ETC={r['CSP-2_etc']:.4f}, "
              f"floor={floor:.0f}, residual={r['CSP-2_etc'] - floor:.4f} "
              f"(= c_rej x N_trans at i*={r['CSP-2_i']:.0f}, f*={r['CSP-2_f']:.3f})")


if __name__ == "__main__":
    part_b()
    part_c()
    part_d()
    part_a()          # last: the two grid re-optimizations take ~2 min
