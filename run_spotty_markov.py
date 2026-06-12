"""
Paper 3 -- Q2 task T2 (final): serially correlated ("spotty") quality via a two-state
Markov-modulated defect process, over the CLASSICAL MIL-STD-1235 plans.

Model. Unit t is produced in state S_t in {G, B}; defect probability p_G in the good
state, p_B >> p_G in the bad state. Per-unit transitions P(G->B) = lam, P(B->G) = mu,
so bad spells start every ~1/lam good units and last 1/mu units on average. The chain
is EXOGENOUS: inspection does not alter the process; reversion to 100% screening is
purely an inspection-intensity response. This is exactly the "spotty production"
setting CSP-2/CSP-3 were designed for (Dodge & Torrey, 1951). p_B = p_G recovers the
i.i.d. base model.

Method. No closed form is attempted (the regenerative cycle is no longer i.i.d.).
Each plan is evaluated by the unit-by-unit walker of csp_classic_plans.simulate_classic
(same rule logic line-for-line), fed with pre-generated defect/sampling arrays so that
all plans and all (i, f) candidates within a cell share COMMON RANDOM NUMBERS (paired
comparisons). Validation by reduction: with p_B = p_G the walker must reproduce the
validated closed forms of ClassicCSPModel (<1% AFI/AOQ; small-count tolerance for
N_trans), which is checked before the factorial runs.

Per cell: coarse (i, f) grid on 0.4M units -> refine around the incumbent on 1M units
-> final evaluation of each plan's optimum on 3 independent replicates of 2M units
(CRN shared across plans within a replicate). Winner = strict if its paired mean gap
to the runner-up exceeds max(1 cost unit, 2 SE); otherwise an explicit tie.

Output: spotty_dominance.csv + console summary.
"""
import itertools
import time

import numpy as np
import pandas as pd

from csp_classic_plans import ClassicCSPModel, CSP3_BURST

PLANS = ("CSP-1", "CSP-2", "CSP-3")
Q = 1000.0
C_INS, C_REW = 1.0, 20.0
TIE_TOL = 1.0

P_G = 0.005
LAM = 1.0 / 2000.0
P_BS = [0.05, 0.10, 0.20]
LEN_BS = [50, 200]            # mean bad-spell length 1/mu
C_ESCS = [50.0, 100.0]
C_REJS = [500.0, 2000.0]

I_COARSE = [5, 10, 20, 40, 80, 160]
F_COARSE = [0.02, 0.05, 0.10, 0.20, 0.33, 0.50, 1.00]

N_COARSE, N_REFINE, N_FINAL, REPS = 400_000, 1_000_000, 2_000_000, 3


def gen_arrays(rng, n, p_b, len_b):
    """Markov-modulated defect indicators + sampling uniforms (one draw per unit)."""
    k = int(n * (LAM + 1.0 / len_b)) + 20          # generous sojourn count
    g = rng.geometric(LAM, size=k)
    b = rng.geometric(1.0 / len_b, size=k)
    lens = np.empty(2 * k, dtype=np.int64)
    lens[0::2], lens[1::2] = g, b
    states = np.zeros(2 * k, dtype=np.int8)
    states[1::2] = 1
    state = np.repeat(states, lens)[:n]
    p_arr = np.where(state == 0, P_G, p_b)
    d = (rng.random(n) < p_arr)
    s = rng.random(n)
    return d.tolist(), s.tolist(), float(state.mean())


def walk(def_l, smp_l, n, i, f, plan):
    """Unit-by-unit walk of the exact classical rule (mirrors simulate_classic)."""
    mode = 0                      # 0 screen, 1 sample, 2 verify
    screen_count = 0
    alert = False
    sample_clear = 0
    verify_count = 0
    n_ins = n_esc = n_found = n_trans = 0
    is1 = plan == "CSP-1"
    is2 = plan == "CSP-2"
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
                    if is1:
                        mode = 0; screen_count = 0; n_trans += 1
                    elif is2:
                        if alert:
                            mode = 0; screen_count = 0; n_trans += 1
                            alert = False
                        else:
                            alert = True; sample_clear = 0
                    else:
                        mode = 2; verify_count = 0
                else:
                    if is2 and alert:
                        sample_clear += 1
                        if sample_clear >= i:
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
                if verify_count >= CSP3_BURST:
                    mode = 1; alert = False; sample_clear = 0
    sc = Q / n
    return n_ins * sc, n_esc * sc, n_found * sc, n_trans * sc


def etc_of(metrics, c_esc, c_rej):
    n_ins, n_esc, n_found, n_trans = metrics
    return C_INS * n_ins + c_esc * n_esc + c_rej * n_trans + C_REW * n_found


def optimize_cell(def_l, smp_l, plan, c_esc, c_rej):
    best = (float("inf"), None, None)
    for i, f in itertools.product(I_COARSE, F_COARSE):
        v = etc_of(walk(def_l, smp_l, N_COARSE, i, f, plan), c_esc, c_rej)
        if v < best[0]:
            best = (v, i, f)
    i0, f0 = best[1], best[2]
    i_ref = sorted({max(1, int(round(i0 * m))) for m in (0.5, 0.7, 1.0, 1.4, 2.0)})
    f_ref = sorted({min(1.0, max(0.01, f0 * m)) for m in (0.6, 0.8, 1.0, 1.25, 1.6)})
    best = (float("inf"), i0, f0)
    for i, f in itertools.product(i_ref, f_ref):
        v = etc_of(walk(def_l, smp_l, N_REFINE, i, f, plan), c_esc, c_rej)
        if v < best[0]:
            best = (v, i, f)
    return best[1], best[2]


def validate_degenerate():
    """p_B = p_G: the walker must reproduce the validated i.i.d. closed forms."""
    print("Validation by reduction (p_B = p_G = 0.02, i=10, f=0.10, 2M units):")
    rng = np.random.default_rng(20260611)
    n = 2_000_000
    d = (rng.random(n) < 0.02).tolist()
    s = rng.random(n).tolist()
    ok = True
    for plan in PLANS:
        m = ClassicCSPModel(10, 0.10, 0.02, plan, Q)
        n_ins, n_esc, n_found, n_trans = walk(d, s, n, 10, 0.10, plan)
        afi_s, aoq_s = n_ins / Q, n_esc / Q
        good = (abs(m.afi - afi_s) < 0.01 and abs(m.aoq - aoq_s) < 0.005
                and (abs(m.transition_rate - n_trans)
                     / max(m.transition_rate, 1e-9) < 0.06
                     or abs(m.transition_rate - n_trans) < 0.1))
        ok &= good
        print(f"  {plan}: AFI {m.afi:.4f}/{afi_s:.4f}  AOQ {m.aoq:.4f}/{aoq_s:.4f}  "
              f"Ntr {m.transition_rate:.3f}/{n_trans:.3f}  "
              f"{'OK' if good else 'CHECK'}")
    if not ok:
        raise SystemExit("degenerate-chain validation FAILED -- aborting factorial")
    print("  -> walker reproduces the validated closed forms; proceeding.\n")


def main():
    validate_degenerate()
    cells = list(itertools.product(P_BS, LEN_BS, C_ESCS, C_REJS))
    rows = []
    t0 = time.time()
    for ncell, (p_b, len_b, c_esc, c_rej) in enumerate(cells, 1):
        rng = np.random.default_rng(7_000 + ncell)
        d_l, s_l, pi_b = gen_arrays(rng, N_REFINE, p_b, len_b)
        opt = {}
        for plan in PLANS:
            opt[plan] = optimize_cell(d_l, s_l, plan, c_esc, c_rej)
        # final paired evaluation on fresh replicates (CRN across plans within rep)
        etcs = {pl: [] for pl in PLANS}
        for r in range(REPS):
            rng_r = np.random.default_rng(90_000 + 100 * ncell + r)
            d_r, s_r, _ = gen_arrays(rng_r, N_FINAL, p_b, len_b)
            for pl in PLANS:
                i_o, f_o = opt[pl]
                etcs[pl].append(
                    etc_of(walk(d_r, s_r, N_FINAL, i_o, f_o, pl), c_esc, c_rej))
        mean = {pl: float(np.mean(etcs[pl])) for pl in PLANS}
        w = min(mean, key=mean.get)
        others = [pl for pl in PLANS if pl != w]
        runner = min(others, key=lambda pl: mean[pl])
        diffs = np.array(etcs[runner]) - np.array(etcs[w])
        gap = float(diffs.mean())
        se = float(diffs.std(ddof=1) / np.sqrt(REPS))
        thresh = max(TIE_TOL, 2.0 * se)
        if gap > thresh:
            winner = w
        else:
            tied = [w] + [pl for pl in others
                          if mean[pl] - mean[w] <= max(TIE_TOL, 2.0 * se)]
            winner = "TIE(" + "/".join(sorted(tied)) + ")"
        rows.append({
            "p_B": p_b, "len_B": len_b, "c_esc": c_esc, "c_rej": c_rej,
            "pi_B_emp": round(pi_b, 4),
            **{f"etc_{pl}": round(mean[pl], 2) for pl in PLANS},
            **{f"i_{pl}": opt[pl][0] for pl in PLANS},
            **{f"f_{pl}": round(opt[pl][1], 3) for pl in PLANS},
            "winner": winner, "gap_to_runner": round(gap, 2),
            "gap_se": round(se, 3),
        })
        print(f"[{ncell:2d}/{len(cells)}] p_B={p_b} len_B={len_b} c_esc={c_esc:.0f} "
              f"c_rej={c_rej:.0f} -> {winner}  "
              f"(ETC1={mean['CSP-1']:.0f} ETC2={mean['CSP-2']:.0f} "
              f"ETC3={mean['CSP-3']:.0f}, gap={gap:.1f}+-{se:.2f}, "
              f"{time.time()-t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv("spotty_dominance.csv", index=False)
    print("\n" + "=" * 74)
    print("SPOTTY (MARKOV-MODULATED) QUALITY -- winner counts over "
          f"{len(df)} cells")
    print("=" * 74)
    print(df["winner"].value_counts().to_string())
    for pl in PLANS:
        strict = (df["winner"] == pl).sum()
        print(f"{pl}: strict wins {strict}/{len(df)}")


if __name__ == "__main__":
    main()
