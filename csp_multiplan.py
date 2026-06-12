"""
Economic comparison of continuous sampling plans CSP-1, CSP-2, CSP-3 (Paper 3).

Unified four-component cost model (inspection + escape + transition + rework) under
a regenerative-cycle analysis, for the three classical Dodge plans parameterized by
a single "verification depth" k:

    k = 0  ->  CSP-1 : on a defect found in sampling, revert to 100% immediately.
    k = 1  ->  CSP-2 : on a defect, inspect the next 1 unit 100%; revert if it is
                       defective, otherwise resume sampling.
    k = 2  ->  CSP-3 : on a defect, inspect the next 2 units 100%; revert if any is
                       defective, otherwise resume sampling.

NOTE ON DEFINITIONS:  these are the "k-stage verification" definitions used in the
project plan (PLAN_PAPER_2.md, sec. 13).  They differ from the classical
MIL-STD-1235 / Dodge & Torrey (1951) definitions; see DEFINITIONS_RECONCILIATION.md
for the exact standard rules, the differences, and the rationale for keeping this
variant.  The analytical model is validated unit-for-unit against a discrete-event
simulation of the SAME k-verification rule.

Regeneration cycle = one 100%-screening phase (length u, all inspected) followed by
one sampling excursion that ends when the plan reverts to screening.  Solving the
expectation equations for the sampling excursion gives, with q = 1 - p',

    k = 0 :  L_S = 1/(f p'),                 I_S = 1/p'
    k>= 1 :  L_S = 1/(f p' (1-q^k)) + 1/p',  I_S = 1/(p' (1-q^k)) + 1/p'

and  AFI = (u + I_S)/(u + L_S),  N_trans = Q/(u + L_S),  AOQ = p'(1 - AFI).
For k = 0 this reduces exactly to the classical Dodge (1943) CSP-1 characteristic
AFI = f/(f + (1-f) q^i)  (verified in the self-test).
"""
import numpy as np
from scipy.optimize import minimize_scalar

PLAN_NAME = {0: "CSP-1", 1: "CSP-2", 2: "CSP-3"}


class CSPMultiPlanModel:
    def __init__(self, i=50, f=0.10, p_prime=0.02, k=0, lot_size=1000):
        self.i = int(max(1, round(i)))
        self.f = float(max(1e-4, min(1.0, f)))
        self.p_prime = float(p_prime)
        self.k = int(max(0, k))
        self.lot_size = float(lot_size)
        self._compute_steady_state()

    def _compute_steady_state(self):
        p = self.p_prime
        q = 1.0 - p
        f = self.f
        k = self.k
        qi = q ** self.i

        if p <= 0.0:
            # No defects: clears once, samples forever, never reverts.
            self.afi = f
            self.aoq = 0.0
            self.cycle_length = float('inf')
            self.n_inspected = f * self.lot_size
            self.n_escaped = 0.0
            self.n_found = 0.0
            self.transition_rate = 0.0
            return

        # E1 (100% screening) phase: expected length = units inspected = u
        if qi <= 1e-300:
            # i -> infinity: never clears, stays in 100% inspection.
            self.afi = 1.0
            self.aoq = 0.0
            self.cycle_length = float('inf')
            self.n_inspected = self.lot_size
            self.n_escaped = 0.0
            self.n_found = p * self.lot_size
            self.transition_rate = 0.0
            return

        u = (1.0 - qi) / (p * qi)          # E1 length = E1 inspections

        # Sampling-excursion expectations (units processed L_S, units inspected I_S)
        if k == 0:
            L_S = 1.0 / (f * p)
            I_S = 1.0 / p
        else:
            qk = q ** k
            L_S = 1.0 / (f * p * (1.0 - qk)) + 1.0 / p
            I_S = 1.0 / (p * (1.0 - qk)) + 1.0 / p

        cycle_units = u + L_S
        cycle_insp = u + I_S
        self.cycle_length = cycle_units
        self.afi = cycle_insp / cycle_units
        self.aoq = p * (1.0 - self.afi)

        self.n_inspected = self.afi * self.lot_size
        self.n_escaped = self.aoq * self.lot_size
        self.n_found = p * self.afi * self.lot_size       # perfect inspection
        self.transition_rate = self.lot_size / cycle_units  # one revert per cycle

    def expected_total_cost(self, c_ins=1.0, c_esc=50.0, c_rej=500.0, c_rew=20.0):
        return (c_ins * self.n_inspected
                + c_esc * self.n_escaped
                + c_rej * self.transition_rate
                + c_rew * self.n_found)


def optimize_plan(p_prime, k, lot_size=1000,
                  c_ins=1.0, c_esc=50.0, c_rej=500.0, c_rew=20.0,
                  i_bounds=(1, 500), f_bounds=(0.01, 1.0)):
    """Hybrid optimizer (exhaustive over integer i + Brent over f) for one plan."""
    best_cost = float('inf')
    best_params = (i_bounds[0], f_bounds[0])
    for i in range(i_bounds[0], i_bounds[1] + 1):
        def objective(f):
            m = CSPMultiPlanModel(i=i, f=f, p_prime=p_prime, k=k, lot_size=lot_size)
            return m.expected_total_cost(c_ins, c_esc, c_rej, c_rew)
        res = minimize_scalar(objective, bounds=f_bounds, method='bounded')
        if res.success and res.fun < best_cost:
            best_cost = res.fun
            best_params = (i, float(res.x))
    return best_params, best_cost


def compare_plans(p_prime, lot_size=1000, **costs):
    """Optimize CSP-1/2/3 for one scenario; return per-plan results and the winner."""
    out = {}
    for k in (0, 1, 2):
        (i_opt, f_opt), cost = optimize_plan(p_prime, k, lot_size=lot_size, **costs)
        out[PLAN_NAME[k]] = {'i': i_opt, 'f': f_opt, 'etc': cost}
    winner = min(out, key=lambda nm: out[nm]['etc'])
    out['winner'] = winner
    return out


def simulate_plan(i, f, p_prime, k=0, lot_size=1000, n_units=1_000_000, seed=12345):
    """Discrete-event unit-by-unit simulation of the k-verification CSP plan."""
    rng = np.random.default_rng(seed)
    mode = 'screen'          # 'screen' | 'sample' | 'verify'
    screen_count = 0
    verify_count = 0
    n_ins = n_esc = n_found = n_trans = 0

    chunk = 200_000
    drawn = 0
    while drawn < n_units:
        m = min(chunk, n_units - drawn)
        u_def = rng.random(m)
        u_smp = rng.random(m)
        for t in range(m):
            true_def = u_def[t] < p_prime
            if mode == 'screen':
                n_ins += 1
                if true_def:
                    n_found += 1
                    screen_count = 0
                else:
                    screen_count += 1
                    if screen_count >= i:
                        mode = 'sample'
            elif mode == 'sample':
                if u_smp[t] < f:
                    n_ins += 1
                    if true_def:
                        n_found += 1
                        if k == 0:
                            mode = 'screen'; screen_count = 0; n_trans += 1
                        else:
                            mode = 'verify'; verify_count = 0
                else:
                    if true_def:
                        n_esc += 1
            else:  # verify
                n_ins += 1
                if true_def:
                    n_found += 1
                    mode = 'screen'; screen_count = 0; n_trans += 1
                else:
                    verify_count += 1
                    if verify_count >= k:
                        mode = 'sample'
        drawn += m

    scale = lot_size / n_units
    return {'afi': n_ins / n_units, 'aoq': n_esc / n_units,
            'n_found': n_found * scale, 'n_trans': n_trans * scale}


# --------------------------------------------------------------------------- #
#  Self-test
# --------------------------------------------------------------------------- #
def _run_self_test():
    ok = True
    Q = 1000

    print("=" * 72)
    print("SELF-TEST 1 - CSP-1 (k=0) must reproduce the classical Dodge AFI exactly")
    print("=" * 72)
    for (i, f, p) in [(5, 0.10, 0.02), (50, 0.10, 0.05), (20, 0.10, 0.05)]:
        m = CSPMultiPlanModel(i=i, f=f, p_prime=p, k=0, lot_size=Q)
        afi_dodge = f / (f + (1 - f) * (1 - p) ** i)
        d = abs(m.afi - afi_dodge)
        flag = "OK" if d < 1e-12 else "FAIL"; ok &= flag == "OK"
        print(f"  i={i:>3} f={f} p'={p} | AFI={m.afi:.6f} Dodge={afi_dodge:.6f} | {flag}")

    print("\n" + "=" * 72)
    print("SELF-TEST 2 - Monte Carlo validation of CSP-1/2/3 (1e6 units/scenario)")
    print("=" * 72)
    print(f"  {'plan':>5} {'i':>3} {'f':>5} {'p':>5} | {'AFI_mod':>8} {'AFI_sim':>8} "
          f"{'Ntr_mod':>8} {'Ntr_sim':>8} | flag")
    scen = [
        (0, 10, 0.10, 0.05),
        (1, 10, 0.10, 0.05),
        (2, 10, 0.10, 0.05),
        (1, 20, 0.15, 0.03),
        (2, 8,  0.20, 0.08),
    ]
    for (k, i, f, p) in scen:
        m = CSPMultiPlanModel(i=i, f=f, p_prime=p, k=k, lot_size=Q)
        s = simulate_plan(i, f, p, k=k, lot_size=Q, n_units=1_000_000)
        d_afi = abs(m.afi - s['afi'])
        d_ntr = abs(m.transition_rate - s['n_trans'])
        flag = "OK" if (d_afi < 0.01 and d_ntr < max(0.05 * m.transition_rate, 0.5)) else "CHECK"
        ok &= flag == "OK"
        print(f"  {PLAN_NAME[k]:>5} {i:>3} {f:>5} {p:>5} | {m.afi:>8.4f} {s['afi']:>8.4f} "
              f"{m.transition_rate:>8.3f} {s['n_trans']:>8.3f} | {flag}")

    print("\n" + "=" * 72)
    print("SELF-TEST 3 - Economic dominance demo (which plan wins?)")
    print("=" * 72)
    demo = [
        dict(p_prime=0.02, c_esc=50, c_rej=500, c_rew=20),
        dict(p_prime=0.05, c_esc=50, c_rej=1000, c_rew=20),
        dict(p_prime=0.05, c_esc=100, c_rej=100, c_rew=20),
        dict(p_prime=0.10, c_esc=20, c_rej=1000, c_rew=20),
    ]
    for d in demo:
        r = compare_plans(lot_size=Q, **d)
        line = "  ".join(f"{nm}:{r[nm]['etc']:.1f}(i={r[nm]['i']},f={r[nm]['f']:.2f})"
                         for nm in ("CSP-1", "CSP-2", "CSP-3"))
        print(f"  p'={d['p_prime']}, c_esc={d['c_esc']}, c_rej={d['c_rej']}: "
              f"winner={r['winner']}")
        print(f"      {line}")

    print("\n" + "=" * 72)
    print(f"OVERALL: {'ALL TESTS PASSED' if ok else 'SOME TESTS FAILED'}")
    print("=" * 72)
    return ok


if __name__ == "__main__":
    _run_self_test()
