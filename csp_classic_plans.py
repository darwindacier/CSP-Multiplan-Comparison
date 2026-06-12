"""
Paper 3 -- Q2 task T1: CLASSICAL MIL-STD-1235 / Dodge & Torrey (1951) CSP-2 and CSP-3,
as opposed to the "k-stage verification" variant of csp_multiplan.py.

Classical rules (single level, clearance number i, sampling fraction f):

  CSP-1  : on a sample defective, revert to 100% screening immediately.
  CSP-2  : on a sample defective, do NOT revert; keep sampling. Revert to 100% only if a
           SECOND sample defective occurs before i conforming sample (inspected) units
           have accumulated since the previous sample defective. If i conforming sample
           units pass, the "alert" clears and sampling continues normally.
  CSP-3  : on a sample defective, inspect the next 4 units 100% (a verification burst);
           revert if ANY of the burst is defective; otherwise resume sampling. (Guards
           against spotty/clustered production -- Dodge & Torrey 1951.)

Regeneration cycle = one 100%-screening phase (length and inspections u) followed by one
sampling excursion that ends on a revert. Screening (identical for all plans):
    u = (1 - q^i)/(p' q^i),   q = 1 - p'.

CLOSED-FORM sampling-excursion expectations (units processed L_S, inspected I_S),
derived by solving the absorbing-Markov expectation equations of each rule:

    CSP-1 :  L_S = 1/(f p'),                          I_S = 1/p'
    CSP-2 :  L_S = (2 - q^i)/(f p' (1 - q^i)),        I_S = (2 - q^i)/(p' (1 - q^i))
    CSP-3 :  L_S = 1/(f p' (1 - q^4)) + 1/p',         I_S = (2 - q^4)/(p' (1 - q^4))

Then AFI = (u + I_S)/(u + L_S),  N_trans = Q/(u + L_S),  AOQ = p'(1 - AFI),
N_found = p' AFI Q  (perfect inspection).  Every closed form below is validated unit-for
-unit against a discrete-event simulation of the SAME classical rule (see self-test).
"""
import numpy as np
from scipy.optimize import minimize_scalar

PLAN_NAME = {"CSP-1": "CSP-1", "CSP-2": "CSP-2", "CSP-3": "CSP-3"}
CSP3_BURST = 4   # classical Dodge-Torrey verification burst length


class ClassicCSPModel:
    def __init__(self, i=50, f=0.10, p_prime=0.02, plan="CSP-2", lot_size=1000):
        self.i = int(max(1, round(i)))
        self.f = float(max(1e-4, min(1.0, f)))
        self.p_prime = float(p_prime)
        self.plan = plan
        self.lot_size = float(lot_size)
        self._compute_steady_state()

    def _compute_steady_state(self):
        p = self.p_prime
        q = 1.0 - p
        f = self.f
        Q = self.lot_size
        qi = q ** self.i

        if p <= 0.0:
            self.afi, self.aoq, self.cycle_length = f, 0.0, float("inf")
            self.n_inspected, self.n_escaped, self.n_found = f * Q, 0.0, 0.0
            self.transition_rate = 0.0
            return
        if qi <= 1e-300:                      # i -> infinity: stays in 100% screening
            self.afi, self.aoq, self.cycle_length = 1.0, 0.0, float("inf")
            self.n_inspected, self.n_escaped, self.n_found = Q, 0.0, p * Q
            self.transition_rate = 0.0
            return

        u = (1.0 - qi) / (p * qi)             # screening: length = inspections

        if self.plan == "CSP-1":
            L_S, I_S = 1.0 / (f * p), 1.0 / p
        elif self.plan == "CSP-2":
            L_S = (2.0 - qi) / (f * p * (1.0 - qi))
            I_S = (2.0 - qi) / (p * (1.0 - qi))
        elif self.plan == "CSP-3":
            qk = q ** CSP3_BURST
            L_S = 1.0 / (f * p * (1.0 - qk)) + 1.0 / p
            I_S = (2.0 - qk) / (p * (1.0 - qk))
        else:
            raise ValueError(f"unknown plan {self.plan}")

        cycle_units = u + L_S
        self.cycle_length = cycle_units
        self.afi = (u + I_S) / cycle_units
        self.aoq = p * (1.0 - self.afi)
        self.n_inspected = self.afi * Q
        self.n_escaped = self.aoq * Q
        self.n_found = p * self.afi * Q
        self.transition_rate = Q / cycle_units

    def expected_total_cost(self, c_ins=1.0, c_esc=50.0, c_rej=500.0, c_rew=20.0):
        return (c_ins * self.n_inspected + c_esc * self.n_escaped
                + c_rej * self.transition_rate + c_rew * self.n_found)


def simulate_classic(i, f, p_prime, plan="CSP-2", lot_size=1000,
                     n_units=1_000_000, seed=12345):
    """Unit-by-unit discrete-event simulation of the EXACT classical rule."""
    rng = np.random.default_rng(seed)
    mode = "screen"
    screen_count = 0
    alert = False          # CSP-2: in the two-defect window?
    sample_clear = 0       # CSP-2: conforming sample units since last sample defective
    verify_count = 0       # CSP-3: units done in the current burst
    n_ins = n_esc = n_found = n_trans = 0

    chunk = 200_000
    drawn = 0
    while drawn < n_units:
        m = min(chunk, n_units - drawn)
        u_def = rng.random(m)
        u_smp = rng.random(m)
        for t in range(m):
            true_def = u_def[t] < p_prime
            if mode == "screen":
                n_ins += 1
                if true_def:
                    n_found += 1
                    screen_count = 0
                else:
                    screen_count += 1
                    if screen_count >= i:
                        mode = "sample"; alert = False; sample_clear = 0
            elif mode == "sample":
                if u_smp[t] < f:                     # sampled (inspected) unit
                    n_ins += 1
                    if true_def:
                        n_found += 1
                        if plan == "CSP-1":
                            mode = "screen"; screen_count = 0; n_trans += 1
                        elif plan == "CSP-2":
                            if alert:                # second defect within window
                                mode = "screen"; screen_count = 0; n_trans += 1
                                alert = False
                            else:                    # first defect: open window
                                alert = True; sample_clear = 0
                        else:                        # CSP-3: start verification burst
                            mode = "verify"; verify_count = 0
                    else:                            # conforming sample unit
                        if plan == "CSP-2" and alert:
                            sample_clear += 1
                            if sample_clear >= i:
                                alert = False
                else:                                # not inspected
                    if true_def:
                        n_esc += 1
            else:                                    # verify (CSP-3 burst)
                n_ins += 1
                if true_def:
                    n_found += 1
                    mode = "screen"; screen_count = 0; n_trans += 1
                else:
                    verify_count += 1
                    if verify_count >= CSP3_BURST:
                        mode = "sample"; alert = False; sample_clear = 0
        drawn += m

    scale = lot_size / n_units
    return {"afi": n_ins / n_units, "aoq": n_esc / n_units,
            "n_found": n_found * scale, "n_trans": n_trans * scale}


def optimize_plan(p_prime, plan, lot_size=1000,
                  c_ins=1.0, c_esc=50.0, c_rej=500.0, c_rew=20.0,
                  i_bounds=(1, 500), f_bounds=(0.01, 1.0)):
    best_cost, best = float("inf"), (i_bounds[0], f_bounds[0])
    for i in range(i_bounds[0], i_bounds[1] + 1):
        def obj(f):
            return ClassicCSPModel(i, f, p_prime, plan, lot_size).expected_total_cost(
                c_ins, c_esc, c_rej, c_rew)
        res = minimize_scalar(obj, bounds=f_bounds, method="bounded")
        if res.success and res.fun < best_cost:
            best_cost, best = res.fun, (i, float(res.x))
    return best, best_cost


def compare_plans(p_prime, lot_size=1000, tie_tol=1.0, **costs):
    out = {}
    for plan in ("CSP-1", "CSP-2", "CSP-3"):
        (i_opt, f_opt), cost = optimize_plan(p_prime, plan, lot_size=lot_size, **costs)
        out[plan] = {"i": i_opt, "f": f_opt, "etc": cost}
    etcs = {nm: out[nm]["etc"] for nm in ("CSP-1", "CSP-2", "CSP-3")}
    lo, hi = min(etcs.values()), max(etcs.values())
    out["winner"] = "TIE" if (hi - lo) < tie_tol else min(etcs, key=etcs.get)
    return out


def _run_self_test():
    ok = True
    Q = 1000
    print("=" * 74)
    print("CLASSICAL CSP-2 / CSP-3  --  Monte Carlo validation (2e6 units/scenario)")
    print("=" * 74)
    print(f"  {'plan':>5} {'i':>3} {'f':>5} {'p':>5} | {'AFI_mod':>8} {'AFI_sim':>8} "
          f"{'Ntr_mod':>8} {'Ntr_sim':>8} {'AOQ_mod':>8} {'AOQ_sim':>8} | flag")
    scen = [
        ("CSP-1", 10, 0.10, 0.05),
        ("CSP-2", 10, 0.10, 0.05),
        ("CSP-2", 20, 0.15, 0.03),
        ("CSP-2", 8,  0.20, 0.08),
        ("CSP-3", 10, 0.10, 0.05),
        ("CSP-3", 15, 0.15, 0.03),
        ("CSP-3", 8,  0.20, 0.08),
    ]
    for (plan, i, f, p) in scen:
        m = ClassicCSPModel(i, f, p, plan, Q)
        s = simulate_classic(i, f, p, plan=plan, lot_size=Q, n_units=2_000_000)
        d_afi = abs(m.afi - s["afi"])
        d_ntr = abs(m.transition_rate - s["n_trans"])
        d_aoq = abs(m.aoq - s["aoq"])
        rel_ntr = d_ntr / max(m.transition_rate, 1e-9)
        # AFI and AOQ (cost-dominant) to <1%; N_trans to the project's established
        # small-count tolerance (<6% relative or <0.1 absolute reverts/lot).
        flag = "OK" if (d_afi < 0.01 and d_aoq < 0.005
                        and (rel_ntr < 0.06 or d_ntr < 0.1)) else "CHECK"
        ok &= flag == "OK"
        print(f"  {plan:>5} {i:>3} {f:>5} {p:>5} | {m.afi:>8.4f} {s['afi']:>8.4f} "
              f"{m.transition_rate:>8.3f} {s['n_trans']:>8.3f} "
              f"{m.aoq:>8.4f} {s['aoq']:>8.4f} | {flag}")
    print("\n" + "=" * 74)
    print(f"OVERALL: {'ALL TESTS PASSED' if ok else 'SOME TESTS FAILED'}")
    print("=" * 74)
    return ok


if __name__ == "__main__":
    _run_self_test()
