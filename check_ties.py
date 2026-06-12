from csp_multiplan import compare_plans

scenarios = [
    (0.05, 50, 100), (0.05, 50, 500), (0.05, 50, 1000),
    (0.05, 100, 100), (0.05, 100, 500), (0.05, 100, 1000),
    (0.10, 50, 100), (0.10, 50, 500), (0.10, 50, 1000),
    (0.10, 100, 100), (0.10, 100, 500), (0.10, 100, 1000),
    (0.02, 100, 100), (0.02, 100, 500), (0.02, 100, 1000),
]
for p, ce, cr in scenarios:
    r = compare_plans(p_prime=p, lot_size=1000, c_ins=1.0, c_esc=ce, c_rej=cr, c_rew=20.0)
    etcs = [r['CSP-1']['etc'], r['CSP-2']['etc'], r['CSP-3']['etc']]
    span = max(etcs) - min(etcs)
    print(f"p={p}, ce={ce}, cr={cr}: CSP-1={etcs[0]:.6f}, CSP-2={etcs[1]:.6f}, CSP-3={etcs[2]:.6f}, span={span:.6e}, winner={r['winner']}")
