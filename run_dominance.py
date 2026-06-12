"""
run_dominance.py — Paper 3, Task T2
Factorial base de dominancia económica CSP-1/2/3.
Genera dominance.csv con i*, f*, ETC* por plan y ganador por escenario.
Rutas relativas.
"""
import csv
import itertools
from csp_multiplan import compare_plans, PLAN_NAME

# Parámetros fijos del modelo
Q = 1000
C_INS = 1.0
C_REW = 20.0

# Factorial base
P_PRIME_LEVELS = [0.01, 0.02, 0.05, 0.10]
C_ESC_LEVELS = [20, 50, 100]
C_REJ_LEVELS = [100, 500, 1000]

OUT_CSV = "dominance.csv"


def main():
    rows = []
    total = len(P_PRIME_LEVELS) * len(C_ESC_LEVELS) * len(C_REJ_LEVELS)
    count = 0
    for p_prime in P_PRIME_LEVELS:
        for c_esc in C_ESC_LEVELS:
            for c_rej in C_REJ_LEVELS:
                count += 1
                print(f"[{count}/{total}] p'={p_prime}, c_esc={c_esc}, c_rej={c_rej}")
                result = compare_plans(
                    p_prime=p_prime,
                    lot_size=Q,
                    c_ins=C_INS,
                    c_esc=c_esc,
                    c_rej=c_rej,
                    c_rew=C_REW,
                )
                row = {
                    "p_prime": p_prime,
                    "c_esc": c_esc,
                    "c_rej": c_rej,
                    "winner": result["winner"],
                }
                for k in (0, 1, 2):
                    name = PLAN_NAME[k]
                    row[f"{name}_i"] = result[name]["i"]
                    row[f"{name}_f"] = round(result[name]["f"], 4)
                    row[f"{name}_etc"] = round(result[name]["etc"], 4)
                rows.append(row)

    # Escribir CSV
    fieldnames = [
        "p_prime", "c_esc", "c_rej",
        "CSP-1_i", "CSP-1_f", "CSP-1_etc",
        "CSP-2_i", "CSP-2_f", "CSP-2_etc",
        "CSP-3_i", "CSP-3_f", "CSP-3_etc",
        "winner",
    ]
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nGuardado: {OUT_CSV} ({len(rows)} escenarios)")

    # Resumen de penetración
    from collections import Counter
    winners = [r["winner"] for r in rows]
    cnt = Counter(winners)
    print("\n--- % de penetración por plan ---")
    for plan in ("CSP-1", "CSP-2", "CSP-3"):
        pct = 100.0 * cnt.get(plan, 0) / len(rows)
        print(f"  {plan}: {cnt.get(plan,0)}/{len(rows)} ({pct:.1f}%)")

    # Casos de empate (si hay)
    ties = [w for w in winners if w not in ("CSP-1", "CSP-2", "CSP-3")]
    if ties:
        print(f"  Empates: {len(ties)}")

    # Escenarios interesantes: donde CSP-2 o CSP-3 ganan
    print("\n--- Escenarios donde CSP-2/CSP-3 ganan ---")
    for r in rows:
        if r["winner"] in ("CSP-2", "CSP-3"):
            c1 = r["CSP-1_etc"]
            cw = r[f"{r['winner']}_etc"]
            savings = 100 * (c1 - cw) / c1 if c1 > 0 else 0
            print(f"  p'={r['p_prime']}, c_esc={r['c_esc']}, c_rej={r['c_rej']}: "
                  f"ganador={r['winner']}, ahorro vs CSP-1={savings:.1f}%")


if __name__ == "__main__":
    main()
