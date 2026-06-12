"""
analyze_dominance.py — Paper 3, Task T3
- Heatmaps de dominancia (malla fina p' x c_esc a c_rej fijo=500)
- % de penetración (ya del factorial)
- Robustez del ranking ante ±10% en costos
Figuras a 300 dpi, rutas relativas.
"""
import csv
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from csp_multiplan import compare_plans, optimize_plan, PLAN_NAME

Q = 1000
C_INS = 1.0
C_REW = 20.0

# --------------------------------------------------------------------------- #
# 1. Cargar factorial base
# --------------------------------------------------------------------------- #
def load_factorial(csv_path="dominance.csv"):
    df = pd.read_csv(csv_path)
    return df

# --------------------------------------------------------------------------- #
# 2. Heatmap de dominancia — malla fina para c_rej = 500
# --------------------------------------------------------------------------- #
def build_fine_grid(c_rej_fixed=500, n_p=25, n_c=25):
    """Optimiza los 3 planes en una malla fina de p' x c_esc."""
    p_vals = np.linspace(0.005, 0.12, n_p)
    c_vals = np.linspace(10, 110, n_c)
    records = []
    total = n_p * n_c
    count = 0
    for p in p_vals:
        for c in c_vals:
            count += 1
            if count % 50 == 0:
                print(f"  [{count}/{total}] p={p:.4f}, c_esc={c:.1f}")
            res = compare_plans(
                p_prime=p,
                lot_size=Q,
                c_ins=C_INS,
                c_esc=c,
                c_rej=c_rej_fixed,
                c_rew=C_REW,
            )
            records.append({
                'p_prime': p,
                'c_esc': c,
                'winner': res['winner'],
                'CSP-1_etc': res['CSP-1']['etc'],
                'CSP-2_etc': res['CSP-2']['etc'],
                'CSP-3_etc': res['CSP-3']['etc'],
            })
    return pd.DataFrame(records)


def plot_heatmap(df_grid, c_rej_fixed=500, out_file="fig_heatmap_dominance.png"):
    """Genera heatmap coloreado por plan ganador."""
    # Pivot para matriz
    pivot = df_grid.pivot(index='c_esc', columns='p_prime', values='winner')
    # Mapear planes a números para colores discretos
    plan_map = {'CSP-1': 0, 'CSP-2': 1, 'CSP-3': 2}
    mat = pivot.replace(plan_map).values

    fig, ax = plt.subplots(figsize=(7, 5.5))
    # Usar imshow con colores personalizados
    cmap = matplotlib.colors.ListedColormap(['#e41a1c', '#377eb8', '#4daf4a'])
    bounds = [-0.5, 0.5, 1.5, 2.5]
    norm = matplotlib.colors.BoundaryNorm(bounds, cmap.N)

    im = ax.imshow(mat, aspect='auto', origin='lower',
                   extent=[pivot.columns.min(), pivot.columns.max(),
                           pivot.index.min(), pivot.index.max()],
                   cmap=cmap, norm=norm)

    cbar = fig.colorbar(im, ax=ax, ticks=[0, 1, 2])
    cbar.ax.set_yticklabels(['CSP-1', 'CSP-2', 'CSP-3'])
    ax.set_xlabel(r"Process fraction defective $p'$", fontsize=11)
    ax.set_ylabel(r"Escape cost $c_{esc}$", fontsize=11)
    ax.set_title(f"Economic dominance map ($c_{{rej}}={c_rej_fixed}$)", fontsize=12)

    # Añadir líneas de contorno para diferencias de costo
    # Para claridad, no superponemos contornos para no saturar
    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Guardado: {out_file}")


# --------------------------------------------------------------------------- #
# 3. Robustez del ranking ante ±10% en costos
# --------------------------------------------------------------------------- #
def robustness_analysis(df_base, perturb=0.10):
    """Para cada escenario del factorial, perturba c_esc y c_rej en ±perturb
    y cuenta cuántas veces cambia el ganador."""
    results = []
    for _, row in df_base.iterrows():
        p = row['p_prime']
        c_esc = row['c_esc']
        c_rej = row['c_rej']
        base_winner = row['winner']

        # Perturbaciones: -10%, +10% para c_esc y c_rej (4 combinaciones)
        changes = 0
        total_checks = 0
        for delta_ce in (-perturb, 0, perturb):
            for delta_cr in (-perturb, 0, perturb):
                if delta_ce == 0 and delta_cr == 0:
                    continue
                total_checks += 1
                ce2 = c_esc * (1 + delta_ce)
                cr2 = c_rej * (1 + delta_cr)
                res = compare_plans(
                    p_prime=p, lot_size=Q,
                    c_ins=C_INS, c_esc=ce2, c_rej=cr2, c_rew=C_REW,
                )
                if res['winner'] != base_winner:
                    changes += 1
        results.append({
            'p_prime': p,
            'c_esc': c_esc,
            'c_rej': c_rej,
            'base_winner': base_winner,
            'changes': changes,
            'checks': total_checks,
            'fragility': changes / total_checks,
        })
    return pd.DataFrame(results)


def plot_robustness(df_rob, out_file="fig_robustness.png"):
    """Barplot de fragilidad por escenario."""
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [f"p'={r.p_prime},ce={r.c_esc},cr={r.c_rej}" for _, r in df_rob.iterrows()]
    colors = ['#e41a1c' if w == 'CSP-1' else '#377eb8' if w == 'CSP-2' else '#4daf4a'
              for w in df_rob['base_winner']]
    ax.barh(range(len(df_rob)), df_rob['fragility'], color=colors)
    ax.set_yticks(range(len(df_rob)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Fraction of ±10% cost perturbations that change the winner", fontsize=10)
    ax.set_title("Robustness of the economic ranking", fontsize=12)
    ax.set_xlim(0, 1.05)
    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Guardado: {out_file}")


# --------------------------------------------------------------------------- #
# 4. Tabla resumen de % penetración (por c_rej)
# --------------------------------------------------------------------------- #
def penetration_by_crej(df_base):
    print("\n--- % penetración por nivel de c_rej ---")
    for cr, grp in df_base.groupby('c_rej'):
        cnt = grp['winner'].value_counts()
        total = len(grp)
        c1 = cnt.get('CSP-1', 0)
        c2 = cnt.get('CSP-2', 0)
        c3 = cnt.get('CSP-3', 0)
        print(f"  c_rej={cr}: CSP-1={c1}/{total} ({100*c1/total:.1f}%), "
              f"CSP-2={c2}/{total} ({100*c2/total:.1f}%), "
              f"CSP-3={c3}/{total} ({100*c3/total:.1f}%)")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    print("=" * 60)
    print("ANÁLISIS DE DOMINANCIA — T3")
    print("=" * 60)

    df_base = load_factorial()
    penetration_by_crej(df_base)

    # Heatmap malla fina
    print("\n--- Generando malla fina para heatmap (c_rej=500) ---")
    df_grid = build_fine_grid(c_rej_fixed=500, n_p=20, n_c=20)
    plot_heatmap(df_grid, c_rej_fixed=500, out_file="fig_heatmap_dominance.png")

    # Robustez
    print("\n--- Análisis de robustez (±10% costos) ---")
    df_rob = robustness_analysis(df_base, perturb=0.10)
    plot_robustness(df_rob, out_file="fig_robustness.png")
    avg_frag = df_rob['fragility'].mean()
    print(f"Fragilidad promedio: {avg_frag:.2%}")
    print("Escenarios más frágiles (>0):")
    fragile = df_rob[df_rob['fragility'] > 0].sort_values('fragility', ascending=False)
    for _, r in fragile.head(10).iterrows():
        print(f"  p'={r.p_prime}, c_esc={r.c_esc}, c_rej={r.c_rej}: "
              f"fragility={r.fragility:.2%} (winner={r.base_winner})")

    print("\nT3 completado.")


if __name__ == "__main__":
    main()
