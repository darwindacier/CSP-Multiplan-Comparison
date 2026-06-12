"""
Regenera fig_heatmap_dominance con una categoria TIE (empate) explicita.
Un punto es 'tie' cuando los tres planes coinciden (colapso a 100% inspeccion),
detectado como CSP-1 ~ CSP-2 (diferencia relativa < 0.1%). De lo contrario el
ganador es el de menor ETC. Asi la figura ya no pinta una falsa region CSP-1.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from csp_multiplan import compare_plans

Q, C_INS, C_REW = 1000, 1.0, 20.0
C_REJ = 500
n_p, n_c = 18, 18
p_vals = np.linspace(0.005, 0.12, n_p)
c_vals = np.linspace(10, 110, n_c)

# codigo: 0=tie, 1=CSP-1, 2=CSP-2, 3=CSP-3
mat = np.zeros((n_c, n_p), dtype=int)
for jc, c in enumerate(c_vals):
    for ip, p in enumerate(p_vals):
        res = compare_plans(p_prime=p, lot_size=Q, c_ins=C_INS,
                            c_esc=c, c_rej=C_REJ, c_rew=C_REW)
        e1, e2, e3 = res["CSP-1"]["etc"], res["CSP-2"]["etc"], res["CSP-3"]["etc"]
        emin = min(e1, e2, e3)
        if (max(e1, e2, e3) - emin) <= max(0.5, 0.001 * emin):
            mat[jc, ip] = 0  # empate (los tres coinciden)
        else:
            mat[jc, ip] = [e1, e2, e3].index(emin) + 1

present = sorted(set(mat.flatten()))
labels_all = {0: "Tie (100% insp.)", 1: "CSP-1", 2: "CSP-2", 3: "CSP-3"}
colors_all = {0: "#9e9e9e", 1: "#e41a1c", 2: "#377eb8", 3: "#4daf4a"}

# Remapear a indices contiguos para el colormap
remap = {v: i for i, v in enumerate(present)}
mat_r = np.vectorize(remap.get)(mat)
cmap = mcolors.ListedColormap([colors_all[v] for v in present])
bounds = np.arange(-0.5, len(present) + 0.5, 1)
norm = mcolors.BoundaryNorm(bounds, cmap.N)

fig, ax = plt.subplots(figsize=(7, 5.5))
im = ax.imshow(mat_r, aspect="auto", origin="lower",
               extent=[p_vals.min(), p_vals.max(), c_vals.min(), c_vals.max()],
               cmap=cmap, norm=norm)
cbar = fig.colorbar(im, ax=ax, ticks=range(len(present)))
cbar.ax.set_yticklabels([labels_all[v] for v in present])
ax.set_xlabel(r"Process fraction defective $p'$", fontsize=11)
ax.set_ylabel(r"Escape cost $c_{esc}$", fontsize=11)
ax.set_title(r"Economic dominance map ($c_{rej}=500$)", fontsize=12)
plt.tight_layout()
for ext in ("png", "pdf"):
    plt.savefig(f"fig_heatmap_dominance.{ext}", dpi=300, bbox_inches="tight")
plt.close()
print("regenerado. categorias presentes:", [labels_all[v] for v in present])
