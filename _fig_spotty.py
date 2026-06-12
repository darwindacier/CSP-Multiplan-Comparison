"""Dominance map for the spotty (Markov-modulated) extension. Reads
spotty_dominance.csv; same palette as the base heatmap (_regen_heatmap.py)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("spotty_dominance.csv")
COL = {"CSP-1": "#e41a1c", "CSP-2": "#377eb8", "CSP-3": "#4daf4a", "TIE": "#9e9e9e"}
CODE = {"CSP-1": 1, "CSP-2": 2, "CSP-3": 3}
P_BS, LEN_BS = sorted(df.p_B.unique()), sorted(df.len_B.unique())
C_ESCS, C_REJS = sorted(df.c_esc.unique()), sorted(df.c_rej.unique())

cmap = mcolors.ListedColormap([COL["TIE"], COL["CSP-1"], COL["CSP-2"], COL["CSP-3"]])
norm = mcolors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)

fig, axes = plt.subplots(len(C_ESCS), len(C_REJS), figsize=(8.6, 6.2),
                         sharex=True, sharey=True)
for r, c_esc in enumerate(C_ESCS):
    for c, c_rej in enumerate(C_REJS):
        ax = axes[r, c]
        z = np.zeros((len(LEN_BS), len(P_BS)))
        for yi, lb in enumerate(LEN_BS):
            for xi, pb in enumerate(P_BS):
                row = df[(df.p_B == pb) & (df.len_B == lb)
                         & (df.c_esc == c_esc) & (df.c_rej == c_rej)].iloc[0]
                w = row.winner
                z[yi, xi] = CODE.get(w, 0)
                lab = w if not w.startswith("TIE") else "Tie 2/3"
                sub = (f"$\\Delta$={row.gap_to_runner:.0f}"
                       if not w.startswith("TIE") else "")
                ax.text(xi, yi, f"{lab}\n{sub}", ha="center", va="center",
                        fontsize=8.5, color="white", fontweight="bold")
        ax.imshow(z, cmap=cmap, norm=norm, origin="lower", aspect="auto")
        ax.set_title(f"$c_{{esc}}={c_esc:.0f}$, $c_{{rej}}={c_rej:.0f}$", fontsize=10)
        ax.set_xticks(range(len(P_BS)), [str(v) for v in P_BS])
        ax.set_yticks(range(len(LEN_BS)), [str(v) for v in LEN_BS])
        if r == len(C_ESCS) - 1:
            ax.set_xlabel("bad-state defect rate $p_B$")
        if c == 0:
            ax.set_ylabel("mean bad-spell length $1/\\mu$")

handles = [plt.Rectangle((0, 0), 1, 1, color=COL[k]) for k in
           ("CSP-2", "CSP-3", "TIE")]
fig.legend(handles, ["CSP-2 optimal", "CSP-3 optimal", "Tie (CSP-2/CSP-3)"],
           loc="lower center", ncol=3, frameon=False)
fig.suptitle("Economic dominance under Markov-modulated (spotty) quality\n"
             f"$p_G={0.005}$, $\\lambda=1/2000$; $\\Delta$ = paired ETC gap to runner-up",
             fontsize=11)
fig.tight_layout(rect=[0, 0.05, 1, 1])
fig.savefig("fig_spotty_dominance.png", dpi=300)
fig.savefig("fig_spotty_dominance.pdf")
print("saved fig_spotty_dominance.{png,pdf}")
