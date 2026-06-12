"""Dominance maps for the expanded 210-cell classical factorial (dominance_v2.csv),
faceted by c_rej, with explicit tie categories. Same palette as the other maps."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("dominance_v2.csv")
P_PRIMES = sorted(df.p_prime.unique())
C_ESCS = sorted(df.c_esc.unique())
C_REJS = sorted(df.c_rej.unique())

CAT_COLORS = [
    ("CSP-1", "#e41a1c"),
    ("CSP-2", "#377eb8"),
    ("CSP-3", "#4daf4a"),
    ("Tie (all three)", "#9e9e9e"),
    ("Tie (partial)", "#d4d4d4"),
]


def cat_of(w):
    if w == "TIE(CSP-1/CSP-2/CSP-3)":
        return 3
    if w.startswith("TIE"):
        return 4
    return {"CSP-1": 0, "CSP-2": 1, "CSP-3": 2}[w]


present = sorted({cat_of(w) for w in df.winner})
remap = {c: k for k, c in enumerate(present)}
cmap = mcolors.ListedColormap([CAT_COLORS[c][1] for c in present])
norm = mcolors.BoundaryNorm(np.arange(len(present) + 1) - 0.5, cmap.N)

fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), sharex=True, sharey=True)
for k, c_rej in enumerate(C_REJS):
    ax = axes.flat[k]
    z = np.zeros((len(C_ESCS), len(P_PRIMES)))
    for yi, ce in enumerate(C_ESCS):
        for xi, p in enumerate(P_PRIMES):
            w = df[(df.p_prime == p) & (df.c_esc == ce)
                   & (df.c_rej == c_rej)].iloc[0].winner
            z[yi, xi] = remap[cat_of(w)]
    ax.imshow(z, cmap=cmap, norm=norm, origin="lower", aspect="auto")
    ax.set_title(f"$c_{{rej}}={c_rej:.0f}$", fontsize=11)
    ax.set_xticks(range(len(P_PRIMES)),
                  [f"{v:g}" for v in P_PRIMES], fontsize=8)
    ax.set_yticks(range(len(C_ESCS)), [f"{v:g}" for v in C_ESCS], fontsize=8)
for k in range(len(C_REJS), 6):
    axes.flat[k].axis("off")
for ax in axes[1, :]:
    ax.set_xlabel("$p'$")
for ax in axes[:, 0]:
    ax.set_ylabel("$c_{esc}$")

handles = [plt.Rectangle((0, 0), 1, 1, color=CAT_COLORS[c][1]) for c in present]
fig.legend(handles, [CAT_COLORS[c][0] for c in present],
           loc="lower right", bbox_to_anchor=(0.97, 0.10), frameon=False)
fig.suptitle("Economic dominance, expanded classical factorial "
             f"({len(df)} cells)", fontsize=12)
fig.tight_layout(rect=[0, 0.02, 1, 1])
fig.savefig("fig_dominance_v2.png", dpi=300)
fig.savefig("fig_dominance_v2.pdf")
print("saved fig_dominance_v2.{png,pdf}")
