"""
Regenerates fig_surface_response.{png,pdf} from the refitted logistic metamodel:
outcome = CSP-2 strict win (vs collapse tie) on the published classical factorial
(dominance_classic.csv), standardized features [p', c_esc, c_rej, p'*c_esc],
near-unpenalized fit (the interaction separates the data; see revision1_checks.py).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

d = pd.read_csv("dominance_classic.csv")
X = d[["p_prime", "c_esc", "c_rej"]].values.astype(float)
Xi = np.column_stack([X, X[:, 0] * X[:, 1]])
y = (d["winner"] == "CSP-2").astype(int).values
scaler = StandardScaler().fit(Xi)
clf = LogisticRegression(max_iter=5000, C=1e6).fit(scaler.transform(Xi), y)

p_grid = np.linspace(0.005, 0.12, 60)
c_grid = np.linspace(10, 110, 60)
P, C = np.meshgrid(p_grid, c_grid)
G = np.column_stack([P.ravel(), C.ravel(),
                     np.full(P.size, 500.0), (P * C).ravel()])
Z = clf.predict_proba(scaler.transform(G))[:, 1].reshape(P.shape)

fig, ax = plt.subplots(figsize=(7, 5.5))
cs = ax.contourf(P, C, Z, levels=20, cmap="RdYlBu")
cbar = fig.colorbar(cs, ax=ax)
cbar.set_label("Prob(CSP-2 strict win)")
ax.scatter(d["p_prime"], d["c_esc"], c=y, cmap="RdYlBu", edgecolors="k",
           s=28, linewidths=0.6)
ax.set_xlabel(r"$p'$")
ax.set_ylabel(r"$c_{esc}$")
ax.set_title("Logistic surface-response metamodel ($c_{rej}=500$)")
plt.tight_layout()
for out in ("fig_surface_response.png", "fig_surface_response.pdf"):
    plt.savefig(out, dpi=300, bbox_inches="tight")
    print("saved", out)
plt.close()
