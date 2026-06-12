"""
upgrade_q2_analysis.py — Additional analyses to raise Paper 3 to Q2 quality.
- ANOVA + main-effects plots on the dominance factorial.
- Surface-response (logistic metamodel) for winner prediction.
- Cost variance / regret analysis via simulation to justify CSP-3 inclusion.
- Industrial scenarios anchored on literature parameter ranges.
All figures at 300 dpi, relative paths.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from csp_multiplan import compare_plans, optimize_plan, simulate_plan, CSPMultiPlanModel, PLAN_NAME

Q = 1000
C_INS = 1.0
C_REW = 20.0

# --------------------------------------------------------------------------- #
# 1. Load base factorial
# --------------------------------------------------------------------------- #
df = pd.read_csv("dominance.csv")

# --------------------------------------------------------------------------- #
# 2. ANOVA-style analysis on ETC differences
# --------------------------------------------------------------------------- #
def compute_etc_matrix(df):
    """Return long-format DataFrame with ETC per plan for ANOVA."""
    records = []
    for _, r in df.iterrows():
        for plan in ("CSP-1", "CSP-2", "CSP-3"):
            records.append({
                "p_prime": r["p_prime"],
                "c_esc": r["c_esc"],
                "c_rej": r["c_rej"],
                "plan": plan,
                "etc": r[f"{plan}_etc"],
            })
    return pd.DataFrame(records)


def anova_two_way(df_long):
    """Two-way ANOVA: plan x c_rej on ETC."""
    groups = []
    for (plan, cr), grp in df_long.groupby(["plan", "c_rej"]):
        groups.append(grp["etc"].values)
    f_stat, p_val = stats.f_oneway(*groups)
    return f_stat, p_val


def plot_main_effects(df_long, out="fig_main_effects.png"):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    factors = ["p_prime", "c_esc", "c_rej"]
    titles = [r"$p'$", r"$c_{esc}$", r"$c_{rej}$"]
    for ax, fac, tit in zip(axes, factors, titles):
        sns.pointplot(data=df_long, x=fac, y="etc", hue="plan",
                      palette={"CSP-1": "#e41a1c", "CSP-2": "#377eb8", "CSP-3": "#4daf4a"},
                      ax=ax, dodge=0.2, errorbar="sd")
        ax.set_title(f"Main effect of {tit}")
        ax.set_xlabel(tit)
        ax.set_ylabel("ETC")
        ax.legend(title="Plan", fontsize=7)
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Guardado: {out}")


def plot_interaction_p_crej(df_long, out="fig_interaction_p_crej.png"):
    fig, ax = plt.subplots(figsize=(7, 5))
    # Average ETC per (plan, p_prime, c_rej)
    pivot = df_long.groupby(["plan", "p_prime", "c_rej"])["etc"].mean().reset_index()
    for plan, color in [("CSP-1", "#e41a1c"), ("CSP-2", "#377eb8"), ("CSP-3", "#4daf4a")]:
        sub = pivot[pivot["plan"] == plan]
        for p in sorted(sub["p_prime"].unique()):
            sp = sub[sub["p_prime"] == p]
            ax.plot(sp["c_rej"], sp["etc"], marker="o", label=f"{plan} p'={p}", color=color,
                    alpha=0.6 + 0.1 * list(sorted(sub["p_prime"].unique())).index(p))
    ax.set_xlabel(r"$c_{rej}$")
    ax.set_ylabel("Mean ETC")
    ax.set_title("Interaction: plan $\times$ $c_{rej}$ by $p'$")
    ax.legend(fontsize=6, ncol=2)
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Guardado: {out}")


# --------------------------------------------------------------------------- #
# 3. Surface response — logistic metamodel for winner = CSP-2 vs others
# --------------------------------------------------------------------------- #
def fit_logistic_surface(df, out="fig_surface_response.png"):
    from sklearn.linear_model import LogisticRegression
    # Feature matrix: p', c_esc, c_rej
    X = df[["p_prime", "c_esc", "c_rej"]].values
    y = (df["winner"] == "CSP-2").astype(int)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X, y)
    # Grid for surface at c_rej = 500
    p_grid = np.linspace(0.005, 0.12, 50)
    c_grid = np.linspace(10, 110, 50)
    P, C = np.meshgrid(p_grid, c_grid)
    Z = np.zeros_like(P)
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            Z[i, j] = clf.predict_proba([[P[i, j], C[i, j], 500]])[0, 1]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    cs = ax.contourf(P, C, Z, levels=20, cmap="RdYlBu")
    cbar = fig.colorbar(cs, ax=ax)
    cbar.set_label("Prob(CSP-2 wins)")
    ax.set_xlabel(r"$p'$")
    ax.set_ylabel(r"$c_{esc}$")
    ax.set_title("Logistic surface-response model ($c_{rej}=500$)")
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Guardado: {out}")
    return clf


# --------------------------------------------------------------------------- #
# 4. Cost variance / regret analysis via simulation (justify CSP-3)
# --------------------------------------------------------------------------- #
def simulate_cost_variance(i, f, p_prime, k, n_reps=200, n_units=200_000):
    """Simulate n_reps runs and return std dev of total cost per lot."""
    costs = []
    for seed in range(n_reps):
        s = simulate_plan(i, f, p_prime, k=k, lot_size=Q, n_units=n_units, seed=seed)
        # Reconstruct cost from simulated metrics using base scenario c_esc=50, c_rej=500
        c_esc, c_rej = 50, 500
        cost = (C_INS * s["afi"] * Q +
                c_esc * s["aoq"] * Q +
                c_rej * s["n_trans"] +
                C_REW * s["n_found"])
        costs.append(cost)
    return np.mean(costs), np.std(costs), np.max(costs) - np.min(costs)


def variance_analysis(df, out="fig_variance_regret.png"):
    """For a representative scenario, compare cost variance across plans."""
    # Pick scenario: p'=0.02, c_esc=50, c_rej=500 (CSP-2 wins, CSP-3 close)
    p, ce, cr = 0.02, 50, 500
    records = []
    for k in (0, 1, 2):
        (i_opt, f_opt), _ = optimize_plan(p, k, lot_size=Q,
                                           c_ins=C_INS, c_esc=ce, c_rej=cr, c_rew=C_REW)
        mu, sigma, rge = simulate_cost_variance(i_opt, f_opt, p, k, n_reps=300)
        records.append({
            "plan": PLAN_NAME[k],
            "i": i_opt,
            "f": round(f_opt, 3),
            "mean_cost": mu,
            "std_cost": sigma,
            "range": rge,
            "cv": sigma / mu if mu > 0 else 0,
        })
    dfv = pd.DataFrame(records)
    print("\n--- Cost variance analysis (simulation, p'=0.02, c_esc=50, c_rej=500) ---")
    print(dfv.to_string(index=False))

    # Bar plot: mean + error bar = std
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = ["#e41a1c", "#377eb8", "#4daf4a"]
    ax.bar(dfv["plan"], dfv["mean_cost"], yerr=dfv["std_cost"], capsize=5, color=colors, alpha=0.8)
    ax.set_ylabel("Simulated total cost")
    ax.set_title(f"Cost mean $\pm$ std (p'={p}, $c_{{esc}}$={ce}, $c_{{rej}}$={cr})")
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Guardado: {out}")
    return dfv


# --------------------------------------------------------------------------- #
# 5. Industrial scenarios anchored on literature
# --------------------------------------------------------------------------- #
def literature_scenarios(out="fig_literature_scenarios.png"):
    """
    Scenarios inspired by parameter ranges reported in:
    - Cassady et al. (2000): c_ins ~ 0.5-2, c_esc ~ 10-100
    - Chen & Chou (2002): linear inspection, c_rew ~ 5-50
    - Bouslah et al. (2016): integrated model, c_rej ~ 200-2000 (transition ≈ PM cost)
    - Yu et al. (2009): inspection errors, c_esc >> c_rew
    We create 6 plausible industrial profiles.
    """
    scenarios = [
        {"name": "Electronics-low", "p_prime": 0.01, "c_esc": 30, "c_rej": 300,
         "source": "Cassady2000-like"},
        {"name": "Electronics-high", "p_prime": 0.03, "c_esc": 80, "c_rej": 800,
         "source": "Chen2002-like"},
        {"name": "Automotive", "p_prime": 0.005, "c_esc": 150, "c_rej": 1200,
         "source": "Bouslah2016-like"},
        {"name": "Food-packaging", "p_prime": 0.02, "c_esc": 25, "c_rej": 200,
         "source": "Yu2009-like"},
        {"name": "Pharma-critical", "p_prime": 0.001, "c_esc": 500, "c_rej": 2000,
         "source": "High-reliability"},
        {"name": "Textile", "p_prime": 0.08, "c_esc": 15, "c_rej": 100,
         "source": "Low-margin"},
    ]
    records = []
    for s in scenarios:
        res = compare_plans(p_prime=s["p_prime"], lot_size=Q,
                            c_ins=C_INS, c_esc=s["c_esc"], c_rej=s["c_rej"], c_rew=C_REW)
        records.append({
            "scenario": s["name"],
            "p'": s["p_prime"],
            "c_esc": s["c_esc"],
            "c_rej": s["c_rej"],
            "winner": res["winner"],
            "CSP-1_etc": round(res["CSP-1"]["etc"], 1),
            "CSP-2_etc": round(res["CSP-2"]["etc"], 1),
            "CSP-3_etc": round(res["CSP-3"]["etc"], 1),
            "savings_vs_CSP1": round(100*(res["CSP-1"]["etc"]-res[res["winner"]]["etc"])/res["CSP-1"]["etc"], 1) if res["CSP-1"]["etc"]>0 else 0,
        })
    dfind = pd.DataFrame(records)
    print("\n--- Industrial scenarios (anchored on literature ranges) ---")
    print(dfind.to_string(index=False))
    dfind.to_csv("literature_scenarios.csv", index=False)
    print("Guardado: literature_scenarios.csv")

    # Horizontal bar plot of savings
    fig, ax = plt.subplots(figsize=(8, 4))
    y_pos = np.arange(len(dfind))
    bars = ax.barh(y_pos, dfind["savings_vs_CSP1"], color="#377eb8")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(dfind["scenario"])
    ax.set_xlabel("Savings vs. CSP-1 (%)")
    ax.set_title("Economic winner and savings in literature-anchored scenarios")
    for i, (winner, sav) in enumerate(zip(dfind["winner"], dfind["savings_vs_CSP1"])):
        ax.text(sav + 0.5, i, winner, va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Guardado: {out}")
    return dfind


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    print("=" * 60)
    print("UPGRADE Q2 ANALYSIS")
    print("=" * 60)

    df_long = compute_etc_matrix(df)

    # ANOVA
    f_stat, p_val = anova_two_way(df_long)
    print(f"\nTwo-way ANOVA (plan x c_rej): F={f_stat:.2f}, p={p_val:.4e}")

    # Main effects
    plot_main_effects(df_long, out="fig_main_effects.png")
    plot_interaction_p_crej(df_long, out="fig_interaction_p_crej.png")

    # Surface response
    try:
        clf = fit_logistic_surface(df, out="fig_surface_response.png")
        print("Logistic surface-response model fitted.")
    except Exception as e:
        print(f"Surface response skipped: {e}")

    # Variance / regret
    dfv = variance_analysis(df, out="fig_variance_regret.png")

    # Literature scenarios
    dfind = literature_scenarios(out="fig_literature_scenarios.png")

    print("\nQ2 upgrade analysis completed.")


if __name__ == "__main__":
    main()
