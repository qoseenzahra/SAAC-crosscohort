"""REVISION 2 figures from existing outputs (no model is refitted).
 fig_centre_forest  per-centre paired differences SAAC - full recalibration (NACC; centres anonymised)
 fig_reliability    reliability diagrams: frozen, full, ridge Platt, SAAC (ADNI->NACC LR, k=25; OASIS-1->Aarhus LR)
 figS_riskcov_nacc  NACC risk-coverage curves (locked held-out run)
 figS_flow          participant flow (counts read from data files)"""
import os, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
O = "results/revision2"; plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6})
C = {"frozen": "#7f7f7f", "full": "#e07b39", "ridge Platt": "#8e44ad", "SAAC": "#2a6fdb"}
LAB = {"frozen": "Frozen", "full": "Full intercept", "ridge Platt": "Ridge Platt", "SAAC": "SAAC"}

# ---------------- centre forest
U = pd.read_csv(f"{O}/Q_centre_forest.csv")
sizes = U.groupby("unit").n_test.max().sort_values(ascending=False)
code = {u: f"C{i + 1:02d}" for i, u in enumerate(sizes.index)}
fig, ax = plt.subplots(1, 4, figsize=(6.6, 4.0), sharey=True, gridspec_kw={"wspace": 0.08})
order = list(sizes.index)[::-1]; ypos = {u: i for i, u in enumerate(order)}
for j, task in enumerate(("cn_vs_mci", "cn_vs_ci")):
    g = U[U.task == task].set_index("unit")
    for col, (v, lo, hi, scale, xl) in enumerate((("harm_diff", "harm_lo", "harm_hi", 100, "Harm-rate difference (points)"),
                                                  ("bacc_diff", "bacc_lo", "bacc_hi", 1, r"$\Delta$BAcc difference"))):
        a = ax[2 * j + col]
        for u, r in g.iterrows():
            y = ypos[u]; good = r[hi] < 0 if col == 0 else r[lo] > 0; bad = r[lo] > 0 if col == 0 else r[hi] < 0
            colr = "#2a6fdb" if good else ("#c0392b" if bad else "#555555")
            a.plot([scale * r[lo], scale * r[hi]], [y, y], color=colr, lw=0.9)
            a.plot(scale * r[v], y, "o", color=colr, ms=3)
        a.axvline(0, color="k", lw=0.6)
        m = scale * g[v].mean(); a.axvline(m, color="#2a6fdb", lw=0.8, ls="--")
        a.set_xlabel(xl); a.grid(axis="x", alpha=0.25, lw=0.4); a.spines[["top", "right"]].set_visible(False)
        a.set_title(("CN vs MCI" if task == "cn_vs_mci" else "CN vs CI") + (": harm" if col == 0 else r": $\Delta$BAcc"), fontsize=7.5)
ax[0].set_yticks(range(len(order))); ax[0].set_yticklabels([f"{code[u]} (n={sizes[u]})" for u in order], fontsize=6.5)
fig.text(0.5, -0.01, "SAAC minus full intercept recalibration per centre (k = 10; LR, RF, XGBoost; ADNI and OASIS-1 sources). "
         "Blue: favours SAAC; red: favours full recalibration (95% CI excludes 0); dashed: mean over centres.", ha="center", fontsize=6.5)
fig.savefig(f"{O}/fig_centre_forest.pdf", bbox_inches="tight"); fig.savefig(f"{O}/fig_centre_forest.png", dpi=200, bbox_inches="tight")
pd.Series(code).to_csv(f"{O}/centre_code_map_PRIVATE.csv")   # mapping kept locally, not published

# ---------------- reliability diagrams
R = pd.read_csv(f"{O}/Q_reliability_data.csv")
panels = [("cn_vs_mci", "NACC, CN vs MCI"), ("cn_vs_ci", "NACC, CN vs CI")]
fig, ax = plt.subplots(1, 2, figsize=(3.5, 2.05), sharey=True, gridspec_kw={"wspace": 0.1})
edges = np.linspace(0, 1, 11)
for a, (t, title) in zip(ax, panels):
    g = R[R.task == t]
    for mth in ("frozen", "full", "ridge Platt", "SAAC"):
        h = g[g.method == mth]; b = np.clip(np.digitize(h.p, edges) - 1, 0, 9)
        s = h.assign(b=b).groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
        s = s[s.n >= (5 if t.startswith("aarhus") else 30)]
        ece = float((np.abs(s.p - s.y) * s.n).sum() / s.n.sum())
        a.plot(s.p, s.y, "-o", color=C[mth], ms=2.5, lw=1.1, label=f"{LAB[mth]} (ECE {ece:.2f})")
    a.plot([0, 1], [0, 1], color="k", lw=0.5, ls=":"); a.set_xlim(0, 1); a.set_ylim(0, 1)
    a.set_title(title, fontsize=7.2); a.set_xlabel("Predicted probability"); a.grid(alpha=0.25, lw=0.4)
    a.spines[["top", "right"]].set_visible(False); a.legend(frameon=False, fontsize=5.2, loc="upper left", handlelength=1.2)
ax[0].set_ylabel("Observed proportion impaired")
fig.savefig(f"{O}/fig_reliability.pdf", bbox_inches="tight"); fig.savefig(f"{O}/fig_reliability.png", dpi=200, bbox_inches="tight")

# ---------------- NACC risk-coverage (supplement)
rc = pd.read_csv("results/nacc/A_risk_coverage_mean.csv")
fig, ax = plt.subplots(1, 4, figsize=(7.16, 2.1), sharey=True, gridspec_kw={"wspace": 0.1})
SC = {"SAAC": "#2a6fdb", "none": "#7f7f7f", "full (w=1)": "#e07b39", "fixed w=0.5": "#27ae60"}
for a, ((task, d), g) in zip(ax, rc.groupby(["task", "direction"])):
    for st, h in g.groupby("strategy"):
        h = h.sort_values("coverage"); a.plot(h.coverage, h.bacc, "-o", ms=2, lw=1, color=SC.get(st, None), label={"none": "Frozen", "full (w=1)": "Full", "fixed w=0.5": "Fixed w=0.5"}.get(st, st))
    a.set_title(f"{d}, {'CN vs CI' if task == 'cn_vs_ci' else 'CN vs MCI'}", fontsize=6.8); a.set_xlabel("Coverage"); a.invert_xaxis()
    a.grid(alpha=0.25, lw=0.4); a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("Balanced accuracy"); ax[0].legend(frameon=False, fontsize=6)
fig.savefig(f"{O}/figS_riskcov_nacc.pdf", bbox_inches="tight"); fig.savefig(f"{O}/figS_riskcov_nacc.png", dpi=200, bbox_inches="tight")
print("figures written")
