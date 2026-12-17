"""REVISION 2: Figure 1 redrawn around the method (frozen model, label-free shift, few-shot recalibration, adaptive
weight, centre-level evaluation). Data panels use existing outputs only."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
plt.rcParams.update({"font.size": 6.8, "font.family": "serif", "axes.linewidth": 0.6})
BL, OR, GR, PU = "#2a6fdb", "#e07b39", "#7f7f7f", "#8e44ad"
fig = plt.figure(figsize=(7.16, 2.75))
xs = [0.005, 0.205, 0.405, 0.605, 0.805]; W = 0.19
titles = ["1  Frozen models", "2  Label-free shift", "3  Few-shot estimate", "4  Adaptive shrinkage", "5  Evaluation"]
bg = fig.add_axes([0, 0, 1, 1]); bg.axis("off"); bg.set_xlim(0, 1); bg.set_ylim(0, 1); bg.set_zorder(-1)
for x, t in zip(xs, titles):
    bg.add_patch(FancyBboxPatch((x, 0.03), W, 0.92, boxstyle="round,pad=0.004,rounding_size=0.012", fc="#f6f8fb", ec="#c9d3e0", lw=0.7))
    bg.text(x + 0.008, 0.905, t, fontsize=7.2, fontweight="bold", color="#1f3b63")
for x in xs[:-1]:
    bg.add_patch(FancyArrowPatch((x + W - 0.002, 0.5), (x + W + 0.017, 0.5), arrowstyle="-|>", mutation_scale=8, color="#1f3b63", lw=0.9))

# 1 frozen models
ax = fig.add_axes([xs[0] + 0.01, 0.07, W - 0.02, 0.8]); ax.axis("off")
ax.text(0.5, 0.92, "Development cohorts\nADNI, OASIS-1, MiND", ha="center", va="top", fontsize=6.6)
ax.text(0.5, 0.66, "150 FreeSurfer measures\nW-scores vs source CN", ha="center", va="top", fontsize=6.3, color="#333")
for i, m in enumerate(["LR", "RF", "XGBoost", "TabM", "TabICL"]):
    cx = [0.18, 0.5, 0.82, 0.34, 0.66][i]; cy = [0.42, 0.42, 0.42, 0.28, 0.28][i]
    ax.add_patch(FancyBboxPatch((cx - 0.14, cy - 0.05), 0.28, 0.1, boxstyle="round,pad=0.01", fc="white", ec="#1f3b63", lw=0.6))
    ax.text(cx, cy, m, ha="center", va="center", fontsize=5.6)
ax.text(0.5, 0.15, "protocol + code hashed\nbefore any external result", ha="center", va="top", fontsize=6.0, style="italic")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)

# 2 label-free shift: real scores (ADNI-trained LR, NACC CN vs CI)
z = np.load("results/nacc/cache/cn_vs_ci_ADNI_NACC_LR.npz"); lam, lam_s = np.clip(z["lam"], -8, 8), np.clip(z["lam_s"], -8, 8)
ax = fig.add_axes([xs[1] + 0.02, 0.3, W - 0.035, 0.45])
bins = np.linspace(-8, 8, 33)
ax.hist(lam_s, bins, density=True, color=GR, alpha=0.55, label="source (OOF)")
ax.hist(lam, bins, density=True, color=BL, alpha=0.55, label="target, unlabelled")
k = lam.mean() - lam_s.mean(); ax.set_ylim(0, ax.get_ylim()[1] * 1.45); y0 = ax.get_ylim()[1] * 0.62
ax.annotate("", xy=(lam.mean(), y0), xytext=(lam_s.mean(), y0), arrowprops=dict(arrowstyle="->", lw=0.9))
ax.text(lam.mean() + 0.4, y0, rf"$\kappa_U$ = {k:+.1f}", ha="left", va="center", fontsize=6.3)
ax.set_yticks([]); ax.set_xlabel(r"frozen score $\lambda$", fontsize=6.2); ax.legend(frameon=False, fontsize=5.2, loc="upper left", bbox_to_anchor=(-0.02, 1.0))
ax.spines[["top", "right", "left"]].set_visible(False)
fig.text(xs[1] + 0.01, 0.055, "Evidence of a possible need\nto adapt, not proof of it", fontsize=5.8, style="italic")

# 3 few-shot estimate: real draws, ADNI-trained LR on NACC CN vs CI
import sys; sys.path.insert(0, "."); sys.path.insert(0, "scripts"); sys.argv = ["x", "NONE"]
import importlib.util
sp = importlib.util.spec_from_file_location("rev", "scripts/25b_revision.py"); rv = importlib.util.module_from_spec(sp); sp.loader.exec_module(rv)
from braintab_xc.evaluate import target_split, draw_k
from saac_lib import fit_intercept
T = rv.td(rv.raw["NACC"], "cn_vs_ci"); yT = T.dx.to_numpy(); pool, test = target_split(T)
ax = fig.add_axes([xs[2] + 0.06, 0.3, W - 0.075, 0.5])
allR = np.arange(len(T)); a_all, _ = fit_intercept(lam[pool], yT[pool])
for kk, off in ((10, -0.15), (25, 0.15)):
    for d in range(10):
        R = draw_k(T, pool, kk, d); a_, se2_ = fit_intercept(lam[R], yT[R])
        xpos = (0 if kk == 10 else 1) + off * 0 + (d - 4.5) * 0.06
        ax.errorbar(xpos, a_, yerr=1.96 * np.sqrt(se2_), fmt="o", color=OR if kk == 10 else "#b35a1f", ms=2, lw=0.6, capsize=0)
ax.axhline(a_all, color=GR, lw=0.7, ls=":"); ax.text(1.5, a_all + 0.25, "pool", fontsize=5.3, va="bottom", ha="center", color=GR)
ax.set_xticks([0, 1]); ax.set_xticklabels(["k=10", "k=25"]); ax.set_xlim(-0.6, 1.75)
ax.set_ylabel(r"$\hat a\ \pm$ 1.96 SE", fontsize=6.2)
ax.spines[["top", "right"]].set_visible(False)
fig.text(xs[2] + 0.01, 0.055, "10 reference draws per k\n(ADNI$\\rightarrow$NACC, LR)", fontsize=5.8, style="italic")

# 4 shrinkage weight
ax = fig.add_axes([xs[3] + 0.06, 0.3, W - 0.075, 0.5])
se2 = np.logspace(-2, 1.3, 200)
for kap, c in ((0.3, "#9ab8ec"), (1.0, BL), (3.0, "#123e8a")):
    ax.plot(se2, kap ** 2 / (kap ** 2 + se2), color=c, lw=1.1, label=rf"$|\kappa_U|$={kap:g}")
ax.set_xscale("log"); ax.set_ylim(0, 1.02); ax.set_xlabel(r"$\widehat{\mathrm{SE}}^2$", fontsize=6.2, labelpad=1); ax.set_ylabel("weight $w$", fontsize=6.2)
ax.legend(frameon=False, fontsize=5.3, loc="lower left"); ax.spines[["top", "right"]].set_visible(False)
fig.text(xs[3] + 0.01, 0.055, "Probability and threshold\nshifts both scaled by $w$", fontsize=5.8, style="italic")

# 5 evaluation: centre-level harm (post hoc), from results
S = pd.read_csv("results/revision2/Q_summary.csv"); S = S[(S.rule == "default") & S.group.str.startswith("NACC centres")]
ax = fig.add_axes([xs[4] + 0.06, 0.3, W - 0.075, 0.5])
lab = {"full": "Full", "ridge Platt": "Ridge\nPlatt", "SAAC": "SAAC"}
for j, task in enumerate(("cn_vs_mci", "cn_vs_ci")):
    g = S[S.group.str.endswith(task)].set_index("prob")
    for i, m in enumerate(["full", "ridge Platt", "SAAC"]):
        v = 100 * g.loc[m, "harm0.02"]; ax.bar(i + 0.38 * j - 0.19, v, 0.36, color=[OR, PU, BL][i], alpha=1 if j == 0 else 0.55)
ax.set_xticks(range(3)); ax.set_xticklabels([lab[m] for m in ["full", "ridge Platt", "SAAC"]], fontsize=5.6)
ax.set_ylabel("harm rate (%)", fontsize=6.2); ax.spines[["top", "right"]].set_visible(False)
ax.set_title("dark: CN vs MCI\nlight: CN vs CI", fontsize=5.3, pad=2)
fig.text(xs[4] + 0.01, 0.055, "NACC centres as targets\n(post hoc analysis)", fontsize=5.8, style="italic")
fig.savefig("results/revision2/fig1_saac.pdf"); fig.savefig("results/revision2/fig1_saac.png", dpi=220); print("ok", round(k, 2))
