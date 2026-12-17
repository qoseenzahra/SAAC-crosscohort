"""SUPPLEMENTARY tables and figures (few-shot, conformal, selective prediction, feature
groups, target z-scoring / ComBat). The main-paper tables come from 03_report.py.

python scripts/04_supplementary_report.py results/cn_vs_ci [--primary TabICL-v1]
Writes <task folder>/report_supplementary/.
Statistics: participant-level bootstrap CIs; the generalisation gap is a PAIRED bootstrap
of AUC(internal CV, out-of-fold) - AUC(external) on the same target participants.
"""
import os
import argparse, glob, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def _md(df):
    """Markdown table; falls back to plain text when the optional 'tabulate' package is missing."""
    try:
        return df.to_markdown(index=False)
    except ImportError:
        return "```\n" + df.to_string(index=False) + "\n```"

from braintab_xc.metrics import bootstrap_auc, bootstrap_auc_diff, all_metrics
from braintab_xc.uncertainty import risk_coverage

ap = argparse.ArgumentParser(); ap.add_argument("res"); ap.add_argument("--primary", default=None)
a = ap.parse_args(); R = a.res; O = os.path.join(R, "report_supplementary"); os.makedirs(O, exist_ok=True)
names = {}
for line in open(f"{R}/cohorts.txt"):
    if line[:2] in ("A ", "B "):
        names[line[0]] = line.split("=")[1].split()[0]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": 300})
md = ["# BrainTab-XC report", ""]


def save(fig, n):
    fig.savefig(f"{O}/{n}.png")
    try:
        fig.savefig(f"{O}/{n}.pdf")
    except Exception as e:                      # noqa: BLE001 - PDF backend blocked on some PCs
        print(f"  (PDF skipped for {n}: {type(e).__name__})")
    plt.close(fig)


def latex(df, n, caption):
    with open(f"{O}/{n}.tex", "w") as f:
        f.write(df.to_latex(index=False, escape=True, caption=caption, label=f"tab:{n}",
                            column_format="l" * len(df.columns)).replace("\\toprule", "\\toprule").replace("\\begin{table}", "\\begin{table}[!htbp]\\centering\\small"))
    df.to_csv(f"{O}/{n}.csv", index=False)


# ---------- T1 internal vs external with paired generalisation gap -------------------
rows = []
for sn, tn in (("A", "B"), ("B", "A")):
    oof = pd.read_csv(f"{R}/E1_oof_{tn}.csv"); ext = pd.read_csv(f"{R}/E2_external_{sn}to{tn}_pred.csv")
    ada = pd.read_csv(f"{R}/S1_target_z_{sn}to{tn}_pred.csv"); y = oof["dx"].to_numpy()
    cbf = f"{R}/S2_combat_{sn}to{tn}_pred.csv"; cb = pd.read_csv(cbf) if os.path.exists(cbf) else None
    assert (ext["dx"].to_numpy() == y).all(), "row order of target cohort must match"
    for m in [c for c in oof.columns if c != "dx"]:
        ilo, ihi = bootstrap_auc(y, oof[m]); elo, ehi = bootstrap_auc(y, ext[m])
        d, dlo, dhi, p = bootstrap_auc_diff(y, oof[m], ext[m])
        mi, me, mad = all_metrics(y, oof[m]), all_metrics(y, ext[m]), all_metrics(y, ada[m])
        rows.append({"Direction": f"{names[sn]} to {names[tn]}", "Model": m,
                     "Internal AUC": f"{mi['auc']:.3f} [{ilo:.3f}, {ihi:.3f}]",
                     "External AUC": f"{me['auc']:.3f} [{elo:.3f}, {ehi:.3f}]",
                     "Gap": f"{d:+.3f} [{dlo:+.3f}, {dhi:+.3f}]", "p": f"{p:.3f}",
                     "Adapted AUC": f"{mad['auc']:.3f}",
                     "ComBat AUC": f"{all_metrics(y, cb[m])['auc']:.3f}" if cb is not None and m in cb else "-",
                     "ECE int/ext": f"{mi['ece']:.3f} / {me['ece']:.3f}",
                     "Cal. slope ext": f"{me['cal_slope']:.2f}", "CITL ext": f"{me['cal_itl']:+.2f}",
                     "_m": m, "_d": f"{sn}{tn}", "_i": mi["auc"], "_e": me["auc"], "_ilo": ilo, "_ihi": ihi, "_elo": elo, "_ehi": ehi})
T1 = pd.DataFrame(rows)
latex(T1[[c for c in T1 if not c.startswith("_")]], "T1_internal_vs_external",
      "Internal (repeated CV, out-of-fold) versus external discrimination and calibration on the same target participants. Gap: paired bootstrap of internal minus external AUC (95\\% CI, two-sided p).")
md += ["## Internal vs external", _md(T1[[c for c in T1 if not c.startswith("_")]]), ""]
models = list(dict.fromkeys(T1["_m"])); primary = a.primary if a.primary in models else models[0]

fig, axs = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
for ax, (dd, lab) in zip(axs, (("AB", f"{names['A']} → {names['B']}"), ("BA", f"{names['B']} → {names['A']}"))):
    t = T1[T1._d == dd]; x = np.arange(len(t))
    ax.errorbar(x - .12, t._i, yerr=[t._i - t._ilo, t._ihi - t._i], fmt="o", ms=4, capsize=2, label="internal CV (target)")
    ax.errorbar(x + .12, t._e, yerr=[t._e - t._elo, t._ehi - t._e], fmt="s", ms=4, capsize=2, label="external (source-trained)")
    ax.set_xticks(x, t._m, rotation=30); ax.set_title(lab); ax.axhline(.5, color="grey", lw=.6, ls=":")
axs[0].set_ylabel("AUC (95% CI)"); axs[0].legend(frameon=False, fontsize=7)
save(fig, "F1_internal_vs_external")

# ---------- T2 / F2 few-shot ---------------------------------------------------------
lab = {"source_only": "source only", "target_only": "target only (k)", "pooled": "source + k",
       "recal_intercept": "recalibrate intercept", "recal_platt": "recalibrate Platt"}
fig, axs = plt.subplots(2, 2, figsize=(7, 5), sharex=True)
t2 = []
for j, (sn, tn) in enumerate((("A", "B"), ("B", "A"))):
    F = pd.read_csv(f"{R}/S4_fewshot_{sn}to{tn}.csv"); F = F[F.strategy != "conformal_target_cal"]
    g = F.groupby(["model", "strategy", "k"])[["auc", "ece", "cal_itl"]].agg(["mean", "std"]).reset_index()
    g.columns = ["_".join(c).strip("_") for c in g.columns]
    g["Direction"] = f"{names[sn]} to {names[tn]}"; t2.append(g)
    so = g[(g.model == primary) & (g.strategy == "source_only")]
    for i, met in enumerate(("auc", "ece")):
        ax = axs[i, j]
        for s in ("target_only", "pooled", "recal_intercept", "recal_platt"):
            q = g[(g.model == primary) & (g.strategy == s)].sort_values("k")
            ax.errorbar(q.k, q[f"{met}_mean"], yerr=q[f"{met}_std"], marker="o", ms=3, capsize=2, label=lab[s])
        ax.axhline(so[f"{met}_mean"].iloc[0], color="k", ls="--", lw=.8, label="source only")
        ax.set_xscale("log"); ax.set_xticks([10, 25, 50, 100], ["10", "25", "50", "100"])
        ax.set_ylabel(met.upper()); axs[0, j].set_title(f"{names[sn]} → {names[tn]} ({primary})")
axs[1, 0].set_xlabel("labelled target participants k"); axs[1, 1].set_xlabel("labelled target participants k")
axs[0, 0].legend(frameon=False, fontsize=6.5); save(fig, "F2_fewshot")
T2 = pd.concat(t2); T2.round(3).to_csv(f"{O}/T2_fewshot_all.csv", index=False)
md += ["## Few-shot adaptation (mean over draws)", _md(T2[T2.model == primary].round(3)), ""]

# ---------- F3 reliability ------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(6, 2.8))
for ax, (sn, tn) in zip(axs, (("A", "B"), ("B", "A"))):
    oof = pd.read_csv(f"{R}/E1_oof_{tn}.csv"); ext = pd.read_csv(f"{R}/E2_external_{sn}to{tn}_pred.csv"); y = oof.dx.values
    for p, l in ((oof[primary].values, "internal CV"), (ext[primary].values, "external")):
        b = np.clip((p * 10).astype(int), 0, 9); xs, ys = [], []
        for k in range(10):
            if (b == k).sum() >= 5:
                xs.append(p[b == k].mean()); ys.append(y[b == k].mean())
        ax.plot(xs, ys, "o-", ms=3, label=l)
    ax.plot([0, 1], [0, 1], "k:", lw=.7); ax.set_xlabel("predicted probability"); ax.set_title(f"{names[sn]} → {names[tn]}")
axs[0].set_ylabel("observed CI fraction"); axs[0].legend(frameon=False, fontsize=7); save(fig, "F3_reliability")

# ---------- T3 / F4 conformal and abstention --------------------------------------------
t3 = []
for sn, tn in (("A", "B"), ("B", "A")):
    F = pd.read_csv(f"{R}/S4_fewshot_{sn}to{tn}.csv")
    s = F[F.strategy == "source_only"][["model"] + [c for c in F if c.startswith("cs_")]]
    s.columns = ["model"] + [c[3:] for c in s.columns[1:]]; s["calibration"] = "source (OOF)"; s["k"] = 0
    c = F[F.strategy == "conformal_target_cal"].groupby(["model", "k"])[[c for c in F if c.startswith("ct_")]].mean().reset_index()
    c.columns = ["model", "k"] + [x[3:] for x in c.columns[2:]]; c["calibration"] = "target (k)"
    u = pd.concat([s, c]); u["Direction"] = f"{names[sn]} to {names[tn]}"; t3.append(u)
T3 = pd.concat(t3)[["Direction", "model", "calibration", "k", "coverage", "coverage_0", "coverage_1",
                    "frac_confident", "frac_uncertain", "frac_insufficient", "acc_confident"]].round(3)
latex(T3[T3.model == primary], "T3_conformal", f"Class-conditional conformal sets (target 90\\% coverage) for {primary}: calibration on source out-of-fold predictions versus on k labelled target participants.")
md += ["## Conformal coverage and three-level abstention", _md(T3), ""]

fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.8))
for ax, (sn, tn) in zip(axs, (("A", "B"), ("B", "A"))):
    per = pd.read_csv(f"{R}/S5_uncertainty_{sn}to{tn}_per.csv"); y = per.dx.values; p = per[f"{primary}_p"].values
    for sc, l in ((-np.abs(p - .5), "confidence"), (per[f"{primary}_spread"].values, "ensemble spread"),
                  (per[f"{primary}_setsize"].values + 1e-3 * per[f"{primary}_spread"].values, "conformal set")):
        cov, risk, au = risk_coverage(y, p, sc); keep = cov >= 0.1   # <10% coverage: too few cases
        ax.plot(cov[keep], risk[keep], label=f"{l} (AURC {au:.3f})")
    ax.set_xlabel("coverage (fraction predicted)"); ax.set_title(f"{names[sn]} → {names[tn]}"); ax.invert_xaxis()
axs[0].set_ylabel("error rate"); axs[0].legend(frameon=False, fontsize=6.5); save(fig, "F4_risk_coverage")
U = pd.concat([pd.read_csv(f).assign(Direction=os.path.basename(f)[15:-4]) for f in sorted(glob.glob(f"{R}/S5_uncertainty_*to?.csv"))])
U.round(3).to_csv(f"{O}/T4_selective.csv", index=False); md += ["## Selective prediction", _md(U.round(3)), ""]

# ---------- T5 feature groups ---------------------------------------------------------
G = pd.concat([pd.read_csv(f).assign(Direction=os.path.basename(f)[10:-4]) for f in sorted(glob.glob(f"{R}/S6_groups_*.csv"))])
P = G.pivot_table(index=["group", "n_features"], columns=["Direction", "model"], values="auc").round(3)
P.to_csv(f"{O}/T5_groups.csv"); md += ["## Feature groups (external AUC)", _md(P.reset_index()), ""]
open(f"{O}/summary.md", "w").write("\n".join(md))
print("\n".join(md[:8])); print("report written to", O)
