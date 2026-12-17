"""Write the MiND macros, table and figure for both papers from the REAL results/mind outputs.

python fill_mind.py <results/mind dir> <MIND_BUILD_REPORT.txt> <paper dir> [<paper dir> ...]
Every number comes from MIND_external.csv, MIND_score_shift.csv, S4_fewshot_*_to_MiND.csv,
MIND_SUMMARY.txt and the aggregate build report. Nothing is typed by hand.
"""
import os, re, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RD, BUILD, PAPERS = sys.argv[1], sys.argv[2], sys.argv[3:]
E = pd.read_csv(f"{RD}/MIND_external.csv")
SH = pd.read_csv(f"{RD}/MIND_score_shift.csv") if os.path.exists(f"{RD}/MIND_score_shift.csv") else pd.DataFrame()
SUM = open(f"{RD}/MIND_SUMMARY.txt", encoding="utf-8").read()
BR = open(BUILD, encoding="utf-8").read()
DIRS = {"A": "ADNI -> MiND", "B": "OASIS1 -> MiND"}
NAME = {"LR": "LR", "RF": "RF", "XGB": "XGBoost", "XGBoost": "XGBoost", "TabM": "TabM", "TabICL": "TabICL", "TabICL-v1": "TabICL"}
MAIN = "E2 external (pure)"


def rng(v, fmt="{:.2f}", sign=False):
    v = np.asarray([x for x in v if np.isfinite(x)])
    if not len(v):
        return "n.e."
    f = (lambda x: ("+" if x >= 0 else "$-$") + fmt.format(abs(x))) if sign else (lambda x: fmt.format(x))
    lo, hi = v.min(), v.max()
    return f(lo) if f(lo) == f(hi) else (f"{f(lo)} to {f(hi)}" if sign else f"{f(lo)}--{f(hi)}")


m = re.search(r"MiND n = (\d+) \(CN (\d+), MCI (\d+)\)", SUM)
N, NCN, NCI = m.groups()
miss = re.search(r"features absent in MiND: (\d+)", SUM).group(1)
low = re.search(r"features with < 90% coverage: (\d+)", SUM).group(1)
a = re.search(r"age mean \(SD\), range: ([\d.]+) \(([\d.]+)\)", BR); fem = re.search(r"female %: ([\d.]+)", BR)
nsel = re.search(r"selected participants: (\d+) \| FreeSurfer finished: (\d+)", BR)
notal = "-notal-check" in BR

mac = dict(MindN=N, MindNcn=NCN, MindNci=NCI, MindPrev=f"{100*int(NCI)/int(N):.1f}\\%",
           MindAge=f"{a.group(1)} ({a.group(2)})", MindFemale=f"{float(fem.group(1)):.1f}\\%")
for k, d in DIRS.items():
    g = E[(E.direction == d) & (E.analysis == MAIN)]
    g4 = g[g.model != "TabM"]
    b = g.loc[g.auc.idxmax()]
    mac[f"MindAUC{k}"] = rng(g4.auc)
    mac[f"MindBest{k}"] = f"{NAME.get(b.model, b.model)} {b.auc:.3f} [{b.auc_lo:.3f}, {b.auc_hi:.3f}]"
    mac[f"MindBacc{k}"] = rng(g4.bacc); mac[f"MindBaccBest{k}"] = rng(g4.bacc_best_thr); mac[f"MindECE{k}"] = rng(g4.ece)
    t = g[g.model == "TabM"]
    mac[f"MindTabM{k}"] = f"AUC {t.auc.iloc[0]:.3f}" if len(t) else "n.a."
    s = SH[(SH.direction == d) & (SH.model != "TabM")] if len(SH) else SH
    mac[f"MindShift{k}"] = (rng(s.common_shift, sign=True) + f" logits (expected from prevalence {s.expected_shift_from_prevalence.iloc[0]:+.2f})".replace("-", "$-$")) if len(s) else "n.a."
    z = E[(E.direction == d) & (E.analysis == "S1 target z (adapted)") & (E.model != "TabM")]
    c = E[(E.direction == d) & (E.analysis == "S2 ComBat (adapted)") & (E.model != "TabM")]
    mac[f"MindZBacc{k}"] = rng(z.bacc); mac[f"MindCombatAUC{k}"] = rng(c.auc)
    src = "ADNI" if k == "A" else "OASIS1"; f = f"{RD}/S4_fewshot_{src}_to_MiND.csv"
    if os.path.exists(f):
        F0 = pd.read_csv(f); F = F0[(F0.strategy == "recal_intercept") & (F0.k == 25) & (F0.model != "TabM")]
        S0 = F0[(F0.strategy == "source_only") & (F0.model != "TabM")]
        mac[f"MindFew{k}"] = rng(F.groupby("model").bacc.mean()) if len(F) else "n.a."
        mac[f"MindFewSrc{k}"] = rng(S0.groupby("model").bacc.mean()) if len(S0) else "n.a."
        mac[f"MindFewECE{k}"] = (f"mean {S0.groupby('model').ece.mean().mean():.2f} $\\rightarrow$ {F.groupby('model').ece.mean().mean():.2f}") if len(F) else "n.a."
    else:
        mac[f"MindFew{k}"] = mac[f"MindFewSrc{k}"] = mac[f"MindFewECE{k}"] = "n.a."
sent = (f"All {N} analysed MiND participants ({NCN} CN, {NCI} MCI) were inside the frozen age range"
        + (f" (FreeSurfer finished for {nsel.group(2)} of {nsel.group(1)} selected)" if nsel and nsel.group(1) != nsel.group(2) else "")
        + ("; all 150 frozen features were available, none below 90\\% coverage" if miss == "0" and low == "0" else f"; {miss} of the 150 frozen features were absent in MiND and {low} had less than 90\\% coverage")
        + ("; one scan was processed with \\texttt{-notal-check}." if notal else "."))
mac["MindSentence"] = sent

# table
rows = []
for k, d in DIRS.items():
    g = E[(E.direction == d) & (E.analysis == MAIN)]
    for i, r in enumerate(g.itertuples()):
        lab = d.replace(" -> ", "$\\rightarrow$").replace("OASIS1", "OASIS-1") if i == 0 else ""
        rows.append(f"{lab} & {NAME.get(r.model, r.model)} & {r.auc:.3f} [{r.auc_lo:.3f}, {r.auc_hi:.3f}] & {r.bacc:.3f} & "
                    f"{r.bacc_best_thr:.3f} & {r.sens:.2f} / {r.spec:.2f} & {r.ece:.3f} & {r.cal_itl:+.2f}\\\\".replace("+-", "$-$").replace(" -", " $-$"))
    rows.append("\\midrule")
rows = rows[:-1]
tab = ("\\begin{table*}[!t]\\centering\\caption{MiND (independent third cohort): pure external validation of the frozen models, "
       f"CN vs MCI, $n={N}$ ({NCN} CN, {NCI} MCI), 95\\% bootstrap CIs.}}\\label{{tab:mind}}\n\\footnotesize\\setlength{{\\tabcolsep}}{{4pt}}\n"
       "\\begin{tabular}{llcccccc}\\toprule\nDirection & Model & External AUC & Bal. acc. (frozen thr.) & Bal. acc. (best thr.) & Sens. / Spec. & ECE & Cal. intercept\\\\\\midrule\n"
       + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\\\[2pt]\n\\footnotesize Frozen threshold = CI prevalence of the source cohort. "
       "Best threshold is an oracle on MiND, descriptive only.\n\\end{table*}\n")

# compact table (single-column LNCS)
srows = []
for k, d in DIRS.items():
    g = E[(E.direction == d) & (E.analysis == MAIN)]
    for i, r in enumerate(g.itertuples()):
        lab = d.replace(" -> MiND", "").replace("OASIS1", "OASIS-1") if i == 0 else ""
        srows.append(f"{lab} & {NAME.get(r.model, r.model)} & {r.auc:.3f} [{r.auc_lo:.2f}, {r.auc_hi:.2f}] & {r.bacc:.2f} & {r.bacc_best_thr:.2f} & {r.ece:.2f}\\\\")
    srows.append("\\midrule")
srows = srows[:-1]
stab = ("\\begin{table}[t]\\centering\\caption{MiND (independent 3T cohort, " + f"$n={N}$: {NCN} CN, {NCI} MCI" + "): frozen models trained on ADNI or OASIS-1, applied unchanged. "
        "BA: balanced accuracy at the frozen threshold and at the best (oracle) threshold.}\\label{tab:mind}\n\\scriptsize\\setlength{\\tabcolsep}{4pt}\n"
        "\\begin{tabular}{llcccc}\\toprule\nSource & Model & AUC [95\\% CI] & BA frozen & BA best & ECE\\\\\\midrule\n" + "\n".join(srows) +
        "\n\\bottomrule\\end{tabular}\n\\end{table}\n")

# figure
fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.2), sharey=False)
cols = {"A": "#932480", "B": "#B07D2B"}
for k, d in DIRS.items():
    g = E[(E.direction == d) & (E.analysis == MAIN)].reset_index(drop=True)
    x = np.arange(len(g)) + (-0.17 if k == "A" else 0.17)
    lab = d.split(" ->")[0].replace("OASIS1", "OASIS-1") + "-trained"
    axs[0].errorbar(x, g.auc, yerr=[g.auc - g.auc_lo, g.auc_hi - g.auc], fmt="s", ms=3.5, color=cols[k], lw=0.8, capsize=1.5, label=lab)
    axs[1].scatter(x, g.bacc, marker="o", s=12, color=cols[k], label=lab)
    axs[1].scatter(x, g.bacc_best_thr, marker="^", s=12, facecolors="none", edgecolors=cols[k])
    names = [NAME.get(mm, mm).replace("XGBoost", "XGB") for mm in g.model]
for ax, t in zip(axs, ["External AUC", "Balanced accuracy"]):
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=45, fontsize=6); ax.axhline(0.5, color="#999", lw=0.5, ls="--")
    ax.set_title(t, fontsize=7); ax.tick_params(labelsize=6); ax.spines[["top", "right"]].set_visible(False)
axs[0].legend(fontsize=5.5, frameon=False, loc="lower left")
axs[1].text(0.02, 0.98, "o frozen thr.   △ best thr.", transform=axs[1].transAxes, fontsize=5.5, va="top")
fig.tight_layout()

for P in PAPERS:
    os.makedirs(f"{P}/generated", exist_ok=True); os.makedirs(f"{P}/figures", exist_ok=True)
    with open(f"{P}/generated/mind_macros.tex", "w") as fh:
        fh.write("% written by fill_mind.py from results/mind (real run)\n")
        for kk, v in mac.items():
            fh.write(f"\\renewcommand{{\\{kk}}}{{{v}}}\n")
    open(f"{P}/generated/mind_table.tex", "w").write(tab); open(f"{P}/generated/mind_table_small.tex", "w").write(stab)
    fig.savefig(f"{P}/figures/fig_mind.pdf", bbox_inches="tight"); fig.savefig(f"{P}/figures/fig_mind.png", dpi=300, bbox_inches="tight")
for kk, v in mac.items():
    print(kk, "=", v)
