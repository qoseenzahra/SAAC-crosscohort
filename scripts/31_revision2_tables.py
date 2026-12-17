"""REVISION 2: LaTeX rows from results/revision2/*.csv (no number typed by hand)."""
import os, pandas as pd, numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
O = "results/revision2"; os.makedirs(f"{O}/tex", exist_ok=True)
S = pd.read_csv(f"{O}/Q_summary.csv"); P = pd.read_csv(f"{O}/Q_paired.csv")
f3 = lambda x: f"{x:+.3f}".replace("0.", ".")
sig = lambda lo, hi: "$^{*}$" if (lo > 1e-12 or hi < -1e-12) else ""
G = [("development | cn_vs_ci", "Dev. CI"), ("development | cn_vs_mci", "Dev. MCI"), ("Aarhus | cn_vs_mci", "Aarhus"),
     ("NACC pooled | cn_vs_mci", "NACC MCI"), ("NACC pooled | cn_vs_ci", "NACC CI"), ("NACC centres | cn_vs_mci", "Centers MCI"), ("NACC centres | cn_vs_ci", "Centers CI")]
# paired table (default rules), new uncertainty
L = []
for comp, lab in (("full", "Full intercept"), ("w=0.5", "Fixed $w=0.5$"), ("ridge Platt", "Ridge Platt"), ("Bayes Platt", "Bayesian Platt")):
    cells = []
    for g, _ in G:
        r = P[(P.group == g) & (P.rule == "default") & (P.comparison == f"SAAC - {comp}")].iloc[0]
        cells.append(f"{100*r['harm0.02']:+.1f}{sig(r['harm0.02_lo'], r['harm0.02_hi'])} & {f3(r.d_bacc)}{sig(r.d_bacc_lo, r.d_bacc_hi)}")
    L.append(f"{lab} & " + " & ".join(cells) + "\\\\")
open(f"{O}/tex/paired_rows.tex", "w").write("\n".join(L) + "\n")
# identical threshold rules (supplement): harm % for each probability method under each rule
RU = [("source prevalence", "$\\pi_s$"), ("reference prevalence", "$\\hat\\pi_t$"), ("SAAC rule", "$\\tau'$")]
GG = [("Aarhus | cn_vs_mci", "Aarhus"), ("NACC pooled | cn_vs_mci", "NACC MCI"), ("NACC pooled | cn_vs_ci", "NACC CI"), ("NACC centres | cn_vs_mci", "Centers MCI"), ("NACC centres | cn_vs_ci", "Centers CI")]
L = []
for pm, lab in (("SAAC", "SAAC"), ("full", "Full intercept"), ("ridge Platt", "Ridge Platt"), ("Bayes Platt", "Bayesian Platt"), ("frozen", "Frozen (threshold only)")):
    cells = []
    for g, _ in GG:
        for rn, _ in RU:
            r = S[(S.group == g) & (S.prob == pm) & (S.rule == rn)].iloc[0]
            cells.append(f"{100*r['harm0.02']:.1f}")
    L.append(f"{lab} & " + " & ".join(cells) + "\\\\")
open(f"{O}/tex/identical_rules_rows.tex", "w").write("\n".join(L) + "\n")
# harm thresholds with counts (supplement)
L = []
for g, glab in GG:
    for i, (pm, lab) in enumerate((("SAAC", "SAAC"), ("full", "Full intercept"), ("w=0.5", "Fixed $w=0.5$"), ("ridge Platt", "Ridge Platt"), ("Bayes Platt", "Bayesian Platt"))):
        r = S[(S.group == g) & (S.prob == pm) & (S.rule == "default")].iloc[0]
        cells = [f"{int(r[f'harm{h}_events'])}/{int(r[f'harm{h}_N'])} ({100*r[f'harm{h}']:.1f})" for h in (0.01, 0.02, 0.05)]
        L.append(f"{glab if i == 0 else ''} & {lab} & " + " & ".join(cells) + "\\\\" + ("\\midrule" if i == 4 and g != GG[-1][0] else ""))
open(f"{O}/tex/harm_thresholds_rows.tex", "w").write("\n".join(L) + "\n")
for fn in ("paired_rows", "identical_rules_rows", "harm_thresholds_rows"):
    print(fn); print(open(f"{O}/tex/{fn}.tex").read())
