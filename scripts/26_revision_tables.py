"""Write LaTeX tables for the revision from results/revision/*.csv (no number typed by hand)."""
import pandas as pd, numpy as np, os, sys
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
O = "results/revision"; os.makedirs(f"{O}/tex", exist_ok=True)
S = pd.read_csv(f"{O}/R1_summary.csv"); P = pd.read_csv(f"{O}/R1_paired.csv")
G = [("development", "cn_vs_ci", "Dev.\\ CI"), ("development", "cn_vs_mci", "Dev.\\ MCI"), ("Aarhus (held out)", "cn_vs_mci", "Aarhus"),
     ("NACC (held out)", "cn_vs_mci", "NACC MCI"), ("NACC (held out)", "cn_vs_ci", "NACC CI")]
ROWS = [("SAAC", "SAAC (proposed)"), ("SAAC: probability only", "\\quad probability shift only"), ("SAAC: threshold only", "\\quad threshold shift only"),
        ("full (w=1)", "Full intercept"), ("full: probability only", "\\quad probability shift only"), ("full: threshold only", "\\quad threshold shift only"),
        ("fixed w=0.5", "Fixed $w=0.5$"), ("Bayes intercept, prior sd 0.5", "Bayes intercept, $\\sigma_0=0.5$"), ("Bayes intercept, prior sd 1", "Bayes intercept, $\\sigma_0=1$"),
        ("Platt (ML)", "Platt (ML)"), ("Platt (ridge)", "Platt (ridge)"), ("Bayes Platt (Laplace)", "Bayesian Platt"), ("label-shift EM (unlabelled)", "Label-shift EM$^{a}$")]
f = lambda x: f"{x:+.3f}".replace("0.", ".")
L = []
for st, lab in ROWS:
    cells = []
    for c, t, _ in G:
        r = S[(S.cohort == c) & (S.task == t) & (S.strategy == st)].iloc[0]
        cells.append(f"{100*r.harm:.1f} & {f(r.d_bacc)} & {f(r.d_brier)}")
    L.append(f"{lab} & " + " & ".join(cells) + "\\\\" + ("\\midrule" if st in ("SAAC: threshold only", "full: threshold only") else ""))
open(f"{O}/tex/tab_comparators_rows.tex", "w").write("\n".join(L) + "\n")
# paired
CMP = [("full (w=1)", "full"), ("fixed w=0.5", "$w=0.5$"), ("Bayes intercept, prior sd 1", "Bayes, $\\sigma_0=1$"), ("Platt (ridge)", "Platt (ridge)"), ("Bayes Platt (Laplace)", "Bayes. Platt")]
L = []
for st, lab in CMP:
    cells = []
    for c, t, _ in G:
        r = P[(P.cohort == c) & (P.task == t) & (P.comparison == f"SAAC - {st}")].iloc[0]
        sig = lambda lo, hi: "$^{*}$" if (lo > 0 or hi < 0) else ""
        cells.append(f"{100*r.harm:+.1f}{sig(r.harm_lo, r.harm_hi)} & {f(r.bacc)}{sig(r.bacc_lo, r.bacc_hi)}")
    L.append(f"{lab} & " + " & ".join(cells) + "\\\\")
open(f"{O}/tex/tab_paired_rows.tex", "w").write("\n".join(L) + "\n")
print(open(f"{O}/tex/tab_comparators_rows.tex").read()); print(open(f"{O}/tex/tab_paired_rows.tex").read())

# ---- frozen held-out performance with full calibration (Aarhus, NACC)
F = pd.read_csv(f"{O}/R1_frozen_calibration.csv")
tic = f"{O}/R7_tabicl_nacc_frozen.csv"
if os.path.exists(tic):
    F = pd.concat([F, pd.read_csv(tic)], ignore_index=True)
F = F[F.direction.str.contains("NACC|Aarhus")]
nm = {"LR": "LR", "RF": "RF", "XGBoost": "XGBoost", "TabICL-v1": "TabICL"}
L = []; last = None
for (task, tgt), g in F.assign(tgt=F.direction.str.split(" -> ").str[1]).groupby(["task", "tgt"], sort=False):
    pass
order = [("cn_vs_mci", "Aarhus", "Aarhus, CN vs MCI"), ("cn_vs_mci", "NACC", "NACC, CN vs MCI"), ("cn_vs_ci", "NACC", "NACC, CN vs CI")]
for task, tgt, lab in order:
    g = F[(F.task == task) & F.direction.str.endswith(tgt)]
    first = True
    for src in ("ADNI", "OASIS1"):
        for m in ("LR", "RF", "XGBoost", "TabICL-v1"):
            r = g[(g.direction == f"{src} -> {tgt}") & (g.model == m)]
            if not len(r):
                continue
            r = r.iloc[0]; dag = "$^{\\ddagger}$" if (tgt == "NACC" and m == "TabICL-v1") else ""
            L.append(f"{lab if first else ''} & {'ADNI' if src == 'ADNI' else 'OASIS-1'} & {nm[m]}{dag} & {r.auc:.3f} [{r.auc_lo:.2f}, {r.auc_hi:.2f}] & {r.bacc:.3f} & {r.brier:.3f} & {r.ece:.3f} & ${r.cal_itl:+.2f}$ & {r.cal_slope:.2f}\\\\")
            first = False
    L[-1] += "\\midrule" if tgt != "NACC" or task != "cn_vs_ci" else ""
open(f"{O}/tex/tab_frozen_rows.tex", "w").write("\n".join(L) + "\n")

# ---- NACC centre / vendor
rows = []
for unit, fn in (("centre", "R2_centre_summary.csv"), ("vendor", "R2_vendor_summary.csv")):
    if not os.path.exists(f"{O}/{fn}"):
        continue
    Su = pd.read_csv(f"{O}/{fn}")
    for st, lab in (("SAAC", "SAAC"), ("full (w=1)", "Full intercept"), ("fixed w=0.5", "Fixed $w=0.5$"), ("Bayes intercept, prior sd 1", "Bayes intercept, $\\sigma_0=1$"),
                    ("Platt (ridge)", "Platt (ridge)"), ("Bayes Platt (Laplace)", "Bayesian Platt")):
        cells = []
        for t in ("cn_vs_mci", "cn_vs_ci"):
            r = Su[(Su.task == t) & (Su.strategy == st)].iloc[0]
            cells.append(f"{100*r.harm:.1f} [{100*r.harm_lo:.1f}, {100*r.harm_hi:.1f}] & {f(r.d_bacc)} & {f(r.d_brier)}")
        rows.append((unit, lab, cells))
L = []
for unit in ("centre", "vendor"):
    rr = [r for r in rows if r[0] == unit]
    for i, (_, lab, cells) in enumerate(rr):
        L.append(f"{'By centre' if unit == 'centre' else 'By vendor'} & {lab} & " + " & ".join(cells) + "\\\\" if i == 0 else f" & {lab} & " + " & ".join(cells) + "\\\\")
    if rr and unit == "centre":
        L[-1] += "\\midrule"
open(f"{O}/tex/tab_centre_rows.tex", "w").write("\n".join(L) + "\n")
print(open(f"{O}/tex/tab_frozen_rows.tex").read()); print(open(f"{O}/tex/tab_centre_rows.tex").read())
