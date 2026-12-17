"""MiND (third, independent cohort): pure external validation of the FROZEN models.

Nothing is retuned. The frozen joint protocol (features, preprocessing, model settings,
threshold rule = source CI prevalence) is verified first, together with the code hashes.
Each source cohort (ADNI, OASIS-1) is used as a whole to train the frozen models, which
are applied once, unchanged, to MiND. Task: CN vs CI (MiND CI = MCI only).

Main (pure external, E2-MiND): AUC, balanced accuracy, sensitivity, specificity, Brier,
ECE, calibration slope and intercept, bootstrap 95% CIs; balanced accuracy at the best
threshold (oracle, descriptive only); common logit shift of the scores vs the source
out-of-fold scores (same definition as E10).
Separate track (adaptation, reported apart): S1 target z-scoring and S2 ComBat (label-free) and S4
few-shot recalibration on a fixed adaptation pool, evaluated on the held-out half only.

Interim runs are allowed while FreeSurfer is still running: n is reported in every file.

python scripts/09_external_mind.py            (XC_MIND_FEWSHOT=0 skips the few-shot part)
"""
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, pandas as pd, yaml
from sklearn.metrics import roc_curve

from braintab_xc import protocol as pc, evaluate as ev
from braintab_xc.models import available
from braintab_xc.metrics import bootstrap_metrics
from braintab_xc.calibrate import logit
from braintab_xc.tasks import make_task

PREP = dict(transform="w")
NBOOT = int(os.environ.get("XC_NBOOT", "2000"))


def best_bacc(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max((tpr + 1 - fpr) / 2))


def main():
    P0 = yaml.safe_load(open("configs/paths.yaml")); res = P0["out"]
    A_path, B_path, M_path = P0["adni"], "data/oasis1.csv", "data/mind.csv"
    pc.verify_source(f"{res}/protocol_source", ROOT)                 # stops if frozen code changed
    P = pc.verify(f"{res}/protocol", {"A": A_path, "B": B_path})     # stops if protocol/data changed
    feats, models, (lo, hi) = P["features"], available(P["main_models"]), P["age_range"]
    out = f"{res}/mind"; os.makedirs(out, exist_ok=True)

    D = {}
    for k, path in (("ADNI", A_path), ("OASIS1", B_path), ("MiND", M_path)):
        d = make_task(pd.read_csv(path), "cn_vs_ci")
        D[k] = d[(d.age >= lo) & (d.age <= hi)].reset_index(drop=True)
    M = D["MiND"].copy(); y = M.dx.to_numpy()
    miss = [f for f in feats if f not in M]
    for f in miss:
        M[f] = np.nan                                               # imputed with the SOURCE median
    cov = M[feats].notna().mean()
    L = [f"MiND EXTERNAL VALIDATION - frozen protocol {P['fingerprint'][:12]}, {len(feats)} features, models {models}",
         f"MiND n = {len(M)} (CN {int((y == 0).sum())}, MCI {int((y == 1).sum())}) within the frozen age range {lo:.1f}-{hi:.1f}",
         f"features absent in MiND: {len(miss)} {miss[:10]} | features with < 90% coverage: {int((cov < 0.9).sum())}"]
    print("\n".join(L), flush=True)

    rows, shifts, preds = [], [], {}
    oof_file = {"ADNI": f"{res}/cn_vs_ci/E1_oof_A.csv", "OASIS1": f"{res}/cn_vs_ci/E1_oof_B.csv"}
    for src in ("ADNI", "OASIS1"):
        S = D[src]; thr = float(S.dx.mean())
        t0 = time.time(); Pr = ev.external(S, M, feats, models, PREP)
        soof = pd.read_csv(oof_file[src]) if os.path.exists(oof_file[src]) else None
        for m in models:
            p = Pr[m]; preds[f"{src}|{m}"] = p
            r = dict(direction=f"{src} -> MiND", model=m, analysis="E2 external (pure)", n=len(y),
                     **bootstrap_metrics(y, p, thr, n=NBOOT), bacc_best_thr=best_bacc(y, p))
            rows.append(r)
            if soof is not None and len(soof) == len(S):
                ls, lt, ys = logit(soof[m].to_numpy()), logit(p), soof.dx.to_numpy()
                s_cn = lt[y == 0].mean() - ls[ys == 0].mean(); s_ci = lt[y == 1].mean() - ls[ys == 1].mean()
                shifts.append(dict(direction=f"{src} -> MiND", model=m, logit_shift_cn=s_cn, logit_shift_ci=s_ci,
                                   common_shift=(s_cn + s_ci) / 2,
                                   expected_shift_from_prevalence=float(logit(y.mean()) - logit(S.dx.mean()))))
        # S1 target z-scoring and S2 ComBat (label-free adaptation, separate track)
        for lab, how in (("S1 target z (adapted)", True), ("S2 ComBat (adapted)", "combat")):
            Pz = ev.external(S, M, feats, models, PREP, target_adapt=how)
            for m in models:
                rows.append(dict(direction=f"{src} -> MiND", model=m, analysis=lab, n=len(y),
                                 **bootstrap_metrics(y, Pz[m], thr, n=NBOOT), bacc_best_thr=best_bacc(y, Pz[m])))
        print(f"{src} -> MiND done in {(time.time()-t0)/60:.1f} min", flush=True)
        R = pd.DataFrame(rows); R.to_csv(f"{out}/MIND_external.csv", index=False)
    pd.DataFrame(preds).assign(dx=y, subject=M.subject.to_numpy()).to_csv(f"{out}/MIND_external_pred.csv", index=False)
    Sh = pd.DataFrame(shifts); Sh.to_csv(f"{out}/MIND_score_shift.csv", index=False)

    cols = ["auc", "auc_lo", "auc_hi", "bacc", "bacc_best_thr", "sens", "spec", "ece", "cal_slope", "cal_itl"]
    for lab in ("E2 external (pure)", "S1 target z (adapted)", "S2 ComBat (adapted)"):
        L += [f"\n{lab}:", R[R.analysis == lab][["direction", "model"] + cols].round(3).to_string(index=False)]
    if len(Sh):
        L += ["\nScore shift (logit units; MiND vs source out-of-fold):", Sh.round(2).to_string(index=False)]
    open(f"{out}/MIND_SUMMARY.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")

    if os.environ.get("XC_MIND_FEWSHOT", "1") == "1" and (y == 1).sum() >= 12:
        ks = tuple(int(k) for k in os.environ.get("XC_MIND_KS", "10,25").split(","))
        for src in ("ADNI", "OASIS1"):
            f = f"{out}/S4_fewshot_{src}_to_MiND.csv"
            fs = ev.fewshot(D[src], M, feats, models, PREP, ks=ks, draws=int(os.environ.get("XC_DRAWS", "10")))
            fs.assign(n_target=len(M)).to_csv(f, index=False)
            g = fs[fs.strategy.isin(["source_only", "recal_intercept", "recal_platt", "pooled"])]
            g = g.groupby(["model", "strategy", "k"])[["auc", "bacc", "ece"]].mean().round(3)
            L += [f"\nS4 few-shot {src} -> MiND (adapted; held-out half of MiND; mean over draws):", g.to_string()]
            open(f"{out}/MIND_SUMMARY.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print("\nMIND DONE ->", f"{out}/MIND_SUMMARY.txt")


if __name__ == "__main__":
    main()
