"""ADNI internal validation under the frozen source protocol (no external data involved).

python scripts/05_adni_internal.py   -> results/adni_internal/
5-fold x 3 repeated stratified CV (seed 2026, identical to evaluate.internal_cv); imputation and
W-scores fitted inside each training fold; threshold = CI prevalence of the training fold.
Primary task CN vs CI, secondary CN vs dementia. RESUMABLE: every (task, split, model) result is
saved as soon as it is computed, so a stopped run continues where it stopped.
Only frozen library functions are called (evaluate.Prep, evaluate.fit_predict); nothing frozen is edited.
"""
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, pandas as pd, yaml
from sklearn.model_selection import RepeatedStratifiedKFold
from braintab_xc import protocol as pc, evaluate as ev
from braintab_xc.models import available
from braintab_xc.tasks import make_task
from braintab_xc.metrics import all_metrics, bootstrap_metrics

P_ = yaml.safe_load(open("configs/paths.yaml"))
SP = pc.verify_source(os.path.join(P_["out"], "protocol_source"), ROOT)
if SP is None:
    sys.exit("freeze the source protocol first (FREEZE_ADNI_PROTOCOL.bat)")
if pc.sha256_file(P_["adni"]) != SP["source_data"]["sha256"]:
    sys.exit("data/adni.csv differs from the frozen file")
out = os.path.join(P_["out"], "adni_internal"); os.makedirs(out, exist_ok=True)
feats = SP["source_eligible_features"]; models = available(SP["main_models"])
print("models:", models, "| features:", len(feats), flush=True)
nboot = int(os.environ.get("XC_NBOOT", "2000")); t0 = time.time(); summ = []
for task in ("cn_vs_ci", "cn_vs_dem"):
    D = make_task(pd.read_csv(P_["adni"]), task).reset_index(drop=True); y = D.dx.to_numpy()
    fm, fp = f"{out}/E1_{task}_splits.csv", f"{out}/E1_{task}_preds.csv"
    done = set(map(tuple, pd.read_csv(fm)[["split", "model"]].values)) if os.path.exists(fm) else set()
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=2026)
    for s, (tr, te) in enumerate(rskf.split(D, y)):
        todo = [m for m in models if (s, m) not in done]
        if not todo:
            continue
        pr = ev.Prep(feats, transform="w").fit(D.iloc[tr])
        Xtr, Xte = pr.transform(D.iloc[tr]), pr.transform(D.iloc[te])
        for m in todo:
            p = ev.fit_predict(m, Xtr, y[tr], Xte, seed=s)
            r = dict(split=s, model=m, **all_metrics(y[te], p, thr=float(y[tr].mean())))
            pd.DataFrame([r]).to_csv(fm, mode="a", header=not os.path.exists(fm), index=False)
            pd.DataFrame(dict(split=s, model=m, idx=te, p=p)).to_csv(fp, mode="a", header=not os.path.exists(fp), index=False)
            print(f"{task} split {s+1}/15 {m} AUC {r['auc']:.3f} ({(time.time()-t0)/60:.1f} min)", flush=True)
    res = pd.read_csv(fm).drop_duplicates(["split", "model"], keep="last")
    pp = pd.read_csv(fp).drop_duplicates(["split", "model", "idx"], keep="last")
    for m in models:
        q = pp[pp.model == m].assign(rep=lambda d: d.split // 5).groupby("idx").p.mean().reindex(range(len(y)))
        r = res[res.model == m]; b = bootstrap_metrics(y, q.to_numpy(), float(y.mean()), n=nboot)
        summ.append(dict(task=task, model=m, n=len(y), n_ci=int(y.sum()), splits=len(r),
                         auc_mean=r.auc.mean(), auc_sd=r.auc.std(), bacc_mean=r.bacc.mean(), bacc_sd=r.bacc.std(),
                         sens_mean=r.sens.mean(), spec_mean=r.spec.mean(), brier_mean=r.brier.mean(), ece_mean=r.ece.mean(),
                         cal_slope_mean=r.cal_slope.mean(), pooled_oof_auc=b["auc"], pooled_oof_auc_lo=b["auc_lo"],
                         pooled_oof_auc_hi=b["auc_hi"]))
S = pd.DataFrame(summ); S.to_csv(f"{out}/ADNI_internal_summary.csv", index=False)
txt = ["ADNI INTERNAL VALIDATION (frozen source protocol " + SP["fingerprint"][:12] + ")",
       f"features: {len(feats)} | models: {models} | 5-fold x 3 repeats | aggregate results only", "",
       S.round(3).to_string(index=False)]
open(f"{out}/ADNI_INTERNAL_SUMMARY.txt", "w", encoding="utf-8").write("\n".join(txt) + "\n")
print("\n".join(txt)); print(f"\nDONE in {(time.time()-t0)/60:.1f} min")
