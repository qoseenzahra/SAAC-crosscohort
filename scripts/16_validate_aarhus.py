"""Independent validation of SAAC on the held-out Aarhus MCI cohort (CN vs MCI).
Nothing is tuned: the SAAC lock (results/saac/protocol_saac.json) is verified first, so the
method code must be byte-identical to the version run on the development cohorts.
Reports: frozen external validation (ADNI- and OASIS-1-trained), SAAC vs none vs full
recalibration (k = 0, 10, 25; 10 draws; fixed test half), negative adaptation, selective
prediction, and the top-30 transferable-feature model from results/features.
python scripts/16_validate_aarhus.py"""
import hashlib, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts")); os.chdir(ROOT)
import numpy as np, pandas as pd, yaml
from sklearn.metrics import roc_auc_score
from braintab_xc import protocol as pc
from braintab_xc.evaluate import Prep, fit_predict, source_oof, target_split, draw_k
from braintab_xc.metrics import all_metrics, bootstrap_metrics
from braintab_xc.models import available
from braintab_xc.calibrate import logit
from saac_lib import SAAC, OODDetector, conformal_sets, selective_metrics, risk_coverage_bacc, sig, label_free_shift

lock = json.load(open("results/saac/protocol_saac.json"))
for f, h in lock["code_sha256"].items():
    if hashlib.sha256(open(f, "rb").read()).hexdigest() != h:
        sys.exit(f"SAAC code changed after the development run: {f} - validation refused")
P0 = yaml.safe_load(open("configs/paths.yaml")); res = P0["out"]
pc.verify_source(f"{res}/protocol_source", ROOT)
P = pc.verify(f"{res}/protocol", {"A": P0["adni"], "B": "data/oasis1.csv"})
feats, (lo, hi) = P["features"], P["age_range"]
models = available(P["main_models"])
out = f"{res}/aarhus"; os.makedirs(out, exist_ok=True)
T = pd.read_csv("data/aarhus.csv"); T = T[(T.age >= lo) & (T.age <= hi)].reset_index(drop=True)
for f in feats:
    if f not in T:
        T[f] = np.nan
yT = T.dx.to_numpy(); pool, test = target_split(T); yte = yT[test]
rows, ext = [], []
for src, path in (("ADNI", P0["adni"]), ("OASIS1", "data/oasis1.csv")):
    S = pd.read_csv(path); S = S[S.dx3.isin([0, 1])]; S = S[(S.age >= lo) & (S.age <= hi)].reset_index(drop=True)
    S["dx"] = S.dx3.astype(int); ys = S.dx.to_numpy(); pi_s = float(ys.mean())
    pr = Prep(feats, transform="w").fit(S); Xs, Xt = pr.transform(S), pr.transform(T)
    ood_te = OODDetector().fit(Xs).flag(Xt[test], Xt)
    for m in models:
        p = fit_predict(m, Xs, ys, Xt); lam = logit(p)
        ext.append(dict(direction=f"{src} -> Aarhus", model=m, n=len(T), **bootstrap_metrics(yT, p, pi_s)))
        lam_s = logit(source_oof(S, feats, m, dict(transform="w"))); kap = label_free_shift(lam, lam_s)
        for k in (0, 10, 25):
            kk = min(k, len(pool)); nd = 1 if k == 0 else 10
            for d in range(nd):
                R = np.array([], int) if k == 0 else draw_k(T, pool, kk, d)
                sa = SAAC(pi_s, kap).fit(lam[R] if len(R) else None, yT[R] if len(R) else None)
                st = {"none": (lam[test], pi_s), "saac_intercept": (sa.lam(lam[test]), sa.tau())}
                if len(R):
                    st["full_intercept"] = (sa.lam(lam[test], 1.0), sa.tau(1.0))
                for name, (lt, tau) in st.items():
                    pp = sig(lt); r = dict(direction=f"{src} -> Aarhus", model=m, k=k, draw=d, strategy=name, kappa_u=kap,
                                           w={"none": 0.0, "full_intercept": 1.0}.get(name, sa.w_), **all_metrics(yte, pp, tau))
                    if name != "full_intercept":
                        cal = (sig(sa.lam(lam[R]) if name == "saac_intercept" else lam[R]), yT[R]) if len(R) >= 10 else (sig(lam_s), ys)
                        sets = conformal_sets(cal[0], cal[1], pp); acc = (sets.sum(1) == 1) & ~ood_te
                        sm = selective_metrics(yte, pp, tau, acc)
                        r.update(accept_rate=sm["coverage"], sel_bacc=sm["sel_bacc"], reject_ood=float(ood_te.mean()),
                                 **risk_coverage_bacc(yte, pp, tau, -np.abs(lt - logit(tau))))
                    rows.append(r)
        print(src, m, "kappa_U", round(kap, 2), flush=True)
E = pd.DataFrame(ext); E.to_csv(f"{out}/AARHUS_external.csv", index=False)
R_ = pd.DataFrame(rows); R_.to_csv(f"{out}/AARHUS_saac_records.csv", index=False)
key = ["direction", "model", "k", "draw"]
nn = R_[R_.strategy == "none"][key + ["bacc"]].rename(columns={"bacc": "bacc_none"})
M = R_.merge(nn, on=key); M["negative"] = (M.bacc - M.bacc_none <= -0.02).astype(float)
G = M[M.model != "TabM"].groupby(["direction", "strategy", "k"]).agg(w=("w", "mean"), auc=("auc", "mean"), bacc=("bacc", "mean"),
      ece=("ece", "mean"), neg_rate=("negative", "mean"), accept=("accept_rate", "mean"), sel_bacc=("sel_bacc", "mean"),
      bacc_at_80=("bacc_at_80", "mean")).round(3).reset_index()
G.to_csv(f"{out}/AARHUS_saac_summary.csv", index=False)
F = pd.read_csv(f"{res}/features/FEATURE_transfer.csv"); top = F.feature.head(30).tolist()
sens = F.reindex(F.d_off_ADNI_OASIS1.abs().sort_values(ascending=False).index).feature.head(30).tolist(); sub = []
for src, path in (("ADNI", P0["adni"]), ("OASIS1", "data/oasis1.csv")):
    S = pd.read_csv(path); S = S[S.dx3.isin([0, 1])].reset_index(drop=True); S["dx"] = S.dx3.astype(int)
    for name, fs in (("all_150", feats), ("top30_transfer", top), ("top30_offset_sensitive", sens)):
        pr = Prep(fs, transform="w").fit(S); p = fit_predict("LR", pr.transform(S), S.dx.to_numpy(), pr.transform(T))
        b = bootstrap_metrics(yT, p, float(S.dx.mean()))
        sub.append(dict(direction=f"{src} -> Aarhus", features=name, auc=b["auc"], auc_lo=b["auc_lo"], auc_hi=b["auc_hi"]))
S_ = pd.DataFrame(sub); S_.to_csv(f"{out}/AARHUS_feature_subsets.csv", index=False)
cols = ["direction", "model", "auc", "auc_lo", "auc_hi", "bacc", "ece", "cal_itl"]
L = [f"AARHUS INDEPENDENT VALIDATION (held out; SAAC lock verified) n = {len(T)} (CN {int((yT==0).sum())}, MCI {int((yT==1).sum())})",
     "\nFrozen external validation:", E[cols].round(3).to_string(index=False),
     "\nSAAC vs none vs full recalibration (mean of LR, RF, XGBoost, TabICL; held-out half):", G.to_string(index=False),
     "\nFeature subsets (LR):", S_.round(3).to_string(index=False)]
open(f"{out}/AARHUS_SUMMARY.txt", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
