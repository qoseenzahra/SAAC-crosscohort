"""NACC (SCAN MRI) as the second held-out cohort, replacing UCSF (labels unavailable).
Everything locked: protocol + SAAC hashes verified (via 18_prof_experiments.setup), no tuning on NACC.
Rules: results/nacc/NACC_PREREGISTRATION.txt. Analyses identical to the Aarhus held-out analyses:
 0  model-free label check (eTIV-normalised hippocampal volume, CN vs MCI and CN vs dementia)
 1  frozen external validation (AUC + bootstrap CI, BAcc at frozen threshold, ECE), all main models
 A  adaptation strategies (none / full / fixed w / SAAC), k = 10 and 25, 10 draws, cluster bootstrap
 C  feature panels (TI-ranked, effect-ranked, all, random)        D  atypical-scan detection
python scripts/24_nacc_heldout.py"""
import importlib.util, os, sys, time, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts")); os.chdir(ROOT)
spec = importlib.util.spec_from_file_location("prof", os.path.join("scripts", "18_prof_experiments.py"))
pf = importlib.util.module_from_spec(spec); spec.loader.exec_module(pf)
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from braintab_xc.evaluate import Prep, fit_predict, source_oof, target_split, draw_k
from braintab_xc.metrics import all_metrics, bootstrap_auc
from braintab_xc.models import available
from braintab_xc.calibrate import logit
from saac_lib import SAAC, OODDetector, sig, label_free_shift
import ood_variants

res, feats, (lo, hi), main_models, raw, FEAT = pf.setup()
raw.pop("UCSF", None); raw["NACC"] = pd.read_csv("data/nacc.csv"); pf.FEAT = FEAT
models = available(os.environ.get("XC_MODELS", ",".join(main_models)).split(","))
out = "results/nacc"; os.makedirs(f"{out}/cache", exist_ok=True)
td = lambda c, task: pf.task_df(raw[c], task, lo, hi, feats)
L = [f"NACC HELD-OUT RUN {time.strftime('%Y-%m-%d %H:%M')} | models {models} | features absent in NACC: "
     f"{sorted(f for f in feats if f not in raw['NACC'] or raw['NACC'][f].isna().all())}"]

# 0 model-free check
N = raw["NACC"]; N = N[(N.age >= lo) & (N.age <= hi)]
hv = (N.vol_lh_hippocampus + N.vol_rh_hippocampus) / N.etiv * 1000
for lab, g in (("MCI", 1), ("dementia", 2)):
    m = N.dx3.isin([0, g]); a = roc_auc_score((N.dx3[m] == 0).astype(int), hv[m])
    L.append(f"model-free: hippocampus/eTIV CN {hv[N.dx3 == 0].mean():.3f} vs {lab} {hv[N.dx3 == g].mean():.3f}; AUC (smaller in {lab}) {a:.3f}")
L.append(f"n in age range: CN {int((N.dx3 == 0).sum())}, MCI {int((N.dx3 == 1).sum())}, dementia {int((N.dx3 == 2).sum())}")

# 1 frozen external validation
rows = []
for task in ("cn_vs_mci", "cn_vs_ci"):
    T = td("NACC", task); yT = T.dx.to_numpy()
    for s in ("ADNI", "OASIS1"):
        S = td(s, task); ys = S.dx.to_numpy(); pi = float(ys.mean())
        pr = Prep(feats, transform="w").fit(S); Xs, Xt = pr.transform(S), pr.transform(T)
        for m in models:
            p = fit_predict(m, Xs, ys, Xt); mt = all_metrics(yT, p, pi); a_, b_ = bootstrap_auc(yT, p, n=2000)
            rows.append(dict(task=task, direction=f"{s} -> NACC", model=m, n=len(yT), n_cn=int((yT == 0).sum()), n_ci=int((yT == 1).sum()),
                             auc=mt["auc"], auc_lo=a_, auc_hi=b_, bacc=mt["bacc"], ece=mt["ece"], mean_p=float(p.mean()), prev=float(yT.mean()), pi_s=pi))
            print(rows[-1], flush=True)
E1 = pd.DataFrame(rows); E1.to_csv(f"{out}/NACC_external.csv", index=False)
L += ["\n== frozen external validation ==", E1.round(3).to_string(index=False)]

# A adaptation strategies (as for Aarhus: k = 10, 25; 10 draws)
recs, curves = [], []
for task in ("cn_vs_mci", "cn_vs_ci"):
    T = td("NACC", task); yT = T.dx.to_numpy(); pool, test = target_split(T); yte = yT[test]
    for s in ("ADNI", "OASIS1"):
        S = td(s, task); ys = S.dx.to_numpy(); pi_s = float(ys.mean())
        pr = Prep(feats, transform="w").fit(S); Xs, Xt = pr.transform(S), pr.transform(T)
        for m in models:
            cf = f"{out}/cache/{task}_{s}_NACC_{m}.npz"
            if os.path.exists(cf):
                z = np.load(cf); lam, lam_s = z["lam"], z["lam_s"]
            else:
                lam = logit(fit_predict(m, Xs, ys, Xt)); lam_s = logit(source_oof(S, feats, m, dict(transform="w")))
                np.savez(cf, lam=lam, lam_s=lam_s, yT=yT, ys=ys)
            kap = label_free_shift(lam, lam_s)
            for k in (10, 25):
                for d in range(10):
                    R = draw_k(T, pool, k, d); sa = SAAC(pi_s, kap).fit(lam[R], yT[R])
                    for name, (lt, tau) in pf.strategies(sa, lam[test], pi_s).items():
                        pp = sig(lt); mt = all_metrics(yte, pp, tau)
                        recs.append(dict(task=task, direction=f"{s} -> NACC", held_out=True, model=m, k=k, draw=d, strategy=name,
                                         kappa_u=kap, w=pf.wof(name, sa), auc=mt["auc"], bacc=mt["bacc"], ece=mt["ece"]))
                        if k == 25 and name in ("none", "full (w=1)", "fixed w=0.5", "SAAC"):
                            c = pf.rc_curve(yte, pp, tau, -np.abs(lt - logit(tau)))
                            curves += [dict(task=task, direction=f"{s} -> NACC", held_out=True, model=m, draw=d, strategy=name,
                                            coverage=cv, bacc=b) for cv, b in zip(pf.COV_GRID, c)]
            print(f"A {task} {s}->NACC {m} kappa_U={kap:+.2f}", flush=True)
R = pd.DataFrame(recs); R.to_csv(f"{out}/A_strategy_records.csv", index=False)
C = pd.DataFrame(curves); C.to_csv(f"{out}/A_risk_coverage_curves.csv", index=False)
pf.summarise_A(R, C, models, out)
L += ["\n== A: strategies ==", pd.read_csv(f"{out}/A_strategy_summary.csv").round(3).to_string(index=False),
      "\nPaired SAAC - other:", pd.read_csv(f"{out}/A_paired_differences.csv").round(3).to_string(index=False),
      "\nAURC:", pd.read_csv(f"{out}/A_aurc.csv").round(3).to_string(index=False)]

# C feature panels (logistic regression, as for MiND/Aarhus)
F = FEAT[FEAT.feature.isin(feats)]
ti = F.sort_values("TI", ascending=False).feature.tolist()
eff = F.reindex(F.d_ci_ADNI.abs().sort_values(ascending=False).index).feature.tolist()
rng = np.random.default_rng(42); rand_sets = {k: [list(rng.choice(feats, k, replace=False)) for _ in range(200)] for k in (10, 20, 30, 50)}
rows = []
for task in ("cn_vs_mci", "cn_vs_ci"):
    T = td("NACC", task); yT = T.dx.to_numpy()
    for s in ("ADNI", "OASIS1"):
        S = td(s, task); ys = S.dx.to_numpy()
        def ext(fs):
            pr = Prep(list(fs), transform="w").fit(S); return fit_predict("LR", pr.transform(S), ys, pr.transform(T))
        panels = [("all 150", feats)] + [(f"top-{k} transferable (TI)", ti[:k]) for k in (10, 20, 30, 50)] + \
                 [(f"top-{k} by ADNI disease effect", eff[:k]) for k in (10, 20, 30, 50)]
        for name, fs in panels:
            p = ext(fs); a = roc_auc_score(yT, p); l_, h_ = bootstrap_auc(yT, p, n=1000)
            rows.append(dict(task=task, direction=f"{s} -> NACC", panel=name, size=len(fs), auc=a, auc_lo=l_, auc_hi=h_))
        for k, sets in rand_sets.items():
            aucs = np.array([roc_auc_score(yT, ext(fs)) for fs in sets])
            ta = [r["auc"] for r in rows if r["direction"] == f"{s} -> NACC" and r["task"] == task and r["panel"] == f"top-{k} transferable (TI)"][0]
            rows.append(dict(task=task, direction=f"{s} -> NACC", panel=f"random {k} (n=200)", size=k, auc=float(aucs.mean()),
                             auc_lo=float(np.percentile(aucs, 2.5)), auc_hi=float(np.percentile(aucs, 97.5)), ti_percentile=float((aucs < ta).mean())))
        print(f"C {task} {s}->NACC", flush=True)
Cp = pd.DataFrame(rows); Cp.to_csv(f"{out}/C_feature_panels.csv", index=False)
L += ["\n== C: feature panels ==", Cp.round(3).to_string(index=False)]

# D atypical-scan detection (LR, k = 25, as in part D)
tic = [feats.index(f) for f in FEAT.sort_values("TI", ascending=False).feature.tolist()[:30] if f in feats]
rows, curves = [], []
for s in ("ADNI", "OASIS1"):
    for task in ("cn_vs_mci", "cn_vs_ci"):
        S, T = td(s, task), td("NACC", task); ys, yT = S.dx.to_numpy(), T.dx.to_numpy(); pi_s = float(ys.mean())
        pr = Prep(feats, transform="w").fit(S); Xs, Xt = pr.transform(S), pr.transform(T)
        pool, test = target_split(T); yte = yT[test]
        z = np.load(f"{out}/cache/{task}_{s}_NACC_LR.npz"); lam, lam_s = z["lam"], z["lam_s"]; kap = label_free_shift(lam, lam_s)
        frozen = OODDetector().fit(Xs).flag(Xt[test], Xt).mean()
        for vname, det in ood_variants.variants(tic).items():
            det.fit(Xs); sc = det.score(Xt, Xt); fl = sc > det.thr_
            rows.append(dict(source=s, target="NACC", task=task, detector=vname, flag_rate_target=float(fl.mean()), flag_rate_test=float(fl[test].mean()),
                             frozen_rule_check=float(frozen) if vname.startswith("lw_all") else np.nan, n_source=len(S), n_target=len(T)))
            for d in range(10):
                Rr = draw_k(T, pool, 25, d); sa = SAAC(pi_s, kap).fit(lam[Rr], yT[Rr])
                lt, tau = sa.lam(lam[test]), sa.tau(); pp = sig(lt); unc = -np.abs(lt - logit(tau)); ood = sc[test]
                rk = lambda x: np.argsort(np.argsort(x)) / len(x)
                for crit, u in (("uncertainty", unc), ("atypicality", ood), ("both (mean rank)", rk(unc) + rk(ood))):
                    c = pf.rc_curve(yte, pp, tau, u)
                    curves += [dict(source=s, target="NACC", task=task, detector=vname, criterion=crit, draw=d, coverage=cv, bacc=b)
                               for cv, b in zip(pf.COV_GRID, c)]
        print(f"D {s}->NACC {task}", flush=True)
D = pd.DataFrame(rows); D.to_csv(f"{out}/D_ood_flag_rates.csv", index=False)
Cv = pd.DataFrame(curves); Cv.to_csv(f"{out}/D_rejection_curves.csv", index=False)
Cv.groupby(["source", "target", "task", "detector", "criterion", "coverage"]).bacc.mean().reset_index().to_csv(f"{out}/D_rejection_curves_mean.csv", index=False)
L += ["\n== D: atypical scans ==", D.round(3).to_string(index=False)]
open(f"{out}/NACC_SUMMARY.txt", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L)); print("NACC HELD-OUT DONE")
