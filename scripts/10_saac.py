"""Shift-Aware Adaptive Calibration (SAAC): when to adapt, how much, and when not to predict.

Development cohorts only: ADNI, OASIS-1 and MiND. Aarhus MCI and UCSF are held out for the
independent validation of the method and are NOT read here.

Tasks: cn_vs_ci (primary) and cn_vs_mci (separate; dementia removed from every cohort).
Directions: ADNI->OASIS1, OASIS1->ADNI, ADNI->MiND, OASIS1->MiND.
For every direction x model: the frozen model (same features, W-scores, settings as the
frozen protocol) is applied to the target; the target is split once into an adaptation pool
and a fixed test half (seed 7). For k in {0, 10, 25, 50, 100} labelled reference cases drawn
from the pool (10 draws), five strategies are evaluated on the SAME test half:
  none            frozen model, frozen threshold (source prevalence)
  full_intercept  intercept recalibration on the k cases (w = 1)
  full_platt      Platt recalibration on the k cases (w = 1)
  saac_intercept  SAAC weight w in [0,1] (scripts/saac_lib.py)
  saac_platt      SAAC weight with the Platt form
Negative adaptation = balanced accuracy at least 0.02 below `none` on the same draw.
Selective prediction: OOD (Mahalanobis) + conformal ambiguity rejection, and balanced
accuracy when the most uncertain 10-50% are rejected.

python scripts/10_saac.py      (XC_SAAC_MODELS=LR,RF to restrict models; XC_DRAWS=10)
"""
import hashlib, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts")); os.chdir(ROOT)
import numpy as np, pandas as pd, yaml

from braintab_xc import protocol as pc
from braintab_xc.evaluate import Prep, fit_predict, source_oof, target_split, draw_k
from braintab_xc.metrics import all_metrics
from braintab_xc.models import available
from braintab_xc.calibrate import logit
from braintab_xc.tasks import make_task
from saac_lib import SAAC, OODDetector, conformal_sets, selective_metrics, risk_coverage_bacc, sig, label_free_shift

PREP = dict(transform="w")
KS = (0, 10, 25, 50, 100)
DRAWS = int(os.environ.get("XC_DRAWS", "10"))
NEG = 0.02


def task_df(df, task):
    if task == "cn_vs_ci":
        return make_task(df, "cn_vs_ci")
    d = df[df["dx3"].isin([0, 1])].copy(); d["dx"] = d["dx3"].astype(int)       # CN vs MCI
    return d.reset_index(drop=True)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    P0 = yaml.safe_load(open("configs/paths.yaml")); res = P0["out"]
    A_path, B_path, M_path = P0["adni"], "data/oasis1.csv", "data/mind.csv"
    pc.verify_source(f"{res}/protocol_source", ROOT)
    P = pc.verify(f"{res}/protocol", {"A": A_path, "B": B_path})
    feats, (lo, hi) = P["features"], P["age_range"]
    models = available(os.environ.get("XC_SAAC_MODELS", ",".join(P["main_models"])).split(","))
    out = f"{res}/saac"; os.makedirs(out, exist_ok=True)
    # freeze the method before any held-out cohort is touched
    lock = {"method": "SAAC v1.1 (cross-fitted OOD threshold)", "ks": KS, "draws": DRAWS, "neg_margin": NEG, "alpha": 0.10, "ood_q": 0.99,
            "weight": "w = kappa_U^2 / (kappa_U^2 + SE(a)^2)", "threshold": "sigmoid((1-w) logit pi_s + w logit pi_hat_t)",
            "code_sha256": {f: sha(f) for f in ("scripts/saac_lib.py", "scripts/10_saac.py")},
            "held_out_not_used": ["Aarhus MCI", "UCSF"], "protocol_fingerprint": P["fingerprint"]}
    json.dump(lock, open(f"{out}/protocol_saac.json", "w"), indent=1)

    raw = {"ADNI": pd.read_csv(A_path), "OASIS1": pd.read_csv(B_path), "MiND": pd.read_csv(M_path)}
    dirs = [("ADNI", "OASIS1"), ("OASIS1", "ADNI"), ("ADNI", "MiND"), ("OASIS1", "MiND")]
    recs, info = [], []
    for task in ("cn_vs_ci", "cn_vs_mci"):
        D = {}
        for k, d in raw.items():
            d = task_df(d, task); d = d[(d.age >= lo) & (d.age <= hi)].reset_index(drop=True)
            for f in feats:
                if f not in d:
                    d[f] = np.nan
            D[k] = d
        for s, t in dirs:
            S, T = D[s], D[t]; ys, yT = S.dx.to_numpy(), T.dx.to_numpy(); pi_s = float(ys.mean())
            pr = Prep(feats, **PREP).fit(S); Xs, Xt = pr.transform(S), pr.transform(T)
            pool, test = target_split(T); yte = yT[test]
            ood = OODDetector().fit(Xs); ood_test = ood.flag(Xt[test], Xt)
            info.append(dict(task=task, direction=f"{s} -> {t}", n_source=len(S), n_target=len(T), pi_s=pi_s,
                             pi_t=float(yT.mean()), n_pool=len(pool), n_test=len(test), ood_rate_test=float(ood_test.mean())))
            for m in models:
                t0 = time.time()
                p_t = fit_predict(m, Xs, ys, Xt); lam = logit(p_t)
                lam_s = logit(source_oof(S, feats, m, PREP))
                kap = label_free_shift(lam, lam_s)
                p_src_cal = sig(lam_s)
                for k in KS:
                    kk = min(k, len(pool))
                    nd = 1 if k == 0 or kk == len(pool) else DRAWS
                    for d_ in range(nd):
                        R = np.array([], int) if k == 0 else (pool if kk == len(pool) else draw_k(T, pool, kk, d_))
                        base = dict(task=task, direction=f"{s} -> {t}", model=m, k=k, k_used=len(R), draw=d_, kappa_u=kap)
                        for form in ("intercept", "platt"):
                            sa = SAAC(pi_s, kap, form).fit(lam[R] if len(R) else None, yT[R] if len(R) else None)
                            strategies = {f"saac_{form}": (sa.lam(lam[test]), sa.tau())}
                            if len(R):
                                strategies[f"full_{form}"] = (sa.lam(lam[test], 1.0), sa.tau(1.0))
                            if form == "intercept":
                                strategies["none"] = (lam[test], pi_s)
                            for st, (lt, tau) in strategies.items():
                                p = sig(lt); r = dict(base, strategy=st, w=(sa.w_ if st.startswith("saac") else (1.0 if st.startswith("full") else 0.0)),
                                                      a_hat=sa.a_, se2=sa.se2_, **all_metrics(yte, p, tau))
                                if st in ("none", "saac_intercept"):
                                    # conformal calibration: k reference cases if available, else source OOF
                                    if len(R) >= 10:
                                        pc_cal = sig(sa.lam(lam[R]) if st == "saac_intercept" else lam[R]); yc = yT[R]
                                    else:
                                        pc_cal, yc = p_src_cal, ys
                                    sets = conformal_sets(pc_cal, yc, p)
                                    single = sets.sum(1) == 1
                                    acc = single & ~ood_test
                                    sm = selective_metrics(yte, p, tau, acc)
                                    r.update(accept_rate=sm["coverage"], sel_bacc=sm["sel_bacc"], sel_auc=sm["sel_auc"],
                                             reject_ood=float(ood_test.mean()), reject_ambiguous=float((~single).mean()),
                                             **risk_coverage_bacc(yte, p, tau, -np.abs(lt - logit(tau))))
                                recs.append(r)
                print(f"{task} {s}->{t} {m}: kappa_U={kap:+.2f} ({(time.time()-t0)/60:.1f} min)", flush=True)
                pd.DataFrame(recs).to_csv(f"{out}/SAAC_records.csv", index=False)
    R = pd.DataFrame(recs); R.to_csv(f"{out}/SAAC_records.csv", index=False)
    pd.DataFrame(info).to_csv(f"{out}/SAAC_cohorts.csv", index=False)

    # negative adaptation: compare each strategy with `none` on the same draw
    key = ["task", "direction", "model", "k", "draw"]
    none = R[R.strategy == "none"][key + ["bacc", "ece"]].rename(columns={"bacc": "bacc_none", "ece": "ece_none"})
    M = R.merge(none, on=key, how="left")
    M["d_bacc"] = M.bacc - M.bacc_none; M["d_ece"] = M.ece - M.ece_none
    M["negative"] = (M.d_bacc <= -NEG).astype(float)
    M.to_csv(f"{out}/SAAC_vs_none.csv", index=False)
    main_m = [m for m in models if m != "TabM"]
    G = M[M.model.isin(main_m)].groupby(["task", "direction", "strategy", "k"]).agg(
        w=("w", "mean"), auc=("auc", "mean"), bacc=("bacc", "mean"), d_bacc=("d_bacc", "mean"),
        ece=("ece", "mean"), neg_rate=("negative", "mean"), accept=("accept_rate", "mean"),
        sel_bacc=("sel_bacc", "mean"), bacc_at_80=("bacc_at_80", "mean")).round(3).reset_index()
    G.to_csv(f"{out}/SAAC_summary.csv", index=False)
    L = [f"SAAC v1.1 - development cohorts only (Aarhus, UCSF held out). Models in summary: {main_m} (TabM reported in records).",
         f"Frozen protocol {P['fingerprint'][:12]}; SAAC lock written before analysis: {out}/protocol_saac.json",
         pd.DataFrame(info).round(3).to_string(index=False), ""]
    for task in ("cn_vs_ci", "cn_vs_mci"):
        g = G[(G.task == task) & G.strategy.isin(["none", "full_intercept", "saac_intercept", "full_platt", "saac_platt"])]
        L += [f"=== {task} ===", g.drop(columns="task").to_string(index=False), ""]
    open(f"{out}/SAAC_SUMMARY.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print("SAAC DONE ->", out)


if __name__ == "__main__":
    main()
