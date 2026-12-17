"""REVISION ANALYSES (requested by the supervisor, 14 Dec 2026). Post hoc, written after the locked
held-out results; nothing locked is changed: frozen models, protocol, SAAC code and their hashes are
verified by 18_prof_experiments.setup() and only read. New comparators are added; the frozen SAAC is not retuned.

 R1  ablation of SAAC (probability shift vs threshold shift) and comparison with conventional recalibration:
     full intercept, fixed w, Platt (ML), ridge Platt, Bayesian intercept with fixed priors, Bayesian Platt
     (Laplace predictive), label-shift EM (unlabelled), on development, Aarhus and NACC directions.
     Full calibration metrics (Brier, ECE, calibration intercept and slope, log loss); paired cluster-bootstrap CIs.
 R2  NACC by centre (each ADRC as its own target) and by scanner vendor.
 R3  NACC with the 14 systematically missing features removed from the source models (sensitivity).
 R4  NACC diagnosis-matching window 90 / 180 (locked) / 365 days.
 R5  possible ADNI participant overlap (morphometric fingerprint check, calibrated on NACC repeat scans).
 R6  transfer index vs disease-effect ranking: paired AUC differences.
python scripts/25b_revision.py [R1 R2 ...]"""
import importlib.util, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts")); os.chdir(ROOT)
spec = importlib.util.spec_from_file_location("prof", os.path.join("scripts", "18_prof_experiments.py"))
pf = importlib.util.module_from_spec(spec); spec.loader.exec_module(pf)
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, log_loss
from braintab_xc.evaluate import Prep, fit_predict, source_oof, target_split, draw_k
from braintab_xc.metrics import all_metrics, bootstrap_auc_diff
from braintab_xc.calibrate import logit
from saac_lib import SAAC, sig, label_free_shift, fit_platt, fit_intercept, LAM_CLIP

PARTS = [a.upper() for a in sys.argv[1:]] or ["R1", "R2", "R3", "R4", "R5", "R6"]
res, feats, (lo, hi), main_models, raw, FEAT = pf.setup()
raw.pop("UCSF", None); raw["NACC"] = pd.read_csv("data/nacc.csv"); pf.FEAT = FEAT
MODELS = ["LR", "RF", "XGBoost"]          # TabM is excluded from all strategy summaries in the locked analysis
OUT = "results/revision"; os.makedirs(f"{OUT}/cache", exist_ok=True)
MISSING = sorted(f for f in feats if f not in raw["NACC"] or raw["NACC"][f].isna().all())
NEG = pf.NEG
td = lambda df, task: pf.task_df(df, task, lo, hi, feats)
LOG = [f"REVISION RUN {time.strftime('%Y-%m-%d %H:%M')} | models {MODELS} | missing in NACC ({len(MISSING)}): {MISSING}"]


def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


# ------------------------------------------------------------------ frozen predictions (cached)
def frozen(task, s, tname, T, use=None, tag=""):
    """lam (target linear predictor) and lam_s (source OOF) for each model. For NACC with all 150
    features the locked cache from 24_nacc_heldout.py is used, so the numbers are those of the paper."""
    use = use or feats; S = td(raw[s], task); ys = S.dx.to_numpy(); out = {}
    pr = None
    models = MODELS + (["TabICL-v1"] if not tag and (tname != "NACC" or os.path.exists(f"{OUT}/cache/{task}_{s}_NACC_TabICL-v1.npz")) else [])
    for m in models:
        locked = f"results/nacc/cache/{task}_{s}_NACC_{m}.npz" if tname == "NACC" else f"results/prof/cache/{task}_{s}_{tname}_{m}.npz"
        cf = f"{OUT}/cache/{task}_{s}_{tname}{tag}_{m}.npz"
        if not tag and os.path.exists(locked):
            z = np.load(locked); out[m] = (z["lam"], z["lam_s"]); continue
        if os.path.exists(cf):
            z = np.load(cf); out[m] = (z["lam"], z["lam_s"]); continue
        if pr is None:
            pr = Prep(list(use), transform="w").fit(S); Xs, Xt = pr.transform(S), pr.transform(T)
        lam = logit(fit_predict(m, Xs, ys, Xt)); lam_s = logit(source_oof(S, list(use), m, dict(transform="w")))
        np.savez(cf, lam=lam, lam_s=lam_s); out[m] = (lam, lam_s)
    return out, float(ys.mean())


# ------------------------------------------------------------------ conventional recalibration comparators
def platt_ml(lam, y, ridge=1e-4, cap=50.0):
    """Ordinary Platt scaling (logistic regression of y on lam), essentially unpenalised."""
    lam = np.clip(lam, -LAM_CLIP, LAM_CLIP); X = np.column_stack([np.ones_like(lam), lam]); b = np.array([0.0, 1.0])
    for _ in range(200):
        q = sig(X @ b); g = X.T @ (y - q) - ridge * b; H = (X * (q * (1 - q))[:, None]).T @ X + ridge * np.eye(2)
        st = np.clip(np.linalg.solve(H, g), -1, 1); b = np.clip(b + st, -cap, cap)
        if np.abs(st).max() < 1e-8:
            break
    return b


def bayes_platt(lam, y, prior_mu=(0.0, 1.0), prior_sd=(1.0, 0.5)):
    """Bayesian logistic recalibration (intercept, slope) with Gaussian priors; MAP + Laplace,
    posterior predictive by the probit approximation (MacKay)."""
    lam = np.clip(lam, -LAM_CLIP, LAM_CLIP); X = np.column_stack([np.ones_like(lam), lam])
    mu0, P0 = np.array(prior_mu), np.diag(1 / np.square(prior_sd)); b = mu0.copy()
    for _ in range(200):
        q = sig(X @ b); g = X.T @ (y - q) - P0 @ (b - mu0); H = (X * (q * (1 - q))[:, None]).T @ X + P0
        st = np.clip(np.linalg.solve(H, g), -1, 1); b = b + st
        if np.abs(st).max() < 1e-8:
            break
    q = sig(X @ b); H = (X * (q * (1 - q))[:, None]).T @ X + P0
    return b, np.linalg.inv(H)


def bayes_platt_predict(b, Sig, lam):
    lam = np.clip(lam, -LAM_CLIP, LAM_CLIP); X = np.column_stack([np.ones_like(lam), lam])
    mu = X @ b; v = np.einsum("ij,jk,ik->i", X, Sig, X)
    return mu / np.sqrt(1 + np.pi * v / 8)


def em_prior(lam_unl, pi_s, it=200):
    """Saerens et al. (2002) label-shift EM on unlabelled target predictions."""
    p = sig(np.clip(lam_unl, -LAM_CLIP, LAM_CLIP)); pt = pi_s
    for _ in range(it):
        a = p * pt / pi_s; b = (1 - p) * (1 - pt) / (1 - pi_s); new = float(np.mean(a / (a + b)))
        if abs(new - pt) < 1e-9:
            break
        pt = float(np.clip(new, 0.01, 0.99))
    return pt


STRATS = ["none", "SAAC", "SAAC: probability only", "SAAC: threshold only", "full (w=1)", "full: probability only",
          "full: threshold only", "fixed w=0.5", "Bayes intercept, prior sd 0.5", "Bayes intercept, prior sd 1",
          "Platt (ML)", "Platt (ridge)", "Bayes Platt (Laplace)", "label-shift EM (unlabelled)"]


def suite(lam_R, y_R, lam_te, pi_s, kap, lam_unl):
    sa = SAAC(pi_s, kap).fit(lam_R, y_R); st = {"none": (np.clip(lam_te, -LAM_CLIP, LAM_CLIP), pi_s)}
    st["SAAC"] = (sa.lam(lam_te), sa.tau())
    st["SAAC: probability only"] = (sa.lam(lam_te), pi_s)
    st["SAAC: threshold only"] = (st["none"][0], sa.tau())
    st["full (w=1)"] = (sa.lam(lam_te, 1.0), sa.tau(1.0))
    st["full: probability only"] = (sa.lam(lam_te, 1.0), pi_s)
    st["full: threshold only"] = (st["none"][0], sa.tau(1.0))
    st["fixed w=0.5"] = (sa.lam(lam_te, 0.5), sa.tau(0.5))
    for sd in (0.5, 1.0):
        sb = SAAC(pi_s, sd).fit(lam_R, y_R)          # same estimator, prior sd fixed instead of |kappa_U|
        st[f"Bayes intercept, prior sd {sd:g}"] = (sb.lam(lam_te), sb.tau())
    pit = float(np.clip(np.mean(y_R), 0.02, 0.98))
    b = platt_ml(lam_R, y_R); st["Platt (ML)"] = (b[0] + b[1] * np.clip(lam_te, -LAM_CLIP, LAM_CLIP), pit)
    a, bb = fit_platt(lam_R, y_R); st["Platt (ridge)"] = (a + bb * np.clip(lam_te, -LAM_CLIP, LAM_CLIP), pit)
    bm, Sg = bayes_platt(lam_R, y_R); st["Bayes Platt (Laplace)"] = (bayes_platt_predict(bm, Sg, lam_te), (y_R.sum() + 1) / (len(y_R) + 2))
    pe = em_prior(lam_unl, pi_s); st["label-shift EM (unlabelled)"] = (st["none"][0] + logit(pe) - logit(pi_s), pe)
    return st, sa


def metr(y, lt, tau):
    p = sig(lt); m = all_metrics(y, p, tau)
    return dict(auc=m["auc"], bacc=m["bacc"], brier=m["brier"], ece=m["ece"], cal_itl=m["cal_itl"], cal_slope=m["cal_slope"],
                logloss=log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]))


def run_target(task, s, tname, T, lam_by_model, pi_s, ks=(10, 25), draws=10, strats=None, extra=None):
    """Adaptation records on the fixed test half of T for every model, k and draw."""
    yT = T.dx.to_numpy(); pool, test = target_split(T); yte = yT[test]; recs = []
    for m, (lam, lam_s) in lam_by_model.items():
        kap = label_free_shift(lam, lam_s)
        for k in ks:
            if k > len(pool) - 2:
                continue
            for d in range(draws):
                R = draw_k(T, pool, k, d)
                st, sa = suite(lam[R], yT[R], lam[test], pi_s, kap, lam[pool])
                for name, (lt, tau) in st.items():
                    if strats and name not in strats:
                        continue
                    recs.append(dict(task=task, direction=f"{s} -> {tname}", model=m, k=k, draw=d, strategy=name, kappa_u=kap,
                                     w=sa.w_ if name.startswith("SAAC") else np.nan, **(extra or {}), **metr(yte, lt, tau)))
    return recs


METRICS = ["bacc", "brier", "ece", "logloss", "cal_itl", "cal_slope"]


def summarise(R, groupcols, cl=("direction", "model"), tag="", ref="none"):
    """Per strategy: harm rate (BAcc drop >= 0.02 vs frozen), mean change of every metric vs frozen, and
    paired SAAC - comparator differences; 95% CIs by cluster bootstrap (direction x model, draw)."""
    key = [c for c in ["task", "direction", "model", "k", "draw", "centre", "vendor", "window", "featureset"] if c in R]
    base = R[R.strategy == ref][key + METRICS].rename(columns={c: c + "_0" for c in METRICS})
    M = R.merge(base, on=key)
    for c in METRICS:
        M["d_" + c] = M[c] - M[c + "_0"]
    M["harm"] = (M.d_bacc <= -NEG).astype(float)
    M["abs_itl"] = M.cal_itl.abs(); M["d_abs_itl"] = M.abs_itl - M.cal_itl_0.abs()
    M["cl"] = M[list(cl)].astype(str).agg("|".join, axis=1)
    rows, pair = [], []
    for gv, G in M.groupby(groupcols):
        gv = gv if isinstance(gv, tuple) else (gv,)
        sa = G[G.strategy == "SAAC"].set_index(key)
        for st, g in G.groupby("strategy"):
            r = dict(zip(groupcols, gv), strategy=st, n=len(g))
            for v in ["harm", "d_bacc", "d_brier", "d_ece", "d_logloss", "d_abs_itl", "cal_slope", "bacc", "brier", "ece"]:
                r[v], r[v + "_lo"], r[v + "_hi"] = pf.cluster_boot(g, v, ("cl", "draw"))
            rows.append(r)
            if st == "SAAC":
                continue
            j = sa.join(g.set_index(key), lsuffix="_s", rsuffix="_o", how="inner").reset_index()
            if not len(j):
                continue
            j["cl"] = j["cl_s"]; pr = dict(zip(groupcols, gv), comparison=f"SAAC - {st}", n=len(j))
            for v in ["harm", "bacc", "brier", "ece", "logloss", "abs_itl"]:
                j["dd"] = j[v + "_s"] - j[v + "_o"]; m_, l_, h_ = pf.cluster_boot(j, "dd", ("cl", "draw"))
                pr[v], pr[v + "_lo"], pr[v + "_hi"] = m_, l_, h_
            pair.append(pr)
    S, P = pd.DataFrame(rows), pd.DataFrame(pair)
    S.to_csv(f"{OUT}/{tag}_summary.csv", index=False); P.to_csv(f"{OUT}/{tag}_paired.csv", index=False)
    return S, P


def show(S, P, groupcols, strats=None):
    for gv, g in S.groupby(groupcols):
        log(f"  -- {gv}")
        for _, r in g.iterrows():
            if strats and r.strategy not in strats:
                continue
            log(f"     {r.strategy:32s} harm {100*r.harm:5.1f}% [{100*r.harm_lo:4.1f},{100*r.harm_hi:4.1f}]  dBAcc {r.d_bacc:+.3f} [{r.d_bacc_lo:+.3f},{r.d_bacc_hi:+.3f}]"
                f"  dBrier {r.d_brier:+.4f} [{r.d_brier_lo:+.4f},{r.d_brier_hi:+.4f}]  dECE {r.d_ece:+.3f} [{r.d_ece_lo:+.3f},{r.d_ece_hi:+.3f}]  dLogLoss {r.d_logloss:+.3f}")


def nacc_meta():
    """Centre (NACCADC) and scanner vendor of the earliest SCAN scan per participant."""
    s = pd.read_csv("data/raw/nacc/investigator_scan_clariti_mrisbm_nacc75.csv", usecols=["NACCADC", "NACCID", "SCANDT", "T1SERIESINSTANCEUID"])
    s["dt"] = pd.to_datetime(s.SCANDT, errors="coerce"); s = s.dropna(subset=["dt"]).sort_values(["NACCID", "dt"]).groupby("NACCID", as_index=False).first()
    # the de-identified series UIDs differ between the SBM and QC files, so the scan is matched on participant and study date
    q = pd.read_csv("data/raw/nacc/investigator_scan_clariti_mriqc_nacc75.csv", usecols=["NACCID", "STUDYDATE", "SCANNERMANUFACTURER", "SCANNERMODEL"], low_memory=False)
    q["dt"] = pd.to_datetime(q.STUDYDATE, errors="coerce"); q = q.dropna(subset=["SCANNERMANUFACTURER"]).drop_duplicates(["NACCID", "dt"])
    s = s.merge(q[["NACCID", "dt", "SCANNERMANUFACTURER", "SCANNERMODEL"]], on=["NACCID", "dt"], how="left")
    s["subject"] = "nacc_" + s.NACCID.astype(str)
    return s.set_index("subject")[["NACCADC", "SCANNERMANUFACTURER", "SCANNERMODEL", "dt"]]


# ================================================================== R1
if "R1" in PARTS:
    log("\n== R1: ablation and conventional recalibration (k = 10, 25; 10 draws; test half of each target) ==")
    recs = []
    jobs = [(tk, s_, t_) for tk in ("cn_vs_ci", "cn_vs_mci") for s_, t_ in (("ADNI", "OASIS1"), ("OASIS1", "ADNI"), ("ADNI", "MiND"), ("OASIS1", "MiND"))] + [
            ("cn_vs_mci", "ADNI", "Aarhus"), ("cn_vs_mci", "OASIS1", "Aarhus"),
            ("cn_vs_mci", "ADNI", "NACC"), ("cn_vs_mci", "OASIS1", "NACC"), ("cn_vs_ci", "ADNI", "NACC"), ("cn_vs_ci", "OASIS1", "NACC")]
    for task, s, t in jobs:
        T = td(raw[t], task); lam, pi_s = frozen(task, s, t, T)
        recs += run_target(task, s, t, T, lam, pi_s)
        print("R1", task, s, t, flush=True)
    R = pd.DataFrame(recs)
    R["cohort"] = np.where(R.direction.str.endswith("NACC"), "NACC (held out)", np.where(R.direction.str.endswith("Aarhus"), "Aarhus (held out)", "development"))
    R.to_csv(f"{OUT}/R1_records.csv", index=False)
    S, P = summarise(R, ["cohort", "task"], tag="R1")
    show(S, P, ["cohort", "task"])
    log("  paired SAAC - comparator (BAcc; Brier; ECE):")
    for _, r in P.iterrows():
        log(f"     {r.cohort:18s} {r.task:9s} {r.comparison:44s} dBAcc {r.bacc:+.4f} [{r.bacc_lo:+.4f},{r.bacc_hi:+.4f}]  dHarm {100*r.harm:+.1f} [{100*r.harm_lo:+.1f},{100*r.harm_hi:+.1f}]"
            f"  dBrier {r.brier:+.4f} [{r.brier_lo:+.4f},{r.brier_hi:+.4f}]  dECE {r.ece:+.3f} [{r.ece_lo:+.3f},{r.ece_hi:+.3f}]")
    # frozen calibration of the external models, full metrics with participant-bootstrap CIs
    rows = []
    for task, s, t in jobs:
        T = td(raw[t], task); y = T.dx.to_numpy(); lam, pi_s = frozen(task, s, t, T); rng = np.random.default_rng(0)
        for m, (l, _) in lam.items():
            p = sig(l); base = all_metrics(y, p, pi_s); bs = []
            for _ in range(500):
                i = rng.integers(0, len(y), len(y))
                if len(np.unique(y[i])) == 2:
                    bs.append([all_metrics(y[i], p[i], pi_s)[c] for c in ("auc", "bacc", "brier", "ece", "cal_itl", "cal_slope")])
            bs = np.array(bs); r = dict(task=task, direction=f"{s} -> {t}", model=m, n=len(y))
            for j, c in enumerate(("auc", "bacc", "brier", "ece", "cal_itl", "cal_slope")):
                r[c], r[c + "_lo"], r[c + "_hi"] = base[c], np.percentile(bs[:, j], 2.5), np.percentile(bs[:, j], 97.5)
            rows.append(r)
    FC = pd.DataFrame(rows); FC.to_csv(f"{OUT}/R1_frozen_calibration.csv", index=False)
    log("  frozen external calibration (all metrics, 95% CI):"); log(FC.round(3).to_string(index=False))

# ================================================================== R2
if "R2" in PARTS:
    log("\n== R2: NACC by centre and by scanner vendor (each as its own target; k = 10; 10 draws) ==")
    meta = nacc_meta(); recs, crow = [], []
    for task in ("cn_vs_mci", "cn_vs_ci"):
        T = td(raw["NACC"], task); T = T.join(meta, on="subject"); yT = T.dx.to_numpy()
        for s in ("ADNI", "OASIS1"):
            lam, pi_s = frozen(task, s, "NACC", td(raw["NACC"], task))
            for unit, col in [u for u in (("centre", "NACCADC"), ("vendor", "SCANNERMANUFACTURER")) if os.environ.get("R2UNIT", u[0]) == u[0]]:
                for c, g in T.groupby(col):
                    idx = g.index.to_numpy(); n1 = int(g.dx.sum()); n0 = len(g) - n1
                    if min(n0, n1) < 15 or len(g) < 60:
                        continue
                    Tc = T.loc[idx].reset_index(drop=True)
                    lc = {m: (l[idx], ls) for m, (l, ls) in lam.items()}
                    for m, (l, _) in lc.items():
                        mt = all_metrics(Tc.dx.to_numpy(), sig(l), pi_s)
                        crow.append(dict(unit=unit, level=str(c), task=task, direction=f"{s} -> NACC", model=m, n=len(Tc), n_ci=n1,
                                         auc=mt["auc"], bacc=mt["bacc"], ece=mt["ece"], cal_itl=mt["cal_itl"], kappa_u=label_free_shift(l, lam[m][1])))
                    recs += run_target(task, s, "NACC", Tc, lc, pi_s, ks=(10,) if unit == "centre" else (10, 25),
                                       strats=["none", "SAAC", "full (w=1)", "fixed w=0.5", "Bayes intercept, prior sd 1", "Platt (ridge)", "Bayes Platt (Laplace)"],
                                       extra={unit: str(c), "unit": unit})
            print("R2", task, s, flush=True)
    tagu = os.environ.get("R2UNIT", "")
    R = pd.DataFrame(recs); R.to_csv(f"{OUT}/R2_records{tagu}.csv", index=False)
    CR = pd.DataFrame(crow); CR.to_csv(f"{OUT}/R2_frozen_by_unit{tagu}.csv", index=False)
    for unit in [u for u in ("centre", "vendor") if (R.unit == u).any()]:
        Q = R[R.unit == unit]; C = CR[CR.unit == unit]
        log(f"  {unit}: {C.level.nunique()} levels eligible; frozen AUC range {C.auc.min():.2f}-{C.auc.max():.2f} (median {C.auc.median():.2f}); "
            f"kappa_U range {C.kappa_u.min():+.2f} to {C.kappa_u.max():+.2f}; ECE median {C.ece.median():.2f}")
        cl = (unit, "direction", "model")
        S, P = summarise(Q, ["task"], cl=cl, tag=f"R2_{unit}")
        show(S, P, ["task"])
        for _, r in P.iterrows():
            log(f"     paired {r.task:9s} {r.comparison:40s} dBAcc {r.bacc:+.4f} [{r.bacc_lo:+.4f},{r.bacc_hi:+.4f}]  dHarm {100*r.harm:+.1f} [{100*r.harm_lo:+.1f},{100*r.harm_hi:+.1f}]  dBrier {r.brier:+.4f} [{r.brier_lo:+.4f},{r.brier_hi:+.4f}]")
        # share of units in which SAAC harmed more often than full recalibration
        key = ["task", "direction", "model", "k", "draw", unit]
        Mx = Q.pivot_table(index=key, columns="strategy", values="bacc").reset_index()
        for st in ("SAAC", "full (w=1)", "fixed w=0.5"):
            Mx[f"h_{st}"] = (Mx[st] - Mx["none"] <= -NEG).astype(float)
        U = Mx.groupby(unit)[[f"h_SAAC", "h_full (w=1)", "h_fixed w=0.5"]].mean()
        log(f"     {unit}s where harm rate SAAC < full: {(U['h_SAAC'] < U['h_full (w=1)']).sum()}, equal: {(U['h_SAAC'] == U['h_full (w=1)']).sum()}, "
            f"greater: {(U['h_SAAC'] > U['h_full (w=1)']).sum()} (of {len(U)})")
        U.to_csv(f"{OUT}/R2_{unit}_harm_by_level.csv")

# ================================================================== R3
if "R3" in PARTS:
    log(f"\n== R3: NACC without the {len(MISSING)} systematically missing features (source models refitted on {len(feats) - len(MISSING)}) ==")
    keep = [f for f in feats if f not in MISSING]; recs, rows = [], []
    for task in ("cn_vs_mci", "cn_vs_ci"):
        T = td(raw["NACC"], task); y = T.dx.to_numpy()
        for s in ("ADNI", "OASIS1"):
            for fs, tag, use in (("150 (locked; 14 imputed)", "", None), (f"{len(keep)} available", "_136", keep)):
                lam, pi_s = frozen(task, s, "NACC", T, use=use, tag=tag)
                for m, (l, _) in lam.items():
                    mt = all_metrics(y, sig(l), pi_s)
                    rows.append(dict(task=task, direction=f"{s} -> NACC", model=m, featureset=fs, auc=mt["auc"], bacc=mt["bacc"], ece=mt["ece"], brier=mt["brier"]))
                recs += run_target(task, s, "NACC", T, lam, pi_s, strats=["none", "SAAC", "full (w=1)", "fixed w=0.5"], extra={"featureset": fs})
    F3 = pd.DataFrame(rows); F3.to_csv(f"{OUT}/R3_frozen.csv", index=False)
    log(F3.pivot_table(index=["task", "direction", "model"], columns="featureset", values="auc").round(3).to_string())
    R = pd.DataFrame(recs); R.to_csv(f"{OUT}/R3_records.csv", index=False)
    S, P = summarise(R, ["featureset", "task"], tag="R3"); show(S, P, ["featureset", "task"], ["SAAC", "full (w=1)", "fixed w=0.5"])

# ================================================================== R4
if "R4" in PARTS:
    log("\n== R4: diagnosis-matching window (scan-visit gap) 90 / 180 (locked) / 365 days ==")
    recs, rows = [], []
    for win in (90, 180, 365):
        D = pd.read_csv(f"data/raw/nacc/derived/nacc_win{win}.csv")
        for task in ("cn_vs_mci", "cn_vs_ci"):
            T = td(D, task); y = T.dx.to_numpy()
            for s in ("ADNI", "OASIS1"):
                lam, pi_s = frozen(task, s, "NACC", T, tag="" if win == 180 else f"_win{win}")
                for m, (l, _) in lam.items():
                    mt = all_metrics(y, sig(l), pi_s)
                    rows.append(dict(window=win, task=task, direction=f"{s} -> NACC", model=m, n=len(y), n_ci=int(y.sum()), auc=mt["auc"], bacc=mt["bacc"], ece=mt["ece"]))
                recs += run_target(task, s, "NACC", T, lam, pi_s, strats=["none", "SAAC", "full (w=1)", "fixed w=0.5"], extra={"window": win})
    F4 = pd.DataFrame(rows); F4.to_csv(f"{OUT}/R4_frozen.csv", index=False)
    log(F4.pivot_table(index=["task", "direction", "model"], columns="window", values="auc").round(3).to_string())
    log(F4.groupby(["window", "task"])[["n", "n_ci"]].first().to_string())
    R = pd.DataFrame(recs); R.to_csv(f"{OUT}/R4_records.csv", index=False)
    S, P = summarise(R, ["window", "task"], tag="R4"); show(S, P, ["window", "task"], ["SAAC", "full (w=1)", "fixed w=0.5"])

# ================================================================== R5
if "R5" in PARTS:
    log("\n== R5: possible ADNI participants in NACC (morphometric fingerprint) ==")
    common = [f for f in feats if f not in MISSING and f.startswith(("area_", "thk_", "gmv_"))]
    z = lambda X: (X - np.nanmean(X, 0)) / (np.nanstd(X, 0) + 1e-9)
    sb = pd.read_csv("data/raw/nacc/investigator_scan_clariti_mrisbm_nacc75.csv", low_memory=False)
    import re
    ren = {}
    for c in sb.columns:
        mm = re.fullmatch(r"(LH|RH)([A-Z]+)(GVOL|SAREA|AVGTH)", c)
        if mm:
            ren[c] = {"GVOL": "gmv", "SAREA": "area", "AVGTH": "thk"}[mm.group(3)] + f"_{mm.group(1).lower()}_{mm.group(2).lower()}"
    sb = sb.rename(columns=ren); sb["dt"] = pd.to_datetime(sb.SCANDT, errors="coerce"); sb = sb.dropna(subset=["dt"]).sort_values(["NACCID", "dt"])
    G = sb.groupby("NACCID"); first, second = G.nth(0), G.nth(1)
    second = second[second.NACCID.isin(first.NACCID)]
    F1 = first.set_index("NACCID")[common].apply(pd.to_numeric, errors="coerce"); F2 = second.set_index("NACCID")[common].apply(pd.to_numeric, errors="coerce")
    mu, sd = F1.mean(), F1.std()
    Z1, Z2 = ((F1 - mu) / sd).fillna(0), ((F2 - mu) / sd).fillna(0)
    ids = F2.index.intersection(Z1.index)
    rc = lambda A, B: (A - A.mean(1, keepdims=True)) @ (B - B.mean(1, keepdims=True)).T / (
        np.linalg.norm(A - A.mean(1, keepdims=True), axis=1)[:, None] * np.linalg.norm(B - B.mean(1, keepdims=True), axis=1)[None, :])
    same = np.diag(rc(Z1.loc[ids].to_numpy(), Z2.loc[ids].to_numpy()))
    rng = np.random.default_rng(0); perm = rng.permutation(len(ids))
    diff = np.diag(rc(Z1.loc[ids].to_numpy(), Z2.loc[ids].to_numpy()[perm]))
    thr = float(np.percentile(same, 1))
    A = raw["ADNI"]; Ad = A[common].apply(pd.to_numeric, errors="coerce")
    ZA = ((Ad - Ad.mean()) / Ad.std()).fillna(0).to_numpy()
    N = raw["NACC"]; Nd = N[common]; ZN = ((Nd - Nd.mean()) / Nd.std()).fillna(0).to_numpy()
    C = rc(ZN, ZA); best = C.max(1); jbest = C.argmax(1)
    agegap = N.age.to_numpy() - A.age.to_numpy()[jbest]; sexok = N.sex.to_numpy() == A.sex.to_numpy()[jbest]
    # null for a best match among ~956 different people: NACC first scans against 956 other NACC participants
    nb = []
    for rep in range(3):
        rr = np.random.default_rng(rep); ii = rr.permutation(len(ZN)); a_, b_ = ii[:1500], ii[1500:1500 + len(ZA)]
        nb.append(rc(ZN[a_], ZN[b_]).max(1))
    nb = np.concatenate(nb); thr = float(max(np.percentile(nb, 99.9), np.percentile(same, 25)))
    log(f"  null best match among {len(ZA)} different NACC persons: median {np.median(nb):.3f}, 99.9th percentile {np.percentile(nb, 99.9):.3f}; "
        f"same-person 25th percentile {np.percentile(same, 25):.3f}; threshold used {thr:.3f}")
    flag = (best >= thr) & sexok & (agegap > -1)
    log(f"  NACC repeat scans of the same person (n = {len(ids)}): profile r median {np.median(same):.3f}, 25th percentile {np.percentile(same, 25):.3f}; "
        f"different persons (one random pair each): median {np.median(diff):.3f}, 99.9th percentile {np.percentile(diff, 99.9):.3f}")
    log(f"  NACC x ADNI: best-match r median {np.median(best):.3f}, max {best.max():.3f}; candidate same-person pairs "
        f"(r >= {thr:.3f}, same sex, NACC age >= ADNI age - 1): {int(flag.sum())} of {len(N)}")
    pd.DataFrame({"subject": N.subject, "best_r": best, "same_sex": sexok, "age_gap": agegap, "flag": flag}).to_csv(f"{OUT}/R5_overlap_check.csv", index=False)
    pd.DataFrame({"same_person_r": same, "different_person_r": diff}).to_csv(f"{OUT}/R5_reference_distributions.csv", index=False)
    if flag.any():
        drop = set(N.subject[flag]); rows = []
        for task in ("cn_vs_mci", "cn_vs_ci"):
            T = td(raw["NACC"], task); keepi = ~T.subject.isin(drop).to_numpy(); y = T.dx.to_numpy()
            for s in ("ADNI", "OASIS1"):
                lam, pi_s = frozen(task, s, "NACC", T)
                for m, (l, _) in lam.items():
                    rows.append(dict(task=task, direction=f"{s} -> NACC", model=m, auc_all=roc_auc_score(y, l), auc_excl=roc_auc_score(y[keepi], l[keepi]), n_excl=int((~keepi).sum())))
        X5 = pd.DataFrame(rows); X5.to_csv(f"{OUT}/R5_excluding_candidates.csv", index=False); log(X5.round(3).to_string(index=False))

# ================================================================== R6
if "R6" in PARTS:
    log("\n== R6: transfer index vs ADNI disease-effect ranking (LR, frozen; paired participant bootstrap of AUC difference) ==")
    F = FEAT[FEAT.feature.isin(feats)]
    ti = F.sort_values("TI", ascending=False).feature.tolist(); eff = F.reindex(F.d_ci_ADNI.abs().sort_values(ascending=False).index).feature.tolist()
    rows = []
    for t, tasks in (("MiND", ("cn_vs_mci",)), ("Aarhus", ("cn_vs_mci",)), ("NACC", ("cn_vs_mci", "cn_vs_ci"))):
        for task in tasks:
            T = td(raw[t], task); y = T.dx.to_numpy()
            for s in ("ADNI", "OASIS1"):
                S = td(raw[s], task); ys = S.dx.to_numpy()
                ext = lambda fs: fit_predict("LR", *(lambda pr: (pr.transform(S), ys, pr.transform(T)))(Prep(list(fs), transform="w").fit(S)))
                pa150 = ext(feats)
                for k in (10, 20, 30, 50):
                    pa, pb = ext(ti[:k]), ext(eff[:k])
                    d, l_, h_, p = bootstrap_auc_diff(y, pa, pb, n=2000)
                    d2, l2, h2, p2 = bootstrap_auc_diff(y, pa, pa150, n=2000)
                    rows.append(dict(target=t, task=task, direction=f"{s} -> {t}", k=k, auc_ti=roc_auc_score(y, pa), auc_effect=roc_auc_score(y, pb),
                                     auc_all150=roc_auc_score(y, pa150), d_ti_minus_effect=d, lo=l_, hi=h_, p=p, d_ti_minus_all=d2, lo_all=l2, hi_all=h2, p_all=p2,
                                     overlap=len(set(ti[:k]) & set(eff[:k]))))
            print("R6", t, task, flush=True)
    X6 = pd.DataFrame(rows); X6.to_csv(f"{OUT}/R6_ti_vs_effect.csv", index=False); log(X6.round(3).to_string(index=False))

open(f"{OUT}/REVISION_SUMMARY_{'_'.join(PARTS)}{os.environ.get('R2UNIT', '')}.txt", "w", encoding="utf-8").write("\n".join(LOG) + "\n"); print("REVISION DONE", PARTS)
