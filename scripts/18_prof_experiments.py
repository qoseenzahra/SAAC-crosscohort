"""Experiments requested by Prof. Wu (8 Dec 2026), with SAAC kept FROZEN (lock verified first).

A  Strategy comparison: no adaptation, full recalibration (w = 1), FIXED-weight recalibration
   (w = 0.25, 0.5, 0.75) and SAAC (adaptive w), on the development directions and on held-out
   Aarhus. Negative-adaptation rate, mean change in balanced accuracy, regret against the better
   of {none, full} on the same draw, with cluster-bootstrap 95% CIs and paired SAAC-vs-other
   differences. Risk-coverage curves (BAcc vs coverage, AURC) for none / full / w=0.5 / SAAC.
B  What drives SAAC: (i) reference sample size k (from A), (ii) target disease prevalence
   (target re-sampled to 20/35/50/65% before the pool/test split; frozen predictions reused),
   (iii) cohort shift, controlled: ADNI split into source/target halves and the target W-scores
   moved by delta x (observed OASIS-1 - ADNI CN offset), delta = 0 ... 1.
C  Feature panels: top 10/20/30/50 most transferable features (TI, ranked on ADNI<->OASIS-1 only),
   top-k by ADNI disease effect alone, all 150, and 200 random panels per size; external AUC on
   MiND and Aarhus (logistic regression).
D  Abnormality detection with regularised / lower-dimensional detectors (scripts/ood_variants.py)
   for ADNI and OASIS-1 sources: target flag rates, and whether rejecting atypical scans helps
   (risk-coverage by atypicality vs by uncertainty vs both).

python scripts/18_prof_experiments.py [A B C D]     (XC_MODELS=LR,RF to restrict models)
"""
import hashlib, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts")); os.chdir(ROOT)
import numpy as np, pandas as pd, yaml
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from braintab_xc.evaluate import Prep, fit_predict, source_oof, target_split, draw_k
from braintab_xc.metrics import all_metrics, bootstrap_auc
from braintab_xc.models import available
from braintab_xc.calibrate import logit
from braintab_xc.tasks import make_task
from saac_lib import SAAC, OODDetector, sig, label_free_shift
import ood_variants

NEG = 0.02
FIXED = (0.25, 0.5, 0.75)
COV_GRID = np.round(np.arange(0.30, 1.0001, 0.05), 2)
SYNTH = os.environ.get("XC_SYNTH_TEST") == "1"          # local smoke test only (synthetic data)
PARTS = [a.upper() for a in sys.argv[1:]] or ["A", "B", "C", "D"]


# ----------------------------------------------------------------------------- setup
def setup():
    if SYNTH:
        return synth_setup()
    from braintab_xc import protocol as pc
    lock = json.load(open("results/saac/protocol_saac.json"))
    for f, h in lock["code_sha256"].items():
        if hashlib.sha256(open(f, "rb").read()).hexdigest() != h:
            sys.exit(f"SAAC code changed after the development run: {f} - refused")
    P0 = yaml.safe_load(open("configs/paths.yaml")); res = P0["out"]
    pc.verify_source(f"{res}/protocol_source", ROOT)
    P = pc.verify(f"{res}/protocol", {"A": P0["adni"], "B": "data/oasis1.csv"})
    raw = {"ADNI": pd.read_csv(P0["adni"]), "OASIS1": pd.read_csv("data/oasis1.csv"),
           "MiND": pd.read_csv("data/mind.csv"), "Aarhus": pd.read_csv("data/aarhus.csv")}
    if os.path.exists("data/ucsf.csv"):
        raw["UCSF"] = pd.read_csv("data/ucsf.csv")
    F = pd.read_csv(f"{res}/features/FEATURE_transfer.csv")
    return res, P["features"], P["age_range"], P["main_models"], raw, F


def synth_setup():
    rng = np.random.default_rng(0); p = 40; feats = [f"vol_f{i}" for i in range(p)]
    def make(n, off, prev, dem=True):
        dx3 = rng.choice([0, 1, 2] if dem else [0, 1], n, p=[1 - prev, prev * 0.7, prev * 0.3] if dem else [1 - prev, prev])
        X = rng.normal(size=(n, p)) + off; X[:, :10] -= 0.6 * (dx3[:, None] > 0)
        d = pd.DataFrame(X, columns=feats); d["age"] = rng.uniform(60, 85, n); d["sex"] = rng.integers(0, 2, n)
        d["etiv"] = rng.normal(1500, 100, n); d["dx3"] = dx3; d["dx"] = (dx3 > 0).astype(int); return d
    raw = {"ADNI": make(400, 0, 0.4), "OASIS1": make(160, 0.8, 0.45), "MiND": make(150, 0.2, 0.3, False),
           "Aarhus": make(65, 0.3, 0.6, False)}
    F = pd.DataFrame({"feature": feats, "TI": np.r_[np.linspace(0.9, 0.5, 10), np.linspace(0.3, 0, p - 10)],
                      "d_ci_ADNI": np.r_[-0.6 * np.ones(10), np.zeros(p - 10)], "d_off_ADNI_OASIS1": 0.8})
    os.makedirs("results_synth_test", exist_ok=True)
    return "results_synth_test", feats, (56.4, 89.5), ["LR", "RF"], raw, F


def task_df(df, task, lo, hi, feats):
    if task == "cn_vs_ci":
        d = make_task(df, "cn_vs_ci")
    else:
        d = df[df["dx3"].isin([0, 1])].copy() if "dx3" in df else df.copy()
        d["dx"] = (d["dx3"] if "dx3" in d else d["dx"]).astype(int); d = d.reset_index(drop=True)
    d = d[(d.age >= lo) & (d.age <= hi)].reset_index(drop=True)
    for f in feats:
        if f not in d:
            d[f] = np.nan
    return d


def bacc(y, p, tau):
    return balanced_accuracy_score(y, (p >= tau).astype(int))


def strategies(sa, lam, pi_s):
    st = {"none": (lam, pi_s)}
    if np.isfinite(sa.se2_):
        st["full (w=1)"] = (sa.lam(lam, 1.0), sa.tau(1.0))
        for w in FIXED:
            st[f"fixed w={w}"] = (sa.lam(lam, w), sa.tau(w))
    st["SAAC"] = (sa.lam(lam), sa.tau())
    return st


def wof(name, sa):
    if name == "none":
        return 0.0
    if name == "SAAC":
        return sa.w_
    return 1.0 if name.startswith("full") else float(name.split("=")[1])


def rc_curve(y, p, tau, unc):
    """BAcc when the most uncertain are rejected first, on COV_GRID (risk-coverage)."""
    order = np.argsort(unc); n = len(y); out = []
    for c in COV_GRID:
        keep = order[:max(6, int(round(c * n)))]
        yk = y[keep]
        out.append(bacc(yk, p[keep], tau) if len(np.unique(yk)) == 2 else np.nan)
    return np.array(out)


def cluster_boot(df, value, clusters=("model", "draw"), n=2000, seed=0):
    """Mean and percentile 95% CI, resampling whole clusters (model x draw) with replacement."""
    g = df.groupby(list(clusters))[value].mean().to_numpy()
    if len(g) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed); b = rng.choice(g, (n, len(g))).mean(1)
    return float(np.mean(g)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


# ----------------------------------------------------------------------------- A
def part_A(res, feats, rng_age, models, raw, out):
    lo, hi = rng_age; recs, curves = [], []
    jobs = [(task, s, t) for task in ("cn_vs_ci", "cn_vs_mci")
            for s, t in (("ADNI", "OASIS1"), ("OASIS1", "ADNI"), ("ADNI", "MiND"), ("OASIS1", "MiND"))]
    jobs += [("cn_vs_mci", s, t) for t in ("Aarhus", "UCSF") if t in raw for s in ("ADNI", "OASIS1")]
    jobs += [("cn_vs_ci", s, "UCSF") for s in ("ADNI", "OASIS1") if "UCSF" in raw]
    cache = f"{out}/cache"; os.makedirs(cache, exist_ok=True)
    for task, s, t in jobs:
        S, T = task_df(raw[s], task, lo, hi, feats), task_df(raw[t], task, lo, hi, feats)
        ys, yT = S.dx.to_numpy(), T.dx.to_numpy(); pi_s = float(ys.mean())
        pr = Prep(feats, transform="w").fit(S); Xs, Xt = pr.transform(S), pr.transform(T)
        pool, test = target_split(T); yte = yT[test]
        held = t in ("Aarhus", "UCSF")
        KS = (10,) if t == "UCSF" else (10, 25) if held else (10, 25, 50, 100)
        for m in models:
            t0 = time.time(); cf = f"{cache}/{task}_{s}_{t}_{m}.npz"
            if os.path.exists(cf):
                z = np.load(cf); lam, lam_s = z["lam"], z["lam_s"]
            else:
                lam = logit(fit_predict(m, Xs, ys, Xt)); lam_s = logit(source_oof(S, feats, m, dict(transform="w")))
                np.savez(cf, lam=lam, lam_s=lam_s, yT=yT, ys=ys)
            kap = label_free_shift(lam, lam_s)
            for k in KS:
                kk = min(k, len(pool))
                for d in range(10):
                    R = draw_k(T, pool, kk, d)
                    sa = SAAC(pi_s, kap).fit(lam[R], yT[R])
                    for name, (lt, tau) in strategies(sa, lam[test], pi_s).items():
                        pp = sig(lt); mt = all_metrics(yte, pp, tau)
                        recs.append(dict(task=task, direction=f"{s} -> {t}", held_out=held, model=m, k=k, draw=d, strategy=name,
                                         kappa_u=kap, w=wof(name, sa),
                                         auc=mt["auc"], bacc=mt["bacc"], ece=mt["ece"]))
                        if k == 25 and name in ("none", "full (w=1)", "fixed w=0.5", "SAAC"):
                            c = rc_curve(yte, pp, tau, -np.abs(lt - logit(tau)))
                            curves += [dict(task=task, direction=f"{s} -> {t}", held_out=held, model=m, draw=d, strategy=name,
                                            coverage=cv, bacc=b) for cv, b in zip(COV_GRID, c)]
            print(f"A {task} {s}->{t} {m} kappa_U={kap:+.2f} ({(time.time()-t0)/60:.1f} min)", flush=True)
    R = pd.DataFrame(recs); R.to_csv(f"{out}/A_strategy_records.csv", index=False)
    C = pd.DataFrame(curves); C.to_csv(f"{out}/A_risk_coverage_curves.csv", index=False)
    summarise_A(R, C, models, out)
    return R


def summarise_A(R, C, models, out):
    key = ["task", "direction", "model", "k", "draw"]
    base = R[R.strategy == "none"][key + ["bacc"]].rename(columns={"bacc": "b_none"})
    full = R[R.strategy == "full (w=1)"][key + ["bacc"]].rename(columns={"bacc": "b_full"})
    M = R.merge(base, on=key).merge(full, on=key, how="left")
    M["d_bacc"] = M.bacc - M.b_none; M["neg"] = (M.d_bacc <= -NEG).astype(float)
    M["regret"] = np.maximum(M.b_none, M.b_full) - M.bacc
    M = M[M.model != "TabM"]; M.to_csv(f"{out}/A_strategy_vs_none.csv", index=False)
    rows = []
    groups = [("development, CN vs CI", (M.task == "cn_vs_ci") & ~M.held_out),
              ("development, CN vs MCI", (M.task == "cn_vs_mci") & ~M.held_out)]
    groups += [(f"held out, {tk}, {d}", (M.direction == d) & (M.task == tk)) for tk, d in
               sorted(set(map(tuple, M[M.held_out][["task", "direction"]].to_numpy())))]
    for coh in ("Aarhus", "UCSF"):
        for tk in ("cn_vs_mci", "cn_vs_ci"):
            mk = M.held_out & M.direction.str.endswith(coh) & (M.task == tk)
            if mk.any():
                groups += [(f"held out, {coh}, {tk}, all", mk)]
    for gname, mask in groups:
        for st in ["full (w=1)"] + [f"fixed w={w}" for w in FIXED] + ["SAAC"]:
            g = M[mask & (M.strategy == st) & M.k.isin([10, 25])]
            if not len(g):
                continue
            g = g.assign(cl=g.direction + "|" + g.model)
            neg = cluster_boot(g, "neg", ("cl", "draw")); dlt = cluster_boot(g, "d_bacc", ("cl", "draw"))
            reg = cluster_boot(g, "regret", ("cl", "draw"))
            rows.append(dict(group=gname, strategy=st, w=g.w.mean(), neg_rate=neg[0], neg_lo=neg[1], neg_hi=neg[2],
                             d_bacc=dlt[0], d_lo=dlt[1], d_hi=dlt[2], regret=reg[0], regret_lo=reg[1], regret_hi=reg[2], n=len(g)))
    S = pd.DataFrame(rows); S.to_csv(f"{out}/A_strategy_summary.csv", index=False)
    # paired SAAC - other differences (same direction, model, k, draw)
    P = []
    sa = M[M.strategy == "SAAC"].set_index(key)
    for gname, mask in groups:
        for st in ["full (w=1)", "fixed w=0.5"]:
            o = M[mask & (M.strategy == st) & M.k.isin([10, 25])].set_index(key)
            j = sa.join(o, lsuffix="_s", rsuffix="_o", how="inner").reset_index()
            if not len(j):
                continue
            j["dneg"] = j.neg_s - j.neg_o; j["dbacc"] = j.bacc_s - j.bacc_o; j["cl"] = j.direction + "|" + j.model
            a, b = cluster_boot(j, "dneg", ("cl", "draw")), cluster_boot(j, "dbacc", ("cl", "draw"))
            P.append(dict(group=gname, comparison=f"SAAC - {st}", d_neg=a[0], d_neg_lo=a[1], d_neg_hi=a[2],
                          d_bacc=b[0], d_bacc_lo=b[1], d_bacc_hi=b[2],
                          saac_better=int((j.bacc_s > j.bacc_o + 1e-9).sum()), other_better=int((j.bacc_o > j.bacc_s + 1e-9).sum()), n=len(j)))
    pd.DataFrame(P).to_csv(f"{out}/A_paired_differences.csv", index=False)
    K = M[~M.held_out & M.strategy.isin(["full (w=1)", "fixed w=0.5", "SAAC"])].groupby(["task", "strategy", "k"]).agg(
        w=("w", "mean"), neg_rate=("neg", "mean"), d_bacc=("d_bacc", "mean"), regret=("regret", "mean")).round(3).reset_index()
    K.to_csv(f"{out}/B_effect_of_k.csv", index=False)
    C = C[C.model != "TabM"]
    CC = C.groupby(["task", "direction", "strategy", "coverage"]).bacc.mean().reset_index()
    CC.to_csv(f"{out}/A_risk_coverage_mean.csv", index=False)
    A = C.assign(err=1 - C.bacc).groupby(["task", "direction", "strategy", "model", "draw"]).err.mean().reset_index()
    AU = []
    for (tk, dr, st), g in A.groupby(["task", "direction", "strategy"]):
        g = g.assign(cl=g.model)
        a = cluster_boot(g, "err", ("cl", "draw")); AU.append(dict(task=tk, direction=dr, strategy=st, aurc=a[0], aurc_lo=a[1], aurc_hi=a[2]))
    pd.DataFrame(AU).to_csv(f"{out}/A_aurc.csv", index=False)


# ----------------------------------------------------------------------------- B
def part_B(res, feats, rng_age, models, raw, out):
    lo, hi = rng_age; cache = f"{out}/cache"; rows = []
    # (ii) prevalence: frozen predictions (cache from A) re-used; target re-sampled to a prevalence
    for task in ("cn_vs_ci", "cn_vs_mci"):
        for s, t in (("ADNI", "OASIS1"), ("OASIS1", "ADNI"), ("ADNI", "MiND"), ("OASIS1", "MiND")):
            S = task_df(raw[s], task, lo, hi, feats); pi_s = float(S.dx.mean())
            for m in models:
                cf = f"{cache}/{task}_{s}_{t}_{m}.npz"
                if m == "TabM" or not os.path.exists(cf):
                    continue
                z = np.load(cf); lam_all, lam_s, yT = z["lam"], z["lam_s"], z["yT"]
                i0, i1 = np.where(yT == 0)[0], np.where(yT == 1)[0]
                for prev in (0.20, 0.35, 0.50, 0.65):
                    n1 = min(len(i1), int(len(i0) * prev / (1 - prev))); n0 = min(len(i0), int(n1 * (1 - prev) / prev))
                    for r in range(10):
                        rg = np.random.default_rng(500 + r)
                        idx = np.r_[rg.choice(i0, n0, replace=False), rg.choice(i1, n1, replace=False)]
                        lam, y = lam_all[idx], yT[idx]; kap = label_free_shift(lam, lam_s)
                        pool, test = train_test_split(np.arange(len(y)), test_size=0.5, stratify=y, random_state=r)
                        yp = y[pool]; a, b = pool[yp == 0], pool[yp == 1]
                        k1 = int(np.clip(round(25 * len(b) / len(pool)), 2, min(len(b), 23))); k0 = min(len(a), 25 - k1)
                        R = np.r_[rg.choice(a, k0, replace=False), rg.choice(b, k1, replace=False)]
                        sa = SAAC(pi_s, kap).fit(lam[R], y[R])
                        for name, (lt, tau) in strategies(sa, lam[test], pi_s).items():
                            rows.append(dict(factor="prevalence", level=prev, task=task, direction=f"{s} -> {t}", model=m, rep=r,
                                             strategy=name, kappa_u=kap, w=sa.w_ if name == "SAAC" else np.nan,
                                             bacc=bacc(y[test], sig(lt), tau)))
            print(f"B prevalence {task} {s}->{t}", flush=True)
    # (iii) controlled cohort shift inside ADNI
    fast = [m for m in models if m in ("LR", "RF", "XGBoost")]
    for task in ("cn_vs_ci", "cn_vs_mci"):
        A = task_df(raw["ADNI"], task, lo, hi, feats); O = task_df(raw["OASIS1"], task, lo, hi, feats)
        src_i, tgt_i = train_test_split(np.arange(len(A)), test_size=0.5, stratify=A.dx, random_state=11)
        S, T = A.iloc[src_i].reset_index(drop=True), A.iloc[tgt_i].reset_index(drop=True)
        ys, yT = S.dx.to_numpy(), T.dx.to_numpy(); pi_s = float(ys.mean())
        pr = Prep(feats, transform="w").fit(S); Xs, Xt0 = pr.transform(S), pr.transform(T)
        v = pr.transform(O)[O.dx.to_numpy() == 0].mean(0) - Xs[ys == 0].mean(0)   # observed CN offset (W-space)
        pool, test = target_split(T)
        for m in fast:
            lam_s = np.zeros(len(ys))
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=2026).split(Xs, ys):
                lam_s[te] = logit(fit_predict(m, Xs[tr], ys[tr], Xs[te]))
            for delta in (0.0, 0.25, 0.5, 0.75, 1.0):
                lam = logit(fit_predict(m, Xs, ys, Xt0 + delta * v)); kap = label_free_shift(lam, lam_s)
                for k in (10, 25, 50):
                    for d in range(10):
                        R = draw_k(T, pool, k, d); sa = SAAC(pi_s, kap).fit(lam[R], yT[R])
                        for name, (lt, tau) in strategies(sa, lam[test], pi_s).items():
                            rows.append(dict(factor="shift", level=delta, task=task, direction="ADNI half -> ADNI half + delta*offset",
                                             model=m, k=k, rep=d, strategy=name, kappa_u=kap, w=sa.w_ if name == "SAAC" else np.nan,
                                             bacc=bacc(yT[test], sig(lt), tau)))
            print(f"B shift {task} {m}", flush=True)
    B = pd.DataFrame(rows); B.to_csv(f"{out}/B_factor_records.csv", index=False)
    key = ["factor", "level", "task", "direction", "model", "k", "rep"]
    B["k"] = B["k"].fillna(25)
    base = B[B.strategy == "none"][key + ["bacc"]].rename(columns={"bacc": "b_none"})
    full = B[B.strategy == "full (w=1)"][key + ["bacc"]].rename(columns={"bacc": "b_full"})
    M = B.merge(base, on=key).merge(full, on=key, how="left")
    M["d_bacc"] = M.bacc - M.b_none; M["neg"] = (M.d_bacc <= -NEG).astype(float); M["regret"] = np.maximum(M.b_none, M.b_full) - M.bacc
    G = M[M.strategy.isin(["full (w=1)", "fixed w=0.5", "SAAC"])].groupby(["factor", "task", "level", "strategy"]).agg(
        kappa_u=("kappa_u", lambda s: s.abs().mean()), w=("w", "mean"), neg_rate=("neg", "mean"), d_bacc=("d_bacc", "mean"),
        regret=("regret", "mean"), n=("neg", "size")).round(3).reset_index()
    G.to_csv(f"{out}/B_factor_summary.csv", index=False)
    return G


# ----------------------------------------------------------------------------- C
def part_C(res, feats, rng_age, models, raw, out, n_random=200):
    lo, hi = rng_age
    F = FEAT.copy(); F = F[F.feature.isin(feats)]
    ti = F.sort_values("TI", ascending=False).feature.tolist()
    eff = F.reindex(F.d_ci_ADNI.abs().sort_values(ascending=False).index).feature.tolist()
    targets = [("cn_vs_mci", "MiND"), ("cn_vs_ci", "MiND"), ("cn_vs_mci", "Aarhus")] + ([("cn_vs_mci", "UCSF"), ("cn_vs_ci", "UCSF")] if "UCSF" in raw else [])
    rows = []; rng = np.random.default_rng(42)
    rand_sets = {k: [list(rng.choice(feats, k, replace=False)) for _ in range(n_random)] for k in (10, 20, 30, 50) if k < len(feats)}
    for task, t in targets:
        T = task_df(raw[t], task, lo, hi, feats); yT = T.dx.to_numpy()
        for s in ("ADNI", "OASIS1"):
            S = task_df(raw[s], task, lo, hi, feats); ys = S.dx.to_numpy()
            def ext(fs):
                pr = Prep(list(fs), transform="w").fit(S)
                return fit_predict("LR", pr.transform(S), ys, pr.transform(T))
            panels = [("all 150", feats)] + [(f"top-{k} transferable (TI)", ti[:k]) for k in (10, 20, 30, 50)] + \
                     [(f"top-{k} by ADNI disease effect", eff[:k]) for k in (10, 20, 30, 50)]
            for name, fs in panels:
                p = ext(fs); a = roc_auc_score(yT, p); l_, h_ = bootstrap_auc(yT, p, n=1000)
                rows.append(dict(task=task, direction=f"{s} -> {t}", panel=name, size=len(fs), auc=a, auc_lo=l_, auc_hi=h_))
            for k, sets in rand_sets.items():
                aucs = np.array([roc_auc_score(yT, ext(fs)) for fs in sets])
                ti_auc = [r["auc"] for r in rows if r["direction"] == f"{s} -> {t}" and r["task"] == task and r["panel"] == f"top-{k} transferable (TI)"][0]
                rows.append(dict(task=task, direction=f"{s} -> {t}", panel=f"random {k} (n={n_random})", size=k, auc=float(aucs.mean()),
                                 auc_lo=float(np.percentile(aucs, 2.5)), auc_hi=float(np.percentile(aucs, 97.5)),
                                 ti_percentile=float((aucs < ti_auc).mean())))
            print(f"C {task} {s}->{t}", flush=True)
    C = pd.DataFrame(rows); C.to_csv(f"{out}/C_feature_panels.csv", index=False)
    return C


# ----------------------------------------------------------------------------- D
def part_D(res, feats, rng_age, models, raw, out):
    lo, hi = rng_age; cache = f"{out}/cache"
    ti = FEAT.sort_values("TI", ascending=False).feature.tolist()[:30]
    cols = [feats.index(f) for f in ti if f in feats]
    rows, curves = [], []
    for s in ("ADNI", "OASIS1"):
        targets = [("cn_vs_ci", t) for t in ("ADNI", "OASIS1", "MiND") if t != s] + [("cn_vs_mci", "Aarhus")] + \
                  ([("cn_vs_mci", "UCSF")] if "UCSF" in raw else [])
        for task, t in targets:
            S, T = task_df(raw[s], task, lo, hi, feats), task_df(raw[t], task, lo, hi, feats)
            ys, yT = S.dx.to_numpy(), T.dx.to_numpy(); pi_s = float(ys.mean())
            pr = Prep(feats, transform="w").fit(S); Xs, Xt = pr.transform(S), pr.transform(T)
            pool, test = target_split(T); yte = yT[test]
            cf = f"{cache}/{task}_{s}_{t}_LR.npz"
            if os.path.exists(cf):
                z = np.load(cf); lam, lam_s = z["lam"], z["lam_s"]
            else:
                lam = logit(fit_predict("LR", Xs, ys, Xt)); lam_s = logit(source_oof(S, feats, "LR", dict(transform="w")))
            kap = label_free_shift(lam, lam_s)
            frozen = OODDetector().fit(Xs).flag(Xt[test], Xt).mean()
            for vname, det in ood_variants.variants(cols).items():
                det.fit(Xs); sc = det.score(Xt, Xt); fl = sc > det.thr_
                rows.append(dict(source=s, target=t, task=task, detector=vname, flag_rate_target=float(fl.mean()),
                                 flag_rate_test=float(fl[test].mean()), frozen_rule_check=float(frozen) if vname.startswith("lw_all") else np.nan,
                                 n_source=len(S), n_target=len(T)))
                for d in range(10):
                    R = draw_k(T, pool, 25, d); sa = SAAC(pi_s, kap).fit(lam[R], yT[R])
                    lt, tau = sa.lam(lam[test]), sa.tau(); pp = sig(lt); unc = -np.abs(lt - logit(tau))
                    ood = sc[test]; rk = lambda x: np.argsort(np.argsort(x)) / len(x)
                    for crit, u in (("uncertainty", unc), ("atypicality", ood), ("both (mean rank)", rk(unc) + rk(ood))):
                        c = rc_curve(yte, pp, tau, u)          # higher u = rejected first (lowest u kept)
                        curves += [dict(source=s, target=t, task=task, detector=vname, criterion=crit, draw=d, coverage=cv, bacc=b)
                                   for cv, b in zip(COV_GRID, c)]
            print(f"D {s}->{t}", flush=True)
    D = pd.DataFrame(rows); D.to_csv(f"{out}/D_ood_flag_rates.csv", index=False)
    Cv = pd.DataFrame(curves); Cv.to_csv(f"{out}/D_rejection_curves.csv", index=False)
    Cm = Cv.groupby(["source", "target", "detector", "criterion", "coverage"]).bacc.mean().reset_index()
    Cm.to_csv(f"{out}/D_rejection_curves_mean.csv", index=False)
    return D


# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    res, feats, rng_age, main_models, raw, FEAT = setup()
    models = available(os.environ.get("XC_MODELS", ",".join(main_models)).split(","))
    out = f"{res}/prof"; os.makedirs(out, exist_ok=True)
    json.dump({"date": time.strftime("%Y-%m-%d %H:%M"), "parts": PARTS, "models": models, "saac": "frozen v1.1 (lock verified)",
               "fixed_weights": FIXED, "neg_margin": NEG, "cohorts": list(raw)}, open(f"{out}/run_info.json", "w"), indent=1)
    L = []
    if "A" in PARTS:
        part_A(res, feats, rng_age, models, raw, out)
        L += ["== A: strategy comparison ==", pd.read_csv(f"{out}/A_strategy_summary.csv").round(3).to_string(index=False),
              "\nPaired SAAC - other:", pd.read_csv(f"{out}/A_paired_differences.csv").round(3).to_string(index=False),
              "\nAURC (lower is better):", pd.read_csv(f"{out}/A_aurc.csv").round(3).to_string(index=False)]
    if "B" in PARTS:
        G = part_B(res, feats, rng_age, models, raw, out)
        L += ["\n== B: factors ==", G.to_string(index=False)]
        if os.path.exists(f"{out}/B_effect_of_k.csv"):
            L += ["\nEffect of k:", pd.read_csv(f"{out}/B_effect_of_k.csv").to_string(index=False)]
    if "C" in PARTS:
        L += ["\n== C: feature panels ==", part_C(res, feats, rng_age, models, raw, out).round(3).to_string(index=False)]
    if "D" in PARTS:
        L += ["\n== D: abnormality detection ==", part_D(res, feats, rng_age, models, raw, out).round(3).to_string(index=False)]
    open(f"{out}/PROF_SUMMARY_{''.join(PARTS)}.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print("PROF EXPERIMENTS DONE ->", out)
