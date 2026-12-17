"""REVISION 2 (supervisor comments, 17 Dec 2026). Post hoc; frozen models, protocol and SAAC code are only read
(verified by 18_prof_experiments.setup()); predictions come from the locked caches.

 Q4  identical decision-threshold rules across recalibration methods (source prevalence, reference prevalence, SAAC rule)
 Q5  uncertainty: cluster bootstrap: pooled cohorts resample draw clusters (k, d); centres resample centres, then draw clusters
     within each centre (one within-centre resample per centre and replicate); test participants are
     resampled as well for dBAcc and Brier (not for harm). Models and source directions stay together in a draw
 Q7  harm thresholds 0.01 / 0.02 / 0.05 with event counts and denominators
 Q9  non-transductive shift: kappa_U from the adaptation pool only (test participants excluded)
 Q12 per-centre paired differences (data for the forest plot)
 Q18 reliability-diagram data (frozen, full, ridge Platt, SAAC)
python scripts/28_revision2.py"""
import importlib.util, os, sys, time, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts")); os.chdir(ROOT)
sys.argv = [sys.argv[0], "NONE"]
spec = importlib.util.spec_from_file_location("rev", "scripts/25b_revision.py"); rv = importlib.util.module_from_spec(spec); spec.loader.exec_module(rv)
import numpy as np, pandas as pd
from braintab_xc.evaluate import target_split, draw_k
from braintab_xc.calibrate import logit
from saac_lib import SAAC, sig, label_free_shift, fit_platt, LAM_CLIP

OUT = "results/revision2"; os.makedirs(OUT, exist_ok=True)
B = 1000; HARM = (0.01, 0.02, 0.05); LOG = [f"REVISION 2 RUN {time.strftime('%Y-%m-%d %H:%M')}"]


def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def methods(lam_R, y_R, lam_te, pi_s, kap, kap_pool):
    """Probability methods (linear predictor on the test half) and threshold rules."""
    c = lambda l: np.clip(l, -LAM_CLIP, LAM_CLIP)
    sa = SAAC(pi_s, kap).fit(lam_R, y_R); sp = SAAC(pi_s, kap_pool).fit(lam_R, y_R)
    a, b = fit_platt(lam_R, y_R); bm, Sg = rv.bayes_platt(lam_R, y_R)
    P = {"frozen": c(lam_te), "SAAC": sa.lam(lam_te), "full": sa.lam(lam_te, 1.0), "w=0.5": sa.lam(lam_te, 0.5),
         "ridge Platt": a + b * c(lam_te), "Bayes Platt": rv.bayes_platt_predict(bm, Sg, lam_te), "SAAC (pool shift)": sp.lam(lam_te)}
    T = {"source prevalence": pi_s, "reference prevalence": sa.pi_t_, "SAAC rule": sa.tau()}
    default = {"frozen": pi_s, "SAAC": sa.tau(), "full": sa.tau(1.0), "w=0.5": sa.tau(0.5), "ridge Platt": sa.pi_t_,
               "Bayes Platt": (y_R.sum() + 1) / (len(y_R) + 2), "SAAC (pool shift)": sp.tau()}
    return P, T, default, sa.w_, sp.w_


def run_unit(unit, task, s, T, lam_by_model, pi_s, ks):
    """All decisions on the fixed test half of one target unit; returns y_test and a list of records with decision
    and probability vectors."""
    yT = T.dx.to_numpy(); pool, test = target_split(T); yte = yT[test]; recs = []
    for m, (lam, lam_s) in lam_by_model.items():
        kap = label_free_shift(lam, lam_s); kap_pool = label_free_shift(lam[pool], lam_s)
        for k in ks:
            if k > len(pool) - 2:
                continue
            for d in range(10):
                R = draw_k(T, pool, k, d)
                P, TR, default, w, wp = methods(lam[R], yT[R], lam[test], pi_s, kap, kap_pool)
                for pm, lt in P.items():
                    p = sig(lt)
                    rules = dict(TR, default=default[pm])
                    for rn, tau in rules.items():
                        recs.append(dict(unit=unit, task=task, direction=f"{s} -> ...", model=m, k=k, draw=d, prob=pm, rule=rn,
                                         w=w if pm == "SAAC" else (wp if pm == "SAAC (pool shift)" else np.nan),
                                         kappa=kap, kappa_pool=kap_pool, dec=(p >= tau), p=p))
    return yte, recs


def bacc_w(D, y, W):
    """Balanced accuracy of decision matrix D (r x n) under participant weights W (B x n) -> (r x B)."""
    y = y.astype(float); D = D.astype(float)
    tp = D @ (W * y).T; tn = (1 - D) @ (W * (1 - y)).T
    n1 = (W * y).sum(1); n0 = (W * (1 - y)).sum(1)
    return 0.5 * (tp / n1 + tn / n0)


def brier_w(P, y, W):
    return ((P - y) ** 2) @ W.T / W.sum(1)


def analyse(units, label, two_level):
    """units: list of (unit_id, yte, recs). Point estimates use the observed test sets.
    95% CIs: resample units (centres; only when two_level), then reference-draw clusters (k, draw) within each unit,
    which keeps all models and source directions of one draw together; for balanced-accuracy and Brier changes the
    test participants of each unit are resampled as well. Harm is an event defined on the observed test set, so its
    CI resamples units and draws only (resampling test participants would bias a thresholded event upwards)."""
    rng = np.random.default_rng(0)
    Ucount = np.ones((B, len(units)))
    if two_level:
        Ucount = np.stack([np.bincount(rng.integers(0, len(units), len(units)), minlength=len(units)) for _ in range(B)]).astype(float)
    per = []
    for j, (uid, yte, recs) in enumerate(units):
        R = pd.DataFrame([{k: v for k, v in r.items() if k not in ("dec", "p")} for r in recs]).reset_index(drop=True)
        D = np.stack([r["dec"] for r in recs]); Pm = np.stack([r["p"] for r in recs])
        W = np.vstack([np.ones(len(yte)), np.stack([np.bincount(rng.integers(0, len(yte), len(yte)), minlength=len(yte)) for _ in range(B)])]).astype(float)
        ok = ((W * yte).sum(1) > 0) & ((W * (1 - yte)).sum(1) > 0); W = np.where(ok[:, None], W, 1.0)
        BA = bacc_w(D, yte, W); BR = brier_w(Pm, yte, W)
        key = ["model", "k", "draw"]
        base = R.index[(R.prob == "frozen") & (R.rule == "default")]
        bmap = {tuple(R.loc[i, key]): i for i in base}
        bi = np.array([bmap[tuple(R.loc[i, key])] for i in R.index])
        R["_i"] = np.arange(len(R))
        cl = R.k.astype(str) + "_" + R.draw.astype(str); cls = sorted(cl.unique()); ci = cl.map({c: i for i, c in enumerate(cls)}).to_numpy()
        Dm = np.stack([np.bincount(rng.integers(0, len(cls), len(cls)), minlength=len(cls)) for _ in range(B)]).astype(float)   # B x clusters
        per.append(dict(uid=uid, R=R, dB=BA - BA[bi], dR=BR - BR[bi], ci=ci, Dm=Dm))

    def agg(sel_fn, val_fn, use_participants):
        num = np.zeros(B + 1); den = np.zeros(B + 1); ev = 0; N = 0
        for j, u in enumerate(per):
            sel = sel_fn(u["R"])
            if sel is None or not len(sel):
                continue
            V = val_fn(u, sel)                                   # (len(sel) x (1+B))
            mult = u["Dm"][:, u["ci"][sel]]                       # B x len(sel)
            vb = V[:, 1:] if use_participants else np.repeat(V[:, :1], B, 1)
            # record-weighted: each adaptation (model x k x draw) counts once, as in the locked summaries
            num += np.r_[1.0, Ucount[:, j]] * np.r_[V[:, 0].sum(), (mult * vb.T).sum(1)]
            den += np.r_[1.0, Ucount[:, j]] * np.r_[len(sel), mult.sum(1)]
            ev += V[:, 0].sum(); N += len(sel)
        est = num / np.where(den > 0, den, np.nan)
        return est[0], np.nanpercentile(est[1:], 2.5), np.nanpercentile(est[1:], 97.5), ev, N

    combos = sorted({(p_, r_) for u in per for p_, r_ in zip(u["R"].prob, u["R"].rule)})
    rows = []
    for pm, rn in combos:
        sel = lambda R, pm=pm, rn=rn: R._i[(R.prob == pm) & (R.rule == rn)].to_numpy()
        r = dict(group=label, prob=pm, rule=rn)
        e, lo, hi, _, _ = agg(sel, lambda u, s_: u["dB"][s_], True); r.update(d_bacc=e, d_bacc_lo=lo, d_bacc_hi=hi)
        e, lo, hi, _, _ = agg(sel, lambda u, s_: u["dR"][s_], True); r.update(d_brier=e, d_brier_lo=lo, d_brier_hi=hi)
        for h in HARM:
            e, lo, hi, ev, N = agg(sel, lambda u, s_, h=h: (u["dB"][s_] <= -h + 1e-12).astype(float), False)
            r.update({f"harm{h}": e, f"harm{h}_lo": lo, f"harm{h}_hi": hi, f"harm{h}_events": int(ev), f"harm{h}_N": int(N)})
        rows.append(r)
    S = pd.DataFrame(rows)
    pairs = []
    for rn in ("default", "source prevalence", "reference prevalence", "SAAC rule"):
        for comp in ("full", "w=0.5", "ridge Platt", "Bayes Platt", "SAAC (pool shift)"):
            def selp(R, rn=rn, comp=comp):
                a_ = R[(R.prob == "SAAC") & (R.rule == rn)].sort_values(["model", "k", "draw"])._i.to_numpy()
                b_ = R[(R.prob == comp) & (R.rule == rn)].sort_values(["model", "k", "draw"])._i.to_numpy()
                return np.c_[a_, b_] if len(a_) == len(b_) and len(a_) else None
            def selw(R, f=selp):
                x = f(R); return None if x is None else x[:, 0]
            # pair index is carried through the first column; val functions read the comparator from a closure map
            res = dict(group=label, rule=rn, comparison=f"SAAC - {comp}")
            for name, fn, usep in (("d_bacc", lambda d: d, True), ("harm0.02", lambda d: (d <= -0.02 + 1e-12).astype(float), False)):
                cache = {}
                def val(u, s_, fn=fn):
                    pr = selp(u["R"]); m = dict(zip(pr[:, 0], pr[:, 1]))
                    return fn(u["dB"][s_]) - fn(u["dB"][[m[i] for i in s_]])
                e, lo, hi, _, _ = agg(selw, val, usep); res.update({name: e, name + "_lo": lo, name + "_hi": hi})
            pairs.append(res)
    P = pd.DataFrame(pairs)
    U = []
    for u in per:
        R = u["R"]; a_ = R[(R.prob == "SAAC") & (R.rule == "default")].sort_values(["model", "k", "draw"])._i.to_numpy()
        b_ = R[(R.prob == "full") & (R.rule == "default")].sort_values(["model", "k", "draw"])._i.to_numpy()
        hs, hf = (u["dB"][a_, 0] <= -0.02 + 1e-12), (u["dB"][b_, 0] <= -0.02 + 1e-12)
        bd = (u["dB"][a_] - u["dB"][b_]).mean(0); mult = u["Dm"][:, u["ci"][a_]]
        hd_b = (mult * (hs.astype(float) - hf).reshape(1, -1)).sum(1) / mult.sum(1)
        U.append(dict(group=label, unit=u["uid"], n_test=int(len(units[[x[0] for x in units].index(u["uid"])][1])), harm_saac=hs.mean(), harm_full=hf.mean(),
                      harm_diff=hs.mean() - hf.mean(), harm_lo=np.percentile(hd_b, 2.5), harm_hi=np.percentile(hd_b, 97.5),
                      bacc_diff=bd[0], bacc_lo=np.percentile(bd[1:], 2.5), bacc_hi=np.percentile(bd[1:], 97.5)))
    return S, P, pd.DataFrame(U)


meta = rv.nacc_meta()
ALL_S, ALL_P, ALL_U, REL = [], [], [], []
jobs = []
for task in ("cn_vs_ci", "cn_vs_mci"):
    for s, t in (("ADNI", "OASIS1"), ("OASIS1", "ADNI"), ("ADNI", "MiND"), ("OASIS1", "MiND")):
        jobs.append(("development", task, s, t))
for s in ("ADNI", "OASIS1"):
    jobs.append(("Aarhus", "cn_vs_mci", s, "Aarhus"))
for task in ("cn_vs_mci", "cn_vs_ci"):
    for s in ("ADNI", "OASIS1"):
        jobs.append(("NACC pooled", task, s, "NACC"))

groups = {}
for grp, task, s, t in jobs:
    T = rv.td(rv.raw[t], task); lam, pi_s = rv.frozen(task, s, t, T)
    if t == "NACC":
        lam = {m: v for m, v in lam.items() if m != "TabICL-v1"}
    yte, recs = run_unit(f"{s}->{t}|{task}", task, s, T, lam, pi_s, (10, 25))
    for r in recs:
        r["model"] = f"{s}:{r['model']}"
    G = groups.setdefault((grp, task), {})
    if t in G:                                   # same target, same test participants: one resampling unit
        assert np.array_equal(G[t][0], yte); G[t][1].extend(recs)
    else:
        G[t] = [yte, recs]
    if t == "NACC" and s == "ADNI":
        for r in recs:
            if r["model"].endswith(":LR") and r["k"] == 25 and r["rule"] == "default" and r["prob"] in ("frozen", "full", "ridge Platt", "SAAC"):
                REL.append(pd.DataFrame({"task": task, "method": r["prob"], "draw": r["draw"], "p": r["p"], "y": yte}))
    if t == "Aarhus" and s == "OASIS1":
        for r in recs:
            if r["model"].endswith(":LR") and r["k"] == 25 and r["rule"] == "default" and r["prob"] in ("frozen", "full", "ridge Platt", "SAAC"):
                REL.append(pd.DataFrame({"task": "aarhus_" + task, "method": r["prob"], "draw": r["draw"], "p": r["p"], "y": yte}))
    print("done", grp, task, s, t, flush=True)

for (grp, task), G in groups.items():
    units = [(t, v[0], v[1]) for t, v in G.items()]
    S, P, U = analyse(units, f"{grp} | {task}", two_level=False)
    ALL_S.append(S); ALL_P.append(P)
    print("analysed", grp, task, flush=True)

# NACC centres as separate targets (two-level bootstrap: centres, then draw clusters; participants for dBAcc/Brier)
for task in ("cn_vs_mci", "cn_vs_ci"):
    T0 = rv.td(rv.raw["NACC"], task); T0 = T0.join(meta, on="subject"); units = []
    for s in ("ADNI", "OASIS1"):
        lam, pi_s = rv.frozen(task, s, "NACC", rv.td(rv.raw["NACC"], task)); lam = {m: v for m, v in lam.items() if m != "TabICL-v1"}
        for c, g in T0.groupby("NACCADC"):
            n1 = int(g.dx.sum()); n0 = len(g) - n1
            if min(n0, n1) < 15 or len(g) < 60:
                continue
            idx = g.index.to_numpy(); Tc = T0.loc[idx].reset_index(drop=True)
            yte, recs = run_unit(f"{c}", task, s, Tc, {m: (l[idx], ls) for m, (l, ls) in lam.items()}, pi_s, (10,))
            units.append((f"{c}|{s}", yte, recs))
    # merge the two source directions of the same centre into one cluster
    merged = {}
    for uid, yte, recs in units:
        c = uid.split("|")[0]; merged.setdefault(c, []).append((uid, yte, recs))
    # a centre's two directions share the same test participants (same split), so they form one unit
    U2 = []
    for c, lst in merged.items():
        yte = lst[0][1]; recs = []
        for uid, y_, rr in lst:
            assert np.array_equal(y_, yte)
            for r in rr:
                r = dict(r); r["model"] = f"{uid.split('|')[1]}:{r['model']}"; recs.append(r)
        U2.append((c, yte, recs))
    S, P, U = analyse(U2, f"NACC centres | {task}", two_level=True)
    ALL_S.append(S); ALL_P.append(P); ALL_U.append(U.assign(task=task))
    print("centres analysed", task, len(U2), flush=True)

S = pd.concat(ALL_S); P = pd.concat(ALL_P); U = pd.concat(ALL_U)
S.to_csv(f"{OUT}/Q_summary.csv", index=False); P.to_csv(f"{OUT}/Q_paired.csv", index=False); U.to_csv(f"{OUT}/Q_centre_forest.csv", index=False)
pd.concat(REL).to_csv(f"{OUT}/Q_reliability_data.csv", index=False)
pd.set_option("display.width", 250)
D = S[S.rule == "default"][["group", "prob", "harm0.02", "harm0.02_lo", "harm0.02_hi", "harm0.02_events", "harm0.02_N", "d_bacc", "d_bacc_lo", "d_bacc_hi", "d_brier"]]
log(D.round(3).to_string(index=False))
log(P[P.rule == "default"].round(3).to_string(index=False))
open(f"{OUT}/REVISION2_SUMMARY.txt", "w").write("\n".join(LOG) + "\n"); print("REVISION2 DONE")
