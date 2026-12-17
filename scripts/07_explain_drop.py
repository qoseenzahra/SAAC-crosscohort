"""WHY does discrimination transfer better than calibration, and how much can simple
leakage-safe adaptation recover?  (post-hoc explanatory analyses, 24 Nov 2026)

Nothing here changes or retunes the frozen models: every fit uses the frozen feature list,
preprocessing (training-only imputation + W-scores) and model settings through the frozen
functions in braintab_xc (whose code hashes are verified first). Target labels are used
only to DESCRIBE results that were already computed. Adaptation analyses (S1, S2, S4) are
reported separately from the pure external validation (E2), as recovery fractions.

E9  source sample size     ADNI training subsamples of the OASIS-1 size (and larger),
                           tested on OASIS-1 and on held-out ADNI; OASIS-1 subsamples
                           tested on ADNI. Separates "small source n" from "cohort shift".
E10 discrimination vs      per direction x model: AUC, balanced accuracy at the frozen
    calibration            threshold vs the best possible threshold (oracle, descriptive
                           only), ECE, calibration intercept/slope; how much of the
                           miscalibration a prevalence correction alone removes; how the
                           score distribution moves (common shift vs class separation);
                           recovery fractions for S1 target z, S2 ComBat and S4 few-shot.
E11 disease signal vs      per-feature CI-vs-CN effect size in each cohort (is the disease
    cohort offset          pattern the same?) against the CN offset between cohorts (E8);
                           per feature group: offset size vs external AUC (S6).

python scripts/07_explain_drop.py data/oasis1.csv            (both tasks; resumable)
"""
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
import yaml

from braintab_xc import protocol as pc, evaluate as ev
from braintab_xc.models import REGISTRY, available
from braintab_xc.metrics import all_metrics
from braintab_xc.calibrate import logit, Intercept, Platt
from braintab_xc.tasks import make_task
from braintab_xc.mapper import feature_group

PREP = dict(transform="w")
REPS = int(os.environ.get("XC_E9_REPS", "10"))
GROUPS = ["temporal", "frontal", "parietal", "cingulate", "subcortical", "thickness", "gmv", "area"]


def sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def best_bacc(y, p):
    """Balanced accuracy at the best threshold on the target itself (oracle, NOT deployable;
    an upper bound that isolates discrimination from threshold choice)."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max((tpr + 1 - fpr) / 2))


def row_metrics(y, p, thr):
    m = all_metrics(y, p, thr)
    return dict(auc=m["auc"], bacc=m["bacc"], sens=m["sens"], spec=m["spec"], ece=m["ece"],
                brier=m["brier"], cal_slope=m["cal_slope"], cal_itl=m["cal_itl"], bacc_best_thr=best_bacc(y, p))


# ------------------------------------------------------------------------------------ E9
def e9(D, names, feats, models, out):
    f = f"{out}/E9_sample_size.csv"
    done = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame()
    key = set(zip(done.get("direction", []), done.get("n_train", []), done.get("rep", [])))
    plans = []
    nB, nA = len(D["B"]), len(D["A"])
    for n in sorted({nB, 300, 500, nA}):
        if n <= nA:
            plans.append(("A", "B", n, 1 if n == nA else REPS))
    for n in sorted({int(round(nB * 0.5)), int(round(nB * 0.75)), nB}):
        plans.append(("B", "A", n, 1 if n == nB else REPS))
    for sn, tn, n, R in plans:
        S0, T = D[sn], D[tn]; direction = f"{names[sn]} -> {names[tn]}"
        for r in range(R):
            if (direction, n, r) in key:
                continue
            t0 = time.time()
            if n == len(S0):
                tr, ho = np.arange(len(S0)), np.array([], int)
            else:
                tr, ho = train_test_split(np.arange(len(S0)), train_size=n, stratify=S0.dx, random_state=100 + r)
            S = S0.iloc[tr]; H = S0.iloc[ho]; ys = S.dx.to_numpy(); thr = float(ys.mean())
            pr = ev.Prep(feats, **PREP).fit(S)
            Xs, Xt = pr.transform(S), pr.transform(T); Xh = pr.transform(H) if len(H) else None
            rows = []
            for m in models:
                mdl = REGISTRY[m](r).fit(Xs, ys)
                pt = mdl.predict_proba(Xt)[:, 1]
                rr = dict(direction=direction, n_train=n, rep=r, model=m,
                          **{f"target_{k}": v for k, v in row_metrics(T.dx.to_numpy(), pt, thr).items()})
                if Xh is not None and len(np.unique(H.dx)) == 2:
                    ph = mdl.predict_proba(Xh)[:, 1]
                    rr.update({f"heldout_source_{k}": v for k, v in row_metrics(H.dx.to_numpy(), ph, thr).items()})
                rows.append(rr)
            new = pd.DataFrame(rows)
            done = pd.concat([done, new], ignore_index=True); done.to_csv(f, index=False)
            print(f"  E9 {direction} n={n} rep={r}: {time.time() - t0:.0f} s", flush=True)
    return done


# ----------------------------------------------------------------------------------- E10
def e10(D, names, out):
    rows, shifts, rec = [], [], []
    for sn, tn in (("A", "B"), ("B", "A")):
        tag = f"{sn}to{tn}"; direction = f"{names[sn]} -> {names[tn]}"
        S, T = D[sn], D[tn]; prev_s, prev_t = S.dx.mean(), T.dx.mean(); thr = float(prev_s)
        ext = pd.read_csv(f"{out}/E2_external_{tag}_pred.csv"); y = ext.dx.to_numpy()
        intl = pd.read_csv(f"{out}/E1_oof_{tn}.csv"); soof = pd.read_csv(f"{out}/E1_oof_{sn}.csv")
        assert (intl.dx.to_numpy() == y).all()
        models = [c for c in ext.columns if c not in ("dx", "dx3")]
        files = {"E2 external (pure)": ext}
        for lab, fn in (("S1 target z (adapted)", "S1_target_z"), ("S2 ComBat (adapted)", "S2_combat")):
            if os.path.exists(f"{out}/{fn}_{tag}_pred.csv"):
                files[lab] = pd.read_csv(f"{out}/{fn}_{tag}_pred.csv")
        delta = float(logit(prev_t) - logit(prev_s))
        for m in models:
            ref = row_metrics(y, intl[m].to_numpy(), float(prev_t))
            rows.append(dict(direction=direction, model=m, analysis="internal CV in target (reference)", **ref))
            base = None
            for lab, P in files.items():
                p = P[m].to_numpy(); r = row_metrics(y, p, thr)
                rows.append(dict(direction=direction, model=m, analysis=lab, **r))
                if lab.startswith("E2"):
                    base = r
                    # prevalence correction alone (uses only the target CI prevalence)
                    pc_ = sig(logit(p) + delta)
                    rows.append(dict(direction=direction, model=m, analysis="E2 + prevalence correction only",
                                     **row_metrics(y, pc_, float(prev_t))))
                    for nm, cal in (("E2 + oracle intercept recalibration", Intercept), ("E2 + oracle Platt recalibration", Platt)):
                        rows.append(dict(direction=direction, model=m, analysis=nm,
                                         **row_metrics(y, cal().fit(p, y)(p), float(prev_t))))
                    # score distribution: target external vs source out-of-fold
                    ls, lt, ysrc = logit(soof[m].to_numpy()), logit(p), soof.dx.to_numpy()
                    mu = lambda l, yy, c: float(l[yy == c].mean())
                    sd = lambda l, yy: float(np.sqrt((l[yy == 0].var() + l[yy == 1].var()) / 2))
                    s_cn, s_ci = mu(lt, y, 0) - mu(ls, ysrc, 0), mu(lt, y, 1) - mu(ls, ysrc, 1)
                    shifts.append(dict(direction=direction, model=m,
                                       logit_shift_cn=s_cn, logit_shift_ci=s_ci,
                                       common_shift=(s_cn + s_ci) / 2, separation_change=s_ci - s_cn,
                                       dprime_source=(mu(ls, ysrc, 1) - mu(ls, ysrc, 0)) / sd(ls, ysrc),
                                       dprime_target=(mu(lt, y, 1) - mu(lt, y, 0)) / sd(lt, y),
                                       expected_shift_from_prevalence=delta))
            for lab, P in files.items():
                if lab.startswith("E2"):
                    continue
                r = row_metrics(y, P[m].to_numpy(), thr)
                rr = dict(direction=direction, model=m, analysis=lab)
                for k in ("auc", "bacc", "ece"):
                    gap = ref[k] - base[k]
                    rr[f"{k}_external"] = base[k]; rr[f"{k}_adapted"] = r[k]; rr[f"{k}_internal"] = ref[k]
                    rr[f"{k}_recovered_frac"] = (r[k] - base[k]) / gap if abs(gap) > 1e-3 else np.nan
                rec.append(rr)
        # few-shot (its own fixed held-out half of the target; recovery vs its source-only row)
        f4 = f"{out}/S4_fewshot_{tag}.csv"
        if os.path.exists(f4):
            s4 = pd.read_csv(f4); s4 = s4[s4.strategy != "conformal_target_cal"]
            g = s4.groupby(["model", "strategy", "k"])[["auc", "bacc", "ece"]].mean().reset_index()
            for m in g.model.unique():
                b = g[(g.model == m) & (g.strategy == "source_only")].iloc[0]
                ref = row_metrics(y, intl[m].to_numpy(), float(prev_t))
                for _, q in g[(g.model == m) & (g.strategy != "source_only")].iterrows():
                    rr = dict(direction=direction, model=m, analysis=f"S4 few-shot {q.strategy} k={int(q.k)} (adapted)")
                    for k in ("auc", "bacc", "ece"):
                        gap = ref[k] - b[k]
                        rr[f"{k}_external"] = b[k]; rr[f"{k}_adapted"] = q[k]; rr[f"{k}_internal"] = ref[k]
                        rr[f"{k}_recovered_frac"] = (q[k] - b[k]) / gap if abs(gap) > 1e-3 else np.nan
                    rec.append(rr)
    pd.DataFrame(rows).to_csv(f"{out}/E10_discrimination_vs_calibration.csv", index=False)
    pd.DataFrame(shifts).to_csv(f"{out}/E10_score_shift.csv", index=False)
    pd.DataFrame(rec).to_csv(f"{out}/E10_adaptation_recovery.csv", index=False)
    return pd.DataFrame(rows), pd.DataFrame(shifts), pd.DataFrame(rec)


# ----------------------------------------------------------------------------------- E11
def disease_d(df, feats):
    """CI-vs-CN standardised difference per feature inside one cohort, after removing age,
    sex and eTIV with a linear model fitted on that cohort's CN participants."""
    cov = ["age", "sex"] + (["etiv"] if "etiv" in df and df.etiv.notna().all() else [])
    C = df[cov].to_numpy(float); C = (C - C.mean(0)) / (C.std(0) + 1e-8); cn = df.dx.to_numpy() == 0
    out = {}
    for f in feats:
        x = df[f].to_numpy(float); ok = np.isfinite(x)
        lm = LinearRegression().fit(C[ok & cn], x[ok & cn]); r = x - lm.predict(C)
        sd = np.nanstd(r[ok & cn], ddof=1) + 1e-12
        out[f] = (np.nanmean(r[ok & ~cn]) - np.nanmean(r[ok & cn])) / sd
    return pd.Series(out)


def e11(D, names, feats, out):
    dA, dB = disease_d(D["A"], feats), disease_d(D["B"], feats)
    fs = pd.read_csv(f"{out}/E8_feature_shift.csv").set_index("feature").reindex(feats)
    T = pd.DataFrame({"d_disease_" + names["A"]: dA, "d_disease_" + names["B"]: dB, "d_cn_offset": fs.d_cn})
    T.index.name = "feature"; T.to_csv(f"{out}/E11_feature_effects.csv")
    s = dict(pearson_disease_effects=float(np.corrcoef(dA, dB)[0, 1]),
             spearman_disease_effects=float(pd.Series(dA).corr(pd.Series(dB), method="spearman")),
             sign_agreement_pct=float(100 * (np.sign(dA) == np.sign(dB)).mean()),
             median_abs_disease_d_A=float(dA.abs().median()), median_abs_disease_d_B=float(dB.abs().median()),
             median_abs_cn_offset=float(fs.d_cn.abs().median()),
             pct_features_offset_larger_than_disease=float(100 * (fs.d_cn.abs() > np.maximum(dA.abs(), dB.abs())).mean()))
    grp = []
    for g in GROUPS:
        fg = [f for f in feature_group(feats, g) if f in fs.index]
        if len(fg) < 2:
            continue
        grp.append(dict(group=g, n_features=len(fg), mean_abs_cn_offset=float(fs.loc[fg, "d_cn"].abs().mean()),
                        mean_abs_disease_d=float(((dA[fg].abs() + dB[fg].abs()) / 2).mean()),
                        disease_effect_corr=float(np.corrcoef(dA[fg], dB[fg])[0, 1])))
    G = pd.DataFrame(grp)
    for sn, tn in (("A", "B"), ("B", "A")):
        f6 = f"{out}/S6_groups_{sn}to{tn}.csv"
        if os.path.exists(f6):
            a = pd.read_csv(f6); a = a[a.model != "TabM"].groupby("group").auc.mean()
            G[f"mean_auc_{names[sn]}_to_{names[tn]}_noTabM"] = G.group.map(a)
    G.to_csv(f"{out}/E11_group_offset_vs_auc.csv", index=False)
    for c in [c for c in G.columns if c.startswith("mean_auc_")]:
        s[f"spearman_offset_vs_{c}"] = float(G.mean_abs_cn_offset.corr(G[c], method="spearman"))
    pd.DataFrame([s]).to_csv(f"{out}/E11_summary.csv", index=False)
    return s, G


def main():
    B_path = sys.argv[1] if len(sys.argv) > 1 else "data/oasis1.csv"
    P0 = yaml.safe_load(open("configs/paths.yaml")); res = P0["out"]; A_path = P0["adni"]
    pc.verify_source(f"{res}/protocol_source", ROOT)                 # stops if frozen code changed
    P = pc.verify(f"{res}/protocol", {"A": A_path, "B": B_path})
    A0, B0 = pd.read_csv(A_path), pd.read_csv(B_path)
    names = {"A": A0.cohort.iloc[0], "B": B0.cohort.iloc[0]}
    models = available(P["main_models"]); feats = P["features"]; lo, hi = P["age_range"]
    tasks = [t for t in os.environ.get("XC_TASKS", "cn_vs_ci,cn_vs_dem").split(",") if t]
    lines = [f"EXPLAINING THE DROP - frozen protocol {P['fingerprint'][:12]}, {len(feats)} features, models {models}"]
    for task in tasks:
        D = {}
        for k, d in (("A", A0), ("B", B0)):
            d = make_task(d, task); D[k] = d[(d.age >= lo) & (d.age <= hi)].reset_index(drop=True)
        out = f"{res}/{task}"; print(f"\n===== {task} =====", flush=True)
        R, Sh, Rec = e10(D, names, out)
        s, G = e11(D, names, feats, out)
        lines += [f"\n===== {task} =====", "E10 discrimination vs calibration (mean over models except TabM):"]
        keep = R[R.model != "TabM"].groupby(["direction", "analysis"])[["auc", "bacc", "bacc_best_thr", "ece", "cal_itl", "cal_slope"]].mean().round(3)
        lines.append(keep.to_string())
        lines += ["\nE10 score shift (logit units; target external vs source out-of-fold):",
                  Sh.round(2).to_string(index=False)]
        rr = Rec[(Rec.model != "TabM") & Rec.analysis.str.match(r"S1|S2|S4 few-shot (recal_platt|recal_intercept|pooled) k=(10|100)")]
        lines += ["\nE10 adaptation recovery (fraction of the internal-external gap recovered; mean over models except TabM):",
                  rr.groupby(["direction", "analysis"])[["auc_recovered_frac", "bacc_recovered_frac", "ece_recovered_frac"]].mean().round(2).to_string()]
        lines += ["\nE11 disease signal vs cohort offset:", pd.Series(s).round(3).to_string(), G.round(3).to_string(index=False)]
        open(f"{res}/EXPLAIN_DROP_SUMMARY.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
        if task == "cn_vs_ci":
            D_ci = D
    if "cn_vs_ci" in tasks and os.environ.get("XC_SKIP_E9") != "1":       # slow part last
        print("\n===== E9 source sample size (cn_vs_ci) =====", flush=True)
        E9 = e9(D_ci, names, feats, models, f"{res}/cn_vs_ci")
        cols = ["target_auc", "target_ece", "target_bacc", "target_cal_itl", "heldout_source_auc"]
        lines += ["\n===== cn_vs_ci: E9 source sample size (mean over repeats) =====",
                  E9.groupby(["direction", "n_train", "model"])[[c for c in cols if c in E9]].mean().round(3).to_string()]
        open(f"{res}/EXPLAIN_DROP_SUMMARY.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines)); print("\nEXPLAIN DROP DONE ->", f"{res}/EXPLAIN_DROP_SUMMARY.txt")


if __name__ == "__main__":
    main()
