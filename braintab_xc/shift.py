"""E8: WHY does performance change from one cohort to the other?

All analyses below are descriptive. They use target labels only to EXPLAIN the external
result that has already been computed; nothing here feeds back into any model.

1. population shift   age, sex, CI prevalence, MCI/dementia mix, MMSE (description only)
2. covariate shift    domain classifier AUC (can MRI features tell the cohorts apart?),
                      overall and within CN only (scanner/site effect without disease)
3. feature shift      per-feature standardised difference between the cohorts' CN groups,
                      after removing age, sex and eTIV (pooled-CN linear model)
4. prior shift        expected calibration-in-the-large from the prevalence change alone,
                      logit(prev_target) - logit(prev_source), versus the observed value
5. case-mix (spectrum) target AUC separately for CN vs MCI and CN vs dementia, and the
                      external AUC re-weighted to the source cohort's MCI/dementia mix
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def population(S, T):
    rows = []
    for name, d in (("source", S), ("target", T)):
        r = dict(cohort=name, n=len(d), age_mean=d.age.mean(), age_sd=d.age.std(),
                 female_pct=100 * d.sex.mean(), ci_prev_pct=100 * d.dx.mean())
        if "dx3" in d:
            ci = d[d.dx == 1]
            r["dementia_pct_of_ci"] = 100 * (ci.dx3 == 2).mean() if len(ci) else np.nan
        if "mmse" in d and pd.to_numeric(d["mmse"], errors="coerce").notna().any():
            mm = pd.to_numeric(d["mmse"], errors="coerce")
            r["mmse_ci_mean"] = mm[d.dx == 1].mean(); r["mmse_cn_mean"] = mm[d.dx == 0].mean()
        rows.append(r)
    return pd.DataFrame(rows)


def domain_auc(S, T, feats, cn_only=False, seed=0):
    """Cross-validated AUC of a classifier that predicts the COHORT from the MRI features.
    0.5 = indistinguishable cohorts; near 1 = strong scanner/population shift."""
    a, b = (S[S.dx == 0], T[T.dx == 0]) if cn_only else (S, T)
    X = pd.concat([a[feats], b[feats]]).to_numpy(float); y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
    p = cross_val_predict(m, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def feature_shift(S, T, feats):
    """Standardised CN-group difference (target - source) per feature after regressing out
    age, sex and eTIV on the pooled CN sample. |d| > 0.5 = moderate, > 0.8 = large."""
    a, b = S[S.dx == 0], T[T.dx == 0]
    cov = ["age", "sex"] + (["etiv"] if "etiv" in S and "etiv" in T and S.etiv.notna().all() and T.etiv.notna().all() else [])
    C = pd.concat([a[cov], b[cov]]).to_numpy(float); C = (C - C.mean(0)) / (C.std(0) + 1e-8)
    g = np.r_[np.zeros(len(a)), np.ones(len(b))]; rows = []
    for f in feats:
        x = pd.concat([a[f], b[f]]).to_numpy(float); ok = np.isfinite(x)
        r = x[ok] - LinearRegression().fit(C[ok], x[ok]).predict(C[ok]); gg = g[ok]
        sd = np.sqrt((r[gg == 0].var(ddof=1) + r[gg == 1].var(ddof=1)) / 2) + 1e-12
        rows.append(dict(feature=f, d_cn=(r[gg == 1].mean() - r[gg == 0].mean()) / sd))
    out = pd.DataFrame(rows); out["abs_d"] = out.d_cn.abs()
    return out.sort_values("abs_d", ascending=False)


def prior_shift(y_src, y_tgt, p_tgt):
    """Observed calibration-in-the-large on the target vs the part explained by the change
    in CI prevalence alone (a model calibrated on the source shifts by this much)."""
    from .calibrate import calibration_slope_intercept
    _, citl = calibration_slope_intercept(y_tgt, p_tgt)
    exp = float(_logit(np.mean(y_tgt)) - _logit(np.mean(y_src)))
    return dict(prev_source=float(np.mean(y_src)), prev_target=float(np.mean(y_tgt)),
                citl_observed=float(citl), citl_expected_from_prevalence=exp,
                citl_unexplained=float(citl - exp))


def case_mix(T, p, S=None):
    """Spectrum effect: AUC for CN vs MCI and CN vs dementia inside the target cohort, and
    the external AUC re-weighted so that the target's CI cases have the SOURCE cohort's
    MCI/dementia proportions (CN cases keep weight 1)."""
    if "dx3" not in T:
        return {}
    y3 = T["dx3"].to_numpy(); p = np.asarray(p); out = {}
    for lab, k in (("auc_cn_vs_mci", 1), ("auc_cn_vs_dem", 2)):
        m = (y3 == 0) | (y3 == k)
        out[lab] = float(roc_auc_score((y3[m] == k).astype(int), p[m])) if (y3[m] == k).any() and (y3[m] == 0).any() else np.nan
    out["n_mci"] = int((y3 == 1).sum()); out["n_dem"] = int((y3 == 2).sum())
    if S is not None and "dx3" in S and (y3 == 1).any() and (y3 == 2).any():
        s3 = S["dx3"].to_numpy(); fs = (s3 == 2).sum() / max(1, (s3 > 0).sum())
        ft = (y3 == 2).sum() / max(1, (y3 > 0).sum())
        w = np.ones(len(y3)); w[y3 == 2] = fs / ft; w[y3 == 1] = (1 - fs) / (1 - ft)
        out["auc_reweighted_to_source_mix"] = float(roc_auc_score((y3 > 0).astype(int), p, sample_weight=w))
        out["dementia_frac_source"] = float(fs); out["dementia_frac_target"] = float(ft)
    return out
