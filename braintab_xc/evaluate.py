"""Cross-cohort evaluation protocol (BrainTab-Benchmark v2).

E1 internal   repeated stratified CV inside each cohort
E2 external   train on the whole source cohort, test on the whole target cohort
E3 adapted    E2 + label-free target standardisation (reported separately)
E4 few-shot   k labelled target participants (k = 10, 25, 50, 100), class-balanced draws
              from an adaptation pool; evaluation on a FIXED held-out target test set that
              never contributes to adaptation. Strategies: source-only, target-only,
              pooled (source + k), recalibration of the source model on the k cases.
E5 conformal  Mondrian conformal sets calibrated on source OOF predictions vs on the k
              target cases; coverage and three-level abstention on the target test set.
All preprocessing (imputation, W-score/z-score) is fitted on the training rows of each
fit only.
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split

from .harmonize import make_transform, TargetStandardizer
from .models import REGISTRY
from .metrics import all_metrics
from .calibrate import RECAL
from .uncertainty import MondrianConformal, set_metrics


class Prep:
    """Training-only imputation + normative/z transform (+ optional age/sex columns)."""
    def __init__(self, feats, transform="w", covariates=("age", "sex", "etiv"), add_demo=False):
        self.feats, self.kind, self.cov, self.add_demo = feats, transform, covariates, add_demo

    def fit(self, df):
        self.imp_ = SimpleImputer(strategy="median").fit(df[self.feats])
        X = self.imp_.transform(df[self.feats])
        self.t_ = make_transform(self.kind, self.cov).fit(X, df, df["dx"].to_numpy())
        if self.add_demo:
            self.dmu_ = df[["age", "sex"]].mean().to_numpy(); self.dsd_ = df[["age", "sex"]].std().to_numpy() + 1e-8
        return self

    def transform(self, df, target_adapt=False):
        X = self.t_.transform(self.imp_.transform(df[self.feats]), df)
        if target_adapt:  # label-free: the cohort's own unlabelled statistics
            X = (X - X.mean(0)) / (X.std(0) + 1e-8)
        if self.add_demo:
            X = np.column_stack([X, (df[["age", "sex"]].to_numpy() - self.dmu_) / self.dsd_])
        return X


def fit_predict(model, Xtr, ytr, Xte, seed=0):
    m = REGISTRY[model](seed).fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def internal_cv(df, feats, models, prep_kw, folds=5, repeats=3, seed=2026):
    """E1. Returns per-split metrics and pooled OOF probabilities (mean over repeats)."""
    y = df["dx"].to_numpy(); rows = []; oof = {m: np.zeros((repeats, len(y))) for m in models}
    rskf = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    for s, (tr, te) in enumerate(rskf.split(df, y)):
        pr = Prep(feats, **prep_kw).fit(df.iloc[tr])
        Xtr, Xte = pr.transform(df.iloc[tr]), pr.transform(df.iloc[te])
        for m in models:
            p = fit_predict(m, Xtr, y[tr], Xte, seed=s)
            oof[m][s // folds, te] = p
            rows.append(dict(model=m, split=s, **all_metrics(y[te], p, thr=float(y[tr].mean()))))
    return pd.DataFrame(rows), {m: v.mean(0) for m, v in oof.items()}


def source_oof(df, feats, model, prep_kw, folds=5, seed=2026):
    """Out-of-fold source predictions used to calibrate source-side conformal sets."""
    y = df["dx"].to_numpy(); p = np.zeros(len(y))
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(df, y):
        pr = Prep(feats, **prep_kw).fit(df.iloc[tr])
        p[te] = fit_predict(model, pr.transform(df.iloc[tr]), y[tr], pr.transform(df.iloc[te]))
    return p


def combat_align(src, tgt, feats):
    """Label-free ComBat with cohort as the batch and age + sex as protected covariates.
    Uses the unlabelled target features (never target diagnoses), like E3; diagnosis is not
    a covariate in either cohort. Returns harmonized copies of src and tgt."""
    from .combat import ComBat
    from sklearn.impute import SimpleImputer
    both = pd.concat([src, tgt], ignore_index=True)
    imp = SimpleImputer(strategy="median").fit(src[feats])
    X = imp.transform(both[feats]); site = both["cohort"].astype(str).to_numpy()
    cov = both[["age", "sex"]].to_numpy(float); cov = (cov - cov.mean(0)) / (cov.std(0) + 1e-8)
    H = ComBat(eb=True).fit(X, site, cov).transform(X, site, cov)
    s2, t2 = src.copy(), tgt.copy()
    s2[feats] = H[:len(src)]; t2[feats] = H[len(src):]
    return s2, t2


def external(src, tgt, feats, models, prep_kw, target_adapt=False, seed=0):
    """E2/E3. target_adapt: False | True (target z-scoring) | "combat". Returns {model: probs}."""
    if target_adapt == "combat":
        src, tgt = combat_align(src, tgt, feats); target_adapt = False
    pr = Prep(feats, **prep_kw).fit(src)
    Xs, Xt = pr.transform(src, target_adapt), pr.transform(tgt, target_adapt)
    ys = src["dx"].to_numpy()
    return {m: fit_predict(m, Xs, ys, Xt, seed) for m in models}


def target_split(tgt, test_frac=0.5, seed=7):
    """Fixed adaptation pool / test split of the target cohort (stratified on dx)."""
    idx = np.arange(len(tgt))
    pool, test = train_test_split(idx, test_size=test_frac, stratify=tgt["dx"], random_state=seed)
    return np.sort(pool), np.sort(test)


def draw_k(tgt, pool, k, draw, seed_base=1000):
    """Stratified draw of k labelled target participants that keeps the pool's class
    prevalence (>= 2 per class), as a clinic would label consecutive cases. Balanced draws
    would bias any recalibration towards 50% prevalence. The seed depends only on
    (k, draw), so every model and strategy sees exactly the same participants."""
    rng = np.random.default_rng(seed_base + 97 * k + draw)
    y = tgt["dx"].to_numpy()[pool]
    a, b = pool[y == 0], pool[y == 1]
    n1 = int(np.clip(round(k * len(b) / len(pool)), 2, min(len(b), k - 2)))
    n0 = min(len(a), k - n1)
    return np.sort(np.r_[rng.choice(a, n0, replace=False), rng.choice(b, n1, replace=False)])


def fewshot(src, tgt, feats, models, prep_kw, ks=(10, 25, 50, 100), draws=10,
            strategies=("source_only", "target_only", "pooled", "recal_intercept", "recal_platt"),
            alpha=0.1, test_frac=0.5, seed=7):
    """E4 + E5. Long-format records (one row per model x strategy x k x draw)."""
    pool, test = target_split(tgt, test_frac, seed)
    T = tgt.iloc[test]; yT = T["dx"].to_numpy(); ys = src["dx"].to_numpy(); rows = []
    pr_s = Prep(feats, **prep_kw).fit(src)
    Xs, XT = pr_s.transform(src), pr_s.transform(T)
    base = {m: fit_predict(m, Xs, ys, XT) for m in models}           # source-only, fixed
    src_conf = {m: MondrianConformal(alpha).fit(source_oof(src, feats, m, prep_kw), ys) for m in models}
    for m in models:
        rows.append(dict(model=m, strategy="source_only", k=0, draw=0, **all_metrics(yT, base[m]),
                         **{f"cs_{k_}": v for k_, v in set_metrics(src_conf[m].predict_set(base[m]), yT).items()}))
    for k in ks:
        for d in range(draws):
            A = tgt.iloc[draw_k(tgt, pool, k, d)]; yA = A["dx"].to_numpy()
            for m in models:
                XA = pr_s.transform(A); pA_src = fit_predict(m, Xs, ys, XA)
                out = {}
                if "target_only" in strategies:
                    # features from the SOURCE-fitted normative model (uses no target labels);
                    # only the classifier is trained on the k target participants
                    out["target_only"] = fit_predict(m, XA, yA, XT, seed=d)
                if "pooled" in strategies:
                    P = pd.concat([src, A]); prP = Prep(feats, **prep_kw).fit(P)
                    out["pooled"] = fit_predict(m, prP.transform(P), P["dx"].to_numpy(), prP.transform(T), seed=d)
                for r in ("intercept", "platt"):
                    if f"recal_{r}" in strategies:
                        out[f"recal_{r}"] = RECAL[r]().fit(pA_src, yA)(base[m])
                tconf = MondrianConformal(alpha).fit(pA_src, yA)  # target-calibrated sets
                for s, p in out.items():
                    rows.append(dict(model=m, strategy=s, k=k, draw=d, **all_metrics(yT, p)))
                rows.append(dict(model=m, strategy="conformal_target_cal", k=k, draw=d,
                                 **{f"ct_{k_}": v for k_, v in set_metrics(tconf.predict_set(base[m]), yT).items()}))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# E6 uncertainty and selective prediction;  E7 feature groups
# --------------------------------------------------------------------------------------
def member_probs(model, Xtr, ytr, Xte, n_members=10, seed=0):
    """(members, n) probabilities. TabM: its k ensemble heads; other models: bootstrap
    refits of the training set (TabICL: different ensemble seeds on the same context)."""
    m = REGISTRY[model](seed)
    if hasattr(m, "predict_member_proba"):
        m.fit(Xtr, ytr)
        return m.predict_member_proba(Xte)
    rng = np.random.default_rng(seed); out = []
    for b in range(n_members):
        if model.startswith("TabICL"):
            mb = REGISTRY[model](seed + b).fit(Xtr, ytr)
        else:
            i = rng.choice(len(ytr), len(ytr), replace=True)
            while len(np.unique(ytr[i])) < 2:
                i = rng.choice(len(ytr), len(ytr), replace=True)
            mb = REGISTRY[model](seed + b).fit(Xtr[i], ytr[i])
        out.append(mb.predict_proba(Xte)[:, 1])
    return np.asarray(out)


def uncertainty_eval(src, tgt, feats, models, prep_kw, n_members=10, alpha=0.1):
    """E6. Selective classification on the target cohort with three uncertainty scores:
    1 - confidence (|p - 0.5|), ensemble spread, conformal set size (source-calibrated).
    Returns (summary rows, per-participant table)."""
    from .uncertainty import risk_coverage, MondrianConformal
    pr = Prep(feats, **prep_kw).fit(src)
    Xs, Xt = pr.transform(src), pr.transform(tgt); ys, yt = src["dx"].to_numpy(), tgt["dx"].to_numpy()
    rows, per = [], {"dx": yt}
    for m in models:
        M = member_probs(m, Xs, ys, Xt, n_members); p = M.mean(0); spread = M.std(0)
        conf = MondrianConformal(alpha).fit(source_oof(src, feats, m, prep_kw), ys)
        size = conf.predict_set(p).sum(1)
        per.update({f"{m}_p": p, f"{m}_spread": spread, f"{m}_setsize": size})
        for name, score in (("confidence", -np.abs(p - 0.5)), ("spread", spread),
                            ("setsize", size + 1e-3 * spread)):
            cov, risk, aurc = risk_coverage(yt, p, score)
            r = dict(model=m, score=name, aurc=aurc, error_full=risk[-1])
            for c in (0.9, 0.8, 0.7, 0.5):
                r[f"error_at_{int(c*100)}"] = risk[int(np.ceil(c * len(cov))) - 1]
            rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(per)


def group_external(src, tgt, feats, models, prep_kw, groups=None):
    """E7. External AUC when the model sees one feature group only."""
    from .mapper import feature_group
    from sklearn.metrics import roc_auc_score
    groups = groups or ["all", "temporal", "frontal", "parietal", "occipital", "cingulate",
                        "subcortical", "thickness", "gmv", "area"]
    rows = []
    for g in groups:
        f = feature_group(feats, g)
        if len(f) < 2:
            continue
        P = external(src, tgt, f, models, prep_kw)
        for m, p in P.items():
            rows.append(dict(group=g, n_features=len(f), model=m,
                             auc=roc_auc_score(tgt["dx"], p)))
    return pd.DataFrame(rows)
