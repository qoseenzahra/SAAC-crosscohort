"""Feature preprocessing that respects the cross-cohort protocol.

Every transformer is fitted on TRAINING data only (source cohort, or source + labelled
target few-shot set); the external test cohort is only transformed. Label-free target
adaptation (TargetStandardizer) uses unlabelled target features and is always reported
separately from inductive transfer, as in BrainTab-Benchmark v1.
"""
import numpy as np
from sklearn.linear_model import LinearRegression


def icv_normalize(df, cols, etiv_col="etiv", ref=1.5e6):
    """Scale volume/area features by estimated total intracranial volume (proportional)."""
    out = df.copy()
    vol = [c for c in cols if c.startswith(("vol_", "gmv_"))]
    out[vol] = out[vol].div(out[etiv_col], axis=0) * ref
    return out


class Standardizer:
    """z-score with mean/SD from the fitting data."""
    def fit(self, X, meta=None, y=None):
        X = np.asarray(X, float)
        self.mu_, self.sd_ = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-8
        return self

    def transform(self, X, meta=None):
        return (np.asarray(X, float) - self.mu_) / self.sd_


class WScore:
    """Normative W-scores (Jack et al.; La Joie et al.): each feature is regressed on
    covariates (age, sex[, eTIV]) in cognitively-normal TRAINING participants only; the
    W-score is the residual divided by the residual SD of that normative fit.
    Diagnosis is used only to select the normative (CN) subset, never as a covariate."""
    def __init__(self, covariates=("age", "sex", "etiv")):
        self.covariates = list(covariates)

    def _C(self, meta):
        C = meta[self.covariates].to_numpy(float)
        return C

    def fit(self, X, meta, y):
        X = np.asarray(X, float)
        cn = np.asarray(y) == 0
        if cn.sum() < len(self.covariates) + 5:
            raise ValueError("WScore needs CN participants in the fitting data")
        C = self._C(meta)[cn]
        self.cmu_, self.csd_ = C.mean(0), C.std(0) + 1e-8
        Cz = (C - self.cmu_) / self.csd_
        self.reg_ = LinearRegression().fit(Cz, X[cn])
        res = X[cn] - self.reg_.predict(Cz)
        self.sd_ = res.std(0, ddof=Cz.shape[1] + 1) + 1e-8
        return self

    def transform(self, X, meta):
        Cz = (self._C(meta) - self.cmu_) / self.csd_
        return (np.asarray(X, float) - self.reg_.predict(Cz)) / self.sd_


class TargetStandardizer:
    """Label-free target adaptation: re-centre/scale each cohort with its OWN unlabelled
    feature statistics (applied after fitting the source transform). Uses no target labels;
    report as 'target-adapted', never as inductive external validation."""
    def __init__(self, base):
        self.base = base

    def fit(self, X, meta=None, y=None):
        self.base.fit(X, meta, y)
        return self

    def transform_cohort(self, X, meta=None):
        Z = self.base.transform(X, meta)
        return (Z - Z.mean(0)) / (Z.std(0) + 1e-8)


def make_transform(name, covariates=("age", "sex", "etiv")):
    if name == "z":
        return Standardizer()
    if name == "w":
        return WScore(covariates)
    raise ValueError(name)
