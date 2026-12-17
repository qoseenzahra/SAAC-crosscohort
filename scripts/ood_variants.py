"""Regularised / lower-dimensional abnormality (atypical-scan) detectors, compared with the frozen
SAAC v1.1 rule (Ledoit-Wolf Mahalanobis on all 150 W-scores), which flagged every target scan when
the source was OASIS-1 (n = 183 for p = 150).  This file is NEW and does not change the frozen
scripts/saac_lib.py; the frozen rule stays the reference.

All detectors share the SAAC conventions:
  * the target cohort is re-centred on the source mean using its own unlabelled mean, so a common
    cohort offset (handled by SAAC) is not counted as abnormality;
  * the threshold is the 99th percentile of 5-fold CROSS-FITTED source distances (the detector is
    refitted without the participant), so the source false-flag rate is ~1% by construction.

Variants
  lw_all     frozen rule: Ledoit-Wolf covariance on all p features
  oas_all    Oracle-Approximating-Shrinkage covariance on all p features (stronger shrinkage at n~p)
  diag_all   diagonal covariance (sum of squared z-scores), the most regularised
  pca_q      Mahalanobis in the first q principal components (q = 10, 20)
  lw_panel   Ledoit-Wolf on a small feature panel (e.g. the 30 most transferable features)
"""
import numpy as np
from sklearn.covariance import LedoitWolf, OAS
from sklearn.decomposition import PCA

OOD_Q = 0.99


class _Base:
    def __init__(self, cols=None):
        self.cols = cols                       # column indices (panel) or None = all

    def _x(self, X):
        return X if self.cols is None else X[:, self.cols]

    def fit(self, Xs, folds=5, seed=0):
        Xs = self._x(Xs); self.mu_ = Xs.mean(0); self._fit(Xs)
        rng = np.random.default_rng(seed); idx = rng.permutation(len(Xs)); d = np.empty(len(Xs))
        for f in range(folds):
            te = idx[f::folds]; tr = np.setdiff1d(idx, te)
            sub = self.__class__.__new__(self.__class__); sub.__dict__.update(self.__dict__)
            sub._fit(Xs[tr]); mu_tr = Xs[tr].mean(0)
            d[te] = sub._dist(Xs[te] - mu_tr)
        self.cv_dist_ = d; self.thr_ = float(np.quantile(d, OOD_Q))
        return self

    def score(self, X, X_cohort):
        X, Xc = self._x(X), self._x(X_cohort)
        return self._dist(X - Xc.mean(0))      # centred on the cohort's own mean (label-free)

    def flag(self, X, X_cohort):
        return self.score(X, X_cohort) > self.thr_


class CovMaha(_Base):
    def __init__(self, est="lw", cols=None):
        super().__init__(cols); self.est = est

    def _fit(self, X):
        if self.est == "diag":
            self.sd_ = X.std(0) + 1e-8
        else:
            C = (LedoitWolf() if self.est == "lw" else OAS()).fit(X).covariance_
            self.P_ = np.linalg.pinv(C)

    def _dist(self, Xc):
        if self.est == "diag":
            return ((Xc / self.sd_) ** 2).sum(1)
        return np.einsum("ij,jk,ik->i", Xc, self.P_, Xc)


class PCAMaha(_Base):
    def __init__(self, q=10, cols=None):
        super().__init__(cols); self.q = q

    def _fit(self, X):
        self.pca_ = PCA(n_components=min(self.q, X.shape[1], X.shape[0] - 1)).fit(X)

    def _dist(self, Xc):
        Z = Xc @ self.pca_.components_.T
        return ((Z ** 2) / (self.pca_.explained_variance_ + 1e-8)).sum(1)


def variants(panel_cols):
    return {"lw_all (frozen)": CovMaha("lw"), "oas_all": CovMaha("oas"), "diag_all": CovMaha("diag"),
            "pca_10": PCAMaha(10), "pca_20": PCAMaha(20), "lw_top30_panel": CovMaha("lw", panel_cols)}
