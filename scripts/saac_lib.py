"""Shift-Aware Adaptive Calibration (SAAC v1.1) and selective prediction.
(v1.1: OOD threshold from cross-fitted distances; v1 flagged everyone when the source n ~ p.)

A frozen source model gives each target participant a linear predictor lambda_i = logit p_i.
Given k labelled target reference cases R (k may be 0) and the unlabelled target features,
SAAC decides HOW MUCH to move from the frozen prediction towards the recalibrated one:

    lambda_i^SAAC = lambda_i + w * a_hat                (intercept form)
    tau^SAAC      = sigmoid((1-w) logit pi_s + w logit pi_hat_t)

a_hat  : maximum-likelihood intercept shift on R (offset logistic model), SE from Fisher info
w      : empirical-Bayes shrinkage weight  w = s0^2 / (s0^2 + SE^2)
s0^2   : prior variance of the cohort shift, estimated WITHOUT target labels from the shift of
         the mean target linear predictor relative to the source out-of-fold predictions,
         kappa_U = mean_t(lambda) - mean_s(lambda_oof);  s0^2 = kappa_U^2
So: large label-free shift and many reference cases -> w -> 1 (adapt fully); small shift or
few reference cases -> w -> 0 (keep the frozen model). With k = 0, w = 0.
A Platt form adapts slope and intercept with the same weight.

Selective prediction ("when not to predict"): a participant is rejected when
  (i)  it is atypical: Mahalanobis distance of its source-normed features, after re-centring
       the target cohort on the source mean (label-free), above the 99th percentile of the
       source training distances (Ledoit-Wolf covariance), or
  (ii) its Mondrian conformal set (alpha = 0.1) is not a single label.
All parameters are fixed here, before any held-out cohort (Aarhus, UCSF) is analysed.
"""
import numpy as np
from sklearn.covariance import LedoitWolf

from braintab_xc.calibrate import logit
from braintab_xc.uncertainty import MondrianConformal

ALPHA = 0.10          # conformal miscoverage
OOD_Q = 0.99          # source quantile for the Mahalanobis rejection rule
MIN_SE2 = 1e-6
A_PRIOR_SD = 5.0     # weak prior on the intercept shift (only matters under perfect separation)


def sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit_intercept(lam, y):
    """ML intercept a of logit P(y=1) = a + lam (offset model) and its SE (Fisher)."""
    lam = np.clip(lam, -16.0, 16.0)
    y = np.asarray(y, float); a = 0.0; r = 1.0 / A_PRIOR_SD ** 2      # weak N(0, 5^2) prior keeps a finite
    for _ in range(300):
        q = sig(a + lam); g = (y - q).sum() - r * a; h = (q * (1 - q)).sum() + r
        step = float(np.clip(g / h, -1.0, 1.0)); a += step           # damped Newton
        if abs(step) < 1e-8:
            break
    q = sig(a + lam)
    return float(a), float(1.0 / ((q * (1 - q)).sum() + r))


LAM_CLIP = 8.0       # linear predictors are clipped to +-8 (p in [0.0003, 0.9997]) before recalibration
B_RANGE = (0.2, 5.0)


def fit_platt(lam, y, ridge=1.0):
    """a, b of logit P(y=1) = a + b*lam with a ridge on (a, b-1) (Newton); b kept in B_RANGE."""
    lam = np.clip(lam, -LAM_CLIP, LAM_CLIP)
    y = np.asarray(y, float); X = np.column_stack([np.ones_like(lam), lam]); beta = np.array([0.0, 1.0])
    prior = np.array([0.0, 1.0])
    for _ in range(100):
        q = sig(X @ beta); g = X.T @ (y - q) - ridge * (beta - prior)
        H = (X * (q * (1 - q))[:, None]).T @ X + ridge * np.eye(2)
        step = np.clip(np.linalg.solve(H, g), -1.0, 1.0); beta = beta + step
        if np.abs(step).max() < 1e-8:
            break
    b = float(np.clip(beta[1], *B_RANGE)) if beta[1] > 0 else 1.0   # never invert the ranking
    a, _ = fit_intercept(b * lam, y)                                 # intercept given the kept slope
    return float(a), b


def label_free_shift(lam_target, lam_source_oof):
    return float(np.mean(lam_target) - np.mean(lam_source_oof))


def saac_weight(kappa_u, se2):
    s0 = kappa_u ** 2
    return float(s0 / (s0 + max(se2, MIN_SE2)))


class SAAC:
    """Fit on the reference set R (lam_R, y_R) given the label-free shift kappa_u and the
    source prevalence pi_s; apply to any target linear predictors."""
    def __init__(self, pi_s, kappa_u, form="intercept"):
        self.pi_s, self.kappa_u, self.form = float(pi_s), float(kappa_u), form

    def fit(self, lam_R=None, y_R=None):
        if lam_R is None or len(lam_R) == 0 or len(np.unique(y_R)) < 2:
            self.w_, self.a_, self.b_, self.se2_, self.pi_t_ = 0.0, 0.0, 1.0, np.inf, self.pi_s
            return self
        a, se2 = fit_intercept(lam_R, y_R)
        self.se2_ = se2; self.w_ = saac_weight(self.kappa_u, se2)
        if self.form == "platt":
            self.a_, self.b_ = fit_platt(lam_R, y_R)
        else:
            self.a_, self.b_ = a, 1.0
        self.pi_t_ = float(np.clip(np.mean(y_R), 0.02, 0.98))
        return self

    def full(self, lam):
        """Fully recalibrated linear predictor (w = 1)."""
        return self.a_ + self.b_ * np.clip(lam, -LAM_CLIP, LAM_CLIP)

    def lam(self, lam, w=None):
        w = self.w_ if w is None else w
        lam = np.clip(lam, -LAM_CLIP, LAM_CLIP)
        return (1 - w) * lam + w * self.full(lam)

    def tau(self, w=None):
        w = self.w_ if w is None else w
        return float(sig((1 - w) * logit(self.pi_s) + w * logit(self.pi_t_)))


class OODDetector:
    """Participant-level atypicality AFTER removing the cohort-level offset: the target is
    re-centred on the source mean using its own unlabelled mean, so a common scanner offset
    (handled by SAAC) does not flag everyone; what remains flags individual atypical scans."""
    def fit(self, X_source, folds=5, seed=0):
        """Threshold from CROSS-FITTED distances (covariance estimated without the participant),
        because in-sample Mahalanobis distances are too small when n is close to p (OASIS-1:
        n = 183, p = 150) and would flag almost every new participant (found in SAAC v1)."""
        self.mu_ = X_source.mean(0)
        self.lw_ = LedoitWolf().fit(X_source)
        rng = np.random.default_rng(seed); idx = rng.permutation(len(X_source)); d = np.empty(len(X_source))
        for f in range(folds):
            te = idx[f::folds]; tr = np.setdiff1d(idx, te)
            lw = LedoitWolf().fit(X_source[tr]); Xc = X_source[te] - X_source[tr].mean(0) + lw.location_
            d[te] = lw.mahalanobis(Xc)
        self.thr_ = float(np.quantile(d, OOD_Q))
        return self

    def score(self, X, X_cohort):
        Xc = X - X_cohort.mean(0) + self.mu_
        return self.lw_.mahalanobis(Xc)

    def flag(self, X, X_cohort):
        return self.score(X, X_cohort) > self.thr_


def conformal_sets(p_cal, y_cal, p_test, alpha=ALPHA):
    return MondrianConformal(alpha).fit(p_cal, y_cal).predict_set(p_test)


def selective_metrics(y, p, tau, accept):
    """Metrics on the accepted participants plus coverage."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y); acc = np.asarray(accept, bool)
    out = {"coverage": acc.mean()}
    if acc.sum() >= 5 and len(np.unique(y[acc])) == 2:
        yh = (p[acc] >= tau).astype(int); ya = y[acc]
        sens = ((yh == 1) & (ya == 1)).sum() / max(1, (ya == 1).sum())
        spec = ((yh == 0) & (ya == 0)).sum() / max(1, (ya == 0).sum())
        out.update(sel_bacc=(sens + spec) / 2, sel_auc=roc_auc_score(ya, p[acc]))
    else:
        out.update(sel_bacc=np.nan, sel_auc=np.nan)
    return out


def risk_coverage_bacc(y, p, tau, uncertainty, grid=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5)):
    """Balanced accuracy when the most uncertain participants are rejected first."""
    y = np.asarray(y); order = np.argsort(uncertainty); n = len(y); out = {}
    for c in grid:
        keep = np.zeros(n, bool); keep[order[:max(5, int(round(c * n)))]] = True
        out[f"bacc_at_{int(c*100)}"] = selective_metrics(y, p, tau, keep)["sel_bacc"]
    return out
