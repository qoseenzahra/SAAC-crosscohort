"""Post-hoc recalibration and calibration diagnostics for external validation."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def calibration_slope_intercept(y, p):
    """Logistic recalibration curve: logit P(y=1) = a + b*logit(p).
    Ideal: slope b = 1, calibration-in-the-large a (with b fixed at 1) = 0 (Van Calster 2019)."""
    y = np.asarray(y); lp = logit(p)
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    b = LogisticRegression(C=1e6, max_iter=1000).fit(lp[:, None], y).coef_[0, 0]
    # intercept with slope fixed at 1 (offset model) via 1-D Newton iterations
    a = 0.0
    for _ in range(50):
        q = 1 / (1 + np.exp(-np.clip(a + lp, -30, 30)))
        g, h = (y - q).sum(), (q * (1 - q)).sum() + 1e-12
        a += g / h
    return float(b), float(a)


class Platt:
    """Logistic recalibration a + b*logit(p); mild L2 (C=10) keeps b finite when the
    k recalibration cases are perfectly separated."""
    def fit(self, p, y):
        self.m_ = LogisticRegression(C=10.0, max_iter=1000).fit(logit(p)[:, None], y)
        self.fallback_ = None
        if self.m_.coef_[0, 0] <= 0:        # a non-positive slope would invert the ranking
            self.fallback_ = Intercept().fit(p, y)
        return self

    def __call__(self, p):
        if self.fallback_ is not None:
            return self.fallback_(p)
        return self.m_.predict_proba(logit(p)[:, None])[:, 1]


class Intercept:
    """Recalibration-in-the-large: shift the logit only (1 parameter; safest for tiny k)."""
    def fit(self, p, y):
        lp, y = logit(p), np.asarray(y, float); a = 0.0
        for _ in range(50):
            q = 1 / (1 + np.exp(-np.clip(a + lp, -30, 30)))
            a += (y - q).sum() / ((q * (1 - q)).sum() + 1e-12)
        self.a_ = a
        return self

    def __call__(self, p):
        return 1 / (1 + np.exp(-np.clip(self.a_ + logit(p), -30, 30)))


class Isotonic:
    def fit(self, p, y):
        self.m_ = IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1 - EPS).fit(p, y)
        return self

    def __call__(self, p):
        return self.m_.predict(p)


RECAL = {"intercept": Intercept, "platt": Platt, "isotonic": Isotonic}
