"""Uncertainty, conformal prediction sets and three-level abstention.

Three-level decision (roadmap item 9):
  'confident'     conformal set is a single label  -> report the prediction
  'uncertain'     set contains both labels          -> report probability, flag for review
  'insufficient'  empty set (input unlike any calibration case) -> abstain
Class-conditional (Mondrian) split conformal guarantees coverage >= 1-alpha within each
class, provided calibration and test cases are exchangeable. Under cohort shift that
assumption fails when calibrating on the source; calibrating on k labelled target cases
restores it. Both are reported.
"""
import numpy as np


def nonconformity(p1, y):
    """Score = 1 - probability assigned to the label."""
    p1 = np.asarray(p1, float)
    return np.where(np.asarray(y) == 1, 1 - p1, p1)


class MondrianConformal:
    def __init__(self, alpha=0.1):
        self.alpha = alpha

    def fit(self, p1_cal, y_cal):
        y_cal = np.asarray(y_cal); s = nonconformity(p1_cal, y_cal); self.q_ = {}
        for c in (0, 1):
            sc = np.sort(s[y_cal == c]); n = len(sc)
            if n == 0:
                self.q_[c] = 1.0
                continue
            k = int(np.ceil((n + 1) * (1 - self.alpha))) - 1
            self.q_[c] = sc[min(k, n - 1)] if k < n else 1.0
        return self

    def predict_set(self, p1):
        p1 = np.asarray(p1, float)
        in1 = (1 - p1) <= self.q_[1]
        in0 = p1 <= self.q_[0]
        return np.column_stack([in0, in1])  # boolean (n, 2)


def three_level(sets):
    size = sets.sum(1)
    return np.where(size == 1, "confident", np.where(size == 2, "uncertain", "insufficient"))


def set_metrics(sets, y):
    y = np.asarray(y); cov = sets[np.arange(len(y)), y]
    lev = three_level(sets); out = {"coverage": cov.mean(), "avg_set_size": sets.sum(1).mean()}
    for c in (0, 1):
        out[f"coverage_{c}"] = cov[y == c].mean() if (y == c).any() else np.nan
    for l in ("confident", "uncertain", "insufficient"):
        out[f"frac_{l}"] = (lev == l).mean()
    conf = lev == "confident"
    out["acc_confident"] = (sets[conf].argmax(1) == y[conf]).mean() if conf.any() else np.nan
    return out


def ensemble_spread(member_p):
    """Epistemic proxy: SD of member probabilities (TabM heads / seed ensembles)."""
    return np.asarray(member_p).std(0)


def risk_coverage(y, p1, score):
    """Selective classification: drop the least certain cases first (higher score = more
    uncertain). Returns coverage grid, error at each coverage, and area under the curve."""
    y = np.asarray(y); yh = (np.asarray(p1) >= 0.5).astype(int)
    order = np.argsort(score)                     # most certain first
    err = (yh[order] != y[order]).astype(float)
    n = len(y); cov = np.arange(1, n + 1) / n
    risk = np.cumsum(err) / np.arange(1, n + 1)
    return cov, risk, float(np.trapezoid(risk, cov) if hasattr(np, "trapezoid") else np.trapz(risk, cov))
