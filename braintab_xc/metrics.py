import numpy as np
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, brier_score_loss
from .calibrate import calibration_slope_intercept


def ece(y, p, bins=10):
    y, p = np.asarray(y), np.asarray(p)
    idx = np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)) - 1, 0, bins - 1); e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e


def all_metrics(y, p, thr=0.5):
    y = np.asarray(y); p = np.asarray(p); yh = (p >= thr).astype(int)
    slope, citl = calibration_slope_intercept(y, p)
    two = len(np.unique(y)) == 2
    return dict(auc=roc_auc_score(y, p) if two else np.nan,
                bacc=balanced_accuracy_score(y, yh),
                sens=((yh == 1) & (y == 1)).sum() / max(1, (y == 1).sum()),
                spec=((yh == 0) & (y == 0)).sum() / max(1, (y == 0).sum()),
                brier=brier_score_loss(y, p), ece=ece(y, p), cal_slope=slope, cal_itl=citl,
                mean_p=p.mean(), prevalence=y.mean())


def bootstrap_auc(y, p, n=2000, seed=0):
    """Percentile 95% CI of the AUC over participants (stratified resampling)."""
    y, p = np.asarray(y), np.asarray(p); rng = np.random.default_rng(seed)
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]; out = []
    for _ in range(n):
        idx = np.r_[rng.choice(i0, len(i0)), rng.choice(i1, len(i1))]
        out.append(roc_auc_score(y[idx], p[idx]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def bootstrap_auc_diff(y, pa, pb, n=2000, seed=0):
    """Paired bootstrap of AUC(a) - AUC(b) on the same participants: mean, CI, two-sided p."""
    y, pa, pb = map(np.asarray, (y, pa, pb)); rng = np.random.default_rng(seed)
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]; d = []
    for _ in range(n):
        idx = np.r_[rng.choice(i0, len(i0)), rng.choice(i1, len(i1))]
        d.append(roc_auc_score(y[idx], pa[idx]) - roc_auc_score(y[idx], pb[idx]))
    d = np.asarray(d); obs = roc_auc_score(y, pa) - roc_auc_score(y, pb)
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return float(obs), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(p)


def source_threshold(y_train):
    """Pre-specified decision threshold: the CI prevalence of the TRAINING (source) data.
    It needs no tuning and no target information, so balanced accuracy, sensitivity and
    specificity on the target are a pure external result."""
    return float(np.mean(y_train))


METRICS_CI = ("auc", "bacc", "sens", "spec", "brier", "ece", "cal_slope", "cal_itl")


def bootstrap_metrics(y, p, thr, n=2000, seed=0):
    """Point estimates + stratified-bootstrap percentile 95% CIs for all reported metrics.
    The threshold is fixed (from the source), never re-chosen inside the bootstrap."""
    y, p = np.asarray(y), np.asarray(p); rng = np.random.default_rng(seed)
    est = all_metrics(y, p, thr)
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]; B = {k: [] for k in METRICS_CI}
    for _ in range(n):
        idx = np.r_[rng.choice(i0, len(i0)), rng.choice(i1, len(i1))]
        m = all_metrics(y[idx], p[idx], thr)
        for k in METRICS_CI:
            B[k].append(m[k])
    out = {}
    for k, v in est.items():
        out[k] = v
        if k in B:
            arr = np.asarray(B[k], float); arr = arr[np.isfinite(arr)]
            out[k + "_lo"], out[k + "_hi"] = (np.percentile(arr, 2.5), np.percentile(arr, 97.5)) if len(arr) else (np.nan, np.nan)
    out["threshold"] = thr
    return out
