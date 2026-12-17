"""Which of the 150 frozen FreeSurfer features transfer across cohorts, and which are
sensitive to scanner / processing differences?

Per feature j (residuals of age, sex and eTIV fitted on the pooled CN of each cohort pair):
  d_off(pair)     standardised CN difference between two cohorts (scanner/processing/population)
  d_mci(c), d_ci(c), d_dem(c)   disease effects (MCI, CI, dementia vs CN) inside cohort c
  sign agreement of the disease effect across cohorts
Transfer index on the DEVELOPMENT pair ADNI <-> OASIS-1 only:
  TI_j = s_j * min(|d_ci(A)|, |d_ci(B)|) / (min(|d_ci(A)|, |d_ci(B)|) + |d_off(A,B)|),
  s_j = 1 if the disease effect has the same sign in both cohorts, else 0.     TI in [0, 1).
Held-out check on MiND (not used for the ranking): do features with high TI keep their
univariate disease effect and show smaller offsets on MiND, and does a logistic regression on
the top-30 TI features transfer better to MiND than one on the 30 most offset-sensitive
features or on all 150? (CN vs MCI and CN vs CI; source ADNI and OASIS-1.)

python scripts/11_feature_transfer.py
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, pandas as pd, yaml
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import roc_auc_score

from braintab_xc import protocol as pc
from braintab_xc.evaluate import Prep, fit_predict
from braintab_xc.metrics import bootstrap_auc

COV = ["age", "sex", "etiv"]


def kind(f):
    return {"thk": "thickness", "area": "area", "gmv": "grey-matter volume", "vol": "subcortical volume"}.get(f.split("_")[0], "other")


def resid(D1, D2, f):
    """Residuals of f on age/sex/eTIV fitted on the pooled CN of the two cohorts."""
    both = pd.concat([D1.assign(_c=0), D2.assign(_c=1)], ignore_index=True)
    ok = both[[f] + COV].notna().all(1)
    cn = ok & (both.dx3 == 0)
    Z = both[COV].to_numpy(float); mu, sd = Z[cn].mean(0), Z[cn].std(0) + 1e-8; Z = (Z - mu) / sd
    X = np.column_stack([np.ones(len(Z)), Z])
    beta, *_ = np.linalg.lstsq(X[cn], both.loc[cn, f].to_numpy(float), rcond=None)
    r = np.full(len(both), np.nan); r[ok] = both.loc[ok, f].to_numpy(float) - X[ok] @ beta
    return r[both._c == 0], r[both._c == 1]


def cohen(a, b):
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 3 or len(b) < 3:
        return np.nan
    return float((b.mean() - a.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2))


def main():
    P0 = yaml.safe_load(open("configs/paths.yaml")); res = P0["out"]
    A_path, B_path, M_path = P0["adni"], "data/oasis1.csv", "data/mind.csv"
    pc.verify_source(f"{res}/protocol_source", ROOT)
    P = pc.verify(f"{res}/protocol", {"A": A_path, "B": B_path})
    feats, (lo, hi) = P["features"], P["age_range"]
    out = f"{res}/features"; os.makedirs(out, exist_ok=True)
    D = {}
    for k, p in (("ADNI", A_path), ("OASIS1", B_path), ("MiND", M_path)):
        d = pd.read_csv(p); d = d[(d.age >= lo) & (d.age <= hi)].reset_index(drop=True)
        for f in feats:
            if f not in d:
                d[f] = np.nan
        D[k] = d
    pairs = [("ADNI", "OASIS1"), ("ADNI", "MiND"), ("OASIS1", "MiND")]
    rows = []
    for f in feats:
        r = dict(feature=f, kind=kind(f))
        for c1, c2 in pairs:
            a, b = resid(D[c1], D[c2], f)
            y1, y2 = D[c1].dx3.to_numpy(), D[c2].dx3.to_numpy()
            r[f"d_off_{c1}_{c2}"] = cohen(a[y1 == 0], b[y2 == 0])
            for c, x, y in ((c1, a, y1), (c2, b, y2)):
                if f"d_mci_{c}" not in r:            # disease effects from the first pair that contains c
                    r[f"d_mci_{c}"] = cohen(x[y == 0], x[y == 1])
                    r[f"d_ci_{c}"] = cohen(x[y == 0], x[y >= 1])
                    r[f"d_dem_{c}"] = cohen(x[y == 0], x[y == 2]) if (y == 2).sum() >= 3 else np.nan
        rows.append(r)
    F = pd.DataFrame(rows)
    mA, mB = F.d_ci_ADNI.abs(), F.d_ci_OASIS1.abs(); dis = np.minimum(mA, mB)
    agree = (np.sign(F.d_ci_ADNI) == np.sign(F.d_ci_OASIS1)).astype(float)
    F["TI"] = agree * dis / (dis + F.d_off_ADNI_OASIS1.abs() + 1e-12)
    F["offset_mean_abs"] = F[[f"d_off_{a}_{b}" for a, b in pairs]].abs().mean(1)
    F["sign_agree_dev"] = agree
    F = F.sort_values("TI", ascending=False).reset_index(drop=True)
    F.to_csv(f"{out}/FEATURE_transfer.csv", index=False)

    # held-out check on MiND
    chk = dict(
        spearman_TI_vs_MiND_offset_from_ADNI=spearmanr(F.TI, F.d_off_ADNI_MiND.abs(), nan_policy="omit")[0],
        spearman_TI_vs_MiND_mci_effect=spearmanr(F.TI, F.d_mci_MiND.abs(), nan_policy="omit")[0],
        sign_agree_ADNI_MiND_mci=float((np.sign(F.d_mci_ADNI) == np.sign(F.d_mci_MiND)).mean()),
        pearson_mci_ADNI_vs_MiND=pearsonr(F.d_mci_ADNI.fillna(0), F.d_mci_MiND.fillna(0))[0],
        pearson_ci_ADNI_vs_OASIS1=pearsonr(F.d_ci_ADNI.fillna(0), F.d_ci_OASIS1.fillna(0))[0])
    top = F.feature.head(30).tolist()
    sens = F.sort_values("d_off_ADNI_OASIS1", key=lambda s: s.abs(), ascending=False).feature.head(30).tolist()
    sub = []
    for task in ("cn_vs_mci", "cn_vs_ci"):
        for src in ("ADNI", "OASIS1"):
            S = D[src]; T = D["MiND"]
            if task == "cn_vs_mci":
                S = S[S.dx3.isin([0, 1])]
            S = S.assign(dx=(S.dx3 >= 1).astype(int)).reset_index(drop=True); T = T.assign(dx=(T.dx3 >= 1).astype(int))
            for name, fs in (("all_150", feats), ("top30_transfer", top), ("top30_offset_sensitive", sens)):
                pr = Prep(fs, transform="w").fit(S)
                p = fit_predict("LR", pr.transform(S), S.dx.to_numpy(), pr.transform(T))
                lo_, hi_ = bootstrap_auc(T.dx.to_numpy(), p)
                sub.append(dict(task=task, direction=f"{src} -> MiND", features=name, auc=roc_auc_score(T.dx, p), auc_lo=lo_, auc_hi=hi_))
    S_ = pd.DataFrame(sub); S_.to_csv(f"{out}/FEATURE_subset_transfer_MiND.csv", index=False)
    K = F.groupby("kind").agg(n=("feature", "size"), TI=("TI", "mean"), offset_AB=("d_off_ADNI_OASIS1", lambda s: s.abs().mean()),
                              offset_AM=("d_off_ADNI_MiND", lambda s: s.abs().mean()), mci_ADNI=("d_mci_ADNI", lambda s: s.abs().mean()),
                              mci_MiND=("d_mci_MiND", lambda s: s.abs().mean())).round(3)
    K.to_csv(f"{out}/FEATURE_by_kind.csv")
    cols = ["feature", "kind", "TI", "d_ci_ADNI", "d_ci_OASIS1", "d_mci_MiND", "d_off_ADNI_OASIS1", "d_off_ADNI_MiND"]
    L = ["FEATURE TRANSFER (ranking on ADNI<->OASIS-1 only; MiND is a held-out check)",
         "\nTop 20 transferable:", F[cols].head(20).round(2).to_string(index=False),
         "\n20 most scanner/processing-sensitive (largest |CN offset| ADNI vs OASIS-1):",
         F.reindex(F.d_off_ADNI_OASIS1.abs().sort_values(ascending=False).index)[cols].head(20).round(2).to_string(index=False),
         "\nBy feature type:", K.to_string(), "\nHeld-out checks on MiND:", pd.Series(chk).round(3).to_string(),
         "\nLogistic regression on feature subsets, external AUC on MiND:", S_.round(3).to_string(index=False)]
    open(f"{out}/FEATURE_SUMMARY.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print("FEATURES DONE ->", out)


if __name__ == "__main__":
    main()
