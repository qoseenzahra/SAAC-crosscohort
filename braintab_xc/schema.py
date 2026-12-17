"""Common subject-level schema shared by every cohort loader.

One row per participant (one MRI session, baseline by default). Required columns:
  subject  str   cohort-unique participant ID
  cohort   str   'ADNI' | 'OASIS3' | ...
  age      float years at MRI
  sex      int   1 = female, 0 = male
  dx       int   0 = cognitively normal (CN), 1 = cognitively impaired (CI)
  dx3      int   0 = CN, 1 = MCI (or CDR 0.5 without dementia), 2 = dementia  (optional;
                 needed for the secondary CN-vs-dementia task and the case-mix analysis)
Optional: cdr, mmse, moca, site, field_strength, etiv, dx_detail
Label-defining clinical scores (MMSE, CDR, ADAS, MoCA, FAQ, ...) may be stored for
description, but are NEVER model inputs: inputs are only the FreeSurfer feature columns,
and assert_no_label_inputs() refuses any feature name that contains one of them.
Features: every other column whose name starts with a FEATURE_PREFIX.
"""
import pandas as pd

REQUIRED = ["subject", "cohort", "age", "sex", "dx"]
OPTIONAL = ["dx3", "cdr", "mmse", "moca", "site", "field_strength", "etiv", "dx_detail", "session"]
FORBIDDEN_TOKENS = ("mmse", "cdr", "adas", "moca", "faq", "ecog", "ravlt", "ldel", "digitscor",
                    "trab", "npiq", "gdscale", "cdrsb", "dx", "diag", "apoe", "abeta", "tau", "pib", "av45")
FEATURE_PREFIXES = ("thk_", "area_", "gmv_", "vol_", "eng_")


def feature_cols(df):
    return [c for c in df.columns if c.startswith(FEATURE_PREFIXES)]


def assert_no_label_inputs(feats):
    """Refuse any input column whose name contains a label-defining or non-MRI token."""
    bad = [f for f in feats if any(t in f.lower() for t in FORBIDDEN_TOKENS)]
    if bad:
        raise ValueError(f"label-defining / non-MRI variables in the model inputs: {bad[:10]}")
    return True


def validate(df, name="cohort"):
    miss = [c for c in REQUIRED if c not in df.columns]
    if miss:
        raise ValueError(f"{name}: missing required columns {miss}")
    if df["subject"].duplicated().any():
        raise ValueError(f"{name}: duplicated subjects; keep one session per participant")
    bad = set(df["dx"].dropna().unique()) - {0, 1}
    if bad:
        raise ValueError(f"{name}: dx must be 0/1, found {bad}")
    if set(df["sex"].dropna().unique()) - {0, 1}:
        raise ValueError(f"{name}: sex must be 0/1 (1=female)")
    if "dx3" in df and df["dx3"].notna().any():
        if set(df["dx3"].dropna().unique()) - {0, 1, 2}:
            raise ValueError(f"{name}: dx3 must be 0/1/2")
        if ((df["dx3"] > 0).astype(int) != df["dx"]).any():
            raise ValueError(f"{name}: dx must equal (dx3 > 0)")
    assert_no_label_inputs(feature_cols(df))
    if not feature_cols(df):
        raise ValueError(f"{name}: no feature columns with prefixes {FEATURE_PREFIXES}")
    return True


def summary(df):
    g = df.groupby("dx")
    out = pd.DataFrame({"n": g.size(), "age_mean": g["age"].mean(), "age_sd": g["age"].std(),
                        "female_%": 100 * g["sex"].mean()})
    if "mmse" in df:
        out["mmse_mean"] = g["mmse"].mean()
    out.index = out.index.map({0: "CN", 1: "CI"})
    if "dx3" in df and df["dx3"].notna().any():
        out["MCI_n"] = [0, int((df["dx3"] == 1).sum())]; out["dementia_n"] = [0, int((df["dx3"] == 2).sum())]
    return out
