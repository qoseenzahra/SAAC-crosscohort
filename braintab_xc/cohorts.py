"""Cohort loaders -> common schema (see schema.py). File names follow the official
distributions; column names that differ between releases are configured in
configs/*.yaml so that no code change is needed when a new release arrives.

ADNI (LONI IDA, after approval of the ADNI Data Use Agreement)
  * ADNIMERGE.csv            RID, VISCODE, EXAMDATE, AGE, PTGENDER, DX/DX_bl, MMSE, MOCA,
                             FLDSTRENG, SITE
  * UCSFFSX7*.csv (or UCSFFSX6/51) FreeSurfer cross-sectional ROI table, coded ST##XX
  * UCSFFSX7_DICT*.csv       data dictionary (FLDNAME, TEXT)
  Baseline scan per participant; diagnosis at the scan visit: CN -> 0, MCI -> 1,
  Dementia -> 2 (dx3); dx = CN vs CI.
OASIS-3 (NITRC-IR / XNAT, after the OASIS Data Use Agreement)
  * FreeSurfer tables exported from the OASIS-3 FreeSurfer resource (aparc/aseg stats)
  * ADRC clinical data (CDR, MMSE, dx) and demographics (age at entry, sex)
  Session matched to the nearest clinical assessment within +-365 days (configurable).
  CN = CDR 0 with a cognitively-normal clinical diagnosis; dementia = CDR >= 1, or CDR 0.5
  with a dementia diagnosis; MCI-equivalent = remaining CDR 0.5. Sessions whose clinical
  diagnosis matches `exclude_dx_patterns` (e.g. non-neurodegenerative causes) are dropped.
  CDR and MMSE only DEFINE the label; they are never model inputs.
"""
import numpy as np
import pandas as pd
from .mapper import rename_by_dictionary, rename_fs_table
from .schema import validate


def load_adni(merge_csv, fs_csv, dict_csv, cfg):
    m = pd.read_csv(merge_csv, low_memory=False)
    fs = pd.read_csv(fs_csv, low_memory=False)
    dic = pd.read_csv(dict_csv)
    keep = [cfg["fs_rid"], cfg["fs_viscode"]] + [c for c in cfg.get("fs_keep", []) if c in fs]
    if cfg.get("fs_qc_col") in fs:                   # keep scans passing overall QC
        fs = fs[fs[cfg["fs_qc_col"]].astype(str).str.lower().isin(cfg["fs_qc_pass"])]
    fsr, rep = rename_by_dictionary(fs, dic, cfg["dict_code"], cfg["dict_text"], keep=keep)
    if cfg.get("fs_etiv") in fs:
        fsr["etiv"] = fs[cfg["fs_etiv"]].to_numpy()
    d = m.merge(fsr, left_on=[cfg["rid"], cfg["viscode"]],
                right_on=[cfg["fs_rid"], cfg["fs_viscode"]], how="inner")
    d["dx3"] = d[cfg["dx"]].map(dict(cfg["dx3_map"]))
    d = d.dropna(subset=["dx3"]).sort_values([cfg["rid"], cfg["examdate"]])
    d = d.groupby(cfg["rid"], as_index=False).first()     # first (baseline) usable scan
    out = pd.DataFrame({"subject": "ADNI_" + d[cfg["rid"]].astype(str), "cohort": "ADNI",
                        "age": d[cfg["age"]].astype(float),
                        "sex": (d[cfg["sex"]] == cfg["female_value"]).astype(int),
                        "dx": (d["dx3"] > 0).astype(int), "dx3": d["dx3"].astype(int),
                        "mmse": d.get(cfg["mmse"]),
                        "site": d.get(cfg["site"]), "field_strength": d.get(cfg["field"]),
                        "dx_detail": d[cfg["dx"]], "etiv": d.get("etiv")})
    out = pd.concat([out, d[[c for c in d.columns if c.startswith(("thk_", "area_", "gmv_", "vol_"))]]], axis=1)
    validate(out, "ADNI")
    return out, rep


def _dx_code(v):
    """ADNI DXSUM.DIAGNOSIS (numeric 1/2/3 or text label) -> 0 CN / 1 MCI / 2 dementia."""
    s = str(v).strip().lower()
    if s in ("1", "1.0", "cn", "nl", "normal", "cognitively normal"):
        return 0
    if s in ("2", "2.0", "mci", "emci", "lmci", "mild cognitive impairment"):
        return 1
    if s in ("3", "3.0", "dementia", "ad", "alzheimer's disease"):
        return 2
    return np.nan


def _female(v):
    s = str(v).strip().lower()
    return 1 if s in ("2", "2.0", "female", "f") else (0 if s in ("1", "1.0", "male", "m") else np.nan)


def load_adni2(fs_csv, dxsum_csv, demog_csv, dict_csv, cfg):
    """ADNI from the ADNIMERGE2-era files (no single ADNIMERGE table):
    UCSFFSX7 (FreeSurfer 7.x cross-sectional), DXSUM (diagnosis per visit), PTDEMOG (sex,
    date of birth), DATADIC (variable descriptions). One scan per participant: the earliest
    scan that passes overall QC and has a diagnosis at the same visit (RID + VISCODE2), or
    otherwise the nearest DXSUM exam within `max_dx_gap_days`."""
    fs = pd.read_csv(fs_csv, low_memory=False)
    dx = pd.read_csv(dxsum_csv, low_memory=False)
    de = pd.read_csv(demog_csv, low_memory=False)
    dic = pd.read_csv(dict_csv, low_memory=False)
    rep = {"n_fs_rows": int(len(fs)), "n_fs_subjects": int(fs.RID.nunique())}
    if "TBLNAME" in dic:                                   # one description per FS code
        sub = dic[dic.TBLNAME.astype(str).str.upper().str.startswith(cfg.get("fs_table", "UCSFFSX7"))]
        dic = sub if len(sub) else dic
    dic = dic.drop_duplicates(cfg["dict_code"])
    qc = fs[cfg["fs_qc_col"]].fillna("missing").astype(str).str.strip().str.lower().replace({"": "missing", "nan": "missing"})
    rep["qc_counts"] = qc.value_counts().to_dict()
    if "STATUS" in fs:
        rep["status_counts"] = fs["STATUS"].fillna("missing").astype(str).value_counts().to_dict()
    fs = fs[qc.isin(cfg["fs_qc_pass"])].copy()
    fs["_date"] = pd.to_datetime(fs[cfg["fs_examdate"]], errors="coerce")
    keep = ["RID", "VISCODE2", "_date", cfg["field"]]
    fsr, mrep = rename_by_dictionary(fs, dic, cfg["dict_code"], cfg["dict_text"], keep=keep)
    rep.update(mapped=mrep["mapped"], unmapped=mrep["unmapped"], map=mrep["map"])
    fsr["etiv"] = fs[cfg["fs_etiv"]].to_numpy() if cfg.get("fs_etiv") in fs else np.nan

    dx["dx3"] = dx[cfg["dx_col"]].map(_dx_code)
    rep["dxsum_diagnosis_values"] = dx[cfg["dx_col"]].astype(str).value_counts().to_dict()
    dx["_ddate"] = pd.to_datetime(dx[cfg["dx_examdate"]], errors="coerce")
    dx = dx.dropna(subset=["dx3"])
    same = fsr.merge(dx[["RID", "VISCODE2", "dx3"]].drop_duplicates(["RID", "VISCODE2"]),
                     on=["RID", "VISCODE2"], how="left")
    miss = same.dx3.isna()
    if miss.any():                                         # nearest exam within the window
        g = dx.groupby("RID")
        fill = []
        for i, r in same[miss].iterrows():
            if r.RID not in g.groups or pd.isna(r._date):
                fill.append(np.nan); continue
            c = g.get_group(r.RID); gap = (c._ddate - r._date).abs().dt.days
            fill.append(c.loc[gap.idxmin(), "dx3"] if gap.min() <= cfg.get("max_dx_gap_days", 90) else np.nan)
        same.loc[miss, "dx3"] = fill
    rep["dx_matched_same_visit"] = int((~miss).sum()); rep["dx_matched_nearest"] = int(same.dx3.notna().sum() - (~miss).sum())
    d = same.dropna(subset=["dx3", "_date"]).sort_values(["RID", "_date"]).groupby("RID", as_index=False).first()

    de = de.sort_values("RID")
    de["_female"] = de[cfg["sex"]].map(_female)
    rep["ptgender_values"] = de[cfg["sex"]].astype(str).value_counts().head(6).to_dict()
    yy = pd.to_numeric(de[cfg["dob_year"]], errors="coerce") if cfg.get("dob_year") in de \
        else pd.Series(np.nan, index=de.index)
    dob = de[cfg["dob"]].astype(str).str.strip() if cfg.get("dob") in de else pd.Series("", index=de.index)
    # formats seen in ADNI releases: MM/YYYY, YYYY-MM, YYYY-MM-DD, MM/DD/YYYY, numeric days (R Date)
    shape = dob.str.replace(r"\d", "9", regex=True)
    rep["ptdob_formats"] = shape.value_counts().head(6).to_dict()
    rep["ptdobyy_nonmissing"] = int(yy.notna().sum())
    y2 = pd.to_numeric(dob.str.extract(r"((?:19|20)\d{2})")[0], errors="coerce")
    mm = pd.to_numeric(dob.str.extract(r"^(\d{1,2})/")[0], errors="coerce")
    mm = mm.fillna(pd.to_numeric(dob.str.extract(r"^\d{4}-(\d{1,2})")[0], errors="coerce"))
    num = pd.to_numeric(dob, errors="coerce")                # R Date stored as days since 1970-01-01
    rdate = pd.to_datetime(num, unit="D", origin="1970-01-01", errors="coerce").where(num.between(-30000, 20000))
    yy = yy.fillna(y2).fillna(rdate.dt.year); mm = mm.fillna(rdate.dt.month)
    de["_dob"] = pd.to_datetime(dict(year=yy, month=mm.fillna(7).clip(1, 12), day=15), errors="coerce")
    rep["dob_parsed"] = int(de["_dob"].notna().sum()); rep["sex_parsed"] = int(de["_female"].notna().sum())
    de1 = de.dropna(subset=["_dob"]).groupby("RID", as_index=False).agg(_dob=("_dob", "first"))
    sx = de.dropna(subset=["_female"]).groupby("RID", as_index=False).agg(_female=("_female", "first"))
    d = d.merge(de1, on="RID", how="left").merge(sx, on="RID", how="left")
    rep["missing_age_or_sex"] = int((d._dob.isna() | d._female.isna()).sum())
    d = d.dropna(subset=["_dob", "_female"])
    out = pd.DataFrame({"subject": "ADNI_" + d.RID.astype(int).astype(str), "cohort": "ADNI",
                        "age": ((d._date - d._dob).dt.days / 365.25).round(2),
                        "sex": d._female.astype(int), "dx": (d.dx3 > 0).astype(int), "dx3": d.dx3.astype(int),
                        "field_strength": d[cfg["field"]], "session": d.VISCODE2, "etiv": d.etiv})
    out = pd.concat([out.reset_index(drop=True),
                     d[[c for c in d.columns if c.startswith(("thk_", "area_", "gmv_", "vol_"))]].reset_index(drop=True)], axis=1)
    validate(out, "ADNI")
    rep["n_final"] = int(len(out)); rep["dx3_counts"] = out.dx3.value_counts().sort_index().to_dict()
    return out, rep


def load_oasis3(fs_csv, clin_csv, demo_csv, cfg):
    fs = pd.read_csv(fs_csv, low_memory=False)
    keep = [cfg["fs_subject"], cfg["fs_days"]]
    fsr, rep = rename_fs_table(fs, keep=keep)
    if cfg.get("fs_etiv") in fs:
        fsr["etiv"] = fs[cfg["fs_etiv"]].to_numpy()
    cl = pd.read_csv(clin_csv, low_memory=False); de = pd.read_csv(demo_csv, low_memory=False)
    rows = []
    for _, r in fsr.iterrows():                       # nearest clinical visit within window
        c = cl[cl[cfg["cl_subject"]] == r[cfg["fs_subject"]]]
        if c.empty:
            continue
        gap = (c[cfg["cl_days"]] - r[cfg["fs_days"]]).abs()
        if gap.min() > cfg.get("max_gap_days", 365):
            continue
        cc = c.loc[gap.idxmin()]
        rows.append({**r.to_dict(), "cdr": cc[cfg["cdr"]], "mmse": cc.get(cfg["mmse"]),
                     "dx_detail": cc.get(cfg.get("dx_text", ""), np.nan)})
    d = pd.DataFrame(rows).merge(de, left_on=cfg["fs_subject"], right_on=cfg["de_subject"])
    d["age"] = d[cfg["age_at_entry"]] + d[cfg["fs_days"]] / 365.25
    d = d.sort_values([cfg["fs_subject"], cfg["fs_days"]]).groupby(cfg["fs_subject"], as_index=False).first()
    d["dx3"] = oasis_dx3(d["cdr"], d["dx_detail"], cfg)
    d = d.dropna(subset=["dx3"])
    out = pd.DataFrame({"subject": "OAS3_" + d[cfg["fs_subject"]].astype(str), "cohort": "OASIS3",
                        "age": d["age"].astype(float),
                        "sex": (d[cfg["sex"]] == cfg["female_value"]).astype(int),
                        "dx": (d["dx3"] > 0).astype(int), "dx3": d["dx3"].astype(int),
                        "cdr": d["cdr"], "mmse": d["mmse"],
                        "dx_detail": d["dx_detail"], "etiv": d.get("etiv")})
    out = pd.concat([out, d[[c for c in d.columns if c.startswith(("thk_", "area_", "gmv_", "vol_"))]]], axis=1)
    validate(out, "OASIS3")
    return out, rep


def oasis_dx3(cdr, dx_text, cfg):
    """OASIS-3 three-level diagnosis from global CDR + clinical diagnosis text (see header).
    Returns 0/1/2 or NaN (excluded)."""
    txt = dx_text.fillna("").astype(str).str.lower()
    dem = txt.str.contains("|".join(cfg.get("dementia_dx_patterns", ["dementia", "dat"])), regex=True)
    excl = txt.str.contains("|".join(cfg["exclude_dx_patterns"]), regex=True) \
        if cfg.get("exclude_dx_patterns") else pd.Series(False, index=txt.index)
    out = pd.Series(np.nan, index=cdr.index)
    out[cdr == 0] = 0
    out[(cdr == 0.5) & ~dem] = 1
    out[(cdr >= 1) | ((cdr == 0.5) & dem)] = 2
    if cfg.get("cn_requires_normal_dx", True):
        normal = txt.str.contains("|".join(cfg.get("normal_dx_patterns", ["cognitively normal", "normal"])), regex=True)
        out[(cdr == 0) & ~normal & (txt != "")] = np.nan
    out[excl] = np.nan
    return out


def age_overlap(a, b, q=(0.02, 0.98)):
    """Restrict both cohorts to their common age range (reduces trivial age shift)."""
    lo = max(a.age.quantile(q[0]), b.age.quantile(q[0])); hi = min(a.age.quantile(q[1]), b.age.quantile(q[1]))
    return a[(a.age >= lo) & (a.age <= hi)].reset_index(drop=True), b[(b.age >= lo) & (b.age <= hi)].reset_index(drop=True), (lo, hi)
