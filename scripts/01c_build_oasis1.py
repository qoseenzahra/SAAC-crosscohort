"""Build data/oasis1.csv (common schema) from the OASIS-1 FreeSurfer stats files and the
OASIS-1 clinical spreadsheet, using the label rule PRE-SPECIFIED in the frozen source
protocol: global CDR 0 -> CN (dx3 0), 0.5 -> MCI-equivalent (dx3 1), >= 1 -> dementia (dx3 2);
missing CDR (mostly young controls) excluded; reliability rescans (*_MR2) excluded.
Writes data/OASIS1_BUILD_REPORT.txt with aggregate counts and variable names only.

python scripts/01c_build_oasis1.py
"""
import glob, json, os, re, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); os.chdir(HERE)
import numpy as np, pandas as pd
from braintab_xc.mapper import rename_fs_table
from braintab_xc.schema import validate, feature_cols

FS = os.path.join("data", "raw", "oasis1_fs")
CLIN = os.path.join("data", "downloads", "oasis12", "OASIS1_cross-sectional_clinical.xlsx")


def read_table(path):
    """FreeSurfer .stats table -> (rows as dicts, header measures dict)."""
    cols, rows, meas = None, [], {}
    for line in open(path, errors="replace"):
        if line.startswith("# ColHeaders"):
            cols = line.split()[2:]
        elif line.startswith("# Measure"):
            p = [x.strip() for x in line[len("# Measure"):].split(",")]
            if len(p) >= 4:
                try:
                    meas[p[1]] = float(p[3])
                except ValueError:
                    pass
        elif not line.startswith("#") and line.strip() and cols:
            v = line.split()
            if len(v) >= len(cols):
                rows.append(dict(zip(cols, v)))
    return rows, meas


def subject_row(sdir):
    r, info = {}, {}
    a = os.path.join(sdir, "stats", "aseg.stats")
    if os.path.exists(a):
        rows, meas = read_table(a)
        for x in rows:
            if "StructName" in x and "Volume_mm3" in x:
                r[x["StructName"]] = float(x["Volume_mm3"])
        for key in ("eTIV", "ICV", "EstimatedTotalIntraCranialVol", "IntraCranialVol"):
            if key in meas:
                r["_etiv_fs"] = meas[key]; info["etiv_key"] = key; break
    for hemi in ("lh", "rh"):
        p = os.path.join(sdir, "stats", f"{hemi}.aparc.stats")
        if not os.path.exists(p):
            continue
        rows, _ = read_table(p)
        for x in rows:
            n = x.get("StructName", "")
            for src, dst in (("ThickAvg", "thickness"), ("SurfArea", "area"), ("GrayVol", "volume")):
                if src in x:
                    r[f"{hemi}_{n}_{dst}"] = float(x[src])
    b = os.path.join(sdir, "scripts", "build-stamp.txt")
    if os.path.exists(b):
        info["build"] = open(b, errors="replace").read().strip()[:120]
    return r, info


subs = sorted(d for d in os.listdir(FS) if d.startswith("OAS1_") and os.path.isdir(os.path.join(FS, d)))
recs, builds, ekeys = [], {}, {}
for s in subs:
    r, info = subject_row(os.path.join(FS, s))
    if r:
        r["ID"] = s; recs.append(r)
        builds[info.get("build", "unknown")] = builds.get(info.get("build", "unknown"), 0) + 1
        ekeys[info.get("etiv_key", "none")] = ekeys.get(info.get("etiv_key", "none"), 0) + 1
fs = pd.DataFrame(recs)
fsr, rep = rename_fs_table(fs.drop(columns=[c for c in ("_etiv_fs",) if c in fs]), keep=["ID"])
if "_etiv_fs" in fs:
    fsr["etiv_fs"] = fs["_etiv_fs"].to_numpy()

cl = pd.read_excel(CLIN)
cl = cl[~cl.ID.astype(str).str.endswith("_MR2")]
d = fsr.merge(cl, on="ID", how="inner")
n_merged = len(d)
d = d[d.CDR.notna()].copy()
d["dx3"] = np.select([d.CDR == 0, d.CDR == 0.5, d.CDR >= 1], [0, 1, 2], default=-1)
d = d[d.dx3 >= 0]
use_fs = "etiv_fs" in d and d["etiv_fs"].notna().mean() > 0.9   # pre-specified: FreeSurfer ICV, as in ADNI
etiv = d["etiv_fs"] if use_fs else d["eTIV"]
out = pd.DataFrame({"subject": "OAS1_" + d.ID.str.extract(r"OAS1_(\d+)")[0], "cohort": "OASIS1",
                    "age": d.Age.astype(float), "sex": (d["M/F"].astype(str).str.upper() == "F").astype(int),
                    "dx": (d.dx3 > 0).astype(int), "dx3": d.dx3.astype(int), "cdr": d.CDR, "mmse": d.MMSE,
                    "field_strength": "1.5T", "etiv": etiv.astype(float)})
out = pd.concat([out.reset_index(drop=True),
                 d[[c for c in d.columns if c.startswith(("thk_", "area_", "gmv_", "vol_"))]].reset_index(drop=True)], axis=1)
validate(out, "OASIS1")
out.to_csv("data/oasis1.csv", index=False)
json.dump({"map": rep["map"]}, open("data/oasis1_mapping.json", "w"), indent=1)
f = feature_cols(out); kinds = pd.Series([c.split("_")[0] for c in f]).value_counts().to_dict()
L = ["OASIS-1 BUILD REPORT (aggregate counts and variable names only)",
     f"subjects with FreeSurfer stats: {len(subs)} | with parsed stats: {len(fs)} | merged with clinical (MR1 only): {n_merged}",
     f"FreeSurfer build stamps: {builds}", f"eTIV source in aseg.stats: {ekeys} (used: {'FreeSurfer aseg.stats' if use_fs else 'spreadsheet eTIV'})",
     f"excluded for missing CDR: {n_merged - len(d)} | FINAL participants: {len(out)}",
     f"dx3 counts (0 CN, 1 CDR 0.5, 2 CDR >= 1): {out.dx3.value_counts().sort_index().to_dict()}",
     f"age mean (SD), range: {out.age.mean():.1f} ({out.age.std():.1f}), {out.age.min():.0f}-{out.age.max():.0f} | female %: {100*out.sex.mean():.1f}",
     f"features mapped: {len(f)} {kinds}", f"unmapped FreeSurfer columns ({len(rep['unmapped'])}): {rep['unmapped'][:60]}",
     f"feature missingness: max {out[f].isna().mean().max():.3f}"]
txt = "\n".join(L); print(txt)
open("data/OASIS1_BUILD_REPORT.txt", "w", encoding="utf-8").write(txt + "\n")
