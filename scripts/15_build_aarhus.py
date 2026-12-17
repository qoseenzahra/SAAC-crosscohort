"""Build data/aarhus.csv (common schema) from the Aarhus FreeSurfer 7.4.1 outputs (held-out cohort).
Labels from demographics.csv (status Control -> CN 0, MCI -> 1), fixed before any FreeSurfer
output existed. MoCA/MMSE/CDR-SB are never inputs.  python scripts/15_build_aarhus.py"""
import importlib.util, json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); os.chdir(HERE)
import numpy as np, pandas as pd
from braintab_xc.mapper import rename_fs_table
from braintab_xc.schema import validate, feature_cols
spec = importlib.util.spec_from_file_location("b08", os.path.join("scripts", "08_build_mind.py"))
src = open(spec.origin, encoding="utf-8").read().split("sel = pd.read_csv(SEL)")[0]   # reuse the stats readers only
ns = {"__file__": spec.origin}; exec(compile(src, "08_build_mind_funcs", "exec"), ns); os.chdir(HERE)
complete, subject_row = ns["complete"], ns["subject_row"]
FS = os.environ.get("XC_AARHUS_FS", os.path.join("data", "raw", "aarhus_fs"))
dem = pd.read_csv(os.path.join("data", "raw", "aarhus", "extracted", "dki-dataset", "demographics.csv"))
dem["subject"] = dem.Id.map(lambda i: f"aarhus{int(i):04d}")
recs, builds, missing = [], {}, []
for s in dem.subject:
    sdir = os.path.join(FS, s)
    if not complete(sdir):
        missing.append(s); continue
    r, b = subject_row(sdir); r["subject"] = s; recs.append(r); builds[b] = builds.get(b, 0) + 1
if not recs:
    sys.exit("no finished Aarhus subjects")
fs = pd.DataFrame(recs)
fsr, rep = rename_fs_table(fs.drop(columns=["_etiv_fs"]), keep=["subject"])
fsr["etiv"] = fs["_etiv_fs"].to_numpy()
d = dem.merge(fsr, on="subject", how="inner")
dx3 = d.status.map({"Control": 0, "MCI": 1}).astype(int)
out = pd.DataFrame({"subject": d.subject, "cohort": "Aarhus", "age": pd.to_numeric(d.age, errors="coerce"),
                    "sex": (d.Sex.astype(str).str.lower() == "female").astype(int), "dx": (dx3 > 0).astype(int), "dx3": dx3,
                    "amyloid": d.pibgrp, "field_strength": "3T", "etiv": d.etiv.astype(float)})
out = pd.concat([out.reset_index(drop=True), d[[c for c in d.columns if c.startswith(("thk_", "area_", "gmv_", "vol_"))]].reset_index(drop=True)], axis=1)
validate(out, "Aarhus")
out.to_csv("data/aarhus.csv", index=False)
f = feature_cols(out)
L = ["AARHUS BUILD REPORT (aggregate counts only; held-out cohort)",
     f"listed: {len(dem)} | FreeSurfer finished: {len(out)} | missing/failed: {len(missing)} {missing}",
     f"FreeSurfer build stamps: {builds}",
     f"CN / MCI: {int((out.dx == 0).sum())} / {int((out.dx == 1).sum())} | amyloid: {out.amyloid.value_counts().to_dict()}",
     f"age mean (SD), range: {out.age.mean():.1f} ({out.age.std():.1f}), {out.age.min():.0f}-{out.age.max():.0f} | female %: {100*out.sex.mean():.1f}",
     f"features mapped: {len(f)}; max missingness {out[f].isna().mean().max():.3f}"]
open("data/AARHUS_BUILD_REPORT.txt", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
