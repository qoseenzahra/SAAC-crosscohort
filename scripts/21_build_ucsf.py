"""Build data/ucsf.csv (common schema) from the UCSF FreeSurfer 7.4.1 outputs (second held-out cohort,
Dryad doi:10.7272/Q6MW2F2N, CC0).
Labels from the subject-code prefix, fixed before any FreeSurfer output existed:
  FAD -> Alzheimer's disease (dx3 2), FAR -> MCI (dx3 1), FCD -> control (dx3 0).
  The Dryad metadata does not define the codes; the mapping is INFERRED (study of 'MCI and AD vs
  controls'; AD, 'at risk', controls) and is reported as a limitation.
Individual age and sex are NOT provided (only group means, about 70 years and 52% women), so
age = 70 and sex = 0.5 for everyone; W-scores are then adjusted for eTIV only in effect.
python scripts/21_build_ucsf.py"""
import importlib.util, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); os.chdir(HERE)
import numpy as np, pandas as pd
from braintab_xc.mapper import rename_fs_table
from braintab_xc.schema import validate, feature_cols
spec = importlib.util.spec_from_file_location("b08", os.path.join("scripts", "08_build_mind.py"))
src = open(spec.origin, encoding="utf-8").read().split("sel = pd.read_csv(SEL)")[0]
ns = {"__file__": spec.origin}; exec(compile(src, "08_build_mind_funcs", "exec"), ns); os.chdir(HERE)
complete, subject_row = ns["complete"], ns["subject_row"]
FS = os.environ.get("XC_UCSF_FS", os.path.join("data", "raw", "ucsf_fs"))
RAW = os.path.join("data", "raw", "ucsf")
sids = sorted(d for d in os.listdir(RAW) if os.path.isdir(os.path.join(RAW, d)) and d[:3] in ("FAD", "FAR", "FCD"))
LAB = {"FCD": 0, "FAR": 1, "FAD": 2}
recs, builds, missing = [], {}, []
for sid in sids:
    sdir = os.path.join(FS, f"ucsf_{sid}")
    if not complete(sdir):
        missing.append(sid); continue
    r, b = subject_row(sdir); r["subject"] = f"ucsf_{sid}"; r["_dx3"] = LAB[sid[:3]]
    recs.append(r); builds[b] = builds.get(b, 0) + 1
if not recs:
    sys.exit("no finished UCSF subjects")
fs = pd.DataFrame(recs)
fsr, rep = rename_fs_table(fs.drop(columns=["_etiv_fs", "_dx3"]), keep=["subject"])
dx3 = fs["_dx3"].astype(int).to_numpy()
out = pd.DataFrame({"subject": fsr.subject, "cohort": "UCSF", "age": 70.0, "sex": 0.5, "dx": (dx3 > 0).astype(int), "dx3": dx3,
                    "field_strength": "4T", "etiv": fs["_etiv_fs"].astype(float).to_numpy()})
out = pd.concat([out.reset_index(drop=True), fsr[[c for c in fsr.columns if c.startswith(("thk_", "area_", "gmv_", "vol_"))]].reset_index(drop=True)], axis=1)
try:
    validate(out, "UCSF")
except Exception as e:
    print("schema note:", e)
out.to_csv("data/ucsf.csv", index=False)
f = feature_cols(out)
L = ["UCSF BUILD REPORT (aggregate counts only; second held-out cohort)",
     f"listed: {len(sids)} | FreeSurfer finished: {len(out)} | missing/failed: {len(missing)} {missing}",
     f"FreeSurfer build stamps: {builds}",
     f"CN / MCI / AD: {int((out.dx3 == 0).sum())} / {int((out.dx3 == 1).sum())} / {int((out.dx3 == 2).sum())} (labels inferred from FCD/FAR/FAD)",
     "age and sex not provided: age = 70 (cohort mean), sex = 0.5 for all",
     f"features mapped: {len(f)}; max missingness {out[f].isna().mean().max():.3f}"]
open("data/UCSF_BUILD_REPORT.txt", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
