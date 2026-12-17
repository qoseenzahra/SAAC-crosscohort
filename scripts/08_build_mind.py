"""Build data/mind.csv (common schema) from the MiND FreeSurfer 7.4.1 outputs.

Participants and labels come from data/mind_selection.csv, fixed BEFORE any FreeSurfer
result existed (one post-upgrade 3T GE scan per person; group CN -> CN, MCI -> MCI).
Pre-specified label rule: dx3 = 0 for CN, 1 for MCI (MiND has no dementia in this
selection, so only the primary task CN vs CI is defined). MoCA is kept for description
only and is never a model input. Subjects whose recon-all has not finished are listed as
missing (interim analyses report n explicitly). Placeholder files written by the
server's extra run (content 'CLAIMED') are not results and are skipped.

python scripts/08_build_mind.py
"""
import json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); os.chdir(HERE)
import numpy as np, pandas as pd
from braintab_xc.mapper import rename_fs_table
from braintab_xc.schema import validate, feature_cols

FS = os.environ.get("XC_MIND_FS", os.path.join("data", "raw", "mind_fs"))   # FETCH_STATS_187.bat sets a clean server-only copy
SEL = os.path.join("data", "mind_selection.csv")


def read_table(path):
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


def complete(sdir):
    need = [os.path.join(sdir, "stats", f) for f in ("aseg.stats", "lh.aparc.stats", "rh.aparc.stats")]
    if not all(os.path.exists(f) for f in need):
        return False
    return not any(open(f, errors="replace").read(16).startswith("CLAIMED") for f in need)


def subject_row(sdir):
    r = {}
    rows, meas = read_table(os.path.join(sdir, "stats", "aseg.stats"))
    for x in rows:
        if "StructName" in x and "Volume_mm3" in x:
            r[x["StructName"]] = float(x["Volume_mm3"])
    for key in ("eTIV", "EstimatedTotalIntraCranialVol", "ICV", "IntraCranialVol"):
        if key in meas:
            r["_etiv_fs"] = meas[key]; break
    for hemi in ("lh", "rh"):
        rows, _ = read_table(os.path.join(sdir, "stats", f"{hemi}.aparc.stats"))
        for x in rows:
            n = x.get("StructName", "")
            for src, dst in (("ThickAvg", "thickness"), ("SurfArea", "area"), ("GrayVol", "volume")):
                if src in x:
                    r[f"{hemi}_{n}_{dst}"] = float(x[src])
    b = os.path.join(sdir, "scripts", "build-stamp.txt")
    build = open(b, errors="replace").read().strip()[:120] if os.path.exists(b) else "unknown"
    lg = os.path.join(sdir, "scripts", "recon-all.log")
    if os.path.exists(lg) and "-notal-check" in open(lg, errors="replace").read(20000):
        build += " [rerun with -notal-check after Talairach QC failure]"
    return r, build


sel = pd.read_csv(SEL)
recs, builds, missing = [], {}, []
for s in sel.participant_id:
    sdir = os.path.join(FS, s)
    if not complete(sdir):
        missing.append(s); continue
    r, b = subject_row(sdir); r["participant_id"] = s; recs.append(r)
    builds[b] = builds.get(b, 0) + 1
if not recs:
    sys.exit("no finished MiND subjects yet")
fs = pd.DataFrame(recs)
fsr, rep = rename_fs_table(fs.drop(columns=["_etiv_fs"]), keep=["participant_id"])
fsr["etiv"] = fs["_etiv_fs"].to_numpy()
d = sel.merge(fsr, on="participant_id", how="inner")
dx3 = d.group.map({"CN": 0, "MCI": 1}).astype(int)
out = pd.DataFrame({"subject": d.participant_id, "cohort": "MiND", "age": d.age.astype(float),
                    "sex": (d.sex.astype(str).str.upper() == "F").astype(int), "dx": (dx3 > 0).astype(int),
                    "dx3": dx3, "moca": d.moca, "field_strength": "3T", "etiv": d.etiv.astype(float)})
out = pd.concat([out.reset_index(drop=True),
                 d[[c for c in d.columns if c.startswith(("thk_", "area_", "gmv_", "vol_"))]].reset_index(drop=True)], axis=1)
validate(out, "MiND")
out.to_csv("data/mind.csv", index=False)
json.dump({"map": rep["map"]}, open("data/mind_mapping.json", "w"), indent=1)
f = feature_cols(out)
L = ["MiND BUILD REPORT (aggregate counts only)",
     f"selected participants: {len(sel)} | FreeSurfer finished: {len(out)} | not finished yet: {len(missing)}",
     f"FreeSurfer build stamps: {builds}",
     f"CN / MCI among finished: {int((out.dx == 0).sum())} / {int((out.dx == 1).sum())}",
     f"age mean (SD), range: {out.age.mean():.1f} ({out.age.std():.1f}), {out.age.min():.0f}-{out.age.max():.0f} | female %: {100*out.sex.mean():.1f}",
     f"features mapped: {len(f)} | unmapped FreeSurfer columns: {len(rep['unmapped'])}",
     f"feature missingness: max {out[f].isna().mean().max():.3f}"]
txt = "\n".join(L); print(txt)
open("data/MIND_BUILD_REPORT.txt", "w", encoding="utf-8").write(txt + "\n")
