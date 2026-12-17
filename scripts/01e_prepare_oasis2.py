"""Prepare the OASIS-2 subject list for FreeSurfer processing, using the label rule
PRE-SPECIFIED in the frozen source protocol (SOURCE_RULES['second_cohort_labels']['OASIS12']):
global CDR at the MRI session: 0 -> CN, 0.5 -> MCI-equivalent, >= 1 -> dementia.
Baseline session only (*_MR1), one scan session per participant.

Writes (participant-level, stays on this PC): data/oasis2_subjects.csv
Writes (aggregate counts only):              data/OASIS2_PREP_REPORT.txt

python scripts/01e_prepare_oasis2.py
"""
import glob, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(HERE)
import pandas as pd

RAW = os.path.join("data", "raw", "oasis2_raw")
DEM = os.path.join("data", "downloads", "oasis12", "OASIS2_longitudinal_demographics.xlsx")
d = pd.read_excel(DEM)
d.columns = [str(c).strip() for c in d.columns]
low = {c.lower(): c for c in d.columns}
def col(*names):
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    sys.exit(f"column not found: {names}; columns are {list(d.columns)}")
mri, cdr, age, sex = col("MRI ID", "MRI_ID"), col("CDR"), col("Age"), col("M/F", "Sex")
d = d[d[mri].astype(str).str.endswith("_MR1")].copy()
d["has_scan"] = [len(glob.glob(os.path.join(RAW, m, "RAW", "mpr-*.hdr"))) +
                 len(glob.glob(os.path.join(RAW, m, "RAW", "mpr-*.nifti.hdr"))) for m in d[mri]]
d["dx3"] = pd.cut(d[cdr], [-0.1, 0.25, 0.75, 10], labels=[0, 1, 2]).astype("float")
out = pd.DataFrame({"ID": d[mri], "age": d[age], "sex": d[sex].astype(str).str.upper().map({"F": 1, "M": 0}),
                    "cdr": d[cdr], "dx3": d["dx3"], "n_mprage": d["has_scan"]})
out.to_csv(os.path.join("data", "oasis2_subjects.csv"), index=False)
ok = out[(out.n_mprage > 0) & out.dx3.notna()]
lines = ["OASIS-2 PREP REPORT (aggregate counts only)",
         f"demographics columns: {list(d.columns)}",
         f"baseline (MR1) sessions in spreadsheet: {len(out)}",
         f"with raw T1 scans on disk: {int((out.n_mprage > 0).sum())}; T1 scans per session: {out.n_mprage.value_counts().sort_index().to_dict()}",
         f"missing CDR: {int(out.dx3.isna().sum())}",
         f"usable (scan + CDR): {len(ok)}",
         f"dx3 counts (0 CN, 1 CDR 0.5, 2 CDR>=1): {ok.dx3.value_counts().sort_index().to_dict()}",
         f"age mean (SD), range: {ok.age.mean():.1f} ({ok.age.std():.1f}), {ok.age.min():.0f}-{ok.age.max():.0f}",
         f"female %: {100*ok.sex.mean():.1f}",
         f"within ADNI/OASIS-1 joint age range 56.4-89.5: {int(ok.age.between(56.4, 89.5).sum())}"]
txt = "\n".join(lines); print(txt)
open(os.path.join("data", "OASIS2_PREP_REPORT.txt"), "w", encoding="utf-8").write(txt + "\n")
