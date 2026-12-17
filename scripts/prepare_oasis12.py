"""Move the OASIS-1 / OASIS-2 clinical spreadsheets from the Desktop into
data/downloads/oasis12/ and write data/OASIS12_SUMMARY.txt (column names and aggregate
counts only - no participant-level values)."""
import glob, os, shutil, subprocess, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(os.path.expanduser("~"), "Desktop")
DST = os.path.join(HERE, "data", "downloads", "oasis12"); os.makedirs(DST, exist_ok=True)
for pat, new in (("oasis_cross-sectional*.xlsx", "OASIS1_cross-sectional_clinical.xlsx"),
                 ("oasis_longitudinal_demographics*.xlsx", "OASIS2_longitudinal_demographics.xlsx")):
    for f in glob.glob(os.path.join(SRC, pat)):
        shutil.move(f, os.path.join(DST, new)); print("moved", os.path.basename(f), "->", new)
try:
    import openpyxl  # noqa
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "openpyxl"], check=True)
import pandas as pd
L = ["OASIS-1/2 SUMMARY (column names and aggregate counts only)"]
p1 = os.path.join(DST, "OASIS1_cross-sectional_clinical.xlsx")
if os.path.exists(p1):
    d = pd.read_excel(p1)
    L += ["", f"OASIS-1: {len(d)} rows | columns: {list(d.columns)}"]
    if "CDR" in d:
        L.append(f"CDR counts (all ages, incl. missing): {d['CDR'].value_counts(dropna=False).sort_index().to_dict()}")
    if "Age" in d:
        a = d[d.Age >= 60]
        L.append(f"age >= 60: {len(a)}; CDR counts: {a['CDR'].value_counts(dropna=False).sort_index().to_dict() if 'CDR' in a else 'n/a'}")
        L.append(f"age range all: {d.Age.min()}-{d.Age.max()}")
    if "ID" in d:
        L.append(f"reliability rescans (IDs ending _MR2): {int(d.ID.astype(str).str.endswith('MR2').sum())}")
p2 = os.path.join(DST, "OASIS2_longitudinal_demographics.xlsx")
if os.path.exists(p2):
    d = pd.read_excel(p2)
    L += ["", f"OASIS-2: {len(d)} rows (visits) | columns: {list(d.columns)}"]
    sid = "Subject ID" if "Subject ID" in d else d.columns[0]
    L.append(f"subjects: {d[sid].nunique()}")
    b = d.sort_values([sid, "Visit"]).groupby(sid).first() if "Visit" in d else d
    for c in ("Group", "CDR"):
        if c in b:
            L.append(f"baseline {c} counts: {b[c].value_counts(dropna=False).sort_index().to_dict()}")
    if "Age" in b:
        L.append(f"baseline age range: {b.Age.min()}-{b.Age.max()}")
txt = "\n".join(L); print(txt)
open(os.path.join(HERE, "data", "OASIS12_SUMMARY.txt"), "w", encoding="utf-8").write(txt + "\n")
