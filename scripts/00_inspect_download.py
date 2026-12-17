"""Check a downloaded FreeSurfer table BEFORE building the cohort: how many columns map
into the Common Brain Phenotype Space, and which do not.

python scripts/00_inspect_download.py oasis  OASIS3_FreeSurfer.csv
python scripts/00_inspect_download.py adni   UCSFFSX7.csv  --dict UCSFFSX7_DICT.csv
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd
from braintab_xc.mapper import parse_fs_name, parse_dictionary_text

ap = argparse.ArgumentParser(); ap.add_argument("kind", choices=["oasis", "adni"]); ap.add_argument("csv")
ap.add_argument("--dict"); ap.add_argument("--code_col", default="FLDNAME"); ap.add_argument("--text_col", default="TEXT")
a = ap.parse_args(); df = pd.read_csv(a.csv, nrows=5, low_memory=False)
if a.kind == "oasis":
    m = {c: parse_fs_name(c) for c in df.columns}
else:
    d = pd.read_csv(a.dict); t = dict(zip(d[a.code_col].astype(str), d[a.text_col].astype(str)))
    m = {c: parse_dictionary_text(t.get(c, "")) for c in df.columns}
ok = {k: v for k, v in m.items() if v}; bad = [k for k, v in m.items() if not v]
kinds = pd.Series([v.split("_")[0] for v in ok.values()]).value_counts()
print(f"{len(df.columns)} columns: {len(ok)} mapped, {len(bad)} not mapped")
print("mapped by type:", kinds.to_dict())
print("first unmapped (IDs, QC flags and covariates are expected here):", bad[:40])
