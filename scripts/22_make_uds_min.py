"""Write data/raw/nacc/derived/uds_min.csv: the five UDS columns read by 25a_build_nacc_window.py.

The full UDS file (investigator_nacc75.csv) has many columns and is slow to load; this keeps every row and only the
participant ID, visit date, clinician diagnosis, age and sex. No row is filtered and no value is changed, so
25a_build_nacc_window.py selects the same participants as 23_build_nacc.py, which reads the full file.
(Rebuilt from the columns that 23 and 25a read; compare with the original uds_min.csv if you still have it.)

python scripts/22_make_uds_min.py [path/to/investigator_nacc75.csv]"""
import os, sys
import pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = sys.argv[1] if len(sys.argv) > 1 else "data/raw/nacc/investigator_nacc75.csv"
OUT = "data/raw/nacc/derived/uds_min.csv"
COLS = ["NACCID", "VISITDATE", "NACCUDSD", "NACCAGE", "NACCSEX"]
os.makedirs(os.path.dirname(OUT), exist_ok=True)
u = pd.read_csv(SRC, usecols=COLS, dtype=str, keep_default_na=False)[COLS]      # text in, text out: values stay unchanged
u.to_csv(OUT, index=False)
print(f"wrote {OUT}: {len(u)} visits, {u.NACCID.nunique()} participants")
