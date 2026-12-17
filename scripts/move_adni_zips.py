"""Move the three original ADNI download zips from the Desktop into the project:
data/downloads/adni/ (kept as the untouched originals; data/raw/adni/ holds the unpacked copy).
"""
import os, shutil

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(os.path.expanduser("~"), "Desktop")
DST = os.path.join(HERE, "data", "downloads", "adni"); os.makedirs(DST, exist_ok=True)
names = {"download (3).zip": "ADNI_UCSFFSX7_FreeSurfer7_13Nov2026.zip",
         "download (1).zip": "ADNI_ADNIMERGE2_Rpackage_DATADIC_13Nov2026.zip",
         "download.zip": "ADNI_DATADIC_ADNIMERGE2_Methods_13Nov2026.zip"}
for old, new in names.items():
    s = os.path.join(SRC, old)
    if os.path.exists(s):
        shutil.move(s, os.path.join(DST, new)); print(f"moved {old} -> data/downloads/adni/{new}")
    else:
        print(f"not on Desktop: {old}")
print("files in data/downloads/adni:", os.listdir(DST))
