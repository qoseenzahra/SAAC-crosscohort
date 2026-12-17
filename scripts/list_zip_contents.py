"""List what is inside each downloaded zip (file NAMES and sizes only; nothing is unpacked
and no data values are read). Writes data/ZIP_CONTENTS.txt.

python scripts/list_zip_contents.py [folder, default Desktop]
"""
import glob, hashlib, os, sys, zipfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.expanduser("~"), "Desktop")
os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
out = []
for z in sorted(glob.glob(os.path.join(SRC, "download*.zip")), key=lambda p: os.path.getmtime(p)):
    h = hashlib.md5(open(z, "rb").read()).hexdigest()[:10]
    try:
        with zipfile.ZipFile(z) as zf:
            items = [f"{i.filename} ({i.file_size/1e6:.1f} MB)" for i in zf.infolist()]
    except zipfile.BadZipFile:
        items = ["NOT A VALID ZIP"]
    out.append(f"{os.path.basename(z)} | {os.path.getsize(z)/1e6:.1f} MB | md5 {h} | " + " ; ".join(items))
txt = "\n".join(out)
print(txt)
open(os.path.join(HERE, "data", "ZIP_CONTENTS.txt"), "w", encoding="utf-8").write(txt + "\n")
print("\nwritten data/ZIP_CONTENTS.txt")
