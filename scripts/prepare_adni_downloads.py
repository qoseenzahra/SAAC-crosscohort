"""Unpack the ADNI files downloaded from LONI IDA into data/raw/adni/ and write a
manifest (file names, sizes, row counts and COLUMN NAMES only - no participant values).

python scripts/prepare_adni_downloads.py  [folder with the downloaded zips, default: Desktop]

Handles: zip files (download.zip, download (1).zip, ...), the ADNIMERGE R package
(.tar.gz with .rda/.rdata tables -> exported to CSV with pyreadr), and plain CSVs.
Everything stays on this computer. The manifest is the only file meant to be shared.
"""
import glob, os, shutil, sys, tarfile, zipfile, hashlib

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.expanduser("~"), "Desktop")
OUT = os.path.join(HERE, "data", "raw", "adni"); os.makedirs(OUT, exist_ok=True)
log = []


def say(s=""):
    print(s, flush=True); log.append(s)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# 1) zip files from the download folder (skip exact duplicates such as "download (2).zip")
say(f"source folder: {SRC}")
seen = set()
for z in sorted(glob.glob(os.path.join(SRC, "download*.zip"))):
    h = md5(z)
    if h in seen:
        say(f"skip duplicate: {os.path.basename(z)}"); continue
    seen.add(h)
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist(); zf.extractall(OUT)
    say(f"unzipped {os.path.basename(z)} -> {len(names)} file(s): {names[:10]}")

# 2) R packages (ADNIMERGE_*.tar.gz) -> unpack, then export every .rda/.rdata table to CSV
for t in glob.glob(os.path.join(OUT, "**", "*.tar.gz"), recursive=True):
    dest = os.path.join(OUT, "Rpkg"); os.makedirs(dest, exist_ok=True)
    with tarfile.open(t) as tf:
        tf.extractall(dest)
    say(f"unpacked R package {os.path.basename(t)}")
rdas = glob.glob(os.path.join(OUT, "**", "*.rda"), recursive=True) + \
       glob.glob(os.path.join(OUT, "**", "*.rdata"), recursive=True) + \
       glob.glob(os.path.join(OUT, "**", "*.RData"), recursive=True)
if rdas:
    try:
        import pyreadr
    except ImportError:
        import subprocess
        say("installing pyreadr (reads R data files) ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyreadr"], check=True)
        import pyreadr
    csvdir = os.path.join(OUT, "csv"); os.makedirs(csvdir, exist_ok=True)
    want = {"adnimerge", "ucsffsx7", "ucsffsx", "dxsum", "ptdemog", "datadic"}
    for r in rdas:
        base = os.path.splitext(os.path.basename(r))[0].lower()
        if base not in want and not base.startswith(("ucsffsx", "adnimerge")):
            continue
        for name, df in pyreadr.read_r(r).items():
            p = os.path.join(csvdir, f"{name or base}.csv")
            df.to_csv(p, index=False); say(f"exported R table {name or base} -> {os.path.relpath(p, HERE)}")

# 3) manifest of every CSV: size, rows, columns (names only)
say("\n=== MANIFEST (column names only, no values) ===")
import pandas as pd
for p in sorted(glob.glob(os.path.join(OUT, "**", "*.csv"), recursive=True)):
    try:
        cols = pd.read_csv(p, nrows=0).columns.tolist()
        with open(p, "rb") as f:
            n = sum(1 for _ in f) - 1
    except Exception as e:                                      # noqa: BLE001
        say(f"{os.path.relpath(p, OUT)}: could not read ({type(e).__name__})"); continue
    say(f"\n{os.path.relpath(p, OUT)} | {os.path.getsize(p)/1e6:.1f} MB | {n} rows | {len(cols)} columns")
    say("  columns: " + ", ".join(map(str, cols[:400])) + (" ..." if len(cols) > 400 else ""))
others = [os.path.relpath(p, OUT) for p in glob.glob(os.path.join(OUT, "**", "*"), recursive=True)
          if os.path.isfile(p) and not p.lower().endswith(".csv")]
say(f"\nother files ({len(others)}): {others[:60]}")
open(os.path.join(HERE, "data", "ADNI_MANIFEST.txt"), "w", encoding="utf-8").write("\n".join(log))
say(f"\nmanifest written: data/ADNI_MANIFEST.txt")
