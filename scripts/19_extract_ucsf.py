"""Extract the UCSF Dryad dataset (doi:10.7272/Q6MW2F2N, CC0) downloaded by the user as a zip:
only the T1 MPRAGE images (*_mpr_acq*.hdr/.img) and the documentation files go to data/raw/ucsf
(DTI maps are not needed). Replaces any placeholder files left by the blocked API download.
python scripts/19_extract_ucsf.py "C:\\Users\\...\\doi_10_7272_Q6MW2F2N__v20130822.zip" """
import io, os, re, sys, zipfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
src = sys.argv[1]; OUT = os.path.join("data", "raw", "ucsf"); os.makedirs(OUT, exist_ok=True)
keep = re.compile(r"(_mpr_acq\d*\.(hdr|img)$)|(\.(doc|docx|txt|csv|xls|xlsx|pdf|rtf)$)", re.I)
def walk(z, prefix=""):
    n = 0
    for info in z.infolist():
        name = info.filename
        if name.lower().endswith(".zip"):
            with z.open(info) as f:
                n += walk(zipfile.ZipFile(io.BytesIO(f.read())), prefix); continue
        if info.is_dir() or not keep.search(name):
            continue
        dst = os.path.join(OUT, *[p for p in name.split("/") if p])
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with z.open(info) as f, open(dst, "wb") as o:
            o.write(f.read())
        ok = os.path.getsize(dst) == info.file_size
        print(("ok   " if ok else "SIZE MISMATCH ") + name, info.file_size, flush=True); n += 1
    return n
print("zip:", src, os.path.getsize(src))
n = walk(zipfile.ZipFile(src)); print("extracted", n, "files ->", OUT)
imgs = sorted(set(re.sub(r"\.(hdr|img)$", "", p) for r, _, fs in os.walk(OUT) for p in [os.path.join(r, f)] if p.endswith(".img") and "_mpr_acq" in p))
print("T1 images:", len(imgs)); print("UCSF EXTRACT DONE")
