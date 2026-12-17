"""Download the UCSF MCI/AD dataset (Dryad doi:10.7272/Q6MW2F2N, Cardenas et al. 2013) to data/raw/ucsf.
Held out for the independent validation of the locked SAAC method: downloaded and processed, never used
for tuning. Only the T1 MPRAGE images (*_mpr_acq*.hdr/.img), the metadata document and any small text/doc
files are downloaded (not the DTI maps). Uses the public Dryad API v2; resumable by size check.
python scripts/17_download_ucsf.py"""
import json, os, re, sys, time, urllib.request, urllib.parse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
OUT = os.path.join("data", "raw", "ucsf"); os.makedirs(OUT, exist_ok=True)
BASE = "https://datadryad.org"
DOI = "doi:10.7272/Q6MW2F2N"
HDR = {"User-Agent": "BrainTab-XC research download (NJUST)", "Accept": "application/json"}
def get(url):
    req = urllib.request.Request(url if url.startswith("http") else BASE + url, headers=HDR)
    return json.load(urllib.request.urlopen(req, timeout=120))
ds = get("/api/v2/datasets/" + urllib.parse.quote(DOI, safe=""))
json.dump(ds, open(os.path.join(OUT, "dryad_dataset.json"), "w"), indent=1)
print("title:", ds.get("title")); print("license:", ds.get("license"))
vers = get(ds["_links"]["stash:versions"]["href"])
vlist = vers["_embedded"]["stash:versions"]; v = vlist[-1]
print("version:", v.get("versionNumber"), v.get("publicationDate"))
files, url = [], v["_links"]["stash:files"]["href"]
while url:
    page = get(url); files += page["_embedded"]["stash:files"]
    url = page.get("_links", {}).get("next", {}).get("href")
json.dump(files, open(os.path.join(OUT, "dryad_files.json"), "w"), indent=1)
print(len(files), "files in dataset,", round(sum(f.get("size", 0) for f in files) / 1e9, 2), "GB")
keep = [f for f in files if re.search(r"_mpr_acq\d*\.(hdr|img)$", f["path"]) or re.search(r"\.(doc|docx|txt|csv|xls|xlsx|pdf)$", f["path"], re.I)]
print("downloading", len(keep), "files,", round(sum(f.get("size", 0) for f in keep) / 1e6, 1), "MB", flush=True)
bad = 0
for f in keep:
    dst = os.path.join(OUT, *f["path"].split("/")); os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) == f.get("size"):
        print("have", f["path"]); continue
    href = f["_links"]["stash:download"]["href"]
    fid = re.search(r"/files/(\d+)/", href).group(1)
    urls = [BASE + "/downloads/file_stream/" + fid, BASE + href]   # public web stream first (API needs a token)
    err = None
    for u in urls * 3:
        time.sleep(3)
        try:
            req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0 (BrainTab-XC research download)"})
            with urllib.request.urlopen(req, timeout=300) as r, open(dst, "wb") as o:
                while True:
                    b = r.read(1 << 20)
                    if not b: break
                    o.write(b)
            err = None; break
        except Exception as e:
            err = e
            if "429" in repr(e): time.sleep(60)
    if err is not None:
        print("FAILED", f["path"], repr(err), flush=True); bad += 1; continue
    ok = os.path.getsize(dst) == f.get("size")
    print(("ok   " if ok else "SIZE MISMATCH ") + f["path"], flush=True); bad += (not ok)
print("UCSF DOWNLOAD DONE ->", OUT, "| problems:", bad)
