"""Download the Aarhus MCI dataset (Figshare article 30850301, CC BY 4.0) to data/raw/aarhus.
Held out for the independent validation of SAAC: it is downloaded and processed, never used
for tuning. Lists the files through the public Figshare API and downloads each one (resumable
by size check). python scripts/12_download_aarhus.py"""
import json, os, sys, urllib.request
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
OUT = os.path.join("data", "raw", "aarhus"); os.makedirs(OUT, exist_ok=True)
API = "https://api.figshare.com/v2/articles/30850301"
meta = json.load(urllib.request.urlopen(API, timeout=60))
json.dump(meta, open(os.path.join(OUT, "figshare_metadata.json"), "w"), indent=1)
print("title:", meta.get("title")); print("license:", (meta.get("license") or {}).get("name"))
files = meta.get("files", [])
print(len(files), "files,", round(sum(f["size"] for f in files) / 1e6, 1), "MB")
for f in files:
    dst = os.path.join(OUT, f["name"])
    if os.path.exists(dst) and os.path.getsize(dst) == f["size"]:
        print("have", f["name"]); continue
    print("downloading", f["name"], round(f["size"] / 1e6, 1), "MB", flush=True)
    urllib.request.urlretrieve(f["download_url"], dst)
    print("  ok" if os.path.getsize(dst) == f["size"] else "  SIZE MISMATCH", flush=True)
print("AARHUS DOWNLOAD DONE ->", OUT)
