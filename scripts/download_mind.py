"""Download the Michigan MiND (OpenNeuro ds007857, CC0) T1 scans selected for BrainTab-XC.

Selection (label-blind, fixed before any result): post-upgrade scanner (UHP) only, so the
mid-study scanner upgrade is not confounded with diagnosis (all MCI were scanned after it);
group CN or MCI at that wave; ONE scan per person (mindb/mindc are follow-up waves of
mindo participants: same sex, +3-9 years), the earliest post-upgrade wave; ses-placebo T1,
else ses-mrs T1. Result: 187 persons (136 CN, 51 MCI) listed in data/mind_selection.csv.

Source: https://s3.amazonaws.com/openneuro.org/ds007857/<BIDS path>  (public, no login)
Output: data/raw/mind/<BIDS path>  (+ participants.tsv / .json, dataset_description.json)
Resumable: finished files are skipped; double-click DOWNLOAD_MIND again after any stop.
"""
import csv, os, sys, time, urllib.request
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(HERE)
OUT = os.path.join("data", "raw", "mind"); os.makedirs(OUT, exist_ok=True)
BASE = "https://s3.amazonaws.com/openneuro.org/ds007857/"
UA = {"User-Agent": "BrainTab-XC/1.0"}
rows = list(csv.DictReader(open(os.path.join("data", "mind_selection.csv"))))
paths = ["participants.tsv", "participants.json", "dataset_description.json"]
for r in rows:
    paths += [r["t1"], r["t1"].replace(".nii.gz", ".json")]


def get(rel):
    dst = os.path.join(OUT, *rel.split("/"))
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return "skip"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for k in range(1, 31):
        for base in (BASE, BASE.replace("https://", "http://")):
            try:
                with urllib.request.urlopen(urllib.request.Request(base + rel, headers=UA), timeout=90) as r, open(dst + ".part", "wb") as f:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
                os.replace(dst + ".part", dst)
                return "ok"
            except Exception as e:                                       # noqa: BLE001
                err = f"{type(e).__name__}: {str(e)[:80]}"
        print(f"  retry {k} for {rel}: {err}", flush=True); time.sleep(20)
    return "FAILED"


t0, n_ok, n_fail, mb = time.time(), 0, 0, 0.0
for i, rel in enumerate(paths, 1):
    s = get(rel)
    if s == "FAILED":
        n_fail += 1
    else:
        n_ok += 1
        p = os.path.join(OUT, *rel.split("/")); mb += os.path.getsize(p) / 1e6 if os.path.exists(p) else 0
    if i % 20 == 0 or i == len(paths):
        print(f"{time.strftime('%H:%M')} {i}/{len(paths)} files, {mb:.0f} MB, failed {n_fail}", flush=True)
nii = sum(os.path.exists(os.path.join(OUT, *r["t1"].split("/"))) for r in rows)
print(f"\nT1 scans on disk: {nii}/{len(rows)}")
print("ALL DONE" if nii == len(rows) else "Not finished - double-click DOWNLOAD_MIND again to continue.")
