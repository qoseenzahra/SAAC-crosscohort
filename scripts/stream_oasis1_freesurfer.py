"""Download the 11 official OASIS-1 FreeSurfer archives ONE AT A TIME with resume support
(HTTP Range), keep ONLY the FreeSurfer statistics files (+ build stamp), then delete the
archive. At most one ~9.5 GB archive is on disk at any time.

Source: https://download.nrg.wustl.edu/data/oasis_cs_freesurfer_disc{1..11}.tar.gz
        (linked from https://sites.wustl.edu/oasisbrains/home/oasis-1/)
Output: data/raw/oasis1_fs/<subject>/stats/*.stats  and  <subject>/scripts/build-stamp.txt
Resumable at every level: a dropped connection continues from the last byte; a finished disc
(marker data/raw/oasis1_fs/_done_discN) is skipped. Double-click the .bat again after any stop.
"""
import os, sys, tarfile, time, traceback, urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "data", "raw", "oasis1_fs"); os.makedirs(OUT, exist_ok=True)
TMP = os.path.join(HERE, "data", "downloads", "oasis1_fs_tmp"); os.makedirs(TMP, exist_ok=True)
URL = "https://download.nrg.wustl.edu/data/oasis_cs_freesurfer_disc{}.tar.gz"
KEEP = ("/stats/", "/scripts/build-stamp.txt")
UA = {"User-Agent": "BrainTab-XC/1.0"}


def size_of(url):
    req = urllib.request.Request(url, headers=UA, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers.get("Content-Length", 0))


def download(url, part, total):
    t0, last, start = time.time(), 0, (os.path.getsize(part) if os.path.exists(part) else 0)
    while True:
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if total and have >= total:
            return True
        try:
            req = urllib.request.Request(url, headers=dict(UA, Range=f"bytes={have}-"))
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab") as f:
                if have and r.status != 206:
                    print("  server ignored resume; restarting this file", flush=True)
                    f.truncate(0); have = 0
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b); have += len(b)
                    if have - last > 50e6:
                        last = have; sp = ((have - start) / 1e6) / (time.time() - t0 + 1e-9)
                        eta = (total - have) / 1e6 / max(sp, 1e-3) / 60 if total else float("nan")
                        print(f"  {time.strftime('%H:%M')} {have/1e9:.2f}/{total/1e9:.2f} GB ({sp:.1f} MB/s), ~{eta:.0f} min left for this file", flush=True)
        except Exception as e:                                            # noqa: BLE001
            print(f"  connection dropped ({type(e).__name__}: {e}); resuming in 20 s", flush=True)
            time.sleep(20)
        if total == 0:
            return True


def extract(path):
    n = 0
    with tarfile.open(path, "r:gz") as tf:
        for m in tf:
            name = m.name.replace("\\", "/")
            if not (m.isfile() and any(k in name for k in KEEP)) or ".." in name:
                continue
            parts = name.split("/")
            subj = next((p for p in parts if p.startswith("OAS1_")), None)
            if subj is None:
                continue
            dst = os.path.join(OUT, *parts[parts.index(subj):])
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with tf.extractfile(m) as src, open(dst, "wb") as f:
                f.write(src.read())
            n += 1
    return n


for i in range(1, 12):
    mark = os.path.join(OUT, f"_done_disc{i}")
    if os.path.exists(mark):
        print(f"disc {i}: already done"); continue
    url, part = URL.format(i), os.path.join(TMP, f"disc{i}.tar.gz.part")
    try:
        total = size_of(url)
        print(f"disc {i}: {total/1e9:.2f} GB", flush=True)
        download(url, part, total)
        print(f"disc {i}: downloaded, extracting stats ...", flush=True)
        n = extract(part)
        open(mark, "w").write(f"{n} files\n"); os.remove(part)
        print(f"disc {i}: done, {n} stats files kept, archive deleted", flush=True)
    except Exception:                                                     # noqa: BLE001
        print(f"disc {i}: ERROR\n{traceback.format_exc()}", flush=True)
        if os.path.exists(part) and "ReadError" in traceback.format_exc():
            os.remove(part); print("  corrupt archive removed; it will be downloaded again next run")
subs = [d for d in os.listdir(OUT) if d.startswith("OAS1_")]
done = sum(os.path.exists(os.path.join(OUT, f"_done_disc{i}")) for i in range(1, 12))
print(f"\nsubjects with stats: {len(subs)} | discs done: {done}/11")
print("ALL DONE" if done == 11 else "Not finished - double-click DOWNLOAD_OASIS1_FREESURFER again to continue.")
