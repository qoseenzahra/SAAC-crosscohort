"""Download the official OASIS-2 raw MRI archives (2 files, ~18 GB) with resume support
(HTTP Range), keep the BASELINE visit (MR1) of every subject, then delete the archive.
The follow-up visits (MR2-MR5) are not needed for the cross-sectional protocol.

Source: https://download.nrg.wustl.edu/data/OAS2_RAW_PART{1,2}.tar.gz
        (linked from https://sites.wustl.edu/oasisbrains/home/oasis-2)
Output: data/raw/oasis2_raw/OAS2_xxxx_MR1/RAW/mpr-*.nifti.hdr/.img
Resumable: a dropped connection continues from the last byte; a finished part
(marker data/raw/oasis2_raw/_done_partN) is skipped. Double-click the .bat again after any stop.
NOTE: OASIS-2 has no FreeSurfer outputs. FreeSurfer must be run on these scans before use.
"""
import os, shutil, sys, tarfile, time, traceback, urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "data", "raw", "oasis2_raw"); os.makedirs(OUT, exist_ok=True)
TMP = os.path.join(HERE, "data", "downloads", "oasis2_dl2"); os.makedirs(TMP, exist_ok=True)
URL = "https://download.nrg.wustl.edu/data/OAS2_RAW_PART{}.tar.gz"
UA = {"User-Agent": "BrainTab-XC/1.0"}


def size_of(url):
    """Return (size, working_url); tries https then plain http, HEAD then a 1-byte GET."""
    import urllib.error
    for k in range(1, 121):
        errs = []
        for u in (url, url.replace("https://", "http://")):
            for method in ("HEAD", "GET"):
                try:
                    h = dict(UA, Range="bytes=0-0") if method == "GET" else UA
                    req = urllib.request.Request(u, headers=h, method=method)
                    with urllib.request.urlopen(req, timeout=60) as r:
                        cr = r.headers.get("Content-Range", "")
                        size = int(cr.split("/")[-1]) if "/" in cr else int(r.headers.get("Content-Length", 0))
                        print(f"  server reached via {r.geturl().split(':')[0]} ({method}), size {size}", flush=True)
                        return size, r.geturl()
                except urllib.error.HTTPError as e:
                    errs.append(f"{u.split(':')[0]} {method}: HTTP {e.code} -> {e.headers.get('Location', '')}")
                except Exception as e:                                    # noqa: BLE001
                    errs.append(f"{u.split(':')[0]} {method}: {type(e).__name__} {str(e)[:80]}")
        print(f"  could not reach server (try {k}): " + " | ".join(errs) + "; retrying in 30 s", flush=True)
        time.sleep(30)
    raise RuntimeError("server unreachable for about an hour")


def _unused(url):
    for k in range(1, 121):                                               # retry ~1 h on a bad link
        try:
            req = urllib.request.Request(url, headers=UA, method="HEAD")
            with urllib.request.urlopen(req, timeout=60) as r:
                return int(r.headers.get("Content-Length", 0))
        except Exception as e:                                            # noqa: BLE001
            print(f"  could not reach server (try {k}: {type(e).__name__}); retrying in 30 s", flush=True)
            time.sleep(30)
    raise RuntimeError("server unreachable for about an hour")


def download(url, part, total):
    t0, last, start = time.time(), 0, (os.path.getsize(part) if os.path.exists(part) else 0)
    while True:
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if total and have >= total:
            return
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
            return


def extract_baseline(path):
    n, subs = 0, set()
    with tarfile.open(path, "r:gz") as tf:
        for m in tf:
            name = m.name.replace("\\", "/")
            if not m.isfile() or ".." in name:
                continue
            parts = name.split("/")
            sess = next((p for p in parts if p.startswith("OAS2_") and p.endswith("_MR1")), None)
            if sess is None:
                continue
            dst = os.path.join(OUT, *parts[parts.index(sess):])
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with tf.extractfile(m) as src, open(dst, "wb") as f:
                shutil.copyfileobj(src, f)
            n += 1; subs.add(sess)
    return n, len(subs)


free = shutil.disk_usage(HERE).free / 1e9
print(f"free disk space: {free:.0f} GB (need about 12 GB at a time)", flush=True)
if free < 15:
    sys.exit("Not enough free space on this drive - free at least 15 GB and run again.")
# reuse the PART2 file from the earlier single-writer attempt (PART1 there was written by two
# processes at once and is discarded)
_old2 = os.path.join(HERE, "data", "downloads", "oasis2_tmp", "OAS2_RAW_PART2.tar.gz.part")
_new2 = os.path.join(TMP, "OAS2_RAW_PART2.tar.gz.part")
if os.path.exists(_old2) and not os.path.exists(_new2):
    os.replace(_old2, _new2); print(f"reusing earlier PART2 download ({os.path.getsize(_new2)/1e9:.2f} GB)", flush=True)
for rnd in range(1, 21):                                                   # whole-pass retries
  if all(os.path.exists(os.path.join(OUT, f"_done_part{j}")) for j in (1, 2)):
    break
  if rnd > 1:
    print(f"\nretry round {rnd} in 60 s ...", flush=True); time.sleep(60)
  for i in (1, 2):
      mark = os.path.join(OUT, f"_done_part{i}")
      if os.path.exists(mark):
          print(f"part {i}: already done"); continue
      url, part = URL.format(i), os.path.join(TMP, f"OAS2_RAW_PART{i}.tar.gz.part")
      try:
          total, url = size_of(url)
          print(f"part {i}: {total/1e9:.2f} GB", flush=True)
          download(url, part, total)
          print(f"part {i}: downloaded, extracting baseline (MR1) scans ...", flush=True)
          n, s = extract_baseline(part)
          open(mark, "w").write(f"{n} files, {s} baseline sessions\n"); os.remove(part)
          print(f"part {i}: done, {s} baseline sessions ({n} files) kept, archive deleted", flush=True)
      except Exception:                                                     # noqa: BLE001
          tb = traceback.format_exc(); print(f"part {i}: ERROR\n{tb}", flush=True)
          if os.path.exists(part) and ("ReadError" in tb or "Compressed file ended" in tb):
              os.remove(part); print("  corrupt archive removed; it will be downloaded again next run")
subs = [d for d in os.listdir(OUT) if d.startswith("OAS2_")]
done = sum(os.path.exists(os.path.join(OUT, f"_done_part{i}")) for i in (1, 2))
print(f"\nbaseline sessions kept: {len(subs)} | parts done: {done}/2")
print("ALL DONE" if done == 2 else "Not finished - double-click DOWNLOAD_OASIS2 again to continue.")
