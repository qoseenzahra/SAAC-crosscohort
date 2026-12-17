"""Download the official FreeSurfer 7.4.1 (Ubuntu 22.04) archive on the Windows side, where the
VPN works, with resume support. SETUP_FREESURFER then installs from this local file.
Output: data/downloads/freesurfer/freesurfer-linux-ubuntu22_amd64-7.4.1.tar.gz  (8.8 GB)"""
import os, time, urllib.request
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(HERE)
F = "freesurfer-linux-ubuntu22_amd64-7.4.1.tar.gz"
URL = "https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer/7.4.1/" + F
D = os.path.join("data", "downloads", "freesurfer"); os.makedirs(D, exist_ok=True)
dst, part = os.path.join(D, F), os.path.join(D, F + ".part")
UA = {"User-Agent": "BrainTab-XC/1.0"}
if os.path.exists(dst):
    print("already downloaded:", dst); raise SystemExit
total = 0
for k in range(1, 121):
    try:
        with urllib.request.urlopen(urllib.request.Request(URL, headers=UA, method="HEAD"), timeout=60) as r:
            total = int(r.headers.get("Content-Length", 0)); break
    except Exception as e:                                                # noqa: BLE001
        print(f"  cannot reach server (try {k}: {type(e).__name__}); retrying in 30 s", flush=True); time.sleep(30)
print(f"FreeSurfer 7.4.1: {total/1e9:.2f} GB", flush=True)
t0, start, last = time.time(), (os.path.getsize(part) if os.path.exists(part) else 0), 0
while True:
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if total and have >= total:
        break
    try:
        req = urllib.request.Request(URL, headers=dict(UA, Range=f"bytes={have}-"))
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab") as f:
            if have and r.status != 206:
                f.truncate(0); have = 0
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b); have += len(b)
                if have - last > 100e6:
                    last = have; sp = (have - start) / 1e6 / (time.time() - t0 + 1e-9)
                    print(f"  {time.strftime('%H:%M')} {have/1e9:.2f}/{total/1e9:.2f} GB ({sp:.1f} MB/s), ~{(total-have)/1e6/max(sp,1e-3)/60:.0f} min left", flush=True)
    except Exception as e:                                                # noqa: BLE001
        print(f"  connection dropped ({type(e).__name__}); resuming in 20 s", flush=True); time.sleep(20)
os.replace(part, dst); print("FREESURFER DOWNLOAD DONE ->", dst)
