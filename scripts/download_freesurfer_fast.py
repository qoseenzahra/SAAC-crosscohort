"""Faster, resumable FreeSurfer 7.4.1 download: the part already downloaded by
download_freesurfer.py is kept, and the REST is fetched with 8 parallel HTTP Range
connections in 64 MB chunks, then joined. Run only after closing the old download window.
Output: data/downloads/freesurfer/freesurfer-linux-ubuntu22_amd64-7.4.1.tar.gz"""
import json, os, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(HERE)
F = "freesurfer-linux-ubuntu22_amd64-7.4.1.tar.gz"
URL = "https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer/7.4.1/" + F
D = os.path.join("data", "downloads", "freesurfer"); C = os.path.join(D, "chunks"); os.makedirs(C, exist_ok=True)
dst, part, state = os.path.join(D, F), os.path.join(D, F + ".part"), os.path.join(C, "state.json")
UA = {"User-Agent": "BrainTab-XC/1.0"}; CH = 64 << 20; WORKERS = int(os.environ.get("FS_WORKERS", "8"))
if os.path.exists(dst):
    print("already downloaded:", dst); raise SystemExit
for k in range(1, 61):
    try:
        with urllib.request.urlopen(urllib.request.Request(URL, headers=UA, method="HEAD"), timeout=60) as r:
            total = int(r.headers["Content-Length"]); break
    except Exception as e:                                                # noqa: BLE001
        print(f"  cannot reach server (try {k}: {type(e).__name__}); retrying in 30 s", flush=True); time.sleep(30)
if os.path.exists(state):
    S0 = json.load(open(state))["S0"]
else:
    S0 = (os.path.getsize(part) // CH) * CH if os.path.exists(part) else 0   # keep whole chunks only
    json.dump({"S0": S0, "total": total}, open(state, "w"))
starts = list(range(S0, total, CH)); lock = threading.Lock(); got = [0]; t0 = time.time()
print(f"total {total/1e9:.2f} GB; kept from earlier download {S0/1e9:.2f} GB; {len(starts)} chunks with {WORKERS} connections", flush=True)


def fetch(s):
    e = min(s + CH, total) - 1; need = e - s + 1; fn = os.path.join(C, f"{s:012d}.bin")
    while True:
        have = os.path.getsize(fn) if os.path.exists(fn) else 0
        if have >= need:
            return
        try:
            req = urllib.request.Request(URL, headers=dict(UA, Range=f"bytes={s + have}-{e}"))
            with urllib.request.urlopen(req, timeout=60) as r, open(fn, "ab") as f:
                if r.status != 206:
                    raise IOError(f"no range support ({r.status})")
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
                    with lock:
                        got[0] += len(b)
        except Exception as ex:                                           # noqa: BLE001
            time.sleep(10)


def progress():
    while not done.is_set():
        time.sleep(60)
        have = S0 + sum(os.path.getsize(os.path.join(C, x)) for x in os.listdir(C) if x.endswith(".bin"))
        sp = got[0] / 1e6 / (time.time() - t0 + 1e-9)
        print(f"  {time.strftime('%H:%M')} {have/1e9:.2f}/{total/1e9:.2f} GB ({sp:.1f} MB/s), ~{(total-have)/1e6/max(sp,1e-3)/60:.0f} min left", flush=True)


done = threading.Event(); threading.Thread(target=progress, daemon=True).start()
with ThreadPoolExecutor(WORKERS) as ex:
    list(ex.map(fetch, starts))
done.set()
print("all chunks downloaded, joining ...", flush=True)
with open(part, "r+b" if os.path.exists(part) else "wb") as f:
    f.truncate(S0); f.seek(S0)
    for s in starts:
        with open(os.path.join(C, f"{s:012d}.bin"), "rb") as g:
            while True:
                b = g.read(16 << 20)
                if not b:
                    break
                f.write(b)
assert os.path.getsize(part) == total, "size mismatch"
os.replace(part, dst)
for x in os.listdir(C):
    os.remove(os.path.join(C, x))
os.rmdir(C)
print("FREESURFER DOWNLOAD DONE ->", dst)
