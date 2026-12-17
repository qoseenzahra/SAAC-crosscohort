"""Pack the 42 UCSF T1 MPRAGE images (Analyze .hdr/.img) for upload to the lab server: data/ucsf_t1.tar"""
import os, re, tarfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
X = os.path.join("data", "raw", "ucsf"); n = 0
with tarfile.open(os.path.join("data", "ucsf_t1.tar"), "w") as t:
    for sid in sorted(os.listdir(X)):
        d = os.path.join(X, sid)
        if not os.path.isdir(d):
            continue
        imgs = sorted(f for f in os.listdir(d) if re.search(r"_mpr_acq\d*\.img$", f))
        if not imgs:
            continue
        base = imgs[0][:-4]
        for ext in (".hdr", ".img"):
            t.add(os.path.join(d, base + ext), arcname=f"t1/{sid}/t1{ext}")
        n += 1
print("packed", n, "UCSF T1 images -> data/ucsf_t1.tar")
