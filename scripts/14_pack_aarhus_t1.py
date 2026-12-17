"""Pack only the Aarhus T1 images (no DKI) for upload to the lab server: data/aarhus_t1.tar"""
import os, tarfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
X = os.path.join("data", "raw", "aarhus", "extracted", "dki-dataset")
n = 0
with tarfile.open(os.path.join("data", "aarhus_t1.tar"), "w") as t:
    for sid in sorted(os.listdir(X)):
        f = os.path.join(X, sid, "t1", "t1_brain.nii.gz")
        if os.path.isfile(f):
            t.add(f, arcname=f"t1/{sid}/t1/t1_brain.nii.gz"); n += 1
print("packed", n, "T1 images -> data/aarhus_t1.tar")
