"""Extract and describe the Aarhus MCI download (aggregate structure only; no images opened).
python scripts/13_inspect_aarhus.py  -> data/raw/aarhus/extracted/, data/AARHUS_INSPECT.txt"""
import os, sys, zipfile, collections, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
R = os.path.join("data", "raw", "aarhus"); X = os.path.join(R, "extracted")
z = os.path.join(R, "dki-dataset.zip")
if not os.path.isdir(X):
    zipfile.ZipFile(z).extractall(X)
L = []
meta = json.load(open(os.path.join(R, "figshare_metadata.json")))
L += ["title: " + str(meta.get("title")), "license: " + json.dumps(meta.get("license")), "doi: " + str(meta.get("doi")),
      "description: " + str(meta.get("description"))[:3000], ""]
ext = collections.Counter(); dirs = collections.Counter(); tabular = []
for root, ds, fs in os.walk(X):
    depth = root[len(X):].count(os.sep)
    if depth <= 3:
        dirs[root[len(X):] or "/"] = len(fs)
    for f in fs:
        e = ".nii.gz" if f.endswith(".nii.gz") else os.path.splitext(f)[1].lower()
        ext[e] += 1
        if e in (".csv", ".tsv", ".txt", ".xlsx", ".xls", ".json", ".md"):
            tabular.append(os.path.join(root, f))
L += ["file types: " + json.dumps(ext.most_common()), "", "folders (depth<=3, n files):"]
L += [f"  {k}: {v}" for k, v in list(dirs.items())[:80]]
L += ["", "first 40 image paths:"]
n = 0
for root, ds, fs in os.walk(X):
    for f in sorted(fs):
        if f.endswith((".nii", ".nii.gz", ".mgz", ".img", ".hdr")) and n < 40:
            L.append("  " + os.path.join(root[len(X):], f)); n += 1
L += ["", "text/table files:"]
for t in tabular[:20]:
    L.append(f"--- {t[len(X):]} ---")
    try:
        if t.endswith((".xlsx", ".xls")):
            import pandas as pd
            d = pd.read_excel(t); L.append(f"columns: {list(d.columns)}; rows {len(d)}")
            for c in d.columns:
                if d[c].nunique() <= 10:
                    L.append(f"  {c}: {d[c].value_counts().to_dict()}")
        else:
            txt = open(t, errors="replace").read(); L.append(txt[:1500])
    except Exception as e:
        L.append(f"(could not read: {e})")
open(os.path.join("data", "AARHUS_INSPECT.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
