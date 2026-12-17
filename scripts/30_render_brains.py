"""Render original T1 images and FreeSurfer segmentations of example participants for the paper figure.
Reads NIfTI / Analyze / MGZ with numpy only. Output: results/figure_brains/*.npz (2-D slices, uint8)."""
import gzip, struct, sys, os, glob, numpy as np
R = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(R, "results", "figure_brains"); os.makedirs(OUT, exist_ok=True)
DT = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64, 512: np.uint16}
def read_nifti_like(hdr_bytes, img_bytes=None):
    end = "<" if struct.unpack("<i", hdr_bytes[:4])[0] == 348 else ">"
    dim = struct.unpack(end + "8h", hdr_bytes[40:56]); dt = struct.unpack(end + "h", hdr_bytes[70:72])[0]
    pix = struct.unpack(end + "8f", hdr_bytes[76:108]); off = int(struct.unpack(end + "f", hdr_bytes[108:112])[0])
    slope, inter = struct.unpack(end + "2f", hdr_bytes[112:120])
    n = dim[1] * dim[2] * dim[3]
    buf = img_bytes if img_bytes is not None else hdr_bytes[off:]
    a = np.frombuffer(buf, dtype=np.dtype(DT[dt]).newbyteorder(end), count=n).astype(np.float32)
    if slope not in (0.0,) and not np.isnan(slope): a = a * slope + (0.0 if np.isnan(inter) else inter)
    print("  dtype", dt, "slope", slope, "inter", inter)
    return a.reshape(dim[3], dim[2], dim[1]).transpose(2, 1, 0), pix[1:4]
def read_nii(p):
    b = gzip.open(p).read() if p.endswith(".gz") else open(p, "rb").read(); return read_nifti_like(b)
def read_analyze(p):
    return read_nifti_like(open(p, "rb").read(), open(p[:-4] + ".img", "rb").read())
def read_mgz(p):
    b = gzip.open(p).read(); w, h, d, nf, t = struct.unpack(">5i", b[4:24])
    dt = {0: ">u1", 1: ">i4", 3: ">f4", 4: ">i2"}[t]
    a = np.frombuffer(b[284:], dtype=dt, count=w * h * d).reshape(d, h, w).transpose(2, 1, 0)
    return a.astype(np.float32), (1, 1, 1)
def norm(a):
    v = a[a > np.percentile(a, 50)]; lo, hi = (0.0, np.percentile(v, 99.0)) if v.size else (0, 1)
    return (np.clip((a - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)
def three(a, c=None):
    c = c or [s // 2 for s in a.shape]
    return a[c[0], :, :], a[:, c[1], :], a[:, :, c[2]]
mode = sys.argv[1]
if mode == "raw":
    D = os.path.join(R, "data", "raw")
    items = {"mind_o311": glob.glob(os.path.join(D, "mind", "sub-mindo311", "*", "anat", "*T1w.nii*"))[0],
             "aarhus_0004": os.path.join(D, "aarhus", "extracted", "dki-dataset", "0004", "t1", "t1_brain.nii.gz"),
             "aarhus_0005": os.path.join(D, "aarhus", "extracted", "dki-dataset", "0005", "t1", "t1_brain.nii.gz"),
             "ucsf_FCD001": os.path.join(D, "ucsf", "FCD001-1", "FCD001-1a_mpr_acq3.hdr"),
             "ucsf_FAD084": glob.glob(os.path.join(D, "ucsf", "FAD084-1", "*mpr*.hdr"))[0]}
    for k, p in items.items():
        a, pix = read_analyze(p) if p.endswith(".hdr") else read_nii(p)
        n_ = norm(a); out = {}
        for ax_ in range(3):
            for fr in (0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65):
                i_ = int(a.shape[ax_] * fr); out["a%d_%02d" % (ax_, int(fr * 100))] = np.take(n_, i_, axis=ax_)
        np.savez_compressed(os.path.join(OUT, "raw_" + k + ".npz"), pix=np.array(pix), shape=np.array(a.shape), **out)
        print(k, a.min(), a.max())
        print(k, a.shape, pix, os.path.basename(p))
else:
    import tarfile
    tf = tarfile.open(os.path.join(R, "data", "seg_fig.tgz"))
    names = [m.name for m in tf.getmembers() if m.name.endswith("T1.mgz")]
    tmp = os.path.join(OUT, "_tmp"); os.makedirs(tmp, exist_ok=True)
    for n in names:
        d = os.path.dirname(os.path.dirname(n)); key = os.path.basename(d)
        tf.extract(n, tmp); tf.extract(d + "/mri/aparc+aseg.mgz", tmp)
        t1, _ = read_mgz(os.path.join(tmp, n)); seg, _ = read_mgz(os.path.join(tmp, d, "mri", "aparc+aseg.mgz"))
        seg = seg.astype(np.int32)
        hip = np.argwhere(np.isin(seg, [17, 53])); c = [int(v) for v in hip.mean(0)] if len(hip) else None
        st = three(norm(t1), c); ss = three(seg, c)
        np.savez_compressed(os.path.join(OUT, "fs_" + key + ".npz"), x=st[0], y=st[1], z=st[2], sx=ss[0].astype(np.int16), sy=ss[1].astype(np.int16), sz=ss[2].astype(np.int16))
        print(key, t1.shape, c)
