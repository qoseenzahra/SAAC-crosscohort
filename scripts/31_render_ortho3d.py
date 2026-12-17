"""3-D orthogonal-plane rendering of one original T1 volume (UCSF FCD001, CC0) and of its FreeSurfer
segmentation, for the methodology figure. Output PNGs in results/figure_brains."""
import os, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.argv = ["x", "none"]; src = open(os.path.join(os.path.dirname(__file__), "30_render_brains.py")).read().split("mode = sys.argv[1]")[0]
exec(src)
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); OUT = os.path.join(R, "results", "figure_brains")
a, _ = read_analyze(os.path.join(R, "data", "raw", "ucsf", "FCD001-1", "FCD001-1a_mpr_acq3.hdr"))
a = norm(a).astype(np.float32) / 255.0
a = a[::2, ::2, ::2]
nx, ny, nz = a.shape; cx, cy, cz = nx // 2, int(ny * 0.5), int(nz * 0.55)
fig = plt.figure(figsize=(4, 4), dpi=200); ax = fig.add_subplot(projection="3d")
def plane(img, X, Y, Z):
    ax.plot_surface(X, Y, Z, rstride=1, cstride=1, facecolors=plt.cm.gray(img), shade=False, antialiased=False, linewidth=0)
Y, Z = np.mgrid[0:ny, 0:nz]; plane(a[cx, :, :], np.full_like(Y, cx), Y, Z)
X, Z = np.mgrid[0:nx, 0:nz]; plane(a[:, cy, :], X, np.full_like(X, cy), Z)
X, Y = np.mgrid[0:nx, 0:ny]; plane(a[:, :, cz], X, Y, np.full_like(X, cz))
ax.set_box_aspect((nx, ny, nz)); ax.view_init(elev=22, azim=-58); ax.axis("off")
plt.subplots_adjust(0, 0, 1, 1); fig.savefig(os.path.join(OUT, "ortho3d_ucsf_FCD001.png"), transparent=True); print("ok", a.shape)
