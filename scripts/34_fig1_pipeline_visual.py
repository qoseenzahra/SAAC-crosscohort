"""Figure 1 (revision v6b): visual methodology pipeline, no results.
Brain images: open data only (MiND raw T1, CC0; Aarhus T1 and FreeSurfer output, CC BY-NC-SA 4.0) from
results/figure_brains (scripts/30_render_brains.py). The feature strip shows the real 150 common features of one
MiND participant (z-scored within MiND). Panels B2-B5 are schematic illustrations of the method (not data).
python scripts/34_fig1_pipeline_visual.py <figure_brains_dir> <out.pdf>"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Arc

B, OUT = sys.argv[1], sys.argv[2]
mind = np.load(B + "/raw_mind_o311.npz")
aar = np.load(B + "/raw_aarhus_0004.npz")
fs = np.load(B + "/fs_aarhus0004.npz")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.4, "mathtext.fontset": "dejavusans",
                     "axes.linewidth": 0.6})
W, H = 7.16, 3.95
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
BLUE, GREEN, GREY, RED = "#2B5C8A", "#2E7D5B", "#4A5568", "#B03A2E"


def sub(x, y, w, h):
    a = fig.add_axes([x / W, y / H, w / W, h / H]); return a


def img(x, y, w, h, im, overlay=None, frame=None):
    a = sub(x, y, w, h); a.imshow(im, cmap="gray", interpolation="bilinear")
    if overlay is not None:
        a.imshow(overlay, interpolation="nearest")
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(frame is not None); s.set_color(frame or "k"); s.set_linewidth(0.8)
    return a


def title(x, y, s, c="#1A202C"):
    ax.text(x, y, s, ha="center", va="bottom", fontsize=6.6, weight="bold", color=c)


def note(x, y, s, c="#2D3748", size=5.8):
    ax.text(x, y, s, ha="center", va="top", fontsize=size, color=c, linespacing=1.3)


def arrow(x0, y0, x1, y1, c=GREY):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=0.9, color=c))


def seg_rgba(seg, alpha=0.6, hippo=True):
    rng = np.random.default_rng(11); out = np.zeros(seg.shape + (4,))
    for lab in np.unique(seg):
        if lab in (0, 2, 41, 7, 46):
            continue
        if lab in (17, 53): c = (0.98, 0.80, 0.10)
        elif lab in (18, 54): c = (0.95, 0.40, 0.25)
        elif lab in (4, 5, 43, 44, 14, 15): c = (0.15, 0.45, 0.85)
        elif lab >= 1000: c = tuple(0.30 + 0.65 * rng.random(3))
        else: c = tuple(0.45 + 0.4 * rng.random(3))
        out[seg == lab] = (*c, alpha)
    return out


# ================= A: development =================
ax.add_patch(FancyBboxPatch((0.04, 2.08), W - 0.08, 1.83, boxstyle="round,pad=0,rounding_size=0.08",
                            fc="#F7FAFC", ec=BLUE, lw=0.9))
ax.text(0.12, 3.80, "A   Model development on a source cohort", fontsize=7.4, weight="bold", color=BLUE, va="center")

# A1 multi-cohort MRI (stack)
title(0.72, 3.52, "T1 MRI, 5 cohorts")
img(0.16, 2.62, 0.62, 0.80, mind["a0_40"], frame="#888")
img(0.44, 2.50, 0.62, 0.80, mind["a2_50"].T[::-1] if False else mind["a2_50"], frame="#888")
img(0.80, 2.40, 0.55, 0.72, aar["a0_50"], frame="#888")
note(0.72, 2.33, "ADNI, OASIS-1, MiND,\nAarhus, NACC")
arrow(1.40, 2.90, 1.52, 2.90)

# A2 skull strip / normalisation
title(2.00, 3.52, "Skull stripping")
img(1.56, 2.45, 0.88, 1.02, fs["x"])
note(2.00, 2.38, "FreeSurfer recon-all\n(conformed T1)")
arrow(2.48, 2.90, 2.58, 2.90)

# A3 segmentation & parcellation
title(3.12, 3.52, "Segmentation")
img(2.62, 2.45, 0.88, 1.02, fs["x"], seg_rgba(fs["sx"]))
img(3.24, 2.45, 0.58, 0.62, np.rot90(fs["z"], 3), seg_rgba(np.rot90(fs["sz"], 3)), frame="white")
note(3.12, 2.38, "cortical parcels and\nsubcortical structures")
arrow(3.86, 2.90, 3.96, 2.90)

# A4 feature vector (real features of the shown MiND participant)
title(4.52, 3.52, "Regional features")
fd = pd.read_csv(sys.argv[3]) if len(sys.argv) > 3 else None
feats = fd["feature"].tolist() if fd is not None else None
a4 = sub(4.02, 2.62, 1.00, 0.80)
d = pd.read_csv(sys.argv[4]) if len(sys.argv) > 4 else None
if d is not None and feats is not None:
    cols = [c for c in feats if c in d.columns]
    z = (d[cols] - d[cols].mean()) / d[cols].std()
    v = z[d["subject"] == "sub-mindo311"].iloc[0].fillna(0).values
    kinds = [("thick", "thickness"), ("area", "area"), ("vol", "volume")]
    order = np.argsort([0 if c.startswith("thick") else 1 if c.startswith("area") else 2 for c in cols], kind="stable")
    v = v[order]
    a4.imshow(v.reshape(10, -1), cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto")
a4.set_xticks([]); a4.set_yticks([])
note(4.52, 2.55, "150 thickness, area and\nvolume measures")
arrow(5.06, 2.90, 5.16, 2.90)

# A5 normative W-score (schematic)
title(5.62, 3.52, "W-scores")
a5 = sub(5.22, 2.62, 0.82, 0.80)
age = np.linspace(55, 90, 50); mu = 4.2 - 0.035 * (age - 55)
a5.fill_between(age, mu - 0.6, mu + 0.6, color="#CBD5E0"); a5.plot(age, mu, color=BLUE, lw=1)
a5.plot([78], [2.4], "o", ms=3.5, color=RED); a5.annotate("", (78, mu[33] - 0.02), (78, 2.45),
                                                       arrowprops=dict(arrowstyle="<->", lw=0.6, color=RED))
a5.text(79.5, 2.95, r"$w_{ij}$", fontsize=6.4, color=RED)
a5.set_xticks([]); a5.set_yticks([]); a5.set_xlabel("age", fontsize=5.5, labelpad=1)
a5.set_ylabel("measure", fontsize=5.5, labelpad=1)
note(5.62, 2.48, "source CN reference\n(age, sex, eTIV)")
arrow(6.08, 2.90, 6.16, 2.90)

# A6 frozen classifiers + lock
title(6.58, 3.52, "Frozen models")
for i, (m, c) in enumerate(zip(["LR", "RF", "XGBoost", "TabM", "TabICL"],
                                ["#E3ECF7", "#E6F4EA", "#FCEFE3", "#EFEAF7", "#F9E5E5"])):
    ax.add_patch(FancyBboxPatch((6.22, 3.33 - i * 0.150), 0.72, 0.12, boxstyle="round,pad=0,rounding_size=0.03",
                                fc=c, ec="#718096", lw=0.5))
    ax.text(6.58, 3.39 - i * 0.150, m, ha="center", va="center", fontsize=5.9)
ax.add_patch(Rectangle((6.49, 2.36), 0.18, 0.14, fc="#4A5568", ec="none"))
ax.add_patch(Arc((6.58, 2.50), 0.12, 0.14, theta1=0, theta2=180, lw=1.4, color="#4A5568"))
ax.text(6.58, 2.27, "SHA-256 locked", ha="center", va="top", fontsize=5.6)

# ================= B: SAAC =================
ax.add_patch(FancyBboxPatch((0.04, 0.04), W - 0.08, 1.86, boxstyle="round,pad=0,rounding_size=0.08",
                            fc="#F5FAF7", ec=GREEN, lw=0.9))
ax.text(0.85, 1.79, "B   Shift-aware adaptive calibration (SAAC) in a new target cohort", fontsize=7.4,
        weight="bold", color=GREEN, va="center")
# connector
ax.plot([6.95, 6.95], [2.30, 1.99], color=BLUE, lw=0.9)
ax.plot([6.95, 0.66, 0.66], [1.99, 1.99, 1.92], color=BLUE, lw=0.9)
arrow(0.66, 1.93, 0.66, 1.55, c=BLUE)
ax.text(3.8, 2.005, "frozen model and preprocessing applied unchanged", ha="center", va="bottom",
        fontsize=5.6, style="italic", color=BLUE, bbox=dict(fc="white", ec="none", pad=0.4))

# B1 target scan
title(0.66, 1.42, "Target cohort")
img(0.24, 0.42, 0.84, 0.98, np.rot90(fs["y"], 3), frame="#888")
note(0.66, 0.36, "new scanner, site\nand population")
arrow(1.12, 0.90, 1.24, 0.90)

# B2 score shift (schematic)
title(1.84, 1.42, r"Label-free shift $\kappa_U$")
b2 = sub(1.30, 0.48, 1.08, 0.86); xs = np.linspace(-6, 7, 300)
ns = lambda m, s: np.exp(-0.5 * ((xs - m) / s) ** 2)
b2.fill_between(xs, ns(-0.6, 1.6), color="#A0AEC0", alpha=0.6, lw=0)
b2.fill_between(xs, ns(1.7, 1.7), color="#68D391", alpha=0.55, lw=0)
b2.annotate("", (1.7, 1.08), (-0.6, 1.08), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=GREEN))
b2.text(0.55, 1.13, r"$\kappa_U$", ha="center", fontsize=6.4, color=GREEN)
b2.text(-3.9, 0.55, "source", fontsize=5.4, color="#4A5568"); b2.text(3.3, 0.55, "target", fontsize=5.4, color=GREEN)
b2.set_ylim(0, 1.35); b2.set_yticks([]); b2.set_xticks([]); b2.set_xlabel(r"frozen score $\lambda$", fontsize=5.5, labelpad=1)
for s in ("top", "right", "left"): b2.spines[s].set_visible(False)
note(1.84, 0.28, "unlabeled scans only")
arrow(2.42, 0.90, 2.54, 0.90)

# B3 few labeled cases -> a_hat +- SE (schematic)
title(3.10, 1.42, r"$k$ labeled cases: $\hat a\pm\widehat{\mathrm{SE}}$")
b3 = sub(2.58, 0.48, 1.04, 0.86)
r = np.random.default_rng(5)
xc = r.normal(-1.2, 0.9, 6); xi = r.normal(1.3, 0.9, 6)
b3.scatter(xc, np.zeros(6) + 0.25, s=9, color="#3182CE", zorder=3); b3.scatter(xi, np.zeros(6) + 0.25, s=9, color=RED, zorder=3)
b3.text(-2.9, 0.38, "CN", fontsize=5.4, color="#3182CE"); b3.text(2.1, 0.38, "CI", fontsize=5.4, color=RED)
b3.errorbar([0.9], [0.72], xerr=[[0.9]], fmt="o", ms=3.5, color=GREEN, capsize=2, lw=0.9)
b3.text(0.9, 0.86, r"$\hat a$ (MAP)", ha="center", fontsize=5.8, color=GREEN)
b3.set_xlim(-3.5, 3.5); b3.set_ylim(0, 1.05); b3.axis("off")
b3.plot([-3.4, 3.4], [0.12, 0.12], color="#A0AEC0", lw=0.6)
note(3.10, 0.28, "Stage 1: intercept and\nits Laplace uncertainty")
arrow(3.66, 0.90, 3.78, 0.90)

# B4 shrinkage weight (schematic)
title(4.36, 1.42, "Stage 2: shrink by $w$")
b4 = sub(3.84, 0.48, 1.04, 0.86)
b4.plot([0, 1], [0.35, 0.35], color="#4A5568", lw=1.2)
for xx, lab_ in ((0, "frozen\n$w=0$"), (1, "full update\n$w=1$")):
    b4.plot([xx], [0.35], "o", ms=3.5, color="#4A5568"); b4.text(xx, 0.08, lab_, ha="center", fontsize=5.3, va="center")
b4.plot([0.62], [0.35], "D", ms=4.5, color=GREEN); b4.text(0.62, 0.50, r"$w\hat a$", ha="center", fontsize=6.2, color=GREEN)
b4.text(0.5, 0.86, r"$w=\dfrac{\kappa_U^2}{\kappa_U^2+\widehat{\mathrm{SE}}^2}$", ha="center", va="center", fontsize=6.8)
b4.set_xlim(-0.2, 1.2); b4.set_ylim(-0.1, 1.05); b4.axis("off")
note(4.36, 0.28, "more evidence of shift,\nlarger step")
arrow(4.92, 0.90, 5.04, 0.90)

# B5 adapted decision (schematic)
title(5.98, 1.42, "Adapted probability and threshold")
b5 = sub(5.16, 0.48, 1.66, 0.86); xs2 = np.linspace(-6, 6, 200)
sig = lambda t: 1 / (1 + np.exp(-t))
b5.plot(xs2, sig(xs2), color="#A0AEC0", lw=1, ls="--", label="frozen")
b5.plot(xs2, sig(xs2 - 1.4), color=GREEN, lw=1.2, label="SAAC")
b5.axhline(0.39, color="#A0AEC0", lw=0.7, ls=":"); b5.axhline(0.55, color=GREEN, lw=0.7, ls=":")
b5.text(6.1, 0.39, r"$\tau_s$", fontsize=5.8, va="center", color="#4A5568")
b5.text(6.1, 0.55, r"$\tau'$", fontsize=5.8, va="center", color=GREEN)
b5.set_xticks([]); b5.set_yticks([0, 1]); b5.tick_params(labelsize=5, length=1.5, pad=1)
b5.set_xlabel(r"score $\lambda$", fontsize=5.5, labelpad=1); b5.set_ylabel(r"$P(\mathrm{CI})$", fontsize=5.5, labelpad=0)
b5.legend(fontsize=5, frameon=False, loc="upper left", handlelength=1.4)
for s in ("top", "right"): b5.spines[s].set_visible(False)
note(5.98, 0.28, r"$\lambda'=\lambda+w\hat a$,  $\tau'=\sigma((1-w)\,\mathrm{logit}\,\pi_s+w\,\mathrm{logit}\,\hat\pi_t)$" + "\nCN vs cognitive impairment, no retraining", size=5.6)

fig.savefig(OUT, bbox_inches="tight", pad_inches=0.01)
fig.savefig(OUT.replace(".pdf", ".png"), dpi=220, bbox_inches="tight", pad_inches=0.01)
print("written", OUT)
