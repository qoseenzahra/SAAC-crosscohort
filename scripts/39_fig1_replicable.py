"""Figure 1 (revision v8): complete, replicable methodology in the PaperDraw reference style.
Every number is taken from the code (braintab_xc/models.py, braintab_xc/evaluate.py, scripts/saac_lib.py; TabM defaults of the
`tabm` package 0.0.3: 3 blocks x 512, ReLU, dropout 0.1). No results are shown. Brain images: open data only (MiND raw T1, CC0;
Aarhus FreeSurfer). Atlas colours: z-scored features of one MiND participant. Risk curve: analytic risk of Proposition 1.
python scripts/39_fig1_replicable.py <figure_brains_dir> <out.pdf> <feature_dictionary.csv> <mind.csv> <fonts_dir>"""
import sys, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from braintab_xc import brainplot

B, OUT, FD, MD, FONTS = sys.argv[1:6]
for f in ("Regular", "Italic", "Bold", "BoldItalic", "SemiBold"):
    font_manager.fontManager.addfont(os.path.join(FONTS, f"RobotoSerif-{f}.ttf"))
FAM = font_manager.FontProperties(fname=os.path.join(FONTS, "RobotoSerif-Regular.ttf")).get_name()
plt.rcParams.update({"font.family": FAM, "font.size": 6.0, "mathtext.fontset": "custom", "mathtext.rm": FAM,
                     "mathtext.it": f"{FAM}:italic", "mathtext.bf": f"{FAM}:bold", "mathtext.cal": FAM,
                     "pdf.fonttype": 42, "axes.linewidth": 0.5})

INK, MUTE = "#2B2B2B", "#6B6B6B"
BUR, BUR2, BUR3 = "#8E2C3A", "#E7B9BC", "#F8E9E9"
TEA, TEA2, TEA3 = "#2E6B6F", "#A9CBCB", "#E6F0F0"
GOL, GOL2, GOL3 = "#94701A", "#E3CB8A", "#F8F0DA"
PUR, PUR2, PUR3 = "#57487F", "#BDB3D6", "#EEEBF5"
GRN, GRN2, GRN3 = "#3D6E4E", "#AFCDB8", "#E7F1EA"
GRY3, DASH = "#F5F3F0", "#A8A29E"

mind = np.load(B + "/raw_mind_o311.npz"); f4 = np.load(B + "/fs_aarhus0004.npz"); f5 = np.load(B + "/fs_aarhus0005.npz")
W, H = 7.16, 7.30
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def sub(x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


def panel(x, y, w, h, title, c):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc="none", ec=DASH, lw=0.8, ls=(0, (3.5, 2))))
    tt = ax.text(x + w / 2, y + h - 0.04, title, ha="center", va="top", fontsize=7.8, weight="bold", style="italic", color=c)
    fig.canvas.draw(); bb = tt.get_window_extent().transformed(ax.transData.inverted())
    ax.plot([bb.x0, bb.x1], [bb.y0 + 0.005, bb.y0 + 0.005], color=c, lw=0.8)


def rbox(x, y, w, h, fc, ec, r=0.05, lw=0.7, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))


def T(x, y, s, size=6.0, c=INK, ha="center", va="center", **k):
    return ax.text(x, y, s, fontsize=size, color=c, ha=ha, va=va, linespacing=1.2, zorder=5, **k)


def arr(x0, y0, x1, y1, c="#4A4A4A", lw=0.7, cs="arc3", ms=6):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, lw=lw, color=c, connectionstyle=cs,
                                 shrinkA=0, shrinkB=0, zorder=4))


def line(xs, ys, c="#8A8580", lw=0.45, z=2):
    ax.plot(xs, ys, color=c, lw=lw, zorder=z, solid_capstyle="round")


def brain(x, y, w, h, im, seg=None):
    a = sub(x, y, w, h); a.imshow(im, cmap="gray"); a.set_xticks([]); a.set_yticks([])
    if seg is not None:
        o = np.zeros(seg.shape + (4,)); pal = [BUR2, TEA2, GOL2, PUR2, GRN2, "#D9A5A0", "#9DBFC9", "#D8C27A"]
        for lab in np.unique(seg):
            if lab in (0, 2, 41, 7, 46): continue
            c = GOL if lab in (17, 53) else BUR if lab in (18, 54) else TEA if lab in (4, 5, 43, 44, 14, 15) else pal[int(lab) % len(pal)]
            o[seg == lab] = (*matplotlib.colors.to_rgb(c), 0.78)
        a.imshow(o, interpolation="nearest")
    for s in a.spines.values(): s.set_color("#BBBBBB"); s.set_linewidth(0.5)


# =============================== A. data and features (top) =========================================
A0, A1 = 5.52, 7.27
panel(0.03, A0, W - 0.06, A1 - A0, "Data and Features", BUR)
iy = 5.98
brain(0.12, iy, 0.58, 0.62, mind["a2_50"]); brain(0.80, iy, 0.58, 0.62, f4["x"], f4["sx"]); brain(1.48, iy, 0.58, 0.62, np.rot90(f5["z"], 3), np.rot90(f5["sz"], 3))
arr(0.71, iy + 0.31, 0.79, iy + 0.31); arr(1.39, iy + 0.31, 1.47, iy + 0.31)
for xx, s in ((0.41, "T1 MRI"), (1.09, "FreeSurfer 7"), (1.77, "segmentation")):
    T(xx, iy - 0.09, s, 5.8, MUTE, style="italic")
T(1.09, 5.68, "open MiND and Aarhus images; FreeSurfer 7.4.1", 5.2, MUTE)
arr(2.08, iy + 0.31, 2.18, iy + 0.31)
fd = pd.read_csv(FD); fd = fd[fd["kept"]]; d = pd.read_csv(MD); feats = [f for f in fd["feature"] if f in d.columns]
z = ((d[feats] - d[feats].mean()) / d[feats].std()).loc[d["subject"] == "sub-mindo311"].iloc[0]
cm = matplotlib.colors.LinearSegmentedColormap.from_list("bt", [TEA, "#F4F1EC", BUR])
dk = {}
for f in feats:
    at, reg = brainplot.feature_to_region(f)
    if at == "dk" and (f.startswith("thk") or reg not in dk): dk[reg] = cm(0.5 + np.clip(z[f], -2.5, 2.5) / 5)
a1 = sub(2.18, 5.72, 1.00, 1.22); brainplot.draw(a1, dk, "dk", edge="white", lw=0.25)
T(3.24, 6.88, r"$\mathbf{x}_i\in\mathbb{R}^{150}$", 6.8, ha="left")
rows = [("DK thickness", "38"), ("DK surface area", "38"), ("DK gray-matter vol.", "38"), ("subcortical vol.", "36")]
for i, (k, n) in enumerate(rows):
    T(3.24, 6.66 - i * 0.16, k, 5.7, INK, ha="left"); T(4.24, 6.66 - i * 0.16, n, 5.8, BUR, ha="right", weight="bold")
T(3.24, 5.92, r"$\leq$10% missing (ADNI, OASIS-1)", 5.1, MUTE, ha="left", style="italic")
T(3.24, 5.77, "cognitive test scores excluded", 5.1, MUTE, ha="left", style="italic")
arr(4.30, iy + 0.31, 4.40, iy + 0.31)
rbox(4.42, 5.62, 1.46, 1.38, BUR3, BUR2, 0.08)
T(5.15, 6.88, "Preprocessing (source only)", 6.2, BUR, weight="bold")
T(4.52, 6.68, "1  impute: source median", 5.8, ha="left")
T(4.52, 6.50, "2  normative W-score", 5.8, ha="left")
T(5.15, 6.20, r"$w_{ij}=\dfrac{x_{ij}-\hat\beta_{0j}-\mathbf{z}_i^{\top}\hat{\boldsymbol{\beta}}_j}{\hat\sigma_j}$", 7.0)
T(5.15, 5.90, r"$\mathbf{z}_i$ = age, sex, eTIV; fit on", 5.6)
T(5.15, 5.75, "source CN participants", 5.6)
# cohorts
cx0 = 6.02
for j, (h_, xx) in enumerate((("cohort", cx0), ("CN / CI", W - 0.10))):
    T(xx, 6.88, h_, 5.6, MUTE, ha="left" if j < 1 else "right", style="italic")
line([cx0 - 0.02, W - 0.08], [6.80, 6.80], DASH, 0.5)
coh = [("ADNI", "S, T", "580 / 376"), ("OASIS-1", "S, T", "95 / 88"), ("MiND", "T", "136 / 51"),
       ("Aarhus", "T held out", "23 / 42"), ("NACC", "T held out", "3,178 / 1,839")]
for i, r in enumerate(coh):
    yy = 6.68 - i * 0.18
    if "held" in r[1]: rbox(cx0 - 0.04, yy - 0.075, W - 0.08 - cx0 + 0.04, 0.15, TEA3, "none", 0.03)
    T(cx0, yy, r[0], 5.7, TEA if "held" in r[1] else INK, ha="left", weight="bold")
    T(W - 0.10, yy, r[2], 5.6, INK, ha="right")
T((cx0 + W) / 2 - 0.04, 5.75, "ADNI, OASIS-1: source and target", 4.7, MUTE, style="italic")
T((cx0 + W) / 2 - 0.04, 5.63, "shaded: held out; NACC 37 centers", 4.7, MUTE, style="italic")

# =============================== B. frozen classifiers (middle) =====================================
B0, B1 = 2.88, 5.46
panel(0.03, B0, W - 0.06, B1 - B0, "Frozen Classifiers: Architecture, Loss and Output", PUR)
cards = [("LR", 0.10, 1.02), ("RF", 1.17, 1.02), ("XGBoost", 2.24, 1.18), ("TabM", 3.47, 1.98), ("TabICL", 5.50, 1.56)]
CY0, CY1 = 3.33, 5.18
for name, x, w in cards:
    rbox(x, CY0, w, CY1 - CY0, "white", PUR2, 0.06, 0.6)
    rbox(x, CY1 - 0.20, w, 0.20, PUR3, PUR2, 0.06, 0.6)
    T(x + w / 2, CY1 - 0.10, name, 6.6, PUR, weight="bold")
DY = 4.53     # centre line of the drawings

# LR drawing: inputs -> sum -> sigmoid
x, w = 0.10, 1.02
ins = np.linspace(DY + 0.28, DY - 0.28, 5)
for k_, yy in enumerate(ins):
    if k_ == 3: T(x + 0.16, yy, r"$\vdots$", 5.5, MUTE); continue
    ax.add_patch(Circle((x + 0.16, yy), 0.035, fc=BUR3, ec=BUR, lw=0.5, zorder=3)); line([x + 0.195, x + 0.50], [yy, DY])
ax.add_patch(Circle((x + 0.53, DY), 0.075, fc=PUR3, ec=PUR, lw=0.6, zorder=3)); T(x + 0.53, DY, r"$\Sigma$", 6.0, PUR)
arr(x + 0.61, DY, x + 0.72, DY, PUR); rbox(x + 0.73, DY - 0.08, 0.15, 0.16, PUR3, PUR, 0.03); T(x + 0.805, DY, r"$\sigma$", 6.2, PUR)
T(x + 0.16, DY - 0.40, r"$\mathbf{w}_i$", 6.0); T(x + 0.81, DY - 0.20, r"$\hat p_i$", 6.0)

# RF drawing: three small trees -> mean
def tree(cx, top, s, c):
    pts = [(cx, top), (cx - s, top - s), (cx + s, top - s), (cx - 1.5 * s, top - 2 * s), (cx - 0.5 * s, top - 2 * s), (cx + 1.5 * s, top - 2 * s)]
    for a_, b_ in ((0, 1), (0, 2), (1, 3), (1, 4), (2, 5)): line([pts[a_][0], pts[b_][0]], [pts[a_][1], pts[b_][1]], c, 0.5)
    for i_, (px, py) in enumerate(pts): ax.add_patch(Circle((px, py), 0.022, fc=(c if i_ >= 3 else "white"), ec=c, lw=0.5, zorder=3))
x = 1.17
for j_, cx in enumerate((x + 0.17, x + 0.42)): tree(cx, DY + 0.22, 0.075, [TEA, GRN][j_])
T(x + 0.62, DY + 0.07, r"$\cdots$", 6.0, MUTE)
tree(x + 0.83, DY + 0.22, 0.075, GOL)
line([x + 0.17, x + 0.17, x + 0.83, x + 0.83], [DY - 0.0, DY - 0.10, DY - 0.10, DY - 0.0], "#8A8580", 0.5); line([x + 0.42, x + 0.42], [DY, DY - 0.10])
arr(x + 0.51, DY - 0.10, x + 0.51, DY - 0.20, PUR); T(x + 0.51, DY - 0.29, r"$\hat p_i=\frac{1}{500}\sum_b \hat p_{ib}$", 6.0)

# XGBoost drawing: additive trees
x = 2.24
for j_, (cx, lab) in enumerate(((x + 0.17, r"$f_1$"), (x + 0.50, r"$f_2$"), (x + 0.98, r"$f_{300}$"))):
    tree(cx, DY + 0.24, 0.07, [GOL, GOL, GOL][j_]); T(cx, DY - 0.03, lab, 5.8)
T(x + 0.335, DY + 0.10, "+", 7.0, MUTE); T(x + 0.70, DY + 0.10, r"$+\cdots+$", 6.0, MUTE)
T(x + 0.59, DY - 0.27, r"$\hat p_i=\sigma(\sum_m \eta f_m(\mathbf{w}_i))$", 6.0)

# TabM drawing: BatchEnsemble MLP, k = 32 submodels
x, w = 3.47, 1.98
T(x + 0.13, DY, r"$\mathbf{w}_i$", 6.0)
bx = [x + 0.30, x + 0.75, x + 1.20]
for j_, b_ in enumerate(bx):
    for sh in (2, 1, 0):
        rbox(b_ + sh * 0.025, DY - 0.24 + sh * 0.025, 0.36, 0.48, [PUR3, GOL3, TEA3][j_ % 1] if sh else "white", PUR, 0.03, 0.5, z=2 + (2 - sh))
    T(b_ + 0.18, DY + 0.13, "Linear", 5.5, PUR); T(b_ + 0.18, DY + 0.0, "512", 5.5, INK)
    T(b_ + 0.18, DY - 0.13, "ReLU", 5.2, MUTE)
    arr((bx[j_ - 1] + 0.37) if j_ else x + 0.20, DY, b_ - 0.005, DY, PUR)
T(x + 0.93, DY + 0.36, r"3 blocks (dropout 0.1); adapters $r_j, s_j$ per head", 5.2, MUTE)
arr(bx[-1] + 0.37, DY, bx[-1] + 0.48, DY, PUR)
for sh in (2, 1, 0):
    rbox(x + 1.69 + sh * 0.025, DY - 0.16 + sh * 0.025, 0.20, 0.32, GRY3 if sh else "white", PUR, 0.03, 0.5, z=2 + (2 - sh))
T(x + 1.79, DY, r"$o_{ij}$", 5.8)
T(x + 1.79, DY - 0.27, r"$k=32$", 5.5, PUR)
T(x + 1.00, DY - 0.42, r"$\hat p_i=\frac{1}{k}\sum_{j=1}^{k}\sigma(o_{ij})$", 6.0)

# TabICL drawing: table of rows -> three transformer stages
x, w = 5.50, 1.56
gx, gy = x + 0.10, DY - 0.30
for r_ in range(6):
    for c_ in range(4):
        fc = "white" if r_ < 4 else GRY3
        ax.add_patch(Rectangle((gx + c_ * 0.085, gy + (5 - r_) * 0.095), 0.085, 0.095, fc=fc, ec="#B9B3AD", lw=0.35, zorder=3))
    ax.add_patch(Rectangle((gx + 4 * 0.085, gy + (5 - r_) * 0.095), 0.07, 0.095, fc=(TEA2 if r_ % 2 else BUR2) if r_ < 4 else "white",
                           ec="#B9B3AD", lw=0.35, zorder=3))
T(gx + 0.21, gy + 0.65, "labeled source", 4.8, MUTE)
T(gx + 0.20, gy - 0.07, "target rows", 4.9, MUTE)
stg = ["column embedding", "row interaction", "in-context learning"]
for j_, s_ in enumerate(stg):
    yy = DY + 0.20 - j_ * 0.21
    rbox(x + 0.61, yy - 0.08, 0.86, 0.16, [PUR3, PUR3, PUR3][j_], PUR, 0.03, 0.5)
    T(x + 1.04, yy, s_, 5.4, PUR)
    if j_: arr(x + 1.04, yy + 0.13, x + 1.04, yy + 0.085, PUR, 0.5, ms=4)
arr(gx + 0.44, DY, x + 0.60, DY, PUR)
T(x + 1.04, DY - 0.44, r"transformer stages $\rightarrow\hat p_i$", 5.6)

# losses and settings (one block per card)
LY = 3.92
txt = {
    "LR": [r"$\sum_i \ell(y_i,\hat p_i)+\frac{\|\boldsymbol{\beta}\|^2}{2C}$", "L2, $C=1$", "standardized input"],
    "RF": [r"split: Gini $1-\sum_c p_c^2$", "500 trees", r"min leaf 3, $\sqrt{p}$ features"],
    "XGBoost": [r"$\sum_i \ell(y_i,\hat p_i)+\sum_m \Omega(f_m)$", r"300 trees, depth 3, $\eta=0.05$", "subsample 0.8 (rows, cols)"],
    "TabM": [r"$\frac{1}{k}\sum_{j}\ell(y_i,\sigma(o_{ij}))$, mean over heads",
             "AdamW, lr $10^{-3}$, wd $3{\\times}10^{-4}$, batch 128", r"$\leq$100 epochs, early stop 10 on 15% val."],
    "TabICL": ["pretrained (checkpoint v1)", "no gradient update", "32 ensemble members"],
}
for name, x, w in cards:
    line([x + 0.08, x + w - 0.08], [LY + 0.12, LY + 0.12], PUR2, 0.5)
    tt = txt[name]
    T(x + w / 2, LY - 0.01, tt[0], 6.0 if name != "TabM" else 6.0, INK)
    T(x + w / 2, LY - 0.21, tt[1], 5.5, MUTE); T(x + w / 2, LY - 0.38, tt[2], 5.5, MUTE)
# output strip
rbox(0.10, 2.95, W - 0.20, 0.32, PUR3, PUR2, 0.06)
T(W / 2, 3.11, r"Loss $\ell(y,\hat p)=-[\,y\log\hat p+(1-y)\log(1-\hat p)\,]$.   Trained once on source $\rightarrow$ frozen.   "
              r"Output $\lambda_i=\mathrm{logit}\,\hat p_i$, threshold $\tau_s=\pi_s$;   source scores $\lambda^{(s)}$ 5-fold out-of-fold", 5.9)

# =============================== C. SAAC (bottom left) ==============================================
C1 = 2.82; CX1 = 4.72
panel(0.03, 0.03, CX1 - 0.03, C1 - 0.03, "SAAC in a New Target Cohort", GRN)
# col 1: target data
T(0.74, 2.42, r"target cohort, frozen scores $\lambda_i$", 5.7, INK)
ax.add_patch(Rectangle((0.12, 2.10), 0.62, 0.20, fc=GOL3, ec=GOL, lw=0.6, zorder=3))
ax.add_patch(Rectangle((0.74, 2.10), 0.62, 0.20, fc=TEA3, ec=TEA, lw=0.6, zorder=3))
T(0.43, 2.20, "adaptation pool", 5.0, GOL); T(1.05, 2.20, r"test half $\mathcal{T}$", 5.3, TEA)
line([0.12, 0.12, 1.36, 1.36], [2.34, 2.37, 2.37, 2.34], MUTE, 0.5)
T(0.74, 1.98, "stratified 50/50 split, fixed seed", 5.2, MUTE, style="italic")
rbox(0.12, 1.08, 1.24, 0.72, GOL3, GOL, 0.06)
T(0.74, 1.68, r"labeled set $\mathcal{S}_k$", 6.2, GOL, weight="bold")
for i in range(8):
    ax.add_patch(Circle((0.30 + i * 0.125, 1.48), 0.032, fc=(TEA if i % 2 else BUR), ec="none", alpha=0.9, zorder=3))
T(0.74, 1.30, r"$k=10$ or $25$ from the pool", 5.5)
T(0.74, 1.16, r"10 draws, $\geq 2$ per class", 5.5)
arr(0.43, 2.09, 0.43, 1.81, GOL)
rbox(0.12, 0.12, 1.24, 0.80, GRY3, DASH, 0.06, 0.5)
T(0.74, 0.80, "from the source", 6.0, MUTE, weight="bold")
T(0.74, 0.60, r"prevalence $\pi_s$", 5.6); T(0.74, 0.44, r"OOF scores $\lambda^{(s)}$", 5.6)
T(0.74, 0.25, r"scores clipped to $\pm 8$", 5.3, MUTE, style="italic")
# col 2
c2, c2w = 1.48, 1.55
rbox(c2, 1.86, c2w, 0.70, TEA3, TEA, 0.06)
T(c2 + c2w / 2, 2.43, "Label-Free Shift (no labels)", 6.2, TEA, weight="bold")
T(c2 + c2w / 2, 2.13, r"$\kappa_U=\frac{1}{n_t}\sum_{i\in\mathcal{D}_t}\lambda_i-\frac{1}{n_s}\sum_{i\in\mathcal{D}_s}\lambda^{(s)}_i$", 6.4)
T(c2 + c2w / 2, 1.94, r"$\mathcal{D}_t$: all target scores", 5.3, MUTE, style="italic")
arr(1.37, 2.33, c2 - 0.01, 2.33, TEA)
rbox(c2, 0.12, c2w, 1.66, GOL3, GOL, 0.06)
T(c2 + c2w / 2, 1.66, "Stage 1: Intercept on $\\mathcal{S}_k$", 6.2, GOL, weight="bold")
T(c2 + c2w / 2, 1.42, r"$\hat a=\arg\max_a\ \sum_{i\in\mathcal{S}_k}[y_i\log q_i$", 6.2)
T(c2 + c2w / 2, 1.22, r"$+(1-y_i)\log(1-q_i)]-\frac{a^2}{2\sigma_a^2}$", 6.2)
T(c2 + c2w / 2, 1.02, r"$q_i=\sigma(a+\lambda_i)$,   $\sigma_a=5$", 5.8)
line([c2 + 0.10, c2 + c2w - 0.10], [0.90, 0.90], GOL2, 0.5)
T(c2 + c2w / 2, 0.70, r"$\mathrm{SE}^2=(\sum_{i\in\mathcal{S}_k}\hat q_i(1-\hat q_i)+\sigma_a^{-2})^{-1}$", 6.0)
T(c2 + c2w / 2, 0.40, "damped Newton, step clipped to $\\pm1$", 5.3, MUTE, style="italic")
T(c2 + c2w / 2, 0.24, "Laplace variance at the mode", 5.3, MUTE, style="italic")
arr(1.37, 1.44, c2 - 0.01, 1.44, GOL)
# col 3
c3, c3w = 3.14, 1.50
rbox(c3, 1.86, c3w, 0.70, BUR3, BUR, 0.06)
T(c3 + c3w / 2, 2.43, "Stage 2: Shrinkage", 6.2, BUR, weight="bold")
T(c3 + c3w / 2, 2.14, r"$w=\dfrac{\kappa_U^2}{\kappa_U^2+\mathrm{SE}^2}\in[0,1]$", 6.6)
T(c3 + c3w / 2, 1.93, r"one class in $\mathcal{S}_k\Rightarrow w=0$", 5.2, MUTE, style="italic")
arr(c2 + c2w + 0.01, 2.21, c3 - 0.01, 2.21, TEA)
arr(c2 + c2w + 0.01, 1.70, c3 + 0.20, 1.855, GOL)
T(c2 + c2w + 0.02, 1.80, r"$\hat a,\mathrm{SE}^2$", 5.2, GOL, ha="left")
rbox(c3, 0.86, c3w, 0.86, GRN3, GRN, 0.06)
T(c3 + c3w / 2, 1.60, "Adapted Output", 6.2, GRN, weight="bold")
T(c3 + c3w / 2, 1.38, r"$\lambda_i'=\lambda_i+w\,\hat a$", 6.4)
T(c3 + c3w / 2, 1.16, r"$\mathrm{logit}\,\tau'=(1-w)\,\mathrm{logit}\,\pi_s$", 6.0)
T(c3 + c3w / 2, 0.98, r"$+\,w\,\mathrm{logit}\,\hat\pi_t$,  $\hat\pi_t\in[0.02,0.98]$", 6.0)
arr(c3 + c3w / 2, 1.85, c3 + c3w / 2, 1.73, BUR)
rbox(c3, 0.12, c3w, 0.66, "white", GRN, 0.06)
T(c3 + c3w / 2, 0.62, "Decision", 6.2, GRN, weight="bold")
T(c3 + c3w / 2, 0.42, r"$\hat y_i=\mathbf{1}[\sigma(\lambda_i')\geq\tau']$", 6.4)
T(c3 + c3w / 2, 0.22, "closed form; model unchanged", 5.3, MUTE, style="italic")
arr(c3 + c3w / 2, 0.85, c3 + c3w / 2, 0.79, GRN)

# =============================== D. evaluation (bottom right) =======================================
D0 = CX1 + 0.06; DW = W - D0 - 0.03
panel(D0, 0.03, DW, C1 - 0.03, "Evaluation", TEA)
rbox(D0 + 0.08, 1.98, DW - 0.16, 0.56, TEA3, TEA2, 0.06)
T(D0 + DW / 2, 2.42, "harmful adaptation on $\\mathcal{T}$", 5.9, TEA, weight="bold")
T(D0 + DW / 2, 2.20, r"$\mathrm{BAcc}(\mathrm{adapted})-\mathrm{BAcc}(\mathrm{frozen})\leq-\delta$", 6.0)
T(D0 + DW / 2, 2.05, r"$\delta=0.02$ (also 0.01, 0.05)", 5.4, MUTE)
rp = sub(D0 + 0.34, 1.13, DW - 0.48, 0.64)
wv = np.linspace(0, 1, 200); K2, S2 = 1.0, 0.6
risk = (1 - wv) ** 2 * K2 + wv ** 2 * S2; ws = K2 / (K2 + S2)
rp.plot(wv, risk, color=BUR, lw=1.1); rp.fill_between(wv, risk, risk.max() * 1.05, color=BUR3, lw=0)
rp.plot([ws], [K2 * S2 / (K2 + S2)], "o", ms=3.0, color=BUR)
rp.text(0.03, 0.18, r"$w^{*}=\kappa^2/(\kappa^2+\mathrm{SE}^2)$", fontsize=5.4, color=BUR)
rp.text(0.0, K2 + 0.03, "frozen", fontsize=5.2, color=MUTE, ha="left", va="bottom")
rp.text(1.0, S2 + 0.03, "full", fontsize=5.2, color=MUTE, ha="right", va="bottom")
rp.set_xlim(-0.02, 1.02); rp.set_ylim(0, 1.25); rp.set_xticks([0, 1]); rp.set_yticks([])
rp.set_xlabel(r"weight $w$", fontsize=5.5, labelpad=-3); rp.set_ylabel("risk", fontsize=5.5, labelpad=1)
rp.tick_params(labelsize=5.2, length=1.5, pad=1)
for s_ in ("top", "right"): rp.spines[s_].set_visible(False)
T(D0 + DW / 2, 1.88, "Proposition 1 (schematic)", 5.5, BUR, style="italic")
line([D0 + 0.10, D0 + DW - 0.10], [0.92, 0.92], DASH, 0.5)
T(D0 + 0.10, 0.80, "comparators on identical draws", 5.6, TEA, ha="left", weight="bold")
comp = [r"full intercept ($w=1$), fixed $w=0.5$", r"Bayesian intercept, $\sigma_0\in\{0.5,1\}$",
        "Platt: ML, ridge, Bayesian", "label-shift EM; ablations"]
for i, s_ in enumerate(comp): T(D0 + 0.10, 0.62 - i * 0.15, s_, 5.4, INK, ha="left")

fig.savefig(OUT, bbox_inches="tight", pad_inches=0.01)
fig.savefig(OUT.replace(".pdf", ".png"), dpi=240, bbox_inches="tight", pad_inches=0.01)
print("written", OUT)
