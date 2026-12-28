"""Fig. 1 (simplified): how the label-free shift and the estimation uncertainty set the SAAC weight.
Schematic. The curves in panel (c) are Eq. (4), w = kappa_U^2 / (kappa_U^2 + SE^2), for three example SE values;
no study result is plotted.   python scripts/41_fig1_mechanism.py [output.pdf]"""
import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8, "pdf.fonttype": 42})
INK, MUTE = "#222222", "#555555"
BLUE, GOLD, RED, GREEN, GREY = "#22666E", "#95701B", "#8E2B3A", "#37704A", "#666666"
W, H = 7.16, 3.75
fig = plt.figure(figsize=(W, 3.45)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

def box(x, y, w, h, c, title, fill=True, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=c + "14" if fill else "white", ec=c, lw=lw))
    ax.text(x + w / 2, y + h - 0.15, title, ha="center", va="center", color=c, fontweight="bold", fontsize=8.3)

def t(x, y, s, fs=8, c=INK, **k):
    ax.text(x, y, s, fontsize=fs, color=c, ha=k.pop("ha", "center"), va="center", **k)

def arrow(p, q, c=INK, lw=1.3, cs=None):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=lw, color=c, shrinkA=0, shrinkB=0, connectionstyle=cs))

# (a) frozen model and target cohort --------------------------------------------------------------
box(0.06, 2.42, 1.62, 1.25, GREY, "(a) Frozen model")
t(0.87, 3.33, "150 FreeSurfer measures", 7.5); t(0.87, 3.17, "LR, RF, XGBoost,", 7, MUTE); t(0.87, 3.04, "TabM, TabICL", 7, MUTE)
t(0.87, 2.86, r"score $\lambda_i=\mathrm{logit}\,\hat p_i$"); t(0.87, 2.62, r"threshold $\tau_s=\pi_s$")
box(0.06, 0.52, 1.62, 1.62, GREY, "Target cohort")
ax.add_patch(plt.Rectangle((0.16, 1.45), 0.71, 0.30, fc=GOLD + "33", ec=GOLD, lw=1)); t(0.515, 1.60, "pool", 7.5)
ax.add_patch(plt.Rectangle((0.87, 1.45), 0.71, 0.30, fc="#EEEEEE", ec=GREY, lw=1)); t(1.225, 1.60, "test half", 7.5)
t(0.87, 1.25, "unlabeled scores", 7.5, BLUE); t(0.87, 1.02, r"$k$ = 10 or 25 labeled", 7.5, GOLD); t(0.87, 0.85, r"cases $\mathcal{S}_k$ from the pool", 7.5, GOLD)
t(0.87, 0.66, "one fixed split, 10 draws", 7, MUTE)
arrow((0.87, 2.42), (0.87, 2.14), GREY)

# (b) the two signals ----------------------------------------------------------------------------
box(2.02, 2.20, 1.72, 1.47, BLUE, "(b) Label-free shift")
t(2.88, 3.12, r"$\kappa_U=\overline{\lambda}_{\rm target}-\overline{\lambda}_{\rm source}$", 9)
t(2.88, 2.80, "Is there a reason to adapt?", 7.5, BLUE, style="italic")
t(2.88, 2.55, "locked: all target scores", 7, MUTE); t(2.88, 2.38, "pool only: no test scores", 7, MUTE)
box(2.02, 0.52, 1.72, 1.47, GOLD, "Estimation uncertainty")
t(2.88, 1.45, r"intercept $\hat a$ and $\widehat{\rm SE}$", 8.5); t(2.88, 1.22, r"from the $k$ labeled cases", 7.5, MUTE)
t(2.88, 0.92, "Can the update be trusted?", 7.5, GOLD, style="italic")
arrow((1.68, 1.95), (2.02, 2.60), BLUE); arrow((1.68, 0.95), (2.02, 1.15), GOLD)

# (c) the weight ---------------------------------------------------------------------------------
box(4.02, 0.52, 1.66, 3.15, RED, "(c) Adaptation weight", lw=2.0)
t(4.85, 3.17, r"$w=\dfrac{\kappa_U^2}{\kappa_U^2+\widehat{\rm SE}^2}$", 10)
a2 = fig.add_axes([4.42 / W, 1.17 / H, 1.12 / W, 1.52 / H]); k = np.linspace(0, 4, 400)
for se, ls, lab in ((0.5, "-", "0.5"), (1.0, "--", "1"), (2.0, ":", "2")):
    a2.plot(k, k ** 2 / (k ** 2 + se ** 2), ls, color=RED, lw=1.6, label=lab)
a2.set_xlim(0, 4); a2.set_ylim(0, 1.03); a2.set_xticks([0, 2, 4]); a2.set_yticks([0, 0.5, 1]); a2.tick_params(labelsize=7, length=2, pad=1.5)
a2.set_xlabel(r"$|\kappa_U|$ (logits)", fontsize=7.5, labelpad=1); a2.set_ylabel(r"weight $w$", fontsize=7.5, labelpad=1)
a2.spines[["top", "right"]].set_visible(False); a2.patch.set_alpha(0)
a2.legend(title=r"$\widehat{\rm SE}$", fontsize=7, title_fontsize=7, frameon=False, loc="lower right", handlelength=1.5, borderpad=0, labelspacing=0.15, borderaxespad=0.1)
t(4.85, 0.68, "schematic", 7, MUTE, style="italic")
arrow((3.74, 2.90), (4.02, 2.90), BLUE, 1.8); arrow((3.74, 1.25), (4.02, 1.25), GOLD, 1.8)

# (d) joint update -------------------------------------------------------------------------------
box(5.96, 1.62, 1.14, 2.05, GREEN, "(d) Joint update")
t(6.53, 3.26, "probability", 7.5, MUTE); t(6.53, 3.05, r"$\lambda_i'=\lambda_i+w\hat a$", 8.5)
t(6.53, 2.74, "threshold", 7.5, MUTE); t(6.53, 2.53, r"$\mathrm{logit}\,\tau'=$", 8.5)
t(6.53, 2.31, r"$(1-w)\,\mathrm{logit}\,\pi_s$", 8); t(6.53, 2.10, r"$+\,w\,\mathrm{logit}\,\hat\pi_t$", 8); t(6.53, 1.80, "model unchanged", 7, MUTE)
box(5.96, 0.52, 1.14, 0.90, GREY, "Harm check")
t(6.53, 1.06, r"$\Delta$BAcc $\leq-0.02$", 7.8); t(6.53, 0.88, "vs frozen model,", 7, MUTE); t(6.53, 0.70, "on the test half", 7, MUTE)
arrow((5.68, 2.65), (5.96, 2.65), RED, 1.8); arrow((6.53, 1.62), (6.53, 1.42), GREEN)

# bottom scale -----------------------------------------------------------------------------------
ax.annotate("", (6.9, 0.27), (0.26, 0.27), arrowprops=dict(arrowstyle="<|-|>", color=RED, lw=1.2))
for x, s in ((0.26, r"$w\to 0$: keep the frozen model (small shift or uncertain estimate)"), (6.9, r"$w\to 1$: full recalibration (large shift, precise estimate)")):
    t(x, 0.11, s, 7.2, RED, ha="left" if x < 1 else "right")
out = sys.argv[1] if len(sys.argv) > 1 else "fig1_saac_mechanism.pdf"
fig.savefig(out); print("wrote", out)
