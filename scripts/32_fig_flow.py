"""Supplementary Fig. S1: participant flow (counts from the build reports and analysis tables)."""
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.size": 6.6, "font.family": "serif"})
cols = [
 ("ADNI", ["UCSF FreeSurfer 7.x:\n12,515 rows,\n3,192 participants", "QC pass/partial, dx at\nscan, earliest scan: 996\n(604 CN/310 MCI/82 dem.)", "Age 56.4–89.5 y: 956\n(580 / 298 / 78)", "CN vs CI 956\nCN vs MCI 878"]),
 ("OASIS-1", ["FreeSurfer stats: 425\nclinical MR1 merge:\n405", "CDR available: 226\n(133 CDR 0 / 68 CDR 0.5\n/ 25 CDR ≥1)", "Age 56.4–89.5 y: 183\n(95 / 64 / 24)", "CN vs CI 183\nCN vs MCI 159"]),
 ("MiND", ["Post-upgrade scans\nselected: 187", "FreeSurfer 7.4.1\nfinished: 187\n(136 CN / 51 MCI)", "Age 56.4–89.5 y: 187", "CN vs MCI 187"]),
 ("Aarhus (held out)", ["Released T1\nimages: 67", "FreeSurfer 7.4.1\nfinished: 67\n(23 CN / 44 MCI)", "Age 56.4–89.5 y: 65\n(23 / 42)", "CN vs MCI 65\n(test half 33)"]),
 ("NACC (held out)", ["SCAN FreeSurfer: 6,608\nany UDS visit: 6,192\nvisit ≤180 d: 5,598", "CN/MCI/dementia: 5,353\none record each:\n5,348", "Age 56.4–89.5 y: 5,017\n(3,178 / 1,243 / 596)", "CN vs CI 5,017;\nCN vs MCI 4,421"]),
]
fig, ax = plt.subplots(figsize=(7.16, 3.0)); ax.axis("off"); ax.set_xlim(0, 5); ax.set_ylim(0, 4.6)
for i, (name, boxes) in enumerate(cols):
    ax.text(i + 0.5, 4.45, name, ha="center", va="center", fontweight="bold", fontsize=7.2, color="#1f3b63")
    for j, t in enumerate(boxes):
        y = 3.75 - j * 1.0
        ax.add_patch(FancyBboxPatch((i + 0.04, y - 0.36), 0.92, 0.72, boxstyle="round,pad=0.01,rounding_size=0.05", fc="#f6f8fb" if j < 3 else "#e8f0fc", ec="#9fb2cc", lw=0.6))
        ax.text(i + 0.5, y, t, ha="center", va="center", fontsize=5.6, linespacing=1.15)
        if j < 3:
            ax.annotate("", xy=(i + 0.5, y - 0.62), xytext=(i + 0.5, y - 0.38), arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#1f3b63"))
fig.savefig("results/revision2/figS_flow.pdf", bbox_inches="tight"); fig.savefig("results/revision2/figS_flow.png", dpi=200, bbox_inches="tight"); print("ok")
