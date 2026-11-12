"""Draws the workflow figure shown on the home page (assets/workflow.png).

Run:  python tools/make_workflow_image.py
Content follows the Materials and Methods section of the manuscript.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent.parent / "assets" / "workflow.png"

NAVY = "#1f3a5f"
BLUE = "#e8f0fa"
BLUE_EDGE = "#6b8fbf"
TEAL = "#0f8b8d"
TEAL_BG = "#e3f4f4"
GREY = "#555555"

fig, ax = plt.subplots(figsize=(16.6, 10.4), dpi=150)
ax.set_xlim(0, 16.6)
ax.set_ylim(0, 10.4)
ax.axis("off")


def box(x, y, w, h, num, title, lines, face=BLUE, edge=BLUE_EDGE, accent=NAVY):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.18",
            linewidth=1.8, edgecolor=edge, facecolor=face,
        )
    )
    ax.add_patch(plt.Circle((x + 0.42, y + h - 0.42), 0.26, color=accent, zorder=3))
    ax.text(x + 0.42, y + h - 0.42, str(num), color="white", ha="center",
            va="center", fontsize=13, fontweight="bold", zorder=4)
    ax.text(x + 0.85, y + h - 0.42, title, color=accent, ha="left", va="center",
            fontsize=13.5, fontweight="bold")
    ax.text(x + 0.3, y + h - 0.95, "\n".join(lines), color="#222222", ha="left",
            va="top", fontsize=10.8, linespacing=1.55)


def arrow(p0, p1, rad=0.0):
    ax.add_patch(
        FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=22, linewidth=2.2,
                        color=GREY, connectionstyle=f"arc3,rad={rad}", zorder=5)
    )


ax.text(8.3, 9.95, "Workflow: graph neural networks for antioxidant prediction",
        ha="center", va="center", fontsize=21, fontweight="bold", color=NAVY)
ax.text(8.3, 9.5, "From literature-mined ChEMBL data to five interpretable GNN classifiers "
        "and this web server", ha="center", va="center", fontsize=12.5, color=GREY)

# Row 1 - data to models
w, h, y1 = 3.6, 2.7, 6.0
xs = [0.3, 4.4, 8.5, 12.6]
box(xs[0], y1, w, h, 1, "Data collection",
    ["PubMed literature mining", "(cancer / antioxidant terms)",
     "ChEMBL IC50 bioactivity data", "4,681 compounds, 572 assays"])
box(xs[1], y1, w, h, 2, "Preprocessing",
    ["IC50 to µM; active if < 50 µM", "InChIKey check, de-duplication",
     "Salts and charges removed", "Scaffold split 80:20"])
box(xs[2], y1, w, h, 3, "Molecular graph",
    ["RDKit graph from SMILES", "Atoms = nodes, bonds = edges",
     "20 atom + 3 bond features", "7 molecular descriptors"])
box(xs[3], y1, w, h, 4, "Five GNN models",
    ["GCN  ·  GAT  ·  GCL", "AdaptGNN  ·  TGCN", "",
     "Same data, features and splits"])
for i in range(3):
    arrow((xs[i] + w + 0.04, y1 + h / 2), (xs[i + 1] - 0.04, y1 + h / 2))

# Row 2 - evaluation, validation, interpretation
y2, h2 = 2.8, 2.55
xs2 = [0.3, 4.4, 8.5]
box(xs2[0], y2, w, h2, 5, "Evaluation",
    ["5-fold cross-validation", "Scaffold-split hold-out set",
     "AUC-ROC, AUC-PR, accuracy,", "MCC, F1, kappa, Brier"])
box(xs2[1], y2, w, h2, 6, "External validation",
    ["9,957 anticancer compounds", "(known antioxidants ranked)",
     "45 plant compounds, 3 species", "(Curcuma, Garcinia, Meyna)"])
box(xs2[2], y2, w, h2, 7, "Interpretation",
    ["Integrated Gradients", "Myerson values on the graph",
     "Atom-level attributions", "(polar atoms, heteroatoms)"])
# elbow arrow from step 4 down to step 5
x4 = xs[3] + w / 2
ymid = y1 - 0.3
ax.plot([x4, x4], [y1 - 0.03, ymid], color=GREY, lw=2.2, zorder=5)
ax.plot([x4, xs2[0] + w / 2], [ymid, ymid], color=GREY, lw=2.2, zorder=5)
arrow((xs2[0] + w / 2, ymid), (xs2[0] + w / 2, y2 + h2 + 0.04))
arrow((xs2[0] + w + 0.04, y2 + h2 / 2), (xs2[1] - 0.04, y2 + h2 / 2))
arrow((xs2[1] + w + 0.04, y2 + h2 / 2), (xs2[2] - 0.04, y2 + h2 / 2))

# Side note beside row 2
ax.text(12.6, y2 + h2 - 0.15,
        "Reported performance", ha="left", va="top", fontsize=12.5,
        fontweight="bold", color=NAVY)
ax.text(12.6, y2 + h2 - 0.65,
        "Cross-validation AUC:\n0.750 (GCN) to 0.829 (TGCN)\n\n"
        "Hold-out AUC:\nup to 0.672 (AdaptGNN)",
        ha="left", va="top", fontsize=10.8, color="#222222", linespacing=1.55)

# Row 3 - web server band
ax.add_patch(
    FancyBboxPatch((0.3, 0.2), 15.9, 2.3, boxstyle="round,pad=0.02,rounding_size=0.2",
                   linewidth=2.2, edgecolor=TEAL, facecolor=TEAL_BG)
)
ax.text(0.6, 2.15, "This web server", ha="left", va="center", fontsize=14.5,
        fontweight="bold", color=TEAL)
steps = [
    ("Input", "SMILES typed in,\nor a batch file\n(CSV / TXT / XLSX)"),
    ("Standardise", "Largest fragment,\nneutralise charges\n(as in training)"),
    ("Graph features", "20 atom + 3 bond\n+ 7 molecular\nfeatures"),
    ("Select ≥ 3 models", "Any 3, 4 or 5 of\nGCN, GAT, GCL,\nAdaptGNN, TGCN"),
    ("Output", "Probability per model,\nmean probability,\nvotes + consensus"),
]
sw, sx0, gap = 2.9, 0.55, 0.28
for i, (t, d) in enumerate(steps):
    x = sx0 + i * (sw + gap)
    ax.add_patch(
        FancyBboxPatch((x, 0.4), sw, 1.4, boxstyle="round,pad=0.02,rounding_size=0.12",
                       linewidth=1.5, edgecolor=TEAL, facecolor="white")
    )
    ax.text(x + sw / 2, 1.6, t, ha="center", va="center", fontsize=11.5,
            fontweight="bold", color=TEAL)
    ax.text(x + sw / 2, 0.97, d, ha="center", va="center", fontsize=9.6,
            color="#222222", linespacing=1.35)
    if i < len(steps) - 1:
        arrow((x + sw + 0.02, 1.1), (x + sw + gap - 0.02, 1.1))

# connector from trained models (step 4) down to the web-server band

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print("wrote", OUT)
