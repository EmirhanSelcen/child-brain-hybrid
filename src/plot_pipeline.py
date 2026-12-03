"""Schematic of the CSR-Fusion pipeline for the paper (reports/csr_fusion/figures_paper/fig0_pipeline.png)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from csr_fusion import OUTPUT

INK, MUTED = "#1f2328", "#57606a"
COG, MRI, CAL, OUT = "#DCEBF7", "#FBE3D1", "#E3F1E4", "#EDE7F6"


def box(ax, x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=color, edgecolor=MUTED, linewidth=1))
    ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top", fontsize=9.5, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h - 0.48, body, ha="center", va="top", fontsize=8, color=INK, linespacing=1.35)


def arrow(ax, start, end, text=None):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12, color=MUTED, linewidth=1.2))
    if text:
        ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.1, text, ha="center", fontsize=7.5, color=MUTED)


def main() -> None:
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    box(ax, 0.1, 2.75, 2.2, 1.6, "Cognitive features",
        "age, sex, reading,\nnumber comparison,\nmatrices, vocabulary", COG)
    box(ax, 0.1, 0.35, 2.2, 1.6, "MRI features",
        "7 ROI grey-matter volumes\nresidualized for\nage, sex and TIV", MRI)
    box(ax, 2.9, 2.75, 2.3, 1.6, "Stage 1: f_c",
        "ridge + random forest\n→ cognitive prediction ŷ_c\nout-of-fold residual\nr = y − ŷ_c", COG)
    box(ax, 2.9, 0.35, 2.3, 1.6, "Stage 2: f_m",
        "ridge regression\ntrained on residual r\n→ MRI correction r̂", MRI)
    box(ax, 5.8, 1.45, 2.0, 1.7, "Stability calibration",
        "inner leave-one-\ncohort-out loop\nα* = argmin J(α)\nharm-averse objective", CAL)
    box(ax, 8.3, 1.45, 1.6, 1.7, "Prediction",
        "ŷ = ŷ_c + α* · r̂\n\nevaluated on the\nheld-out cohort", OUT)

    arrow(ax, (2.3, 3.55), (2.9, 3.55))
    arrow(ax, (2.3, 1.15), (2.9, 1.15))
    arrow(ax, (4.05, 2.75), (4.05, 1.95), "r")
    arrow(ax, (5.2, 3.3), (5.8, 2.75), "ŷ_c")
    arrow(ax, (5.2, 1.0), (5.8, 1.75), "r̂")
    arrow(ax, (7.8, 2.3), (8.3, 2.3), "α*")
    ax.text(5, 4.5, "Outer loop: each of the six cohorts is held out once; all fitting uses the other five",
            ha="center", va="top", fontsize=8.5, color=MUTED, style="italic")

    folder = OUTPUT / "figures_paper"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "fig0_pipeline.png", dpi=200, bbox_inches="tight")
    print(f"written {folder / 'fig0_pipeline.png'}")


if __name__ == "__main__":
    main()
