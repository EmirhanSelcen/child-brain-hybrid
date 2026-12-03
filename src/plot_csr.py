"""Figures for the CSR-Fusion report, read from reports/csr_fusion/.

    python src/plot_csr.py            # Turkish labels -> figures/
    python src/plot_csr.py --lang en  # English labels -> figures_en/
    python src/plot_csr.py --lang paper  # English labels, no titles (captions live in the paper) -> figures_paper/
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from csr_fusion import ALPHA_GRID, OUTPUT

MODEL_KEYS = ["mri_only", "baseline_stacking", "early_fusion", "cognition_only", "residual_alpha1", "csr_fusion", "csr_age"]
TEXT = {
    "tr": {
        "folder": "figures",
        "models": ["Sadece MRI", "Stacking (baseline)", "Early fusion", "Sadece biliş", "Artık füzyonu (α=1)", "CSR-Fusion", "CSR-Fusion + α(yaş)"],
        "set": "Set",
        "fig1_y": "Dışarıda tutulan sette R²",
        "fig1_title": "Şekil 1. Her veri seti için tahmin başarısı (çizgi = 6 setin ortalaması)",
        "held_out": "Set {} dışarıda",
        "fig2_x": "α (MRI düzeltmesinin ağırlığı)",
        "fig2_y": "İç amaç fonksiyonu J(α)",
        "fig2_title": "Şekil 2. İç LOSO'da α seçimi (nokta = seçilen α)",
        "residual": "Artık füzyonu (α=1)",
        "observed": "gözlenen",
        "fig3_x": "Ortalama ΔR² (model − sadece biliş)",
        "fig3_y": "Permütasyon sayısı",
        "fig3_title": "Şekil 3. MRI satırları set içinde karıştırıldığında beklenen dağılım",
        "fig4_left": "Artık füzyonu (α=1) − biliş",
        "fig4_right": "CSR-Fusion − biliş",
        "pooled": "Havuzlanmış (RE)",
        "fig4_title": "Şekil 4. MRI düzeltmesinin set bazında katkısı ve rastgele etkiler meta-analizi",
    },
    "en": {
        "folder": "figures_en",
        "models": ["MRI only", "Stacking (baseline)", "Early fusion", "Cognition only", "Residual fusion (α=1)", "CSR-Fusion", "CSR-Fusion + α(age)"],
        "set": "Set",
        "fig1_y": "R² in the held-out set",
        "fig1_title": "Figure 1. Prediction performance per held-out cohort (bar = mean of 6 cohorts)",
        "held_out": "Set {} held out",
        "fig2_x": "α (weight of the MRI correction)",
        "fig2_y": "Inner objective J(α)",
        "fig2_title": "Figure 2. Selection of α in the inner LOSO loop (dot = selected α)",
        "residual": "Residual fusion (α=1)",
        "observed": "observed",
        "fig3_x": "Mean ΔR² (model − cognition only)",
        "fig3_y": "Number of permutations",
        "fig3_title": "Figure 3. Null distribution when MRI rows are permuted within cohorts",
        "fig4_left": "Residual fusion (α=1) − cognition",
        "fig4_right": "CSR-Fusion − cognition",
        "pooled": "Pooled (RE)",
        "fig4_title": "Figure 4. Per-cohort contribution of the MRI correction and random-effects meta-analysis",
    },
}
# The paper calls the six datasets "cohorts".
TEXT["paper"] = {
    **TEXT["en"],
    **{k: "" for k in TEXT["en"] if k.endswith("_title")},
    "folder": "figures_paper",
    "set": "Cohort",
    "fig1_y": "R² in the held-out cohort",
    "held_out": "Cohort {} held out",
}
SET_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]
INK, MUTED, ACCENT = "#1f2328", "#8c959f", "#0072B2"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def per_set_r2(metrics: pd.DataFrame, text: dict, folder) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sets = sorted(metrics["set"].unique())
    for i, model in enumerate(MODEL_KEYS):
        rows = metrics[metrics["model"] == model].set_index("set").loc[sets]
        jitter = np.linspace(-0.18, 0.18, len(sets))
        for j, set_id in enumerate(sets):
            ax.scatter(i + jitter[j], rows.loc[set_id, "r2"], s=22, color=SET_COLORS[j], zorder=3,
                       label=f"{text['set']} {set_id}" if i == 0 else None)
        ax.hlines(rows["r2"].mean(), i - 0.28, i + 0.28, color=INK, lw=2, zorder=4)
    ax.axhline(0, color=MUTED, lw=0.8, ls="--")
    ax.set_xticks(range(len(MODEL_KEYS)), text["models"], rotation=25, ha="right")
    ax.set_ylabel(text["fig1_y"])
    if text["fig1_title"]:
        ax.set_title(text["fig1_title"], loc="left", fontsize=10)
    ax.legend(ncol=6, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.52))
    fig.savefig(folder / "fig1_per_set_r2.png")
    plt.close(fig)


def objective_curves(report: dict, text: dict, folder) -> None:
    curves = report["primary_inner_objective_curve"]["per_held_out_set"]
    chosen = report["chosen_alpha_per_held_out_set"]["csr_fusion"]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for j, (set_id, curve) in enumerate(sorted(curves.items(), key=lambda kv: int(kv[0]))):
        ax.plot(ALPHA_GRID, curve, color=SET_COLORS[j], lw=1.6, label=text["held_out"].format(set_id))
        alpha = chosen[set_id][0]
        ax.scatter(alpha, curve[int(round(alpha * 100))], color=SET_COLORS[j], s=30, zorder=3, edgecolor="white")
    ax.axhline(0, color=MUTED, lw=0.8, ls="--")
    ax.set_xlabel(text["fig2_x"])
    ax.set_ylabel(text["fig2_y"])
    if text["fig2_title"]:
        ax.set_title(text["fig2_title"], loc="left", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    fig.savefig(folder / "fig2_alpha_objective.png")
    plt.close(fig)


def permutation_null(report: dict, text: dict, folder) -> None:
    tests = report["permutation_test"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, (name, title) in zip(axes, [("residual_alpha1", text["residual"]), ("csr_fusion", "CSR-Fusion")]):
        result = tests[name]
        ax.hist(result["null_values"], bins=40, color=MUTED, edgecolor="white")
        ax.axvline(result["observed_mean_delta_r2"], color=ACCENT, lw=2)
        ax.set_title(
            f"{title}\n{text['observed']} ΔR² = {result['observed_mean_delta_r2']:+.4f}, p = {result['p_value_one_sided']:.3f}",
            fontsize=9, loc="left",
        )
        ax.set_xlabel(text["fig3_x"])
    axes[0].set_ylabel(text["fig3_y"])
    if text["fig3_title"]:
        fig.suptitle(text["fig3_title"], x=0.01, y=1.08, ha="left", fontsize=10)
    fig.savefig(folder / "fig3_permutation_null.png")
    plt.close(fig)


def forest(report: dict, text: dict, folder) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    panels = [("residual_alpha1_vs_cognition_only", text["fig4_left"]), ("csr_fusion_vs_cognition_only", text["fig4_right"])]
    for ax, (key, title) in zip(axes, panels):
        comparison = report["comparisons"][key]
        per_set = comparison["delta_r2_per_set"]
        labels = [f"{text['set']} {s}" for s in per_set] + [text["pooled"]]
        values = list(per_set.values()) + [comparison["meta_random_effects_delta_r2"]]
        y = np.arange(len(labels))[::-1]
        ax.scatter(values[:-1], y[:-1], color=SET_COLORS[: len(per_set)], s=30, zorder=3)
        low, high = comparison["meta_ci95"]
        ax.errorbar(values[-1], y[-1], xerr=[[values[-1] - low], [high - values[-1]]], fmt="D", color=INK, capsize=3)
        ax.axvline(0, color=MUTED, lw=0.8, ls="--")
        ax.set_yticks(y, labels)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlabel("ΔR²")
    if text["fig4_title"]:
        fig.suptitle(text["fig4_title"], x=0.01, y=1.04, ha="left", fontsize=10)
    fig.savefig(folder / "fig4_delta_r2_forest.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=sorted(TEXT), default="tr")
    text = TEXT[parser.parse_args().lang]

    folder = OUTPUT / text["folder"]
    folder.mkdir(parents=True, exist_ok=True)
    report = json.loads((OUTPUT / "csr_report.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(OUTPUT / "per_set_metrics.csv")
    per_set_r2(metrics, text, folder)
    objective_curves(report, text, folder)
    permutation_null(report, text, folder)
    forest(report, text, folder)
    print(f"figures written to {folder}")


if __name__ == "__main__":
    main()
