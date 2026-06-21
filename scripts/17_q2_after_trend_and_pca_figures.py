from __future__ import annotations

import os
import textwrap
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]

Q2_MODEL_PATH = ROOT / "outputs" / "models" / "q2_tag_function" / "q2_tag_panel_coefficients.csv"
Q2_OUTPUT_DIR = ROOT / "outputs" / "q2_tag_function"
Q2_FIG_DIR = Q2_OUTPUT_DIR / "figures"
Q2_TABLE_DIR = Q2_OUTPUT_DIR / "tables"

PCA_OUTPUT_DIR = ROOT / "outputs" / "q1_index_pca"
PCA_FIG_DIR = PCA_OUTPUT_DIR / "figures"
PCA_LOADING_PATH = PCA_OUTPUT_DIR / "q1_pca_loadings.csv"
PCA_CORRELATION_PATH = PCA_OUTPUT_DIR / "q1_index_pca_correlations.csv"
PCA_VARIANCE_PATH = PCA_OUTPUT_DIR / "q1_pca_explained_variance.csv"

TAG_ORDER = ["python", "javascript", "java", "c#", "c++", "sql", "r", "php"]
METRIC_ORDER = ["activity_index", "complexity_index", "resolution_strain_index"]
METRIC_LABELS = {
    "activity_index": "Activity",
    "complexity_index": "Complexity",
    "resolution_strain_index": "Resolution Strain",
}
METRIC_COLORS = {
    "activity_index": {"base": "#A3BEFA", "dark": "#2E4780"},
    "complexity_index": {"base": "#F0986E", "dark": "#804126"},
    "resolution_strain_index": {"base": "#F390CA", "dark": "#8A3A6F"},
}

PCA_BLOCKS = ["activity", "complexity", "strain"]
PCA_BLOCK_LABELS = {
    "activity": "Activity",
    "complexity": "Complexity",
    "strain": "Resolution Strain",
}
PCA_PC1_COLUMNS = {
    "activity": "activity_pc1",
    "complexity": "complexity_pc1",
    "strain": "strain_pc1",
}
COMPONENT_LABELS = {
    "z_log_question_count": "Log question count",
    "z_log_answer_post_count": "Log answer-post count",
    "z_log_avg_body_length": "Log body length",
    "z_log_avg_code_block_count": "Log code-block count",
    "z_avg_tag_count": "Tag count",
    "z_acceptance_pressure": "Acceptance pressure",
    "z_answer_activity": "Answer activity",
    "z_closure_pressure": "Closure pressure",
    "z_interaction_discussion_unresolved": "Discussion unresolved interaction",
}

TOKENS = {
    "surface": "#FCFCFD",
    "panel": "#FFFFFF",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "axis": "#D7DBE7",
    "neutral": "#7A828F",
}


def use_chart_theme() -> None:
    sns.set_theme(
        style="whitegrid",
        rc={
            "figure.facecolor": TOKENS["surface"],
            "savefig.facecolor": TOKENS["surface"],
            "axes.facecolor": TOKENS["panel"],
            "axes.edgecolor": TOKENS["axis"],
            "axes.labelcolor": TOKENS["ink"],
            "axes.titlecolor": TOKENS["ink"],
            "grid.color": TOKENS["grid"],
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.family": "DejaVu Sans",
        },
    )


def add_figure_header(fig, title: str) -> None:
    fig.text(
        0.5,
        0.975,
        textwrap.fill(title, width=82),
        ha="center",
        va="top",
        fontsize=14,
        fontweight="semibold",
        color=TOKENS["ink"],
    )


def significance_label(p_value: float) -> str:
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


def prepare_q2_after_trend_table() -> pd.DataFrame:
    if not Q2_MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing existing Q2 model table: {Q2_MODEL_PATH}")
    raw = pd.read_csv(Q2_MODEL_PATH)
    required = {"model", "tag", "dep_var", "term", "coef", "std_err", "p_value", "nobs", "rsquared"}
    missing = sorted(required.difference(raw.columns))
    if missing:
        raise ValueError(f"Q2 coefficient table is missing columns: {missing}")

    out = raw[
        (raw["model"] == "tag_its")
        & (raw["term"] == "after_trend")
        & (raw["tag"].isin(TAG_ORDER))
        & (raw["dep_var"].isin(METRIC_ORDER))
    ].copy()
    if len(out) != len(TAG_ORDER) * len(METRIC_ORDER):
        raise ValueError(f"Expected 24 Q2 single-tag after_trend rows, found {len(out)}")

    out = out.rename(columns={"dep_var": "metric"})
    out["metric_label"] = out["metric"].map(METRIC_LABELS)
    out["ci_low_95"] = out["coef"] - 1.96 * out["std_err"]
    out["ci_high_95"] = out["coef"] + 1.96 * out["std_err"]
    out["significant_05"] = out["p_value"] < 0.05
    out["significance"] = out["p_value"].map(significance_label)
    out["tag_order"] = out["tag"].map({tag: i for i, tag in enumerate(TAG_ORDER)})
    out["metric_order"] = out["metric"].map({metric: i for i, metric in enumerate(METRIC_ORDER)})
    out = out.sort_values(["metric_order", "tag_order"]).reset_index(drop=True)

    columns = [
        "tag",
        "metric",
        "metric_label",
        "term",
        "coef",
        "std_err",
        "ci_low_95",
        "ci_high_95",
        "p_value",
        "significant_05",
        "significance",
        "nobs",
        "rsquared",
        "model",
    ]
    return out[columns]


def plot_q2_after_trend_comparison(coefficients: pd.DataFrame) -> None:
    use_chart_theme()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 6.4), sharey=True)
    y = np.arange(len(TAG_ORDER))

    for ax, metric in zip(axes, METRIC_ORDER):
        part = coefficients[coefficients["metric"] == metric].set_index("tag").loc[TAG_ORDER]
        color = METRIC_COLORS[metric]
        estimates = part["coef"].to_numpy()
        lower = part["ci_low_95"].to_numpy()
        upper = part["ci_high_95"].to_numpy()
        significant = part["significant_05"].to_numpy(dtype=bool)

        ax.errorbar(
            estimates,
            y,
            xerr=np.vstack([estimates - lower, upper - estimates]),
            fmt="none",
            ecolor=color["dark"],
            elinewidth=1.2,
            capsize=3,
            zorder=2,
        )
        ax.scatter(
            estimates[significant],
            y[significant],
            s=54,
            facecolors=color["base"],
            edgecolors=color["dark"],
            linewidths=1.0,
            zorder=3,
        )
        ax.scatter(
            estimates[~significant],
            y[~significant],
            s=54,
            facecolors=TOKENS["panel"],
            edgecolors=color["dark"],
            linewidths=1.2,
            zorder=3,
        )
        ax.axvline(0, color=TOKENS["ink"], linestyle=":", linewidth=1.0)
        ax.set_title(METRIC_LABELS[metric], fontsize=10.5, fontweight="semibold", loc="center", pad=16)
        ax.set_xlabel("After-trend coefficient")
        ax.set_yticks(y, TAG_ORDER)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        sns.despine(ax=ax)

    axes[0].set_ylabel("Tag")
    axes[-1].legend(
        handles=[
            Line2D(
                [0], [0], marker="o", color=TOKENS["neutral"],
                markerfacecolor="#A3BEFA", markeredgecolor=TOKENS["neutral"],
                linewidth=0, label="p < 0.05",
            ),
            Line2D(
                [0], [0], marker="o", color=TOKENS["neutral"],
                markerfacecolor=TOKENS["panel"], markeredgecolor=TOKENS["neutral"],
                linewidth=0, label="p ≥ 0.05",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=2,
        frameon=False,
        fontsize=8.5,
    )
    add_figure_header(fig, "Q2 post-period after-trend coefficients by tag")
    fig.subplots_adjust(top=0.80, left=0.09, right=0.98, bottom=0.12, wspace=0.22)
    fig.savefig(Q2_FIG_DIR / "q2_after_trend_tag_comparison.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def load_pca_outputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    for path in [PCA_LOADING_PATH, PCA_CORRELATION_PATH, PCA_VARIANCE_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Missing existing PCA output: {path}")
    loadings = pd.read_csv(PCA_LOADING_PATH)
    correlations = pd.read_csv(PCA_CORRELATION_PATH)
    variance = pd.read_csv(PCA_VARIANCE_PATH)
    return loadings, correlations, variance


def prepare_pc1_loading_matrix(loadings: pd.DataFrame) -> pd.DataFrame:
    components = []
    for block in PCA_BLOCKS:
        components.extend(loadings.loc[loadings["pca_block"] == block, "component"].tolist())
    component_order = list(dict.fromkeys(components))

    matrix = pd.DataFrame(index=PCA_BLOCKS, columns=component_order, dtype=float)
    for block in PCA_BLOCKS:
        pc_col = PCA_PC1_COLUMNS[block]
        part = loadings[loadings["pca_block"] == block].set_index("component")
        matrix.loc[block, part.index] = part[pc_col]
    matrix.index = [PCA_BLOCK_LABELS[block] for block in matrix.index]
    matrix.columns = [COMPONENT_LABELS.get(component, component) for component in matrix.columns]
    return matrix


def pc1_variance_labels(variance: pd.DataFrame) -> dict[str, str]:
    labels = {}
    for block in PCA_BLOCKS:
        pc = PCA_PC1_COLUMNS[block]
        row = variance[(variance["pca_block"] == block) & (variance["pc"] == pc)]
        if row.empty:
            raise ValueError(f"Missing explained variance for {block} PC1")
        ratio = float(row.iloc[0]["explained_variance_ratio"])
        labels[PCA_BLOCK_LABELS[block]] = f"{PCA_BLOCK_LABELS[block]}\nPC1 variance: {ratio:.1%}"
    return labels


def plot_pc1_loadings_heatmap(loadings: pd.DataFrame, variance: pd.DataFrame) -> None:
    use_chart_theme()
    matrix = prepare_pc1_loading_matrix(loadings)
    variance_labels = pc1_variance_labels(variance)
    matrix.index = [variance_labels[index] for index in matrix.index]

    fig, ax = plt.subplots(figsize=(14, 4.8))
    cmap = sns.diverging_palette(240, 20, as_cmap=True)
    sns.heatmap(
        matrix,
        mask=matrix.isna(),
        cmap=cmap,
        center=0,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        linewidths=1.0,
        linecolor=TOKENS["panel"],
        cbar_kws={"label": "PC1 loading", "shrink": 0.82},
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=28, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    add_figure_header(fig, "PCA PC1 loadings of hand-built index components")
    fig.subplots_adjust(top=0.80, left=0.13, right=0.97, bottom=0.28)
    fig.savefig(PCA_FIG_DIR / "pca_pc1_loadings_heatmap.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_manual_vs_pca_correlation(correlations: pd.DataFrame) -> None:
    use_chart_theme()
    required = {"index", "pc1", "correlation"}
    missing = sorted(required.difference(correlations.columns))
    if missing:
        raise ValueError(f"PCA correlation table is missing columns: {missing}")

    plot_df = correlations[correlations["index"].isin(METRIC_ORDER)].copy()
    if len(plot_df) != len(METRIC_ORDER):
        raise ValueError(f"Expected three manual-index correlations, found {len(plot_df)}")
    plot_df["metric_order"] = plot_df["index"].map({metric: i for i, metric in enumerate(METRIC_ORDER)})
    plot_df = plot_df.sort_values("metric_order")
    labels = [METRIC_LABELS[metric] for metric in plot_df["index"]]
    colors = [METRIC_COLORS[metric]["base"] for metric in plot_df["index"]]
    edges = [METRIC_COLORS[metric]["dark"] for metric in plot_df["index"]]

    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    bars = ax.bar(
        labels,
        plot_df["correlation"],
        color=colors,
        edgecolor=edges,
        linewidth=1.0,
        width=0.58,
    )
    for bar, value in zip(bars, plot_df["correlation"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.018,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="semibold",
            color=TOKENS["ink"],
        )
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Correlation with PCA PC1")
    ax.set_xlabel("")
    ax.grid(axis="x", visible=False)
    sns.despine(ax=ax)
    add_figure_header(fig, "PCA validation of hand-built indices")
    fig.subplots_adjust(top=0.82, left=0.12, right=0.98, bottom=0.14)
    fig.savefig(PCA_FIG_DIR / "manual_vs_pca_correlation.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    for path in [Q2_FIG_DIR, Q2_TABLE_DIR, PCA_FIG_DIR]:
        path.mkdir(parents=True, exist_ok=True)

    q2_coefficients = prepare_q2_after_trend_table()
    q2_coefficients.to_csv(Q2_TABLE_DIR / "q2_after_trend_tag_comparison.csv", index=False)
    plot_q2_after_trend_comparison(q2_coefficients)

    loadings, correlations, variance = load_pca_outputs()
    plot_pc1_loadings_heatmap(loadings, variance)
    plot_manual_vs_pca_correlation(correlations)

    print(f"Saved Q2 comparison table: {Q2_TABLE_DIR / 'q2_after_trend_tag_comparison.csv'}")
    print(f"Saved Q2 coefficient figure: {Q2_FIG_DIR / 'q2_after_trend_tag_comparison.png'}")
    print(f"Saved PCA figures: {PCA_FIG_DIR}")


if __name__ == "__main__":
    main()
