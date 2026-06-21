from __future__ import annotations

import os
import textwrap
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
Q2_INDEX_PATH = ROOT / "outputs" / "tables" / "q2_tag_function" / "q2_tag_function_indices.csv"
Q2_FIG_DIR = ROOT / "outputs" / "q2_tag_function" / "figures"
Q2B_COEF_PATH = (
    ROOT
    / "outputs"
    / "q2b_module_heterogeneity"
    / "models"
    / "q2b_after_trend_coefficients.csv"
)
Q2B_FIG_DIR = ROOT / "outputs" / "q2b_module_heterogeneity" / "figures"

CUTOFF = pd.Timestamp("2022-12-01")
TAG_ORDER = ["c#", "c++", "java", "javascript", "php", "python", "r", "sql"]
CATEGORY_ORDER = ["Data_Query", "Web_App", "Tooling_DevOps", "AI_ML"]

INDEX_SPECS = {
    "activity_index": "Activity Index",
    "complexity_index": "Observable Complexity Index",
    "resolution_strain_index": "Resolution Strain Index",
}

METRIC_COLORS = {
    "activity_index": {"base": "#A3BEFA", "dark": "#2E4780"},
    "complexity_index": {"base": "#F0986E", "dark": "#804126"},
    "resolution_strain_index": {"base": "#F390CA", "dark": "#8A3A6F"},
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
        textwrap.fill(title, 78),
        ha="center",
        va="top",
        fontsize=14,
        fontweight="semibold",
        color=TOKENS["ink"],
    )


def load_q2_indices() -> pd.DataFrame:
    if not Q2_INDEX_PATH.exists():
        raise FileNotFoundError("Run scripts/07_q2_tag_function_analysis.py first.")
    df = pd.read_csv(Q2_INDEX_PATH, parse_dates=["month"])
    required = {
        "month",
        "tag",
        "time_index",
        "post",
        "after_trend",
        "month_num",
        *INDEX_SPECS,
    }
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Q2 index panel is missing columns: {missing}")
    if set(df["tag"]) != set(TAG_ORDER):
        raise ValueError(f"Unexpected Q2 tags: {sorted(df['tag'].unique())}")
    cutoff_rows = df[df["month"] == CUTOFF]
    if not ((cutoff_rows["post"] == 1) & (cutoff_rows["after_trend"] == 0)).all():
        raise ValueError("Q2 cutoff coding must be post=1 and after_trend=0 at 2022-12")
    return df.sort_values(["tag", "month"]).reset_index(drop=True)


def fit_q2_tag_models(df: pd.DataFrame) -> pd.DataFrame:
    fitted_parts: list[pd.DataFrame] = []
    for metric in INDEX_SPECS:
        for tag in TAG_ORDER:
            group = df[(df["tag"] == tag) & df[metric].notna()].copy()
            model = smf.ols(
                f"{metric} ~ time_index + post + after_trend + C(month_num)",
                data=group,
            ).fit()
            group["metric"] = metric
            group["observed"] = group[metric]
            group["fitted"] = model.fittedvalues
            fitted_parts.append(group[["tag", "month", "metric", "observed", "fitted"]])
    return pd.concat(fitted_parts, ignore_index=True)


def plot_q2_segmented_trends(fitted: pd.DataFrame, metric: str, filename: str) -> None:
    use_chart_theme()
    colors = METRIC_COLORS[metric]
    fig, axes = plt.subplots(4, 2, figsize=(12, 13), sharex=True, sharey=True)
    axes = axes.ravel()

    for ax, tag in zip(axes, TAG_ORDER):
        part = fitted[(fitted["metric"] == metric) & (fitted["tag"] == tag)]
        sns.lineplot(
            data=part,
            x="month",
            y="observed",
            ax=ax,
            color=colors["base"],
            linewidth=1.35,
            label="Observed",
        )
        sns.lineplot(
            data=part,
            x="month",
            y="fitted",
            ax=ax,
            color=colors["dark"],
            linewidth=1.1,
            linestyle="--",
            label="Segmented fit",
        )
        ax.axvline(CUTOFF, color=TOKENS["neutral"], linestyle=":", linewidth=1.0)
        ax.axhline(0, color=TOKENS["axis"], linewidth=0.9)
        ax.set_title(tag, fontsize=10, fontweight="semibold", loc="center", pad=16)
        ax.set_xlabel("")
        ax.set_ylabel("Pre-period SD units")
        locator = mdates.AutoDateLocator(minticks=4, maxticks=6)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        sns.despine(ax=ax)

    add_figure_header(fig, f"Q2 {INDEX_SPECS[metric]} by tag")
    fig.subplots_adjust(
        top=0.89,
        left=0.08,
        right=0.98,
        bottom=0.06,
        hspace=0.42,
        wspace=0.18,
    )
    fig.savefig(Q2_FIG_DIR / filename, dpi=240, bbox_inches="tight")
    plt.close(fig)


def load_q2b_after_trend() -> pd.DataFrame:
    if not Q2B_COEF_PATH.exists():
        raise FileNotFoundError("Run scripts/15_q2b_module_heterogeneity.py first.")
    df = pd.read_csv(Q2B_COEF_PATH)
    df = df[
        (df["model_type"] == "single_category_its")
        & (df["category"].isin(CATEGORY_ORDER))
        & (df["metric"].isin(INDEX_SPECS))
    ].copy()
    if len(df) != len(CATEGORY_ORDER) * len(INDEX_SPECS):
        raise ValueError(f"Expected 12 Q2b module estimates, found {len(df)}")
    return df


def plot_q2b_after_trend_comparison(coefficients: pd.DataFrame) -> None:
    use_chart_theme()
    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    x = np.arange(len(CATEGORY_ORDER), dtype=float)
    offsets = {
        "activity_index": -0.18,
        "complexity_index": 0.0,
        "resolution_strain_index": 0.18,
    }

    for metric, offset in offsets.items():
        part = coefficients[coefficients["metric"] == metric].set_index("category").loc[CATEGORY_ORDER]
        color = METRIC_COLORS[metric]
        estimates = part["coef"].to_numpy()
        lower = part["ci_low_95"].to_numpy()
        upper = part["ci_high_95"].to_numpy()
        significant = part["p_value"].to_numpy() < 0.05
        positions = x + offset

        ax.errorbar(
            positions,
            estimates,
            yerr=np.vstack([estimates - lower, upper - estimates]),
            fmt="none",
            ecolor=color["dark"],
            elinewidth=1.2,
            capsize=3,
            zorder=2,
        )
        ax.scatter(
            positions[significant],
            estimates[significant],
            s=54,
            facecolors=color["base"],
            edgecolors=color["dark"],
            linewidths=1.0,
            zorder=3,
        )
        ax.scatter(
            positions[~significant],
            estimates[~significant],
            s=54,
            facecolors=TOKENS["panel"],
            edgecolors=color["dark"],
            linewidths=1.2,
            zorder=3,
        )

    ax.axhline(0, color=TOKENS["ink"], linestyle=":", linewidth=1.0)
    ax.set_xticks(x, [name.replace("_", " ") for name in CATEGORY_ORDER])
    ax.set_ylabel("After-trend coefficient (pre-period SD units per month)")
    ax.set_xlabel("")
    ax.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color=METRIC_COLORS[metric]["dark"],
                markerfacecolor=METRIC_COLORS[metric]["base"],
                markeredgecolor=METRIC_COLORS[metric]["dark"],
                linewidth=1.0,
                label=INDEX_SPECS[metric],
            )
            for metric in INDEX_SPECS
        ]
        + [
            Line2D(
                [0],
                [0],
                marker="o",
                color=TOKENS["neutral"],
                markerfacecolor=TOKENS["panel"],
                markeredgecolor=TOKENS["neutral"],
                linewidth=0,
                label="p ≥ 0.05",
            )
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=4,
        frameon=False,
        fontsize=8.5,
    )
    sns.despine(ax=ax)
    add_figure_header(fig, "Q2b after-trend slope changes by technology module")
    fig.subplots_adjust(top=0.83, left=0.11, right=0.98, bottom=0.12)
    fig.savefig(
        Q2B_FIG_DIR / "q2b_after_trend_module_comparison.png",
        dpi=240,
        bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:
    Q2_FIG_DIR.mkdir(parents=True, exist_ok=True)
    Q2B_FIG_DIR.mkdir(parents=True, exist_ok=True)

    q2 = load_q2_indices()
    fitted = fit_q2_tag_models(q2)
    plot_q2_segmented_trends(fitted, "activity_index", "q2_activity_segmented_trends.png")
    plot_q2_segmented_trends(fitted, "complexity_index", "q2_complexity_segmented_trends.png")
    plot_q2_segmented_trends(
        fitted,
        "resolution_strain_index",
        "q2_resolution_strain_segmented_trends.png",
    )

    q2b_coefficients = load_q2b_after_trend()
    plot_q2b_after_trend_comparison(q2b_coefficients)

    print(f"Saved Q2 segmented-trend figures: {Q2_FIG_DIR}")
    print(f"Saved Q2b coefficient comparison: {Q2B_FIG_DIR / 'q2b_after_trend_module_comparison.png'}")


if __name__ == "__main__":
    main()
