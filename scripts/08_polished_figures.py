from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from utils import FIG_DIR, MODEL_DIR, OUTPUT_DIR, PROCESSED_DIR, setup_matplotlib


CUTOFF = pd.Timestamp("2022-12-01")
Q1_ANALYSIS_DIR = OUTPUT_DIR / "q1_analysis"
Q1_INDEX_PATH = OUTPUT_DIR / "q1_index_pca" / "q1_function_indices.csv"
Q2_INDEX_PATH = OUTPUT_DIR / "tables" / "q2_tag_function" / "q2_tag_function_indices.csv"
QUESTION_SAMPLE_PATH = PROCESSED_DIR / "Q3_question_tag_sample_clean.csv"
EVENT_STUDY_PATH = MODEL_DIR / "event_study_coefficients.csv"
TAG_PANEL_PATH = PROCESSED_DIR / "Q2_tag_month_panel_clean.csv"
BREAKPOINT_GRID_PATH = Q1_ANALYSIS_DIR / "q1_breakpoint_grid.csv"
FUNCTION_BREAKPOINT_GRID_PATH = Q1_ANALYSIS_DIR / "q1_function_index_breakpoint_grid.csv"

TOKENS = {
    "surface": "#FCFCFD",
    "panel": "#FFFFFF",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "axis": "#D7DBE7",
}

BLUE = {"xlight": "#EAF1FE", "light": "#CEDFFE", "base": "#A3BEFA", "mid": "#5477C4", "dark": "#2E4780"}
ORANGE = {"xlight": "#FFEDDE", "light": "#FFBDA1", "base": "#F0986E", "mid": "#CC6F47", "dark": "#804126"}
GOLD = {"xlight": "#FFF4C2", "light": "#FFEA8F", "base": "#FFE15B", "mid": "#B8A037", "dark": "#736422"}
PINK = {"xlight": "#FCDAD6", "light": "#F5BACC", "base": "#F390CA", "mid": "#BD569B", "dark": "#8A3A6F"}


def add_chart_header(fig, ax, title: str, subtitle: str = "", *, title_width: int = 86) -> None:
    title = textwrap.fill(title, width=title_width, break_long_words=False)
    fig.subplots_adjust(top=0.86)
    fig.text(0.5, 0.955, title, ha="center", va="top", fontsize=15, fontweight="bold", color=TOKENS["ink"])


def style_axis(ax, *, y_grid: bool = True) -> None:
    ax.set_facecolor(TOKENS["panel"])
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(TOKENS["axis"])
    ax.spines["bottom"].set_color(TOKENS["axis"])
    ax.tick_params(colors=TOKENS["muted"], labelsize=9)
    if y_grid:
        ax.grid(axis="y", color=TOKENS["grid"], linewidth=0.8, linestyle="-", alpha=0.85)
    ax.set_axisbelow(True)


def add_cutoff(ax, ymin: float | None = None, ymax: float | None = None) -> None:
    ax.axvspan(CUTOFF, pd.Timestamp("2025-12-31"), color=BLUE["xlight"], alpha=0.55, zorder=0)
    ax.axvline(CUTOFF, color=TOKENS["ink"], linestyle=(0, (4, 4)), linewidth=1.1, alpha=0.85)


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(TOKENS["surface"])
    fig.savefig(path, dpi=260, bbox_inches="tight", facecolor=TOKENS["surface"])


def plot_q1_activity(q1: pd.DataFrame) -> None:
    plt = setup_matplotlib()
    df = q1.copy()
    df["month"] = pd.to_datetime(df["month"])

    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    style_axis(ax)
    ax.plot(df["month"], df["question_count"] / 1000, color=BLUE["dark"], linewidth=2.4, label="Questions")
    ax.plot(df["month"], df["answer_post_count"] / 1000, color=ORANGE["mid"], linewidth=2.4, label="Answers")
    add_cutoff(ax)
    ax.set_ylabel("Posts per month, thousands", color=TOKENS["muted"])
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=2,
        frameon=False,
        fontsize=10,
        labelcolor=TOKENS["ink"],
    )
    add_chart_header(
        fig,
        ax,
        "Monthly Stack Overflow activity",
    )
    save(fig, Q1_ANALYSIS_DIR / "q1_main_trends.png")
    save(fig, FIG_DIR / "01_overall_activity.png")
    plt.close(fig)


def plot_q1_indices(q1: pd.DataFrame) -> None:
    plt = setup_matplotlib()
    df = q1.copy()
    df["month"] = pd.to_datetime(df["month"])

    fig, axes = plt.subplots(3, 1, figsize=(11.5, 8.2), sharex=True)
    series = [
        ("Activity index", "activity_index", BLUE["dark"]),
        ("Observable complexity index", "complexity_index", ORANGE["mid"]),
        ("Resolution strain index", "resolution_strain_index", PINK["dark"]),
    ]
    for ax, (label, col, color) in zip(axes, series):
        style_axis(ax)
        ax.plot(df["month"], df[col], linewidth=2.25, color=color, label=label)
        ax.axhline(0, color=TOKENS["ink"], linewidth=0.9, alpha=0.45)
        add_cutoff(ax)
        ax.set_title(label, loc="center", fontsize=10.5, fontweight="bold", color=TOKENS["ink"], pad=14)
        ax.set_ylabel(label, color=TOKENS["muted"], fontsize=9)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.subplots_adjust(hspace=0.28, top=0.82)
    add_chart_header(
        fig,
        axes[0],
        "Platform function indices",
    )
    save(fig, Q1_ANALYSIS_DIR / "q1_quality_complexity_trends.png")
    save(fig, FIG_DIR / "02_complexity_trends.png")
    plt.close(fig)


def diverging_cmap(negative: str, neutral: str, positive: str) -> mcolors.LinearSegmentedColormap:
    return mcolors.LinearSegmentedColormap.from_list("custom_diverging", [negative, neutral, positive], N=256)


def plot_q2_heatmap(df: pd.DataFrame, value_col: str, title: str, subtitle: str, filename: str, *, order_by: str) -> None:
    plt = setup_matplotlib()
    plot_df = df.copy()
    plot_df["month"] = pd.to_datetime(plot_df["month"])
    order = (
        plot_df.groupby("tag")[order_by]
        .mean()
        .sort_values(ascending=True)
        .index.tolist()
    )
    pivot = plot_df.pivot(index="tag", columns="month", values=value_col).loc[order]

    fig, ax = plt.subplots(figsize=(12.5, 5.8))
    vmax = float(np.nanpercentile(np.abs(pivot.to_numpy()), 95))
    vmax = max(2.0, min(12.0, vmax))
    cmap = diverging_cmap(BLUE["dark"], TOKENS["panel"], ORANGE["mid"])
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="nearest")

    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, color=TOKENS["ink"], fontsize=10)
    months = list(pivot.columns)
    tick_idx = [i for i, m in enumerate(months) if pd.Timestamp(m).month == 1]
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([pd.Timestamp(months[i]).year for i in tick_idx], color=TOKENS["muted"], fontsize=9)
    ax.tick_params(length=0)
    for side in ["top", "right", "left", "bottom"]:
        ax.spines[side].set_visible(False)

    cutoff_cols = [i for i, m in enumerate(months) if pd.Timestamp(m) == CUTOFF]
    if cutoff_cols:
        ax.axvline(cutoff_cols[0] - 0.5, color=TOKENS["ink"], linestyle=(0, (4, 4)), linewidth=1.2)

    ax.set_xlabel("")
    ax.set_ylabel("")
    cbar = fig.colorbar(im, ax=ax, fraction=0.026, pad=0.018)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=8, colors=TOKENS["muted"], length=0)
    cbar.set_label("pre-period standardized index", color=TOKENS["muted"], fontsize=9)

    add_chart_header(fig, ax, title, subtitle)
    save(fig, FIG_DIR / filename)
    plt.close(fig)


def plot_tag_question_counts(tag_panel: pd.DataFrame) -> None:
    plt = setup_matplotlib()
    df = tag_panel.copy()
    df["month"] = pd.to_datetime(df["month"])
    tags = sorted(df["tag"].unique())
    fig, axes = plt.subplots(4, 2, figsize=(11.8, 9.0), sharex=True)
    axes = axes.ravel()
    for ax, tag in zip(axes, tags):
        g = df[df["tag"] == tag].sort_values("month")
        style_axis(ax)
        ax.plot(g["month"], g["question_count"], color=BLUE["dark"], linewidth=1.9)
        add_cutoff(ax)
        ax.set_title(tag, loc="center", fontsize=11, fontweight="bold", color=TOKENS["ink"], pad=14)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for ax in axes[len(tags):]:
        ax.axis("off")
    fig.subplots_adjust(hspace=0.42, wspace=0.18, top=0.88)
    add_chart_header(fig, axes[0], "Monthly question counts by tag")
    save(fig, FIG_DIR / "03_tag_question_counts.png")
    plt.close(fig)


def plot_pre_post_boxplot(qs: pd.DataFrame, value_col: str, title: str, subtitle: str, filename: str, ylabel: str) -> None:
    plt = setup_matplotlib()
    df = qs.dropna(subset=[value_col, "post"]).copy()
    pre = df.loc[df["post"] == 0, value_col].to_numpy()
    post = df.loc[df["post"] == 1, value_col].to_numpy()

    fig, ax = plt.subplots(figsize=(7.8, 5.8))
    style_axis(ax)
    bp = ax.boxplot(
        [pre, post],
        tick_labels=["Pre", "Post"],
        patch_artist=True,
        showfliers=False,
        widths=0.52,
        medianprops={"color": TOKENS["ink"], "linewidth": 1.4},
        whiskerprops={"color": TOKENS["muted"], "linewidth": 1.0},
        capprops={"color": TOKENS["muted"], "linewidth": 1.0},
        boxprops={"edgecolor": TOKENS["axis"], "linewidth": 1.0},
    )
    for patch, color in zip(bp["boxes"], [BLUE["light"], ORANGE["light"]]):
        patch.set_facecolor(color)
        patch.set_alpha(0.82)

    means = [np.nanmean(pre), np.nanmean(post)]
    ax.scatter([1, 2], means, marker="D", s=46, color=[BLUE["dark"], ORANGE["mid"]], zorder=4)
    ax.set_ylabel(ylabel, color=TOKENS["muted"])
    ax.set_xlabel("")
    add_chart_header(fig, ax, title, subtitle)
    save(fig, FIG_DIR / filename)
    plt.close(fig)


def plot_all_pre_post_boxplots(qs: pd.DataFrame) -> None:
    specs = [
        (
            "log_body_length",
            "Question body length",
            "",
            "04_pre_post_log_body_length_boxplot.png",
            "Log body length",
        ),
        (
            "code_block_count",
            "Code block count",
            "",
            "04_pre_post_code_block_count_boxplot.png",
            "Code block count",
        ),
        (
            "title_length",
            "Question title length",
            "",
            "04_pre_post_title_length_boxplot.png",
            "Title length",
        ),
        (
            "answer_count_snapshot",
            "Answer count snapshot",
            "",
            "04_pre_post_answer_count_snapshot_boxplot.png",
            "Answer count snapshot",
        ),
    ]
    for value_col, title, subtitle, filename, ylabel in specs:
        if value_col in qs.columns:
            plot_pre_post_boxplot(qs, value_col, title, subtitle, filename, ylabel)


def readable_dep_var(dep_var: str) -> tuple[str, str]:
    labels = {
        "log_question_count": ("Monthly question count", ""),
        "log_answer_post_count": ("Monthly answer post count", ""),
        "avg_body_length": ("Average body length", ""),
        "avg_code_block_count": ("Average code block count", ""),
        "accepted_rate_optional": ("Accepted-answer rate", ""),
    }
    return labels.get(dep_var, (dep_var.replace("_", " ").title(), ""))


def plot_event_study_points(coefs: pd.DataFrame, dep_var: str) -> None:
    plt = setup_matplotlib()
    g = coefs[coefs["dep_var"] == dep_var].copy().sort_values("event_time")
    if g.empty:
        return
    title, subtitle = readable_dep_var(dep_var)
    g["lo"] = g["coef"] - 1.96 * g["std_err"]
    g["hi"] = g["coef"] + 1.96 * g["std_err"]

    fig, ax = plt.subplots(figsize=(9.4, 5.8))
    style_axis(ax)
    ax.axhline(0, color=TOKENS["ink"], linewidth=1.0, alpha=0.55)
    ax.axvspan(0, g["event_time"].max(), color=BLUE["xlight"], alpha=0.55, zorder=0)
    ax.axvline(0, color=TOKENS["ink"], linestyle=(0, (4, 4)), linewidth=1.1, alpha=0.85)
    ax.vlines(g["event_time"], g["lo"], g["hi"], color=BLUE["light"], linewidth=1.2, alpha=0.9)
    ax.scatter(g["event_time"], g["coef"], s=26, color=BLUE["dark"], edgecolors=TOKENS["panel"], linewidths=0.7, zorder=3)
    ax.plot(g["event_time"], g["coef"], color=BLUE["mid"], linewidth=1.1, alpha=0.55, zorder=2)
    ax.set_xlabel("Months relative to 2022-12", color=TOKENS["muted"])
    ax.set_ylabel("Coefficient relative to month -1", color=TOKENS["muted"])
    ax.xaxis.set_major_locator(mticker.MultipleLocator(12))
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(6))
    add_chart_header(fig, ax, title, subtitle)
    safe_name = dep_var.replace("/", "_").replace(" ", "_")
    save(fig, FIG_DIR / f"05_event_study_{safe_name}.png")
    plt.close(fig)


def plot_all_event_studies(coefs: pd.DataFrame) -> None:
    for dep_var in [
        "log_question_count",
        "log_answer_post_count",
        "avg_body_length",
        "avg_code_block_count",
        "accepted_rate_optional",
    ]:
        plot_event_study_points(coefs, dep_var)


def plot_breakpoint_aic_curves(grid: pd.DataFrame) -> None:
    plt = setup_matplotlib()
    df = grid.copy()
    df["break_month"] = pd.to_datetime(df["break_month"])
    sample = "through_2024" if "through_2024" in set(df["sample"]) else df["sample"].iloc[0]
    outcomes = [
        ("question_count", "Question count", BLUE["dark"]),
        ("answer_post_count", "Answer post count", ORANGE["mid"]),
        ("avg_body_length", "Average body length", PINK["dark"]),
        ("avg_code_block_count", "Average code blocks", GOLD["dark"]),
    ]
    available = [(outcome, label, color) for outcome, label, color in outcomes if outcome in set(df["outcome"])]
    if not available:
        return

    fig, axes = plt.subplots(len(available), 1, figsize=(11.5, 2.35 * len(available) + 1.2), sharex=True)
    if len(available) == 1:
        axes = [axes]
    for ax, (outcome, label, color) in zip(axes, available):
        g = df[(df["sample"] == sample) & (df["outcome"] == outcome)].sort_values("break_month")
        if g.empty:
            continue
        best = g.loc[g["aic"].idxmin()]
        style_axis(ax)
        ax.plot(g["break_month"], g["aic"], color=color, linewidth=2.15)
        ax.axvline(CUTOFF, color=TOKENS["ink"], linestyle=(0, (4, 4)), linewidth=1.0, alpha=0.75)
        ax.scatter([best["break_month"]], [best["aic"]], color=color, edgecolors=TOKENS["panel"], linewidths=0.8, s=48, zorder=4)
        ax.annotate(
            best["break_month"].strftime("%Y-%m"),
            xy=(best["break_month"], best["aic"]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=TOKENS["ink"],
            clip_on=False,
        )
        ax.set_title(f"{label} breakpoint AIC", loc="center", fontsize=10.5, fontweight="bold", color=TOKENS["ink"], pad=14)
        ax.set_ylabel("AIC", color=TOKENS["muted"], fontsize=9)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlabel("Candidate breakpoint month", color=TOKENS["muted"])
    fig.subplots_adjust(hspace=0.30, top=0.86)
    add_chart_header(fig, axes[0], "Breakpoint search by AIC")
    save(fig, Q1_ANALYSIS_DIR / "q1_breakpoint_aic_curves.png")
    save(fig, FIG_DIR / "08_breakpoint_aic_curves.png")
    plt.close(fig)


def plot_function_breakpoint_aic_curves(grid: pd.DataFrame) -> None:
    plt = setup_matplotlib()
    df = grid.copy()
    df["break_month"] = pd.to_datetime(df["break_month"])
    sample = "through_2024" if "through_2024" in set(df["sample"]) else df["sample"].iloc[0]
    indices = [
        ("activity_index", "Activity Index", BLUE["dark"]),
        ("complexity_index", "Observable Complexity Index", ORANGE["mid"]),
        ("resolution_strain_index", "Resolution Strain Index", PINK["dark"]),
    ]
    fig, axes = plt.subplots(len(indices), 1, figsize=(11.5, 7.8), sharex=True)
    for ax, (index, label, color) in zip(axes, indices):
        g = df[(df["sample"] == sample) & (df["index"] == index)].sort_values("break_month")
        if g.empty:
            continue
        best = g.loc[g["aic"].idxmin()]
        style_axis(ax)
        ax.plot(g["break_month"], g["aic"], color=color, linewidth=2.15)
        ax.axvline(CUTOFF, color=TOKENS["ink"], linestyle=(0, (4, 4)), linewidth=1.0, alpha=0.75)
        ax.scatter([best["break_month"]], [best["aic"]], color=color, edgecolors=TOKENS["panel"], linewidths=0.8, s=48, zorder=4)
        ax.annotate(
            best["break_month"].strftime("%Y-%m"),
            xy=(best["break_month"], best["aic"]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=TOKENS["ink"],
            clip_on=False,
        )
        ax.set_title(f"{label} breakpoint AIC", loc="center", fontsize=10.5, fontweight="bold", color=TOKENS["ink"], pad=14)
        ax.set_ylabel("AIC", color=TOKENS["muted"], fontsize=9)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlabel("Candidate breakpoint month", color=TOKENS["muted"])
    fig.subplots_adjust(hspace=0.34, top=0.86)
    add_chart_header(fig, axes[0], "Function-index breakpoint search by AIC")
    save(fig, Q1_ANALYSIS_DIR / "q1_function_index_breakpoint_aic_curves.png")
    save(fig, FIG_DIR / "09_function_index_breakpoint_aic_curves.png")
    plt.close(fig)


def main() -> None:
    q1 = pd.read_csv(Q1_INDEX_PATH)
    q2 = pd.read_csv(Q2_INDEX_PATH)
    tag_panel = pd.read_csv(TAG_PANEL_PATH) if TAG_PANEL_PATH.exists() else None
    qs = pd.read_csv(QUESTION_SAMPLE_PATH) if QUESTION_SAMPLE_PATH.exists() else None
    event_coefs = pd.read_csv(EVENT_STUDY_PATH) if EVENT_STUDY_PATH.exists() else None
    breakpoint_grid = pd.read_csv(BREAKPOINT_GRID_PATH) if BREAKPOINT_GRID_PATH.exists() else None
    function_breakpoint_grid = pd.read_csv(FUNCTION_BREAKPOINT_GRID_PATH) if FUNCTION_BREAKPOINT_GRID_PATH.exists() else None

    plot_q1_activity(q1)
    plot_q1_indices(q1)
    if tag_panel is not None:
        plot_tag_question_counts(tag_panel)
    if qs is not None:
        plot_all_pre_post_boxplots(qs)
    if event_coefs is not None:
        plot_all_event_studies(event_coefs)
    if breakpoint_grid is not None:
        plot_breakpoint_aic_curves(breakpoint_grid)
    if function_breakpoint_grid is not None:
        plot_function_breakpoint_aic_curves(function_breakpoint_grid)
    plot_q2_heatmap(
        q2,
        "activity_index",
        "Tag activity index",
        "",
        "05_tag_activity_heatmap.png",
        order_by="activity_index",
    )
    plot_q2_heatmap(
        q2,
        "complexity_index",
        "Tag observable complexity index",
        "",
        "06_tag_complexity_heatmap.png",
        order_by="complexity_index",
    )
    plot_q2_heatmap(
        q2,
        "resolution_strain_index",
        "Tag resolution strain index",
        "",
        "07_tag_strain_heatmap.png",
        order_by="resolution_strain_index",
    )
    print("Polished figures saved.")


if __name__ == "__main__":
    main()
