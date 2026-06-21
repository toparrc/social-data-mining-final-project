from __future__ import annotations

import os
import warnings
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import patsy
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.special import expit
from scipy.stats import gaussian_kde, mannwhitneyu, norm
from statsmodels.stats.outliers_influence import variance_inflation_factor

from utils import OUTPUT_DIR, PROCESSED_DIR, RAW_DIR, save_df, setup_matplotlib


CUTOFF = pd.Timestamp("2022-12-01")
QUESTION_PATH = PROCESSED_DIR / "Q3_core_question_sample_clean.csv"
COVERAGE_PATH = PROCESSED_DIR / "Q3_core_universe_coverage_clean.csv"
MONTHLY_OVERALL_PATH = RAW_DIR / "monthly_overall.csv"
OUT_DIR = OUTPUT_DIR / "q3_core_universe"
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables"
MODEL_DIR = OUT_DIR / "models"

TAG_COLUMNS = [
    "has_python",
    "has_javascript",
    "has_java",
    "has_csharp",
    "has_cpp",
    "has_sql",
    "has_r",
    "has_php",
]
TAG_LABELS = {
    "has_python": "Python",
    "has_javascript": "JavaScript",
    "has_java": "Java",
    "has_csharp": "C#",
    "has_cpp": "C++",
    "has_sql": "SQL",
    "has_r": "R",
    "has_php": "PHP",
}
BIN_ORDER = ["Q1 Low", "Q2 Lower-middle", "Q3 Upper-middle", "Q4 High"]
OUTCOMES = {
    "not_accepted": "Not accepted",
    "no_answer": "No answer",
    "closed_flag_optional": "Closed",
}
LOGIT_OUTCOME_LABELS = {
    "not_accepted": "NotAccepted",
    "no_answer": "NoAnswer",
    "closed_flag_optional": "Closed",
}
MECHANISM_OUTCOMES = {
    "not_accepted": "Not accepted",
    "no_answer": "No answer",
}
FRACTION_COLUMNS = [
    "frac_python",
    "frac_javascript",
    "frac_java",
    "frac_csharp",
    "frac_cpp",
    "frac_sql",
    "frac_r",
]

TOKENS = {
    "surface": "#FCFCFD",
    "panel": "#FFFFFF",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "axis": "#D7DBE7",
}
BLUE = {"light": "#CEDFFE", "base": "#5477C4", "dark": "#2E4780"}
ORANGE = {"light": "#FFBDA1", "base": "#F0986E", "dark": "#804126"}
OLIVE = {"light": "#DDE6B5", "base": "#9CAE64", "dark": "#596735"}
PINK = {"light": "#F5BACC", "base": "#D76AAE", "dark": "#8A3A6F"}


def weighted_mean(values: pd.Series | np.ndarray, weights: pd.Series | np.ndarray) -> float:
    x = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    mask = np.isfinite(x) & np.isfinite(w) & (w > 0)
    return float(np.average(x[mask], weights=w[mask]))


def weighted_std(values: pd.Series | np.ndarray, weights: pd.Series | np.ndarray) -> float:
    x = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    mean = weighted_mean(x, w)
    mask = np.isfinite(x) & np.isfinite(w) & (w > 0)
    return float(np.sqrt(np.average((x[mask] - mean) ** 2, weights=w[mask])))


def weighted_quantile(
    values: pd.Series | np.ndarray,
    quantiles: list[float] | np.ndarray,
    weights: pd.Series | np.ndarray,
) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    q = np.asarray(quantiles, dtype=float)
    mask = np.isfinite(x) & np.isfinite(w) & (w > 0)
    x = x[mask]
    w = w[mask]
    order = np.argsort(x)
    x = x[order]
    w = w[order]
    positions = (np.cumsum(w) - 0.5 * w) / np.sum(w)
    return np.interp(q, positions, x)


def weighted_ecdf(values: pd.Series, weights: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    mask = np.isfinite(x) & np.isfinite(w) & (w > 0)
    order = np.argsort(x[mask])
    x = x[mask][order]
    w = w[mask][order]
    return x, np.cumsum(w) / np.sum(w)


def style_axis(ax, *, y_grid: bool = True) -> None:
    ax.set_facecolor(TOKENS["panel"])
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(TOKENS["axis"])
    ax.spines["bottom"].set_color(TOKENS["axis"])
    ax.tick_params(colors=TOKENS["muted"], labelsize=9, length=0)
    if y_grid:
        ax.grid(axis="y", color=TOKENS["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def add_title(fig, ax, title: str) -> None:
    fig.subplots_adjust(top=0.86)
    fig.text(
        0.5,
        0.955,
        title,
        ha="center",
        va="top",
        fontsize=15,
        fontweight="bold",
        color=TOKENS["ink"],
    )


def save_figure(fig, filename: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(TOKENS["surface"])
    fig.savefig(FIG_DIR / filename, dpi=260, bbox_inches="tight", facecolor=TOKENS["surface"])


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    questions = pd.read_csv(QUESTION_PATH)
    coverage = pd.read_csv(COVERAGE_PATH)
    questions["creation_date"] = pd.to_datetime(questions["creation_date"], errors="raise")
    questions["creation_month"] = pd.to_datetime(questions["creation_month"], errors="raise")
    coverage["month"] = pd.to_datetime(coverage["month"], errors="raise")

    required = {
        "question_id",
        "creation_month",
        "body_length",
        "code_block_count",
        "tag_count",
        "sample_weight",
        "has_accepted",
        "answer_count_snapshot",
        "no_answer",
        "closed_flag_optional",
        "age_days",
        *TAG_COLUMNS,
    }
    missing = sorted(required - set(questions.columns))
    if missing:
        raise ValueError(f"Missing Q3 columns: {missing}")
    if questions["question_id"].duplicated().any():
        raise ValueError("Q3 question sample contains duplicate question_id values")
    if questions[list(required)].isna().any().any():
        raise ValueError("Q3 question sample contains missing required values")
    if questions["creation_month"].nunique() != 48:
        raise ValueError("Q3 question sample must contain 48 months")

    questions["post"] = (questions["creation_month"] >= CUTOFF).astype(int)
    questions["period"] = np.where(questions["post"].eq(1), "Post", "Pre")
    questions["month_num"] = questions["creation_month"].dt.month
    questions["time_index"] = (
        (questions["creation_month"].dt.year - 2021) * 12
        + questions["creation_month"].dt.month
        - 1
    )
    questions["not_accepted"] = 1 - questions["has_accepted"]
    questions["no_answer"] = questions["answer_count_snapshot"].eq(0).astype(int)
    questions["closed_flag_optional"] = questions["closed_flag_optional"].astype(int)
    for outcome in OUTCOMES:
        observed = set(questions[outcome].dropna().unique())
        if not observed.issubset({0, 1}) or questions[outcome].isna().any():
            raise ValueError(f"Q3 binary outcome {outcome} must contain only complete 0/1 values")
    questions["core_tag_count"] = questions[TAG_COLUMNS].sum(axis=1)
    if questions["core_tag_count"].le(0).any():
        raise ValueError("Every Q3 core-universe question must contain at least one core tag")
    questions["has_multiple_core_tags"] = questions["core_tag_count"].ge(2).astype(int)
    for tag_column in TAG_COLUMNS:
        suffix = tag_column.removeprefix("has_")
        questions[f"frac_{suffix}"] = questions[tag_column] / questions["core_tag_count"]
    return questions, coverage


def build_coverage_outputs(coverage: pd.DataFrame) -> None:
    q3 = coverage.loc[(coverage["month"] >= "2021-01-01") & (coverage["month"] < "2025-01-01")].copy()
    q3["period"] = np.where(q3["month"] >= CUTOFF, "Post", "Pre")
    rows = []
    for period, part in q3.groupby("period", sort=False):
        rows.append(
            {
                "period": period,
                "months": len(part),
                "mean_monthly_coverage": part["coverage_rate"].mean(),
                "pooled_coverage": part["core_question_count"].sum()
                / part["total_question_count"].sum(),
                "total_questions": part["total_question_count"].sum(),
                "core_questions": part["core_question_count"].sum(),
            }
        )
    coverage_summary = pd.DataFrame(rows)
    save_df(coverage_summary, TABLE_DIR / "coverage_pre_post_summary.csv")

    tag_rows = []
    for period, part in q3.groupby("period", sort=False):
        for indicator, label in TAG_LABELS.items():
            count_col = indicator.removeprefix("has_") + "_count"
            tag_rows.append(
                {
                    "period": period,
                    "tag": label,
                    "question_count": part[count_col].sum(),
                    "share_of_core": part[count_col].sum() / part["core_question_count"].sum(),
                }
            )
    save_df(pd.DataFrame(tag_rows), TABLE_DIR / "core_tag_share_pre_post.csv")

    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(11.5, 5.7))
    style_axis(ax)
    ax.plot(coverage["month"], coverage["coverage_rate"], color=BLUE["dark"], linewidth=2.0)
    ax.axvspan(CUTOFF, pd.Timestamp("2024-12-31"), color=BLUE["light"], alpha=0.35, zorder=0)
    ax.axvline(CUTOFF, color=TOKENS["ink"], linestyle=(0, (4, 4)), linewidth=1.1)
    ax.set_ylabel("Core-universe share of all questions", color=TOKENS["muted"])
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    add_title(fig, ax, "Monthly coverage of the eight-tag core universe")
    save_figure(fig, "01_core_universe_coverage.png")
    plt.close(fig)


def construct_complexity(questions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = questions.copy()
    components = {
        "log_body_length": np.log1p(data["body_length"]),
        "log_code_block_count": np.log1p(data["code_block_count"]),
        "tag_count_component": data["tag_count"].astype(float),
    }
    for name, values in components.items():
        data[name] = values

    pre = data["post"].eq(0)
    parameter_rows = []
    z_columns = []
    for name in components:
        mean = weighted_mean(data.loc[pre, name], data.loc[pre, "sample_weight"])
        std = weighted_std(data.loc[pre, name], data.loc[pre, "sample_weight"])
        if std <= 0:
            raise ValueError(f"Zero pre-period standard deviation for {name}")
        z_name = f"z_pre_{name}"
        data[z_name] = (data[name] - mean) / std
        z_columns.append(z_name)
        parameter_rows.append({"component": name, "pre_weighted_mean": mean, "pre_weighted_std": std})

    data["question_complexity"] = data[z_columns].sum(axis=1)
    data["ContentComplexity"] = (
        data["z_pre_log_body_length"] + data["z_pre_log_code_block_count"]
    )
    parameters = pd.DataFrame(parameter_rows)
    return data, parameters


def add_monthly_answer_activity(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    monthly = pd.read_csv(MONTHLY_OVERALL_PATH)
    required = {"month", "answer_post_count"}
    missing = sorted(required - set(monthly.columns))
    if missing:
        raise ValueError(f"monthly_overall.csv is missing required columns: {missing}")
    monthly["creation_month"] = pd.to_datetime(monthly["month"], errors="raise").dt.to_period("M").dt.to_timestamp()
    monthly_columns = ["creation_month", "answer_post_count"]
    monthly = monthly.loc[
        (monthly["creation_month"] >= "2021-01-01")
        & (monthly["creation_month"] < "2025-01-01"),
        monthly_columns,
    ].sort_values("creation_month")
    if monthly["creation_month"].duplicated().any() or len(monthly) != 48:
        raise ValueError("Q3 monthly answer-activity panel must contain 48 unique months")
    if monthly["answer_post_count"].isna().any() or monthly["answer_post_count"].lt(0).any():
        raise ValueError("answer_post_count must be complete and non-negative")

    monthly["log_answer_post_count"] = np.log1p(monthly["answer_post_count"])
    activity_mean = monthly["log_answer_post_count"].mean()
    activity_std = monthly["log_answer_post_count"].std(ddof=0)
    if activity_std <= 0:
        raise ValueError("Monthly log answer activity has zero standard deviation")
    monthly["answer_activity_month"] = (
        monthly["log_answer_post_count"] - activity_mean
    ) / activity_std

    before_rows = len(data)
    enriched = data.merge(monthly, on="creation_month", how="left", validate="many_to_one")
    if len(enriched) != before_rows:
        raise ValueError("Monthly answer-activity merge changed the question-level row count")
    if enriched["answer_activity_month"].isna().any():
        raise ValueError("Monthly answer activity did not cover every Q3 question month")

    full_complexity_mean = weighted_mean(
        enriched["question_complexity"], enriched["sample_weight"]
    )
    full_complexity_std = weighted_std(
        enriched["question_complexity"], enriched["sample_weight"]
    )
    full_activity_mean = monthly["answer_activity_month"].mean()
    full_activity_std = monthly["answer_activity_month"].std(ddof=0)
    enriched["question_complexity_full_z"] = (
        enriched["question_complexity"] - full_complexity_mean
    ) / full_complexity_std

    parameter_rows = [
            {
                "variable": "answer_activity_month",
                "source": "log(answer_post_count + 1), standardized across the 48 Q3 months",
                "mean_before_standardization": activity_mean,
                "std_before_standardization": activity_std,
                "months": len(monthly),
            },
            {
                "variable": "question_complexity",
                "source": "z_pre(log(body_length + 1)) + z_pre(log(code_block_count + 1)) + z_pre(tag_count)",
                "mean_before_standardization": np.nan,
                "std_before_standardization": np.nan,
                "months": np.nan,
            },
            {
                "variable": "question_complexity_full_z",
                "source": "question_complexity standardized with its weighted full-sample mean and SD",
                "mean_before_standardization": full_complexity_mean,
                "std_before_standardization": full_complexity_std,
                "months": int(enriched["creation_month"].nunique()),
            },
            {
                "variable": "answer_activity_month_full_sample",
                "source": "mean and SD of answer_activity_month across all 48 Q3 months",
                "mean_before_standardization": full_activity_mean,
                "std_before_standardization": full_activity_std,
                "months": len(monthly),
            },
        ]
    parameters = pd.DataFrame(parameter_rows)
    save_df(parameters, TABLE_DIR / "q3_mechanism_variable_parameters.csv")
    return enriched, monthly


def run_complexity_distribution_tests(data: pd.DataFrame) -> pd.DataFrame:
    """Test whether the observed post-period complexity distribution is shifted upward."""
    pre = data.loc[data["creation_month"] < CUTOFF, "question_complexity"].dropna()
    post = data.loc[data["creation_month"] >= CUTOFF, "question_complexity"].dropna()
    common = {
        "pre_n": len(pre),
        "post_n": len(post),
        "pre_mean": pre.mean(),
        "post_mean": post.mean(),
        "pre_median": pre.median(),
        "post_median": post.median(),
        "direction": "post-period questions tend to have higher observable complexity",
    }
    tests = []
    for test_name, alternative in [
        ("Mann-Whitney U (two-sided)", "two-sided"),
        ("Mann-Whitney U (post > pre)", "greater"),
    ]:
        result = mannwhitneyu(post, pre, alternative=alternative, method="asymptotic")
        tests.append(
            {
                "test_name": test_name,
                "alternative": alternative,
                "statistic": result.statistic,
                "p_value": result.pvalue,
                **common,
            }
        )
    output = pd.DataFrame(tests)
    save_df(output, TABLE_DIR / "q3_complexity_distribution_tests.csv")
    return output


def build_distribution_outputs(data: pd.DataFrame, parameters: pd.DataFrame) -> np.ndarray:
    save_df(parameters, TABLE_DIR / "question_complexity_parameters.csv")
    score_columns = [
        "question_id",
        "creation_date",
        "creation_month",
        "period",
        "sample_weight",
        "log_body_length",
        "log_code_block_count",
        "tag_count_component",
        "z_pre_log_body_length",
        "z_pre_log_code_block_count",
        "z_pre_tag_count_component",
        "question_complexity",
    ]
    save_df(data[score_columns], TABLE_DIR / "question_complexity_scores.csv")

    quantiles = [0.25, 0.50, 0.75, 0.90]
    summary_rows = []
    period_values = {}
    for period in ["Pre", "Post"]:
        part = data[data["period"].eq(period)]
        qs = weighted_quantile(part["question_complexity"], quantiles, part["sample_weight"])
        row = {
            "period": period,
            "weighted_n": part["sample_weight"].sum(),
            "sample_n": len(part),
            "mean": weighted_mean(part["question_complexity"], part["sample_weight"]),
            "p25": qs[0],
            "p50": qs[1],
            "p75": qs[2],
            "p90": qs[3],
        }
        summary_rows.append(row)
        period_values[period] = row
    difference = {"period": "Post - Pre"}
    for key in ["weighted_n", "sample_n", "mean", "p25", "p50", "p75", "p90"]:
        difference[key] = period_values["Post"][key] - period_values["Pre"][key]
    summary_rows.append(difference)
    save_df(pd.DataFrame(summary_rows), TABLE_DIR / "complexity_distribution_summary.csv")

    monthly_rows = []
    for month, part in data.groupby("creation_month", sort=True):
        qs = weighted_quantile(part["question_complexity"], [0.50, 0.75, 0.90], part["sample_weight"])
        monthly_rows.append({"month": month, "p50": qs[0], "p75": qs[1], "p90": qs[2]})
    monthly_quantiles = pd.DataFrame(monthly_rows)
    save_df(monthly_quantiles, TABLE_DIR / "complexity_monthly_quantiles.csv")

    pre = data[data["period"].eq("Pre")]
    cutpoints = weighted_quantile(
        pre["question_complexity"], [0.25, 0.50, 0.75], pre["sample_weight"]
    )
    save_df(
        pd.DataFrame({"cutpoint": ["pre_p25", "pre_p50", "pre_p75"], "value": cutpoints}),
        TABLE_DIR / "complexity_pre_cutpoints.csv",
    )

    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    style_axis(ax)
    low, high = weighted_quantile(
        data["question_complexity"], [0.005, 0.995], data["sample_weight"]
    )
    grid = np.linspace(low, high, 400)
    for period, color, linestyle in [
        ("Pre", BLUE["dark"], "-"),
        ("Post", ORANGE["dark"], "--"),
    ]:
        part = data[data["period"].eq(period)]
        kde = gaussian_kde(part["question_complexity"], weights=part["sample_weight"])
        ax.plot(grid, kde(grid), color=color, linewidth=2.1, linestyle=linestyle, label=period)
    ax.set_xlabel("Question complexity", color=TOKENS["muted"])
    ax.set_ylabel("Weighted density", color=TOKENS["muted"])
    ax.legend(frameon=False)
    add_title(fig, ax, "Question-complexity distribution before and after ChatGPT")
    save_figure(fig, "02_question_complexity_kde.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    style_axis(ax)
    for period, color, linestyle in [
        ("Pre", BLUE["dark"], "-"),
        ("Post", ORANGE["dark"], "--"),
    ]:
        part = data[data["period"].eq(period)]
        x, y = weighted_ecdf(part["question_complexity"], part["sample_weight"])
        ax.plot(x, y, color=color, linewidth=2.0, linestyle=linestyle, label=period)
    ax.set_xlim(low, high)
    ax.set_xlabel("Question complexity", color=TOKENS["muted"])
    ax.set_ylabel("Weighted cumulative share", color=TOKENS["muted"])
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.legend(frameon=False)
    add_title(fig, ax, "Cumulative distribution of question complexity")
    save_figure(fig, "03_question_complexity_ecdf.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11.2, 5.9))
    style_axis(ax)
    colors = {"p50": BLUE["dark"], "p75": OLIVE["dark"], "p90": ORANGE["dark"]}
    styles = {"p50": "-", "p75": "--", "p90": ":"}
    for column in ["p50", "p75", "p90"]:
        ax.plot(
            monthly_quantiles["month"],
            monthly_quantiles[column],
            color=colors[column],
            linestyle=styles[column],
            linewidth=2.0,
            label=column.upper(),
        )
    ax.axvline(CUTOFF, color=TOKENS["ink"], linestyle=(0, (4, 4)), linewidth=1.1)
    ax.set_ylabel("Question complexity", color=TOKENS["muted"])
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(frameon=False, ncol=3)
    add_title(fig, ax, "Monthly quantiles of question complexity")
    save_figure(fig, "04_question_complexity_quantile_trends.png")
    plt.close(fig)
    return cutpoints


def assign_complexity_bins(data: pd.DataFrame, cutpoints: np.ndarray) -> pd.DataFrame:
    out = data.copy()
    out["complexity_bin"] = pd.cut(
        out["question_complexity"],
        bins=[-np.inf, *cutpoints, np.inf],
        labels=BIN_ORDER,
        include_lowest=True,
        ordered=True,
    )
    return out


def build_bin_outputs(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    share_rows = []
    resolution_rows = []
    for period in ["Pre", "Post"]:
        part = data[data["period"].eq(period)]
        total_weight = part["sample_weight"].sum()
        for bin_name in BIN_ORDER:
            group = part[part["complexity_bin"].eq(bin_name)]
            share_rows.append(
                {
                    "period": period,
                    "complexity_bin": bin_name,
                    "sample_n": len(group),
                    "weighted_n": group["sample_weight"].sum(),
                    "share": group["sample_weight"].sum() / total_weight,
                }
            )
            resolution_rows.append(
                {
                    "period": period,
                    "complexity_bin": bin_name,
                    "sample_n": len(group),
                    "accepted_rate": weighted_mean(group["has_accepted"], group["sample_weight"]),
                    "no_answer_rate": weighted_mean(group["no_answer"], group["sample_weight"]),
                    "closed_rate": weighted_mean(group["closed_flag_optional"], group["sample_weight"]),
                    "avg_answer_count": weighted_mean(
                        group["answer_count_snapshot"], group["sample_weight"]
                    ),
                    "avg_views_per_day": weighted_mean(group["views_per_day"], group["sample_weight"]),
                }
            )
    shares = pd.DataFrame(share_rows)
    resolution = pd.DataFrame(resolution_rows)
    save_df(shares, TABLE_DIR / "complexity_bin_shares.csv")
    save_df(resolution, TABLE_DIR / "resolution_by_complexity_bin.csv")

    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    style_axis(ax)
    x = np.arange(len(BIN_ORDER))
    width = 0.34
    for offset, period, color, edge in [
        (-width / 2, "Pre", BLUE["light"], BLUE["dark"]),
        (width / 2, "Post", ORANGE["light"], ORANGE["dark"]),
    ]:
        values = shares[shares["period"].eq(period)].set_index("complexity_bin").loc[BIN_ORDER, "share"]
        ax.bar(x + offset, values, width=width, label=period, color=color, edgecolor=edge, linewidth=1.0)
    ax.set_xticks(x, ["Q1 Low", "Q2", "Q3", "Q4 High"])
    ax.set_ylabel("Weighted share of questions", color=TOKENS["muted"])
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.legend(frameon=False, ncol=2)
    add_title(fig, ax, "Complexity-group composition before and after ChatGPT")
    save_figure(fig, "05_complexity_bin_shares.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.4), sharex=True)
    metrics = [
        ("accepted_rate", "Accepted rate"),
        ("no_answer_rate", "No-answer rate"),
        ("closed_rate", "Closed rate"),
    ]
    for ax, (metric, label) in zip(axes, metrics):
        style_axis(ax)
        for period, color, marker, linestyle in [
            ("Pre", BLUE["dark"], "o", "-"),
            ("Post", ORANGE["dark"], "s", "--"),
        ]:
            values = resolution[resolution["period"].eq(period)].set_index("complexity_bin").loc[BIN_ORDER, metric]
            ax.plot(range(4), values, color=color, marker=marker, linestyle=linestyle, linewidth=1.8, label=period)
        ax.set_xticks(range(4), ["Q1", "Q2", "Q3", "Q4"])
        ax.set_title(label, fontsize=11, fontweight="bold", color=TOKENS["ink"], loc="center", pad=14)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    axes[0].legend(frameon=False)
    fig.subplots_adjust(wspace=0.22, top=0.83)
    add_title(fig, axes[0], "Resolution status across fixed complexity groups")
    save_figure(fig, "06_resolution_by_complexity_bin.png")
    plt.close(fig)
    return shares, resolution


def run_decomposition(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    detail_rows = []
    for outcome, label in MECHANISM_OUTCOMES.items():
        shares = {}
        rates = {}
        overall = {}
        for period in ["Pre", "Post"]:
            part = data[data["period"].eq(period)]
            overall[period] = weighted_mean(part[outcome], part["sample_weight"])
            total_weight = part["sample_weight"].sum()
            for bin_name in BIN_ORDER:
                group = part[part["complexity_bin"].eq(bin_name)]
                shares[(period, bin_name)] = group["sample_weight"].sum() / total_weight
                rates[(period, bin_name)] = weighted_mean(group[outcome], group["sample_weight"])

        composition = 0.0
        within = 0.0
        for bin_name in BIN_ORDER:
            composition_bin = (
                shares[("Post", bin_name)] - shares[("Pre", bin_name)]
            ) * rates[("Pre", bin_name)]
            within_bin = shares[("Post", bin_name)] * (
                rates[("Post", bin_name)] - rates[("Pre", bin_name)]
            )
            composition += composition_bin
            within += within_bin
            detail_rows.append(
                {
                    "outcome": outcome,
                    "outcome_label": label,
                    "complexity_bin": bin_name,
                    "pre_share": shares[("Pre", bin_name)],
                    "post_share": shares[("Post", bin_name)],
                    "pre_rate": rates[("Pre", bin_name)],
                    "post_rate": rates[("Post", bin_name)],
                    "composition_contribution": composition_bin,
                    "within_bin_contribution": within_bin,
                }
            )
        total_change = overall["Post"] - overall["Pre"]
        if not np.isclose(total_change, composition + within, atol=1e-10):
            raise ValueError(f"Decomposition identity failed for {outcome}")
        summary_rows.append(
            {
                "outcome": outcome,
                "outcome_label": label,
                "pre_rate": overall["Pre"],
                "post_rate": overall["Post"],
                "total_change": total_change,
                "composition_effect": composition,
                "within_bin_effect": within,
                "composition_share_of_change": composition / total_change if total_change else np.nan,
                "within_share_of_change": within / total_change if total_change else np.nan,
            }
        )

    summary = pd.DataFrame(summary_rows)
    details = pd.DataFrame(detail_rows)
    save_df(summary, TABLE_DIR / "resolution_decomposition_summary.csv")
    save_df(details, TABLE_DIR / "resolution_decomposition_by_bin.csv")

    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    style_axis(ax)
    x = np.arange(len(summary))
    width = 0.25
    for offset, column, label, color, edge in [
        (-width, "composition_effect", "Composition", OLIVE["light"], OLIVE["dark"]),
        (0, "within_bin_effect", "Within-bin", ORANGE["light"], ORANGE["dark"]),
        (width, "total_change", "Total change", BLUE["light"], BLUE["dark"]),
    ]:
        ax.bar(x + offset, summary[column], width=width, label=label, color=color, edgecolor=edge, linewidth=1.0)
    ax.axhline(0, color=TOKENS["ink"], linewidth=0.9)
    ax.set_xticks(x, summary["outcome_label"])
    ax.set_ylabel("Change in weighted rate", color=TOKENS["muted"])
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.legend(frameon=False, ncol=3)
    add_title(fig, ax, "Accounting decomposition of resolution-pressure changes")
    save_figure(fig, "07_resolution_decomposition.png")
    plt.close(fig)
    return summary, details



def glm_is_stable(result) -> bool:
    arrays = [np.asarray(result.params), np.asarray(result.bse), np.asarray(result.cov_params())]
    return bool(
        getattr(result, "converged", False)
        and all(np.isfinite(values).all() for values in arrays)
        and np.max(np.abs(result.params)) < 25
        and np.max(result.bse) < 5
    )


def average_marginal_effect(
    result,
    data: pd.DataFrame,
    variable: str,
    *,
    binary: bool,
) -> dict[str, float]:
    """Sample-weighted AME with a delta-method interval from the fitted covariance."""
    design_info = result.model.data.design_info
    beta = np.asarray(result.params)
    weights = data["sample_weight"].to_numpy(dtype=float)

    if binary:
        low = data.copy()
        high = data.copy()
        low[variable] = 0
        high[variable] = 1
        x_low = np.asarray(patsy.build_design_matrices([design_info], low)[0])
        x_high = np.asarray(patsy.build_design_matrices([design_info], high)[0])
        p_low = expit(x_low @ beta)
        p_high = expit(x_high @ beta)
        effect_i = p_high - p_low
        gradient_i = (
            p_high[:, None] * (1 - p_high[:, None]) * x_high
            - p_low[:, None] * (1 - p_low[:, None]) * x_low
        )
    else:
        x = np.asarray(patsy.build_design_matrices([design_info], data)[0])
        column_names = list(design_info.column_names)
        if variable not in column_names:
            raise ValueError(f"AME variable {variable} is not a direct model column")
        column_index = column_names.index(variable)
        p = expit(x @ beta)
        slope = beta[column_index]
        effect_i = p * (1 - p) * slope
        unit = np.zeros(len(beta))
        unit[column_index] = 1
        gradient_i = (
            p[:, None] * (1 - p[:, None]) * unit
            + slope
            * (p * (1 - p) * (1 - 2 * p))[:, None]
            * x
        )

    ame = float(np.average(effect_i, weights=weights))
    gradient = np.average(gradient_i, axis=0, weights=weights)
    covariance = np.asarray(result.cov_params())
    variance = float(gradient @ covariance @ gradient)
    se = float(np.sqrt(max(variance, 0.0)))
    z_value = ame / se if se > 0 else np.nan
    p_value = float(2 * norm.sf(abs(z_value))) if np.isfinite(z_value) else np.nan
    critical = norm.ppf(0.975)
    return {
        "ame": ame,
        "std_err": se,
        "p_value": p_value,
        "ci_low": ame - critical * se,
        "ci_high": ame + critical * se,
    }


def run_content_complexity_activity_models(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tag_controls = " + ".join(FRACTION_COLUMNS)
    formulas = {
        "Q3_main_mechanism": (
            "{outcome} ~ question_complexity_full_z + has_multiple_core_tags + "
            f"answer_activity_month + C(month_num) + {tag_controls}"
        ),
    }
    ame_specs = {
        "question_complexity_full_z": (
            False,
            "one weighted full-sample SD increase in question complexity",
        ),
        "has_multiple_core_tags": (True, "discrete change from 0 to 1"),
        "answer_activity_month": (
            False,
            "one full-sample SD increase in monthly log answer count",
        ),
    }

    coefficient_rows = []
    ame_rows = []
    month_groups = pd.factorize(data["creation_month"])[0]
    for outcome in MECHANISM_OUTCOMES:
        for model_name, template in formulas.items():
            formula = template.format(outcome=outcome)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = smf.glm(
                    formula,
                    data=data,
                    family=sm.families.Binomial(),
                ).fit(cov_type="cluster", cov_kwds={"groups": month_groups})
            stable = glm_is_stable(result)
            status = "stable" if stable else "unstable"
            conf = result.conf_int()
            coefficient_frame = pd.DataFrame(
                {
                    "outcome": LOGIT_OUTCOME_LABELS[outcome],
                    "model_name": model_name,
                    "term": result.params.index,
                    "coef": result.params.values,
                    "std_err": result.bse.reindex(result.params.index).values,
                    "p_value": result.pvalues.reindex(result.params.index).values,
                    "ci_low": conf.iloc[:, 0].reindex(result.params.index).values,
                    "ci_high": conf.iloc[:, 1].reindex(result.params.index).values,
                    "nobs": int(result.nobs),
                    "aic": result.aic,
                    "model_status": status,
                }
            )
            coefficient_frame["standardization_window"] = "all Q3 observations (2021-01 to 2024-12)"
            coefficient_rows.append(coefficient_frame)
            if not stable:
                continue
            for variable, (binary, change_definition) in ame_specs.items():
                if variable not in formula:
                    continue
                ame = average_marginal_effect(result, data, variable, binary=binary)
                ame_rows.append(
                    {
                        "outcome": LOGIT_OUTCOME_LABELS[outcome],
                        "model_name": model_name,
                        "variable": variable,
                        **ame,
                        "nobs": int(result.nobs),
                        "model_status": status,
                        "change_definition": change_definition,
                        "covariance_type": "cluster-robust by creation_month (48 clusters)",
                        "standardization_window": "all Q3 observations (2021-01 to 2024-12)",
                    }
                )

    coefficients = pd.concat(coefficient_rows, ignore_index=True)
    ame = pd.DataFrame(ame_rows)
    save_df(coefficients, TABLE_DIR / "q3_content_complexity_activity_models.csv")
    save_df(ame, TABLE_DIR / "q3_content_complexity_activity_ame.csv")
    return coefficients, ame


def run_complexity_collinearity_diagnostics(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    correlation_pairs = [
        ("QuestionComplexity", "tag_count", "question_complexity", "tag_count"),
        ("QuestionComplexity", "core_tag_count", "question_complexity", "core_tag_count"),
        (
            "QuestionComplexity",
            "has_multiple_core_tags",
            "question_complexity",
            "has_multiple_core_tags",
        ),
    ]
    for display_x, display_y, column_x, column_y in correlation_pairs:
        rows.append(
            {
                "diagnostic_type": "pearson_correlation",
                "variable_1": display_x,
                "variable_2": display_y,
                "term": f"{display_x} vs {display_y}",
                "value": data[column_x].corr(data[column_y]),
            }
        )

    vif_formula = (
        "question_complexity_full_z + has_multiple_core_tags + answer_activity_month + "
        "C(month_num) + " + " + ".join(FRACTION_COLUMNS)
    )
    design = patsy.dmatrix(vif_formula, data=data, return_type="dataframe")
    design = design.drop(columns="Intercept", errors="ignore")
    values = design.to_numpy(dtype=float)
    for index, term in enumerate(design.columns):
        rows.append(
            {
                "diagnostic_type": "variance_inflation_factor",
                "variable_1": term,
                "variable_2": np.nan,
                "term": term,
                "value": variance_inflation_factor(values, index),
            }
        )
    output = pd.DataFrame(rows)
    save_df(output, TABLE_DIR / "q3_complexity_collinearity_diagnostics.csv")
    return output



def write_run_summary(
    data: pd.DataFrame,
    coverage: pd.DataFrame,
    decomposition: pd.DataFrame,
    distribution_tests: pd.DataFrame,
    mechanism_coefficients: pd.DataFrame,
    mechanism_ame: pd.DataFrame,
    collinearity: pd.DataFrame,
) -> None:
    mechanism_terms = mechanism_coefficients[
        mechanism_coefficients["model_name"].eq("Q3_main_mechanism")
        & mechanism_coefficients["term"].isin(
            ["question_complexity_full_z", "has_multiple_core_tags", "answer_activity_month"]
        )
    ][["outcome", "model_name", "term", "coef", "std_err", "p_value"]]
    lines = [
        "Q3 core-universe analysis",
        f"Question sample: {len(data):,} rows across {data['creation_month'].nunique()} months",
        f"Coverage panel: {len(coverage):,} months",
        "",
        "Decomposition summary:",
        decomposition.to_string(index=False),
        "",
        "Complexity distribution tests:",
        distribution_tests.to_string(index=False),
        "",
        "Question-complexity and platform-activity mechanism AMEs:",
        mechanism_ame.to_string(index=False),
        "",
        "Selected mechanism coefficients:",
        mechanism_terms.to_string(index=False),
        "",
        "Collinearity diagnostics:",
        collinearity.to_string(index=False),
        "",
        "Interpretation boundary: accounting decomposition and mechanism-consistency evidence, not causal identification.",
    ]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "run_summary.txt").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    for path in [FIG_DIR, TABLE_DIR, MODEL_DIR]:
        path.mkdir(parents=True, exist_ok=True)

    questions, coverage = load_data()
    build_coverage_outputs(coverage)
    enriched, parameters = construct_complexity(questions)
    enriched, _ = add_monthly_answer_activity(enriched)
    distribution_tests = run_complexity_distribution_tests(enriched)
    cutpoints = build_distribution_outputs(enriched, parameters)
    enriched = assign_complexity_bins(enriched, cutpoints)
    save_df(enriched, TABLE_DIR / "Q3_core_question_sample_with_complexity.csv")
    build_bin_outputs(enriched)
    decomposition, _ = run_decomposition(enriched)
    mechanism_coefficients, mechanism_ame = run_content_complexity_activity_models(enriched)
    collinearity = run_complexity_collinearity_diagnostics(enriched)
    write_run_summary(
        enriched,
        coverage,
        decomposition,
        distribution_tests,
        mechanism_coefficients,
        mechanism_ame,
        collinearity,
    )

    print(f"Q3 outputs: {OUT_DIR}")
    print(f"Figures: {len(list(FIG_DIR.glob('*.png')))}")
    print(f"Tables: {len(list(TABLE_DIR.glob('*.csv')))}")
    print(f"Models: {len(list(MODEL_DIR.glob('*.csv')))}")


if __name__ == "__main__":
    main()
