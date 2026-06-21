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

from utils import PROCESSED_DIR, save_df
from strain_components import equal_weight_strain, raw_strain_components


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROCESSED_DIR / "Q2b_category_month_light_clean.csv"
INDEX_OUTPUT = PROCESSED_DIR / "Q2b_category_month_indices.csv"
OUTPUT_DIR = ROOT / "outputs" / "q2b_module_heterogeneity"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"
MODEL_DIR = OUTPUT_DIR / "models"

CUTOFF = pd.Timestamp("2022-12-01")
CATEGORIES = ["Data_Query", "Web_App", "Tooling_DevOps", "AI_ML"]

INDEX_SPECS = {
    "activity_index": "Activity Index",
    "complexity_index": "Observable Complexity Index",
    "resolution_strain_index": "Resolution Strain Index",
}

RAW_METRICS = [
    "question_count",
    "module_share_of_all_questions",
    "avg_body_length",
    "avg_code_block_count",
    "avg_tag_count",
    "avg_answer_count_per_question",
    "no_answer_rate",
    "accepted_rate_optional",
    "closed_rate_optional",
]

TOKENS = {
    "surface": "#FCFCFD",
    "panel": "#FFFFFF",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "axis": "#D7DBE7",
    "neutral": "#7A828F",
}

METRIC_COLORS = {
    "activity_index": {"base": "#A3BEFA", "dark": "#2E4780"},
    "complexity_index": {"base": "#F0986E", "dark": "#804126"},
    "resolution_strain_index": {"base": "#F390CA", "dark": "#8A3A6F"},
}


def z_pre_within_category(df: pd.DataFrame, value_col: str, out_col: str) -> pd.DataFrame:
    out = df.copy()
    out[out_col] = np.nan
    for category, idx in out.groupby("category", sort=False).groups.items():
        values = pd.to_numeric(out.loc[idx, value_col], errors="coerce")
        pre_values = values[out.loc[idx, "month"] < CUTOFF]
        pre_sd = pre_values.std(ddof=0)
        if pd.isna(pre_sd) or pre_sd == 0:
            raise ValueError(f"Cannot standardize {value_col} for {category}: pre-period SD={pre_sd}")
        out.loc[idx, out_col] = (values - pre_values.mean()) / pre_sd
    return out


def load_and_validate() -> pd.DataFrame:
    if not INPUT_PATH.exists():
        raise FileNotFoundError("Run scripts/14_q2b_clean_data.py first.")

    df = pd.read_csv(INPUT_PATH, encoding="utf-8-sig", parse_dates=["month"])
    required = {
        "category",
        "month",
        "time_index",
        "post",
        "after_trend",
        "month_num",
        *RAW_METRICS,
    }
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Q2b cleaned panel is missing columns: {missing}")

    if set(df["category"]) != set(CATEGORIES):
        raise ValueError(f"Unexpected categories: {sorted(df['category'].unique())}")
    if df.duplicated(["category", "month"]).any():
        raise ValueError("Duplicate category-month rows found")
    if len(df) != len(CATEGORIES) * 48:
        raise ValueError(f"Expected 192 category-month rows, found {len(df)}")
    if df[list(required.difference({"category", "month"}))].isna().any().any():
        raise ValueError("Missing values found in required Q2b fields")

    cutoff_rows = df[df["month"] == CUTOFF]
    if not ((cutoff_rows["post"] == 1) & (cutoff_rows["after_trend"] == 0)).all():
        raise ValueError("Cutoff coding is not post=1 and after_trend=0 at 2022-12")
    return df.sort_values(["category", "month"]).reset_index(drop=True)


def add_module_indices(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.copy()
    df["log_question_count_for_index"] = np.log1p(df["question_count"])
    df["module_share_for_index"] = df["module_share_of_all_questions"]
    df["log_avg_body_length_for_index"] = np.log1p(df["avg_body_length"])
    df["log_avg_code_block_count_for_index"] = np.log1p(df["avg_code_block_count"])
    df["avg_tag_count_for_index"] = df["avg_tag_count"]

    z_specs = [
        ("log_question_count_for_index", "z_log_question_count"),
        ("module_share_for_index", "z_module_share"),
        ("log_avg_body_length_for_index", "z_log_avg_body_length"),
        ("log_avg_code_block_count_for_index", "z_log_avg_code_block_count"),
        ("avg_tag_count_for_index", "z_avg_tag_count"),
        ("avg_answer_count_per_question", "z_avg_answer_count_per_question"),
        ("no_answer_rate", "z_no_answer_rate"),
        ("accepted_rate_optional", "z_accepted_rate"),
        ("closed_rate_optional", "z_closed_rate"),
    ]
    for source, target in z_specs:
        df = z_pre_within_category(df, source, target)

    df["activity_index"] = (
        df["z_log_question_count"] + df["z_module_share"]
    ) / 2
    df["complexity_index"] = (
        df["z_log_avg_body_length"]
        + df["z_log_avg_code_block_count"]
        + df["z_avg_tag_count"]
    ) / 3
    strain_raw = raw_strain_components(
        df["accepted_rate_optional"],
        df["avg_answer_count_per_question"],
        df["closed_rate_optional"],
    )
    for column in strain_raw:
        df[column] = strain_raw[column]
        df = z_pre_within_category(
            df,
            column,
            f"z_{column.removesuffix('_raw')}",
        )
    df["resolution_strain_index"] = equal_weight_strain(
        df["z_acceptance_pressure"],
        df["z_answer_activity"],
        df["z_closure_pressure"],
        df["z_interaction_discussion_unresolved"],
    )
    return df


def summarize_pre_post(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    metrics = RAW_METRICS + list(INDEX_SPECS)
    for category in CATEGORIES:
        group = df[df["category"] == category]
        pre = group[group["month"] < CUTOFF]
        post = group[group["month"] >= CUTOFF]
        for metric in metrics:
            pre_mean = pre[metric].mean()
            post_mean = post[metric].mean()
            is_index = metric in INDEX_SPECS
            rows.append(
                {
                    "category": category,
                    "metric": metric,
                    "metric_type": "index" if is_index else "raw",
                    "pre_months": len(pre),
                    "post_months": len(post),
                    "pre_mean": pre_mean,
                    "post_mean": post_mean,
                    "change_post_minus_pre": post_mean - pre_mean,
                    "pct_change": np.nan
                    if is_index or pre_mean == 0
                    else (post_mean / pre_mean - 1) * 100,
                }
            )
    return pd.DataFrame(rows)


def result_rows(
    result,
    *,
    model_type: str,
    category: str,
    metric: str,
    covariance: str,
    inference_note: str,
) -> list[dict[str, object]]:
    conf_int = result.conf_int()
    rows = []
    for term in ["time_index", "post", "after_trend"]:
        rows.append(
            {
                "model_type": model_type,
                "category": category,
                "metric": metric,
                "metric_label": INDEX_SPECS[metric],
                "term": term,
                "coef": result.params.get(term, np.nan),
                "std_err": result.bse.get(term, np.nan),
                "ci_low_95": conf_int.loc[term, 0] if term in conf_int.index else np.nan,
                "ci_high_95": conf_int.loc[term, 1] if term in conf_int.index else np.nan,
                "p_value": result.pvalues.get(term, np.nan),
                "nobs": result.nobs,
                "rsquared": result.rsquared,
                "aic": result.aic,
                "covariance": covariance,
                "inference_note": inference_note,
            }
        )
    return rows


def run_segmented_models(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    fitted_parts: list[pd.DataFrame] = []

    for metric in INDEX_SPECS:
        pooled_formula = (
            f"{metric} ~ time_index + post + after_trend + C(category) + C(month_num)"
        )
        pooled_data = df.dropna(subset=[metric]).copy()
        pooled = smf.ols(pooled_formula, data=pooled_data).fit(
            cov_type="cluster",
            cov_kwds={"groups": pooled_data["category"], "use_correction": True},
        )
        rows.extend(
            result_rows(
                pooled,
                model_type="pooled_category_fe",
                category="ALL",
                metric=metric,
                covariance="cluster(category)",
                inference_note="Exploratory only: four category clusters.",
            )
        )

        for category in CATEGORIES:
            group = pooled_data[pooled_data["category"] == category].copy()
            formula = f"{metric} ~ time_index + post + after_trend + C(month_num)"
            base_fit = smf.ols(formula, data=group).fit()
            robust_fit = smf.ols(formula, data=group).fit(
                cov_type="HAC",
                cov_kwds={"maxlags": 3},
            )

            rows.extend(
                result_rows(
                    robust_fit,
                    model_type="single_category_its",
                    category=category,
                    metric=metric,
                    covariance="HAC(maxlags=3)",
                    inference_note="Primary exploratory module profile inference.",
                )
            )
            group["metric"] = metric
            group["observed"] = group[metric]
            group["fitted"] = base_fit.fittedvalues
            fitted_parts.append(
                group[["category", "month", "metric", "observed", "fitted"]]
            )

    return pd.DataFrame(rows), pd.concat(fitted_parts, ignore_index=True)


def significance_stars(p_value: float) -> str:
    if pd.isna(p_value):
        return "NA"
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


def direction_text(metric: str, coef: float, significant: bool) -> tuple[str, str]:
    if metric == "activity_index":
        arrow = "↓" if coef < 0 else "↑"
        text = "活跃度下降加快" if coef < 0 else "活跃度上升或下降放缓"
    elif metric == "complexity_index":
        arrow = "↑" if coef > 0 else "↓"
        text = "复杂度上升加快" if coef > 0 else "复杂度下降或上升放缓"
    else:
        arrow = "↑" if coef > 0 else "↓"
        text = "解决压力增强" if coef > 0 else "解决压力减弱"
    if not significant:
        text += "（方向性，未达 5% 显著）"
    return arrow, text


def build_module_profile(coefficients: pd.DataFrame) -> pd.DataFrame:
    key = coefficients[
        (coefficients["model_type"] == "single_category_its")
        & (coefficients["term"] == "after_trend")
    ].copy()
    rows = []
    for category in CATEGORIES:
        row: dict[str, object] = {"category": category}
        summaries = []
        for metric, prefix in [
            ("activity_index", "activity"),
            ("complexity_index", "complexity"),
            ("resolution_strain_index", "strain"),
        ]:
            result = key[(key["category"] == category) & (key["metric"] == metric)].iloc[0]
            significant = bool(result["p_value"] < 0.05)
            arrow, summary = direction_text(metric, result["coef"], significant)
            row[f"{prefix}_after_trend"] = result["coef"]
            row[f"{prefix}_p_value"] = result["p_value"]
            row[f"{prefix}_significance"] = significance_stars(result["p_value"])
            row[f"{prefix}_arrow"] = arrow
            row[f"{prefix}_summary"] = summary
            summaries.append(summary)
        row["module_profile"] = "；".join(summaries)
        rows.append(row)
    return pd.DataFrame(rows)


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
        0.97,
        textwrap.fill(title, 78),
        ha="center",
        va="top",
        fontsize=14,
        fontweight="semibold",
        color=TOKENS["ink"],
    )


def plot_segmented_trends(fitted: pd.DataFrame, metric: str, filename: str) -> None:
    use_chart_theme()
    colors = METRIC_COLORS[metric]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    axes = axes.ravel()

    for ax, category in zip(axes, CATEGORIES):
        part = fitted[(fitted["metric"] == metric) & (fitted["category"] == category)]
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
        ax.set_title(
            category,
            fontsize=10,
            fontweight="semibold",
            loc="center",
            pad=16,
        )
        ax.set_xlabel("")
        ax.set_ylabel("Pre-period SD units")
        locator = mdates.AutoDateLocator(minticks=4, maxticks=6)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        sns.despine(ax=ax)

    add_figure_header(
        fig,
        f"Q2b {INDEX_SPECS[metric]} by mature technology module",
    )
    fig.subplots_adjust(top=0.82, left=0.08, right=0.98, bottom=0.08, hspace=0.34, wspace=0.18)
    for extension in ["png", "svg"]:
        fig.savefig(FIG_DIR / f"{filename}.{extension}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def write_analysis_note() -> None:
    note = """Q2b module heterogeneity analysis notes

- Unit: category x month; Jan 2021-Dec 2024.
- Categories are multi-label and non-exclusive; module shares must not be summed to 100%.
- Code markup count follows the <code> definition used by Q1/Q2/Q3.
- Indices use equal-weighted components standardized to each category's pre-period baseline.
- Main estimand: after_trend. Post is only the immediate Dec 2022 level change.
- Single-category ITS uses HAC standard errors with 3 lags.
- Pooled category-FE inference is exploratory because there are only four category clusters.
- Q2b is descriptive/exploratory heterogeneity evidence, not strict causal identification.
"""
    (OUTPUT_DIR / "q2b_analysis_notes.txt").write_text(note, encoding="utf-8")


def main() -> None:
    for path in [OUTPUT_DIR, FIG_DIR, TABLE_DIR, MODEL_DIR]:
        path.mkdir(parents=True, exist_ok=True)

    panel = load_and_validate()
    indexed = add_module_indices(panel)
    save_df(indexed, INDEX_OUTPUT)
    save_df(indexed, TABLE_DIR / "q2b_category_month_indices.csv")

    pre_post = summarize_pre_post(indexed)
    save_df(pre_post, TABLE_DIR / "q2b_pre_post_changes.csv")

    coefficients, fitted = run_segmented_models(indexed)
    save_df(coefficients, MODEL_DIR / "q2b_segmented_coefficients.csv")
    after_trend = coefficients[coefficients["term"] == "after_trend"].copy()
    save_df(after_trend, MODEL_DIR / "q2b_after_trend_coefficients.csv")

    profile = build_module_profile(coefficients)
    save_df(profile, TABLE_DIR / "q2b_module_profile.csv")

    save_df(fitted, TABLE_DIR / "q2b_segmented_fitted_values.csv")
    plot_segmented_trends(fitted, "activity_index", "q2b_activity_segmented_trends")
    plot_segmented_trends(fitted, "complexity_index", "q2b_complexity_segmented_trends")
    plot_segmented_trends(
        fitted,
        "resolution_strain_index",
        "q2b_resolution_strain_segmented_trends",
    )
    write_analysis_note()

    print(f"Saved indexed panel: {INDEX_OUTPUT}")
    print(f"Saved pre/post table: {TABLE_DIR / 'q2b_pre_post_changes.csv'}")
    print(f"Saved model table: {MODEL_DIR / 'q2b_segmented_coefficients.csv'}")
    print(f"Saved module profile: {TABLE_DIR / 'q2b_module_profile.csv'}")
    print(f"Saved figures: {FIG_DIR}")


if __name__ == "__main__":
    main()
