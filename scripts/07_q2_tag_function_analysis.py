from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from utils import FIG_DIR, MODEL_DIR, PROCESSED_DIR, TABLE_DIR, save_df, setup_matplotlib
from strain_components import equal_weight_strain, raw_strain_components


CUTOFF = pd.Timestamp("2022-12-01")
OUT_TABLE_DIR = TABLE_DIR / "q2_tag_function"
OUT_MODEL_DIR = MODEL_DIR / "q2_tag_function"


def z_pre_within_tag(df: pd.DataFrame, value_col: str, out_col: str) -> pd.DataFrame:
    out = df.copy()
    out[out_col] = np.nan
    for tag, idx in out.groupby("tag").groups.items():
        s = pd.to_numeric(out.loc[idx, value_col], errors="coerce")
        pre = s[out.loc[idx, "month"] < CUTOFF]
        sd = pre.std(ddof=0)
        if pd.isna(sd) or sd == 0:
            continue
        out.loc[idx, out_col] = (s - pre.mean()) / sd
    return out


def add_indices(tag_panel: pd.DataFrame) -> pd.DataFrame:
    df = tag_panel.copy()
    df["month"] = pd.to_datetime(df["month"])
    df = df.sort_values(["tag", "month"]).reset_index(drop=True)
    df["post"] = (df["month"] >= CUTOFF).astype(int)

    df["log_question_count_for_index"] = np.log1p(df["question_count"])
    df["log_avg_body_length_for_index"] = np.log1p(df["avg_body_length"])
    df["log_avg_code_block_count_for_index"] = np.log1p(df["avg_code_block_count"])

    z_specs = [
        ("log_question_count_for_index", "z_log_question_count"),
        ("log_avg_body_length_for_index", "z_log_avg_body_length"),
        ("log_avg_code_block_count_for_index", "z_log_avg_code_block_count"),
        ("avg_tag_count", "z_avg_tag_count"),
        ("accepted_rate_optional", "z_accepted_rate"),
        ("avg_answer_count_per_question", "z_avg_answer_count_per_question"),
        ("closed_rate_optional", "z_closed_rate"),
    ]
    for src, dst in z_specs:
        df = z_pre_within_tag(df, src, dst)

    df["activity_index"] = df["z_log_question_count"]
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
        df = z_pre_within_tag(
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


def plot_heatmap(df: pd.DataFrame, value_col: str, title: str, filename: str) -> None:
    plt = setup_matplotlib()
    pivot = df.pivot(index="tag", columns="month", values=value_col).sort_index()
    fig, ax = plt.subplots(figsize=(13, 4.8))
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-8, vmax=8)
    ax.set_title(title, loc="center", pad=16)
    ax.set_ylabel("Tag")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    months = list(pivot.columns)
    tick_idx = [i for i, m in enumerate(months) if pd.Timestamp(m).month == 1]
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([pd.Timestamp(months[i]).year for i in tick_idx], rotation=0)
    cutoff_cols = [i for i, m in enumerate(months) if pd.Timestamp(m) == CUTOFF]
    if cutoff_cols:
        ax.axvline(cutoff_cols[0] - 0.5, color="black", linestyle="--", linewidth=1)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("pre-period standardized index")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(FIG_DIR / filename, dpi=240)
    plt.close(fig)


def summarize_pre_post(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metrics = [
        "question_count",
        "activity_index",
        "complexity_index",
        "resolution_strain_index",
        "avg_body_length",
        "avg_code_block_count",
        "avg_tag_count",
        "accepted_rate_optional",
        "avg_answer_count_per_question",
        "closed_rate_optional",
    ]
    for tag, g in df.groupby("tag"):
        row = {"tag": tag}
        pre = g[g["month"] < CUTOFF]
        post = g[g["month"] >= CUTOFF]
        for metric in metrics:
            pre_mean = pre[metric].mean()
            post_mean = post[metric].mean()
            row[f"{metric}_pre_mean"] = pre_mean
            row[f"{metric}_post_mean"] = post_mean
            row[f"{metric}_change"] = post_mean - pre_mean
            if pre_mean not in [0, np.nan] and pd.notna(pre_mean):
                row[f"{metric}_pct_change"] = (post_mean / pre_mean - 1) * 100
        rows.append(row)
    return pd.DataFrame(rows)


def run_tag_models(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in ["activity_index", "complexity_index", "resolution_strain_index"]:
        data = df.dropna(subset=[metric]).copy()
        pooled = smf.ols(
            f"{metric} ~ time_index + post + after_trend + C(tag) + C(month_num)",
            data=data,
        ).fit(cov_type="cluster", cov_kwds={"groups": data["tag"]})
        for term in ["post", "after_trend"]:
            rows.append({
                "model": "pooled_tag_fe",
                "tag": "ALL",
                "dep_var": metric,
                "term": term,
                "coef": pooled.params.get(term, np.nan),
                "std_err": pooled.bse.get(term, np.nan),
                "p_value": pooled.pvalues.get(term, np.nan),
                "nobs": pooled.nobs,
                "rsquared": pooled.rsquared,
            })

        for tag, g in data.groupby("tag"):
            res = smf.ols(
                f"{metric} ~ time_index + post + after_trend + C(month_num)",
                data=g,
            ).fit(cov_type="HC1")
            for term in ["post", "after_trend"]:
                rows.append({
                    "model": "tag_its",
                    "tag": tag,
                    "dep_var": metric,
                    "term": term,
                    "coef": res.params.get(term, np.nan),
                    "std_err": res.bse.get(term, np.nan),
                    "p_value": res.pvalues.get(term, np.nan),
                    "nobs": res.nobs,
                    "rsquared": res.rsquared,
                })
    return pd.DataFrame(rows)


def main() -> None:
    path = PROCESSED_DIR / "Q2_tag_month_panel_clean.csv"
    if not path.exists():
        raise FileNotFoundError("Run scripts/01_clean_data.py first.")
    tag_panel = pd.read_csv(path, parse_dates=["month"])
    df = add_indices(tag_panel)

    save_df(df, OUT_TABLE_DIR / "q2_tag_function_indices.csv")
    pre_post = summarize_pre_post(df)
    save_df(pre_post, TABLE_DIR / "q2_tag_pre_post_changes.csv")
    save_df(pre_post, OUT_TABLE_DIR / "q2_tag_pre_post_changes.csv")

    model_tbl = run_tag_models(df)
    save_df(model_tbl, MODEL_DIR / "q2_tag_panel_coefficients.csv")
    save_df(model_tbl, OUT_MODEL_DIR / "q2_tag_panel_coefficients.csv")

    plot_heatmap(df, "activity_index", "Q2 Tag Activity Index", "05_tag_activity_heatmap.png")
    plot_heatmap(df, "complexity_index", "Q2 Tag Observable Complexity Index", "06_tag_complexity_heatmap.png")
    plot_heatmap(df, "resolution_strain_index", "Q2 Tag Interaction-Based Resolution Strain Index", "07_tag_strain_heatmap.png")

    print("saved_indices=", OUT_TABLE_DIR / "q2_tag_function_indices.csv")
    print("saved_pre_post=", TABLE_DIR / "q2_tag_pre_post_changes.csv")
    print("saved_models=", MODEL_DIR / "q2_tag_panel_coefficients.csv")
    print("saved_figures=", FIG_DIR / "05_tag_activity_heatmap.png", FIG_DIR / "06_tag_complexity_heatmap.png", FIG_DIR / "07_tag_strain_heatmap.png")


if __name__ == "__main__":
    main()
