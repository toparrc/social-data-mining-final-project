from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from strain_components import equal_weight_strain, raw_strain_components

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "monthly_overall.csv"
OUT_DIR = ROOT / "outputs" / "q1_index_pca"
CUTOFF = pd.Timestamp("2022-12-01")


def z_pre(values: pd.Series, pre_values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    pre_values = pd.to_numeric(pre_values, errors="coerce")
    sd = pre_values.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return values * np.nan
    return (values - pre_values.mean()) / sd


def z_pre_by_mask(values: pd.Series, pre_mask: pd.Series) -> pd.Series:
    return z_pre(values, values.loc[pre_mask])


def pca_from_columns(df: pd.DataFrame, cols: list[str], prefix: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    x = df[cols].dropna().copy()
    x_centered = x - x.mean(axis=0)
    u, s, vt = np.linalg.svd(x_centered.to_numpy(), full_matrices=False)
    explained = (s ** 2) / np.sum(s ** 2)

    scores = pd.DataFrame(
        u * s,
        index=x.index,
        columns=[f"{prefix}_pc{i + 1}" for i in range(len(cols))],
    )
    loadings = pd.DataFrame(
        vt.T,
        index=cols,
        columns=[f"{prefix}_pc{i + 1}" for i in range(len(cols))],
    ).reset_index(names="component")
    variance = pd.DataFrame({
        "pc": [f"{prefix}_pc{i + 1}" for i in range(len(cols))],
        "explained_variance_ratio": explained,
        "singular_value": s,
    })
    return scores, loadings, variance


def align_pc_direction(scores: pd.DataFrame, loadings: pd.DataFrame, pc_col: str, reference: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    joined = pd.concat([scores[pc_col], reference], axis=1).dropna()
    corr = joined.iloc[:, 0].corr(joined.iloc[:, 1]) if len(joined) > 2 else np.nan
    if pd.notna(corr) and corr < 0:
        scores[pc_col] = -scores[pc_col]
        loadings[pc_col] = -loadings[pc_col]
    return scores, loadings


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW_PATH)
    df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
    df["month"] = pd.to_datetime(df["month"])
    for c in df.columns:
        if c != "month":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.sort_values("month").reset_index(drop=True)
    df["post"] = df["month"] >= CUTOFF
    pre = df.loc[~df["post"]].copy()

    # Pre-period standardized raw components. Post values are interpreted as
    # deviations from the pre-ChatGPT monthly baseline.
    df["z_log_question_count"] = z_pre(np.log1p(df["question_count"]), np.log1p(pre["question_count"]))
    df["z_log_answer_post_count"] = z_pre(np.log1p(df["answer_post_count"]), np.log1p(pre["answer_post_count"]))
    df["z_log_avg_body_length"] = z_pre(np.log1p(df["avg_body_length"]), np.log1p(pre["avg_body_length"]))
    df["z_log_avg_code_block_count"] = z_pre(np.log1p(df["avg_code_block_count"]), np.log1p(pre["avg_code_block_count"]))
    df["z_avg_tag_count"] = z_pre(df["avg_tag_count"], pre["avg_tag_count"])
    df["z_accepted_rate"] = z_pre(df["accepted_rate_optional"], pre["accepted_rate_optional"])
    df["z_avg_answer_count_per_question"] = z_pre(df["avg_answer_count_per_question"], pre["avg_answer_count_per_question"])
    df["z_closed_rate"] = z_pre(df["closed_rate_optional"], pre["closed_rate_optional"])

    # Hand-built platform function indices.
    df["activity_index"] = (df["z_log_question_count"] + df["z_log_answer_post_count"]) / 2
    df["complexity_index"] = (
        df["z_log_avg_body_length"]
        + df["z_log_avg_code_block_count"]
        + df["z_avg_tag_count"]
    ) / 3
    df["complexity_body_code_index"] = (
        df["z_log_avg_body_length"] + df["z_log_avg_code_block_count"]
    ) / 2
    strain_raw = raw_strain_components(
        df["accepted_rate_optional"],
        df["avg_answer_count_per_question"],
        df["closed_rate_optional"],
    )
    for column in strain_raw:
        df[column] = strain_raw[column]
        df[f"z_{column.removesuffix('_raw')}"] = z_pre_by_mask(
            df[column], ~df["post"]
        )
    df["resolution_strain_index"] = equal_weight_strain(
        df["z_acceptance_pressure"],
        df["z_answer_activity"],
        df["z_closure_pressure"],
        df["z_interaction_discussion_unresolved"],
    )
    df["discussion_without_resolution_index"] = (
        df["z_avg_answer_count_per_question"] - df["z_accepted_rate"]
    ) / 2
    df["resolution_friction_index"] = (
        df["complexity_index"]
        + df["z_avg_answer_count_per_question"]
        - df["z_accepted_rate"]
    ) / 3

    index_cols = [
        "activity_index",
        "complexity_index",
        "complexity_body_code_index",
        "resolution_strain_index",
        "discussion_without_resolution_index",
        "resolution_friction_index",
    ]
    component_cols = [
        "z_log_question_count",
        "z_log_answer_post_count",
        "z_log_avg_body_length",
        "z_log_avg_code_block_count",
        "z_avg_tag_count",
        "z_accepted_rate",
        "z_avg_answer_count_per_question",
        "z_closed_rate",
    ]

    df.to_csv(OUT_DIR / "q1_function_indices.csv", index=False)

    summary_rows = []
    for col in index_cols:
        pre_mean = df.loc[~df["post"], col].mean()
        post_mean = df.loc[df["post"], col].mean()
        summary_rows.append({
            "index": col,
            "pre_mean": pre_mean,
            "post_mean": post_mean,
            "post_minus_pre": post_mean - pre_mean,
            "pre_sd": df.loc[~df["post"], col].std(ddof=0),
            "post_sd": df.loc[df["post"], col].std(ddof=0),
        })
    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "q1_function_index_pre_post_summary.csv", index=False)

    # PCA validation for each conceptual block.
    pca_specs = {
        "activity": ["z_log_question_count", "z_log_answer_post_count"],
        "complexity": ["z_log_avg_body_length", "z_log_avg_code_block_count", "z_avg_tag_count"],
        "strain": [
            "z_acceptance_pressure",
            "z_answer_activity",
            "z_closure_pressure",
            "z_interaction_discussion_unresolved",
        ],
        "all_components": component_cols,
    }
    all_loadings = []
    all_variance = []
    all_scores = [df[["month", "post"]].copy()]
    for name, cols in pca_specs.items():
        scores, loadings, variance = pca_from_columns(df, cols, name)
        reference = {
            "activity": df["activity_index"],
            "complexity": df["complexity_index"],
            "strain": df["resolution_strain_index"],
            "all_components": -df["activity_index"] + df["complexity_index"] + df["resolution_strain_index"],
        }[name]
        scores, loadings = align_pc_direction(scores, loadings, f"{name}_pc1", reference)
        loadings.insert(0, "pca_block", name)
        variance.insert(0, "pca_block", name)
        all_loadings.append(loadings)
        all_variance.append(variance)
        all_scores.append(scores[[f"{name}_pc1"]])

    pca_scores = pd.concat(all_scores, axis=1)
    pca_loadings = pd.concat(all_loadings, ignore_index=True)
    pca_variance = pd.concat(all_variance, ignore_index=True)

    # Compare hand-built indices with corresponding PC1s.
    corr_rows = []
    comparisons = [
        ("activity_index", "activity_pc1"),
        ("complexity_index", "complexity_pc1"),
        ("resolution_strain_index", "strain_pc1"),
    ]
    for index_col, pc_col in comparisons:
        x = pd.concat([df[index_col], pca_scores[pc_col]], axis=1).dropna()
        corr_rows.append({
            "index": index_col,
            "pc1": pc_col,
            "correlation": x[index_col].corr(x[pc_col]),
        })
    pd.DataFrame(corr_rows).to_csv(OUT_DIR / "q1_index_pca_correlations.csv", index=False)
    pca_scores.to_csv(OUT_DIR / "q1_pca_scores.csv", index=False)
    pca_loadings.to_csv(OUT_DIR / "q1_pca_loadings.csv", index=False)
    pca_variance.to_csv(OUT_DIR / "q1_pca_explained_variance.csv", index=False)

    print(f"saved={OUT_DIR}")
    print("index_summary=q1_function_index_pre_post_summary.csv")
    print("pca_correlations=q1_index_pca_correlations.csv")
    print("pca_loadings=q1_pca_loadings.csv")


if __name__ == "__main__":
    main()
