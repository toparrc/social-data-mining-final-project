from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from utils import add_time_variables, clean_columns, log1p_cols, save_df


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data" / "we_get" / "Q2b" / "Q2b"
RAW_OUTPUT = ROOT / "data" / "raw" / "category_month_light.csv"
PROCESSED_OUTPUT = ROOT / "data" / "processed" / "Q2b_category_month_light_clean.csv"

EXPECTED_CATEGORIES = {"Data_Query", "Web_App", "Tooling_DevOps", "AI_ML"}
EXPECTED_MONTHS = pd.date_range("2021-01-01", "2024-12-01", freq="MS")
CUTOFF = pd.Timestamp("2022-12-01")

REQUIRED_COLUMNS = [
    "category",
    "month",
    "period",
    "question_count",
    "all_question_count",
    "module_share_of_all_questions",
    "avg_title_length",
    "avg_body_length",
    "avg_code_block_count",
    "avg_tag_count",
    "avg_answer_count_per_question",
    "no_answer_count",
    "no_answer_rate",
    "accepted_count",
    "accepted_rate_optional",
    "closed_count",
    "closed_rate_optional",
    "avg_score_snapshot_optional",
    "avg_view_count_snapshot_optional",
]

COUNT_COLUMNS = [
    "question_count",
    "all_question_count",
    "no_answer_count",
    "accepted_count",
    "closed_count",
]

RATE_COLUMNS = [
    "module_share_of_all_questions",
    "no_answer_rate",
    "accepted_rate_optional",
    "closed_rate_optional",
]

MEASURE_COLUMNS = [
    "avg_title_length",
    "avg_body_length",
    "avg_code_block_count",
    "avg_tag_count",
    "avg_answer_count_per_question",
    "avg_score_snapshot_optional",
    "avg_view_count_snapshot_optional",
]


def load_parts() -> tuple[pd.DataFrame, list[Path]]:
    paths = sorted(SOURCE_DIR.glob("category_*.csv"))
    if not paths:
        raise FileNotFoundError(f"No category CSV parts found in {SOURCE_DIR}")

    parts: list[pd.DataFrame] = []
    reference_columns: list[str] | None = None

    for path in paths:
        part = clean_columns(pd.read_csv(path, encoding="utf-8-sig"))
        columns = part.columns.tolist()
        if reference_columns is None:
            reference_columns = columns
        elif columns != reference_columns:
            raise ValueError(f"Schema mismatch in {path.name}: {columns}")
        part["source_file"] = path.name
        parts.append(part)

    return pd.concat(parts, ignore_index=True), paths


def clean_and_validate(df: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df.copy()
    out["category"] = out["category"].astype("string").str.strip()
    out["month"] = pd.to_datetime(out["month"], errors="raise").dt.to_period("M").dt.to_timestamp()

    numeric_columns = COUNT_COLUMNS + RATE_COLUMNS + MEASURE_COLUMNS
    for column in numeric_columns:
        out[column] = pd.to_numeric(out[column], errors="raise")

    for column in COUNT_COLUMNS:
        if out[column].isna().any() or (out[column] < 0).any():
            raise ValueError(f"Invalid count values in {column}")
        if not np.allclose(out[column], np.round(out[column])):
            raise ValueError(f"Non-integer count values in {column}")
        out[column] = out[column].astype("int64")

    if out[MEASURE_COLUMNS].isna().any().any():
        null_columns = out[MEASURE_COLUMNS].columns[out[MEASURE_COLUMNS].isna().any()].tolist()
        raise ValueError(f"Missing analytical measures: {null_columns}")

    if set(out["category"].dropna()) != EXPECTED_CATEGORIES:
        raise ValueError(f"Unexpected categories: {sorted(out['category'].dropna().unique())}")

    duplicate_mask = out.duplicated(["category", "month"], keep=False)
    if duplicate_mask.any():
        duplicate_keys = out.loc[duplicate_mask, ["category", "month", "source_file"]]
        raise ValueError(f"Duplicate category-month rows:\n{duplicate_keys.to_string(index=False)}")

    expected_index = pd.MultiIndex.from_product(
        [sorted(EXPECTED_CATEGORIES), EXPECTED_MONTHS], names=["category", "month"]
    )
    actual_index = pd.MultiIndex.from_frame(out[["category", "month"]])
    missing_keys = expected_index.difference(actual_index)
    extra_keys = actual_index.difference(expected_index)
    if len(missing_keys) or len(extra_keys):
        raise ValueError(f"Panel coverage mismatch; missing={list(missing_keys)}, extra={list(extra_keys)}")

    for column in RATE_COLUMNS:
        if not out[column].between(0, 1, inclusive="both").all():
            raise ValueError(f"Rate outside [0, 1] in {column}")

    expected_period = np.where(out["month"] < CUTOFF, "pre", "post")
    if not (out["period"].astype(str).str.strip().to_numpy() == expected_period).all():
        raise ValueError("period is inconsistent with the 2022-12 cutoff")

    identity_checks = {
        "module_share_of_all_questions": out["question_count"] / out["all_question_count"],
        "no_answer_rate": out["no_answer_count"] / out["question_count"],
        "accepted_rate_optional": out["accepted_count"] / out["question_count"],
        "closed_rate_optional": out["closed_count"] / out["question_count"],
    }
    for column, expected in identity_checks.items():
        if not np.allclose(out[column], expected, rtol=1e-10, atol=1e-12):
            raise ValueError(f"Derived field does not reconcile: {column}")

    all_count_versions = out.groupby("month")["all_question_count"].nunique()
    if not (all_count_versions == 1).all():
        raise ValueError("all_question_count differs across categories within a month")

    out["period"] = expected_period
    return out.sort_values(["category", "month"]).reset_index(drop=True)


def make_processed(raw: pd.DataFrame) -> pd.DataFrame:
    processed = raw.drop(columns="source_file").copy()
    processed = add_time_variables(processed, "month", str(CUTOFF.date()))
    processed["period"] = np.where(processed["post"] == 1, "post", "pre")
    processed = log1p_cols(
        processed,
        [
            "question_count",
            "all_question_count",
            "avg_body_length",
            "avg_code_block_count",
            "avg_tag_count",
            "avg_answer_count_per_question",
        ],
    )
    return processed.sort_values(["category", "month"]).reset_index(drop=True)


def main() -> None:
    combined, paths = load_parts()
    raw = clean_and_validate(combined)
    processed = make_processed(raw)

    # The canonical raw panel excludes ingestion-only lineage fields.
    save_df(raw.drop(columns="source_file"), RAW_OUTPUT)
    save_df(processed, PROCESSED_OUTPUT)

    print(f"Loaded {len(paths)} source files")
    print(f"Validated raw panel: {raw.shape[0]} rows x {raw.shape[1] - 1} analytical columns")
    print(f"Categories: {', '.join(sorted(raw['category'].unique()))}")
    print(f"Months: {raw['month'].min():%Y-%m} to {raw['month'].max():%Y-%m}")
    print(f"Saved canonical raw panel: {RAW_OUTPUT}")
    print(f"Saved processed panel: {PROCESSED_OUTPUT}")


if __name__ == "__main__":
    main()
