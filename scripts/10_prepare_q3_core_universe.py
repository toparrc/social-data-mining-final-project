from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data" / "we_get"
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

QUESTION_PARTS = [
    SOURCE_DIR / "Q3_core_universe_21_23.csv",
    SOURCE_DIR / "Q3_core_universe_23_25.csv",
]
COVERAGE_SOURCE = SOURCE_DIR / "core_universe_coverage.csv"


def prepare_questions() -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in QUESTION_PARTS]
    columns = frames[0].columns.tolist()
    if any(frame.columns.tolist() != columns for frame in frames[1:]):
        raise ValueError("Q3 question-part columns do not match")

    data = pd.concat(frames, ignore_index=True)
    data["creation_date"] = pd.to_datetime(data["creation_date"], errors="raise")
    data["creation_month"] = pd.to_datetime(data["creation_month"], errors="raise")
    data = data.loc[
        (data["creation_date"] >= "2021-01-01")
        & (data["creation_date"] < "2025-01-01")
    ].copy()
    data = data.drop_duplicates(subset="question_id", keep="first")
    data = data.sort_values(["creation_month", "rn", "question_id"]).reset_index(drop=True)

    expected_months = pd.date_range("2021-01-01", "2024-12-01", freq="MS")
    actual_months = pd.DatetimeIndex(sorted(data["creation_month"].unique()))
    if not actual_months.equals(expected_months):
        raise ValueError("Q3 sample does not cover every month from 2021-01 to 2024-12")
    if data["question_id"].duplicated().any() or data.isna().any().any():
        raise ValueError("Q3 sample contains duplicate IDs or missing values")

    monthly = data.groupby("creation_month", sort=True)
    if not (monthly.size() == monthly["target_n"].first()).all():
        raise ValueError("At least one monthly sample is incomplete")
    if not (monthly["rn"].min() == 1).all() or not (
        monthly["rn"].max() == monthly.size()
    ).all():
        raise ValueError("At least one month has an incomplete rank sequence")

    return data


def prepare_coverage() -> pd.DataFrame:
    data = pd.read_csv(COVERAGE_SOURCE)
    data["month"] = pd.to_datetime(data["month"], errors="raise")
    data = data.loc[(data["month"] >= "2018-01-01") & (data["month"] < "2026-01-01")]
    data = data.drop_duplicates(subset="month", keep="first")
    data = data.sort_values("month").reset_index(drop=True)

    expected_months = pd.date_range("2018-01-01", "2025-12-01", freq="MS")
    if not pd.DatetimeIndex(data["month"]).equals(expected_months):
        raise ValueError("Coverage data does not cover every month from 2018-01 to 2025-12")
    if data.isna().any().any():
        raise ValueError("Coverage data contains missing values")

    return data


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    questions = prepare_questions()
    coverage = prepare_coverage()

    questions.to_csv(RAW_DIR / "core_question_sample.csv", index=False)
    questions.to_csv(PROCESSED_DIR / "Q3_core_question_sample_clean.csv", index=False)
    coverage.to_csv(RAW_DIR / "core_universe_coverage.csv", index=False)
    coverage.to_csv(PROCESSED_DIR / "Q3_core_universe_coverage_clean.csv", index=False)

    print(f"Q3 questions: {len(questions):,} rows, {questions['creation_month'].nunique()} months")
    print(f"Coverage: {len(coverage):,} rows, {coverage['month'].nunique()} months")


if __name__ == "__main__":
    main()
