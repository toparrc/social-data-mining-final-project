from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from utils import (
    RAW_DIR, PROCESSED_DIR, clean_columns, read_csv_flexible, ensure_columns,
    parse_month, add_time_variables, log1p_cols, add_winsorized_cols, safe_numeric, save_df
)


def load_monthly(start: str, end: str, cutoff: str) -> pd.DataFrame:
    path = RAW_DIR / "monthly_overall.csv"
    if not path.exists():
        raise FileNotFoundError("Missing data/raw/monthly_overall.csv")
    df = clean_columns(read_csv_flexible(path))
    ensure_columns(df, ["month", "question_count"], "monthly_overall.csv")
    if "answer_post_count" not in df.columns:
        df["answer_post_count"] = pd.NA
    df["month"] = parse_month(df["month"])
    df = df[(df["month"] >= pd.Timestamp(start)) & (df["month"] <= pd.Timestamp(end))].copy()
    num_cols = [c for c in df.columns if c != "month"]
    df = safe_numeric(df, num_cols)
    if "q_to_a_ratio" not in df.columns and "answer_post_count" in df.columns:
        df["q_to_a_ratio"] = df["answer_post_count"] / df["question_count"].replace(0, pd.NA)
    df = add_time_variables(df, "month", cutoff)
    df = log1p_cols(df, [
        "question_count", "answer_post_count", "avg_title_length", "avg_body_length",
        "avg_code_block_count", "avg_answer_count_per_question"
    ])
    return df.sort_values("month")


def load_tag_panel(start: str, end: str, cutoff: str) -> pd.DataFrame | None:
    path = RAW_DIR / "tag_month_panel.csv"
    if not path.exists():
        print("[INFO] Missing tag_month_panel.csv; skipping tag panel.")
        return None
    df = clean_columns(read_csv_flexible(path))
    ensure_columns(df, ["month", "tag", "question_count"], "tag_month_panel.csv")
    df["month"] = parse_month(df["month"])
    df["tag"] = df["tag"].astype(str).str.lower().str.strip()
    df = df[(df["month"] >= pd.Timestamp(start)) & (df["month"] <= pd.Timestamp(end))].copy()
    num_cols = [c for c in df.columns if c not in ["month", "tag"]]
    df = safe_numeric(df, num_cols)
    df = add_time_variables(df, "month", cutoff)
    df = log1p_cols(df, [
        "question_count", "avg_title_length", "avg_body_length",
        "avg_code_block_count", "avg_answer_count_per_question"
    ])
    return df.sort_values(["tag", "month"])


def load_question_sample(start: str, end: str, cutoff: str) -> pd.DataFrame | None:
    path = RAW_DIR / "question_tag_sample.csv"
    if not path.exists():
        print("[INFO] Missing question_tag_sample.csv; skipping question-level sample.")
        return None
    df = clean_columns(read_csv_flexible(path))
    ensure_columns(df, ["question_id", "sample_tag", "creation_month"], "question_tag_sample.csv")
    df["creation_month"] = parse_month(df["creation_month"])
    if "creation_date" in df.columns:
        df["creation_date"] = pd.to_datetime(df["creation_date"], errors="coerce")
    df["sample_tag"] = df["sample_tag"].astype(str).str.lower().str.strip()
    df = df[(df["creation_month"] >= pd.Timestamp(start)) & (df["creation_month"] <= pd.Timestamp(end))].copy()
    num_cols = [c for c in df.columns if c not in ["creation_date", "creation_month", "sample_tag"]]
    df = safe_numeric(df, num_cols)
    df = df.rename(columns={"creation_month": "month", "sample_tag": "tag"})
    df = add_time_variables(df, "month", cutoff)
    df = add_winsorized_cols(df, ["body_length", "title_length", "view_count_optional", "score_snapshot_optional"])
    df = log1p_cols(df, ["body_length", "title_length", "code_block_count", "answer_count_snapshot", "view_count_optional"])
    if "has_accepted" in df.columns:
        df["has_accepted"] = df["has_accepted"].fillna(0).astype(int)
    if "closed_flag_optional" in df.columns:
        df["closed_flag_optional"] = df["closed_flag_optional"].fillna(0).astype(int)
    return df.sort_values(["month", "tag", "question_id"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--cutoff", default="2022-12-01")
    args = parser.parse_args()

    monthly = load_monthly(args.start, args.end, args.cutoff)
    save_df(monthly, PROCESSED_DIR / "Q1_monthly_overall_clean.csv")
    print("Saved monthly:", monthly.shape)

    tag_panel = load_tag_panel(args.start, args.end, args.cutoff)
    if tag_panel is not None:
        save_df(tag_panel, PROCESSED_DIR / "Q2_tag_month_panel_clean.csv")
        print("Saved tag panel:", tag_panel.shape)

    question_sample = load_question_sample(args.start, args.end, args.cutoff)
    if question_sample is not None:
        save_df(question_sample, PROCESSED_DIR / "Q3_question_tag_sample_clean.csv")
        print("Saved question sample:", question_sample.shape)


if __name__ == "__main__":
    main()
