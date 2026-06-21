from __future__ import annotations

from pathlib import Path
import pandas as pd

from utils import RAW_DIR, clean_columns, read_csv_flexible

EXPECTED = {
    "monthly_overall.csv": ["month", "question_count", "answer_post_count"],
    "tag_month_panel.csv": ["month", "tag", "question_count"],
    "question_tag_sample.csv": ["question_id", "sample_tag", "creation_month"],
}


def check_file(path: Path, required: list[str]) -> None:
    if not path.exists():
        print(f"[MISSING] {path.name}")
        return
    df = clean_columns(read_csv_flexible(path))
    print(f"\n[FOUND] {path.name}")
    print(f"Rows: {len(df):,}; Columns: {len(df.columns)}")
    print("Columns:", ", ".join(df.columns))
    missing = [c for c in required if c not in df.columns]
    if missing:
        print("[WARNING] Missing required columns:", missing)
    else:
        print("[OK] Required columns present")
    if "month" in df.columns:
        dt = pd.to_datetime(df["month"], errors="coerce")
        print("Month range:", dt.min(), "to", dt.max())
    if "creation_month" in df.columns:
        dt = pd.to_datetime(df["creation_month"], errors="coerce")
        print("Creation month range:", dt.min(), "to", dt.max())
    if "tag" in df.columns:
        print("Tags:", sorted(df["tag"].dropna().unique().tolist())[:20])
    if "sample_tag" in df.columns:
        print("Sample tags:", sorted(df["sample_tag"].dropna().unique().tolist())[:20])


def main() -> None:
    print("Raw dir:", RAW_DIR)
    for fname, required in EXPECTED.items():
        check_file(RAW_DIR / fname, required)
    extra = [p.name for p in RAW_DIR.glob("*.csv") if p.name not in EXPECTED]
    if extra:
        print("\nExtra CSV files:", extra)


if __name__ == "__main__":
    main()
