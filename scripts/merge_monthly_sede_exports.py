from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PARTS_DIR = RAW_DIR / "monthly_parts"


def read_parts(pattern: str) -> pd.DataFrame:
    paths = sorted(PARTS_DIR.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No monthly files matched {PARTS_DIR / pattern}")
    frames = []
    for path in paths:
        df = pd.read_csv(path)
        df["source_file"] = path.name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def normalize_month_col(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["month", "creation_month"]:
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], errors="coerce").dt.strftime("%Y-%m-01")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge monthly SEDE exports into final raw CSV files.")
    parser.add_argument("--kind", choices=["tag", "question", "both"], default="both")
    parser.add_argument("--drop-source-file", action="store_true", help="Do not keep source_file column in merged output.")
    args = parser.parse_args()

    if args.kind in ["tag", "both"]:
        tag = read_parts("tag_month_panel/tag_month_panel_full_*.csv")
        tag = normalize_month_col(tag)
        if args.drop_source_file and "source_file" in tag.columns:
            tag = tag.drop(columns=["source_file"])
        out = RAW_DIR / "tag_month_panel.csv"
        tag.to_csv(out, index=False)
        print(f"Saved {out} rows={len(tag)}")

    if args.kind in ["question", "both"]:
        qs = read_parts("question_tag_sample/question_tag_sample_full_*.csv")
        qs = normalize_month_col(qs)
        if args.drop_source_file and "source_file" in qs.columns:
            qs = qs.drop(columns=["source_file"])
        out = RAW_DIR / "question_tag_sample.csv"
        qs.to_csv(out, index=False)
        print(f"Saved {out} rows={len(qs)}")


if __name__ == "__main__":
    main()
