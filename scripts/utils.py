from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
MODEL_DIR = OUTPUT_DIR / "models"
TABLE_DIR = OUTPUT_DIR / "tables"

for p in [RAW_DIR, PROCESSED_DIR, FIG_DIR, MODEL_DIR, TABLE_DIR]:
    p.mkdir(parents=True, exist_ok=True)


def snake_case(name: str) -> str:
    s = str(name).strip()
    s = re.sub(r"[^0-9a-zA-Z]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_").lower()
    return s


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [snake_case(c) for c in df.columns]
    return df


def read_csv_flexible(path: Path) -> pd.DataFrame:
    # SEDE CSVs are usually UTF-8. Some systems may save as UTF-8 with BOM.
    for enc in ["utf-8-sig", "utf-8", "gbk", "latin1"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path)


def parse_month(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series, errors="coerce")
    return dt.dt.to_period("M").dt.to_timestamp()


def add_time_variables(df: pd.DataFrame, date_col: str = "month", cutoff: str = "2022-12-01") -> pd.DataFrame:
    out = df.copy()
    out[date_col] = parse_month(out[date_col])
    out = out.sort_values(date_col).reset_index(drop=True)
    months = sorted(out[date_col].dropna().unique())
    month_to_idx = {m: i for i, m in enumerate(months)}
    cutoff_ts = pd.Timestamp(cutoff).to_period("M").to_timestamp()
    cutoff_idx = month_to_idx.get(cutoff_ts)
    if cutoff_idx is None:
        # Use ordinal month difference if cutoff not in data.
        base = pd.Timestamp(months[0]) if months else pd.Timestamp("2018-01-01")
        cutoff_idx = (cutoff_ts.year - base.year) * 12 + (cutoff_ts.month - base.month)
        out["time_index"] = out[date_col].apply(lambda x: (x.year - base.year) * 12 + (x.month - base.month))
    else:
        out["time_index"] = out[date_col].map(month_to_idx).astype(int)
    out["post"] = (out[date_col] >= cutoff_ts).astype(int)
    out["after_trend"] = np.maximum(0, out["time_index"] - cutoff_idx)
    out["month_num"] = out[date_col].dt.month
    out["year"] = out[date_col].dt.year
    out["event_time"] = out["time_index"] - cutoff_idx
    return out


def log1p_cols(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[f"log_{c}"] = np.log1p(pd.to_numeric(out[c], errors="coerce"))
    return out


def winsorize_series(s: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    lo, hi = x.quantile(lower), x.quantile(upper)
    return x.clip(lo, hi)


def add_winsorized_cols(df: pd.DataFrame, cols: Iterable[str], lower: float = 0.01, upper: float = 0.99) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[f"w_{c}"] = winsorize_series(out[c], lower, upper)
            out[f"log_w_{c}"] = np.log1p(out[f"w_{c}"].clip(lower=0))
    return out


def ensure_columns(df: pd.DataFrame, required: Iterable[str], name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}. Available columns: {list(df.columns)}")


def save_df(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def safe_numeric(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def setup_matplotlib():
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    candidates = [
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "SimHei",
        "Microsoft YaHei",
        "WenQuanYi Micro Hei",
        "Arial Unicode MS",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for font in candidates:
        if font in available:
            plt.rcParams["font.sans-serif"] = [font]
            break
    plt.rcParams["axes.unicode_minus"] = False
    return plt
