from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from utils import MODEL_DIR, OUTPUT_DIR, save_df


CUTOFF = pd.Timestamp("2022-12-01")
ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = OUTPUT_DIR / "q1_index_pca" / "q1_function_indices.csv"
OUT_DIR = OUTPUT_DIR / "q1_index_pca"
Q1_ANALYSIS_DIR = OUTPUT_DIR / "q1_analysis"

INDEX_SPECS = {
    "activity_index": "Activity Index",
    "complexity_index": "Observable Complexity Index",
    "resolution_strain_index": "Resolution Strain Index",
}


def add_time_variables(df: pd.DataFrame, cutoff: pd.Timestamp = CUTOFF) -> pd.DataFrame:
    out = df.copy()
    out["month"] = pd.to_datetime(out["month"]).dt.to_period("M").dt.to_timestamp()
    out = out.sort_values("month").reset_index(drop=True)
    base = out["month"].min()
    out["time_index"] = out["month"].apply(lambda x: (x.year - base.year) * 12 + (x.month - base.month))
    cutoff_idx = (cutoff.year - base.year) * 12 + (cutoff.month - base.month)
    out["post"] = (out["month"] >= cutoff).astype(int)
    out["after_trend"] = np.maximum(0, out["time_index"] - cutoff_idx)
    out["month_num"] = out["month"].dt.month
    return out


def tidy_result(res, dep_var: str, model: str, label: str) -> pd.DataFrame:
    return pd.DataFrame({
        "model": model,
        "index": dep_var,
        "index_label": label,
        "term": res.params.index,
        "coef": res.params.values,
        "std_err": res.bse.reindex(res.params.index).values,
        "p_value": res.pvalues.reindex(res.params.index).values,
        "nobs": res.nobs,
        "rsquared": res.rsquared,
        "aic": res.aic,
        "bic": res.bic,
    })


def run_its_models(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dep_var, label in INDEX_SPECS.items():
        data = df.dropna(subset=[dep_var]).copy()
        res = smf.ols(
            f"{dep_var} ~ time_index + post + after_trend + C(month_num)",
            data=data,
        ).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        rows.append(tidy_result(res, dep_var, "Q1_function_index_ITS", label))
    return pd.concat(rows, ignore_index=True)


def run_breakpoint_grid(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    candidate_months = pd.date_range("2020-01-01", "2024-12-01", freq="MS")
    samples = {
        "through_2024": df[df["month"] < pd.Timestamp("2025-01-01")].copy(),
        "through_2025": df.copy(),
    }
    for sample_name, sample_df in samples.items():
        base = sample_df["month"].min()
        for dep_var, label in INDEX_SPECS.items():
            for break_month in candidate_months:
                data = sample_df.dropna(subset=[dep_var]).copy()
                if break_month < data["month"].min() or break_month > data["month"].max():
                    continue
                bp_idx = (break_month.year - base.year) * 12 + (break_month.month - base.month)
                data["bp_post"] = (data["month"] >= break_month).astype(int)
                data["bp_after_trend"] = np.maximum(0, data["time_index"] - bp_idx)
                res = smf.ols(
                    f"{dep_var} ~ time_index + bp_post + bp_after_trend + C(month_num)",
                    data=data,
                ).fit()
                rows.append({
                    "sample": sample_name,
                    "index": dep_var,
                    "index_label": label,
                    "break_month": break_month.strftime("%Y-%m"),
                    "aic": res.aic,
                    "bic": res.bic,
                    "rss": float(np.sum(res.resid ** 2)),
                    "bp_post_coef": res.params.get("bp_post", np.nan),
                    "bp_after_trend_coef": res.params.get("bp_after_trend", np.nan),
                    "r_squared": res.rsquared,
                    "nobs": res.nobs,
                })
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_csv(INDEX_PATH)
    df = add_time_variables(df)

    its = run_its_models(df)
    save_df(its, MODEL_DIR / "q1_function_index_its_coefficients.csv")
    save_df(its, OUT_DIR / "q1_function_index_its_coefficients.csv")

    key = its[its["term"].isin(["time_index", "post", "after_trend"])].copy()
    save_df(key, MODEL_DIR / "q1_function_index_its_key_coefficients.csv")
    save_df(key, OUT_DIR / "q1_function_index_its_key_coefficients.csv")

    grid = run_breakpoint_grid(df)
    save_df(grid, Q1_ANALYSIS_DIR / "q1_function_index_breakpoint_grid.csv")
    save_df(grid, OUT_DIR / "q1_function_index_breakpoint_grid.csv")

    top5 = (
        grid.sort_values(["sample", "index", "aic"])
        .groupby(["sample", "index"], as_index=False)
        .head(5)
        .reset_index(drop=True)
    )
    save_df(top5, Q1_ANALYSIS_DIR / "q1_function_index_breakpoint_top5_by_aic.csv")
    save_df(top5, OUT_DIR / "q1_function_index_breakpoint_top5_by_aic.csv")

    print("saved_its=", MODEL_DIR / "q1_function_index_its_coefficients.csv")
    print("saved_breakpoint_grid=", Q1_ANALYSIS_DIR / "q1_function_index_breakpoint_grid.csv")


if __name__ == "__main__":
    main()
