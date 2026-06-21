from __future__ import annotations

import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from utils import PROCESSED_DIR, MODEL_DIR, save_df

warnings.filterwarnings("ignore", category=RuntimeWarning)


def stars(p: float) -> str:
    if pd.isna(p):
        return ""
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.1:
        return "*"
    return ""


def tidy_result(res, model_name: str, dep_var: str) -> pd.DataFrame:
    params = res.params
    bse = res.bse
    pvalues = res.pvalues
    out = pd.DataFrame({
        "model": model_name,
        "dep_var": dep_var,
        "term": params.index,
        "coef": params.values,
        "std_err": bse.reindex(params.index).values,
        "p_value": pvalues.reindex(params.index).values,
    })
    out["stars"] = out["p_value"].apply(stars)
    out["nobs"] = getattr(res, "nobs", np.nan)
    out["rsquared"] = getattr(res, "rsquared", np.nan)
    return out


def fit_ols(formula: str, data: pd.DataFrame, model_name: str, dep_var: str, hac: bool = False, cluster_col: str | None = None):
    model = smf.ols(formula, data=data)
    if hac:
        res = model.fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    elif cluster_col is not None and cluster_col in data.columns:
        res = model.fit(cov_type="cluster", cov_kwds={"groups": data[cluster_col]})
    else:
        res = model.fit(cov_type="HC1")
    return tidy_result(res, model_name, dep_var), res


def fit_glm_count(formula: str, data: pd.DataFrame, family, model_name: str, dep_var: str):
    try:
        res = smf.glm(formula, data=data, family=family).fit(cov_type="HC1")
        return tidy_result(res, model_name, dep_var), res
    except Exception as e:
        print(f"[WARNING] GLM failed for {model_name}: {e}")
        return pd.DataFrame(), None


def run_monthly_models(monthly: pd.DataFrame) -> list[pd.DataFrame]:
    results = []
    yvars = [c for c in ["question_count", "answer_post_count", "avg_body_length", "avg_code_block_count", "accepted_rate_optional"] if c in monthly.columns]
    for y in yvars:
        data = monthly.dropna(subset=[y]).copy()
        if len(data) < 20:
            continue
        formula = f"{y} ~ time_index + post + after_trend + C(month_num)"
        tbl, _ = fit_ols(formula, data, f"ITS_OLS_{y}", y, hac=True)
        results.append(tbl)

        logy = f"log_{y}"
        if logy in data.columns:
            formula_log = f"{logy} ~ time_index + post + after_trend + C(month_num)"
            tbl, _ = fit_ols(formula_log, data, f"ITS_logOLS_{y}", logy, hac=True)
            results.append(tbl)

        # Quadratic trend robustness
        data["time_index_sq"] = data["time_index"] ** 2
        if logy in data.columns:
            formula_quad = f"{logy} ~ time_index + time_index_sq + post + after_trend + C(month_num)"
            tbl, _ = fit_ols(formula_quad, data, f"ITS_logOLS_quadratic_{y}", logy, hac=True)
            results.append(tbl)

    # Count models for main count outcomes
    for y in ["question_count", "answer_post_count"]:
        if y in monthly.columns:
            data = monthly.dropna(subset=[y]).copy()
            formula = f"{y} ~ time_index + post + after_trend + C(month_num)"
            tbl, _ = fit_glm_count(formula, data, sm.families.Poisson(), f"ITS_Poisson_{y}", y)
            if not tbl.empty:
                results.append(tbl)
            try:
                nb_fam = sm.families.NegativeBinomial()
                tbl, _ = fit_glm_count(formula, data, nb_fam, f"ITS_NegBin_{y}", y)
                if not tbl.empty:
                    results.append(tbl)
            except Exception:
                pass
    return results


def run_tag_models(tag_panel: pd.DataFrame) -> list[pd.DataFrame]:
    results = []
    yvars = [c for c in ["question_count", "avg_body_length", "avg_code_block_count", "accepted_rate_optional"] if c in tag_panel.columns]
    for y in yvars:
        data = tag_panel.dropna(subset=[y]).copy()
        if len(data) < 30:
            continue
        logy = f"log_{y}"
        dep = logy if logy in data.columns and y == "question_count" else y
        formula = f"{dep} ~ time_index + post + after_trend + C(tag) + C(month_num)"
        tbl, _ = fit_ols(formula, data, f"TagPanel_FE_{dep}", dep, cluster_col="tag")
        results.append(tbl)

        # Heterogeneous post-trend by tag
        formula_het = f"{dep} ~ time_index + post + after_trend + post:C(tag) + after_trend:C(tag) + C(tag) + C(month_num)"
        tbl, _ = fit_ols(formula_het, data, f"TagPanel_Heterogeneous_{dep}", dep, cluster_col="tag")
        results.append(tbl)
    return results


def run_question_models(qs: pd.DataFrame) -> list[pd.DataFrame]:
    results = []
    yvars = [c for c in ["log_body_length", "title_length", "code_block_count", "tag_count", "answer_count_snapshot"] if c in qs.columns]
    if "tag_count" not in qs.columns:
        # question_tag_sample SQL may not include tag_count. Use 1 as fallback if question-tag long form.
        qs["tag_count"] = 1
    for y in yvars:
        data = qs.dropna(subset=[y]).copy()
        if len(data) < 100:
            continue
        formula = f"{y} ~ post + time_index + C(tag) + C(month_num)"
        tbl, _ = fit_ols(formula, data, f"QuestionComplexity_{y}", y, cluster_col="tag")
        results.append(tbl)

    # Count model for code_block_count
    if "code_block_count" in qs.columns:
        data = qs.dropna(subset=["code_block_count"]).copy()
        formula = "code_block_count ~ post + time_index + C(tag) + C(month_num)"
        tbl, _ = fit_glm_count(formula, data, sm.families.Poisson(), "QuestionComplexity_Poisson_code_blocks", "code_block_count")
        if not tbl.empty:
            results.append(tbl)

    # Accepted answer models
    if "has_accepted" in qs.columns:
        data = qs.dropna(subset=["has_accepted"]).copy()
        controls = ["post", "time_index", "C(tag)", "C(month_num)"]
        if "log_body_length" in data.columns:
            controls.insert(2, "log_body_length")
        if "code_block_count" in data.columns:
            controls.insert(3, "code_block_count")
        formula = "has_accepted ~ " + " + ".join(controls)
        tbl, _ = fit_ols(formula, data, "Accepted_LPM", "has_accepted", cluster_col="tag")
        results.append(tbl)
        try:
            logit_res = smf.logit(formula, data=data).fit(disp=False, maxiter=100)
            results.append(tidy_result(logit_res, "Accepted_Logit", "has_accepted"))
        except Exception as e:
            print(f"[WARNING] Logit failed: {e}")
    return results


def run_placebo(monthly: pd.DataFrame, cutoff_months: list[str]) -> list[pd.DataFrame]:
    results = []
    original = monthly.copy()
    base_month = original["month"].min()
    for cutoff in cutoff_months:
        cutoff_ts = pd.Timestamp(cutoff)
        tmp = original.copy()
        cutoff_idx = (cutoff_ts.year - base_month.year) * 12 + (cutoff_ts.month - base_month.month)
        tmp["post_placebo"] = (tmp["month"] >= cutoff_ts).astype(int)
        tmp["after_trend_placebo"] = np.maximum(0, tmp["time_index"] - cutoff_idx )
        for y in ["log_question_count", "log_answer_post_count"]:
            if y in tmp.columns:
                formula = f"{y} ~ time_index + post_placebo + after_trend_placebo + C(month_num)"
                tbl, _ = fit_ols(formula, tmp.dropna(subset=[y]), f"Placebo_{cutoff}_{y}", y, hac=True)
                results.append(tbl)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--placebo", action="store_true")
    args = parser.parse_args()

    all_results = []

    monthly_path = PROCESSED_DIR / "Q1_monthly_overall_clean.csv"
    if monthly_path.exists():
        monthly = pd.read_csv(monthly_path, parse_dates=["month"])
        all_results.extend(run_monthly_models(monthly))
        if args.placebo:
            all_results.extend(run_placebo(monthly, ["2021-12-01", "2023-12-01"]))

    tag_path = PROCESSED_DIR / "Q2_tag_month_panel_clean.csv"
    if tag_path.exists():
        tag_panel = pd.read_csv(tag_path, parse_dates=["month"])
        all_results.extend(run_tag_models(tag_panel))

    qs_path = PROCESSED_DIR / "Q3_question_tag_sample_clean.csv"
    if qs_path.exists():
        qs = pd.read_csv(qs_path, parse_dates=["month"])
        all_results.extend(run_question_models(qs))

    if not all_results:
        raise RuntimeError("No model results generated. Check processed data.")
    summary = pd.concat(all_results, ignore_index=True)
    save_df(summary, MODEL_DIR / "model_summary.csv")

    key_terms = [
        "post", "after_trend", "post_placebo", "after_trend_placebo",
        "time_index", "log_body_length", "code_block_count"
    ]
    key = summary[summary["term"].isin(key_terms) | summary["term"].str.contains("after_trend:C\(tag\)|post:C\(tag\)", regex=True, na=False)].copy()
    save_df(key, MODEL_DIR / "key_coefficients.csv")
    print("Saved model results to", MODEL_DIR)
    print("Rows:", len(summary), "Key rows:", len(key))


if __name__ == "__main__":
    main()
