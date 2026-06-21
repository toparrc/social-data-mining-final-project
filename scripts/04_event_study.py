from __future__ import annotations

import argparse
import re

import pandas as pd
import statsmodels.formula.api as smf

from utils import PROCESSED_DIR, FIG_DIR, MODEL_DIR, setup_matplotlib, save_df


def safe_term_name(h: int) -> str:
    return f"event_{h:+d}".replace("+", "pos").replace("-", "neg")


def add_event_dummies(df: pd.DataFrame, window: int = 36, omit: int = -1) -> tuple[pd.DataFrame, list[tuple[int, str]]]:
    out = df.copy()
    terms = []
    for h in range(-window, window + 1):
        if h == omit:
            continue
        name = safe_term_name(h)
        out[name] = (out["event_time"] == h).astype(int)
        terms.append((h, name))
    return out, terms


def run_event_model(df: pd.DataFrame, y: str, window: int = 36) -> pd.DataFrame:
    data = df.dropna(subset=[y]).copy()
    data = data[(data["event_time"] >= -window) & (data["event_time"] <= window)].copy()
    data, terms = add_event_dummies(data, window=window, omit=-1)
    rhs = " + ".join([name for _, name in terms] + ["C(month_num)"])
    formula = f"{y} ~ {rhs}"
    res = smf.ols(formula, data=data).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    rows = []
    for h, name in terms:
        rows.append({
            "dep_var": y,
            "event_time": h,
            "coef": res.params.get(name, float("nan")),
            "std_err": res.bse.get(name, float("nan")),
            "p_value": res.pvalues.get(name, float("nan")),
            "nobs": res.nobs,
            "rsquared": getattr(res, "rsquared", float("nan")),
        })
    return pd.DataFrame(rows)


def plot_event(coefs: pd.DataFrame, y: str) -> None:
    plt = setup_matplotlib()
    g = coefs[coefs["dep_var"] == y].copy().sort_values("event_time")
    if g.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axhline(0, linewidth=1)
    ax.axvline(0, linestyle="--", linewidth=1)
    ax.errorbar(g["event_time"], g["coef"], yerr=1.96*g["std_err"], fmt="o", markersize=3, linewidth=1)
    ax.set_title(f"Event Study around 2022-12: {y}", loc="center", pad=16)
    ax.set_xlabel("Months relative to 2022-12")
    ax.set_ylabel("Coefficient relative to month -1")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    safe_y = re.sub(r"[^a-zA-Z0-9_]+", "_", y)
    fig.savefig(FIG_DIR / f"05_event_study_{safe_y}.png", dpi=240)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=36)
    args = parser.parse_args()
    path = PROCESSED_DIR / "Q1_monthly_overall_clean.csv"
    if not path.exists():
        raise FileNotFoundError("Run 01_clean_data.py first.")
    df = pd.read_csv(path, parse_dates=["month"])
    yvars = [c for c in ["log_question_count", "log_answer_post_count", "avg_body_length", "avg_code_block_count", "accepted_rate_optional"] if c in df.columns]
    results = []
    for y in yvars:
        results.append(run_event_model(df, y, window=args.window))
    coefs = pd.concat(results, ignore_index=True)
    save_df(coefs, MODEL_DIR / "event_study_coefficients.csv")
    for y in yvars:
        plot_event(coefs, y)
    print("Saved event study coefficients and figures.")


if __name__ == "__main__":
    main()
