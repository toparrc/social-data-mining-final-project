from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.formula.api as smf


ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "outputs" / "q1_index_pca" / "q1_function_indices.csv"

OUTPUT_DIR = ROOT / "outputs" / "q1_counterfactual"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

CUTOFF = pd.Timestamp("2022-12-01")

INDEX_COLS = {
    "activity_index": "Activity Index",
    "complexity_index": "Complexity Index",
    "resolution_strain_index": "Resolution Strain Index",
}


def prepare_data() -> pd.DataFrame:
    df = pd.read_csv(INPUT_PATH)
    df["month"] = pd.to_datetime(df["month"])
    df = df.sort_values("month").reset_index(drop=True)

    # Recreate time variables locally, so the script is not sensitive to older cleaned files.
    df["time_index"] = range(len(df))
    df["month_num"] = df["month"].dt.month
    df["post"] = (df["month"] >= CUTOFF).astype(int)

    return df


def fit_counterfactual(df: pd.DataFrame, outcome: str):
    """
    Fit pre-period seasonal linear trend:
        Y_t = alpha + beta * time_index + month-of-year FE + error

    Then predict all months using the pre-period relationship.
    Post-period predictions are interpreted as pre-trend-based counterfactuals.
    """
    pre_df = df[df["month"] < CUTOFF].copy()

    formula = f"{outcome} ~ time_index + C(month_num)"
    model = smf.ols(formula, data=pre_df).fit()

    pred = model.get_prediction(df)
    pred_summary = pred.summary_frame(alpha=0.05)

    out = df[["month", "time_index", "month_num", "post", outcome]].copy()
    out = out.rename(columns={outcome: "observed"})
    out["counterfactual"] = pred_summary["mean"].values
    out["cf_ci_low"] = pred_summary["mean_ci_lower"].values
    out["cf_ci_high"] = pred_summary["mean_ci_upper"].values
    out["gap_observed_minus_cf"] = out["observed"] - out["counterfactual"]
    out["outcome"] = outcome

    return model, out


def make_gap_summary(pred_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for outcome, g in pred_df.groupby("outcome"):
        post = g[g["post"] == 1].copy()
        rows.append(
            {
                "outcome": outcome,
                "post_months": len(post),
                "mean_observed_post": post["observed"].mean(),
                "mean_counterfactual_post": post["counterfactual"].mean(),
                "mean_gap_observed_minus_cf": post["gap_observed_minus_cf"].mean(),
                "last_observed": post["observed"].iloc[-1],
                "last_counterfactual": post["counterfactual"].iloc[-1],
                "last_gap_observed_minus_cf": post["gap_observed_minus_cf"].iloc[-1],
            }
        )

    return pd.DataFrame(rows)


def plot_counterfactual(pred_df: pd.DataFrame):
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    for ax, (outcome, label) in zip(axes, INDEX_COLS.items()):
        g = pred_df[pred_df["outcome"] == outcome].copy()

        pre = g[g["month"] < CUTOFF]
        post = g[g["month"] >= CUTOFF]

        ax.plot(g["month"], g["observed"], label="Observed", linewidth=1.8)

        # Show pre-period fitted line lightly, and post-period counterfactual clearly.
        ax.plot(pre["month"], pre["counterfactual"], linestyle="--", linewidth=1.2, label="Pre-trend fit")
        ax.plot(post["month"], post["counterfactual"], linestyle="--", linewidth=1.8, label="Counterfactual projection")

        ax.fill_between(
            post["month"],
            post["cf_ci_low"],
            post["cf_ci_high"],
            alpha=0.15,
            label="95% CI for counterfactual mean",
        )

        ax.axvline(CUTOFF, linestyle=":", linewidth=1.5)
        ax.set_title(label, loc="center", pad=14)
        ax.set_ylabel("Index value")
        ax.grid(True, alpha=0.25)

    axes[-1].set_xlabel("Month")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)

    fig.suptitle("Q1 Counterfactual Projection Based on Pre-ChatGPT Trend", x=0.5, y=0.98, ha="center")
    fig.tight_layout(rect=[0, 0.06, 1, 0.90])

    out_path = FIG_DIR / "q1_counterfactual_function_indices.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    df = prepare_data()

    all_predictions = []
    model_rows = []

    for outcome in INDEX_COLS:
        model, pred = fit_counterfactual(df, outcome)
        all_predictions.append(pred)

        model_rows.append(
            {
                "outcome": outcome,
                "n_pre_months": int((df["month"] < CUTOFF).sum()),
                "pre_trend_coef": model.params.get("time_index"),
                "pre_trend_pvalue": model.pvalues.get("time_index"),
                "r_squared_pre_model": model.rsquared,
                "aic_pre_model": model.aic,
            }
        )

    pred_df = pd.concat(all_predictions, ignore_index=True)

    pred_df.to_csv(
        TABLE_DIR / "q1_counterfactual_predictions.csv",
        index=False,
    )

    pd.DataFrame(model_rows).to_csv(
        TABLE_DIR / "q1_counterfactual_pretrend_model_summary.csv",
        index=False,
    )

    gap_summary = make_gap_summary(pred_df)
    gap_summary.to_csv(
        TABLE_DIR / "q1_counterfactual_gap_summary.csv",
        index=False,
    )

    plot_counterfactual(pred_df)

    print("Saved:")
    print(f"  {TABLE_DIR / 'q1_counterfactual_predictions.csv'}")
    print(f"  {TABLE_DIR / 'q1_counterfactual_pretrend_model_summary.csv'}")
    print(f"  {TABLE_DIR / 'q1_counterfactual_gap_summary.csv'}")
    print(f"  {FIG_DIR / 'q1_counterfactual_function_indices.png'}")


if __name__ == "__main__":
    main()
