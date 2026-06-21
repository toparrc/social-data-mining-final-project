from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.formula.api as smf


ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "outputs" / "q1_index_pca" / "q1_function_indices.csv"

OUTPUT_DIR = ROOT / "outputs" / "q1_segmented_fit"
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

    # Recreate segmented regression variables locally.
    # This avoids relying on older intermediate files.
    df["time_index"] = range(len(df))
    cutoff_idx = df.loc[df["month"] == CUTOFF, "time_index"].iloc[0]

    df["post"] = (df["month"] >= CUTOFF).astype(int)
    df["after_trend"] = (df["time_index"] - cutoff_idx).clip(lower=0)
    df["month_num"] = df["month"].dt.month

    return df


def fit_segmented_model(df: pd.DataFrame, outcome: str):
    formula = f"{outcome} ~ time_index + post + after_trend + C(month_num)"

    # HAC standard errors are safer for monthly time-series models.
    model = smf.ols(formula, data=df).fit(cov_type="HAC", cov_kwds={"maxlags": 3})

    fitted_df = df[["month", "time_index", "post", "after_trend", "month_num", outcome]].copy()
    fitted_df = fitted_df.rename(columns={outcome: "observed"})
    fitted_df["fitted"] = model.fittedvalues
    fitted_df["residual"] = fitted_df["observed"] - fitted_df["fitted"]
    fitted_df["outcome"] = outcome

    # Post-period slope = pre slope + slope change
    post_slope_test = model.t_test("time_index + after_trend = 0")
    post_slope_frame = post_slope_test.summary_frame()

    row = {
        "outcome": outcome,
        "n_months": int(model.nobs),
        "r_squared": model.rsquared,
        "aic": model.aic,

        "pre_slope_time_index": model.params.get("time_index"),
        "pre_slope_pvalue": model.pvalues.get("time_index"),

        "level_shift_post": model.params.get("post"),
        "level_shift_pvalue": model.pvalues.get("post"),

        "slope_change_after_trend": model.params.get("after_trend"),
        "slope_change_pvalue": model.pvalues.get("after_trend"),

        "post_slope_time_plus_after_trend": float(post_slope_frame["coef"].iloc[0]),
        "post_slope_pvalue": float(post_slope_frame["P>|z|"].iloc[0])
        if "P>|z|" in post_slope_frame.columns
        else float(post_slope_frame["P>|t|"].iloc[0]),
    }

    return model, fitted_df, row


def plot_segmented_fit(fitted_all: pd.DataFrame):
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    for ax, (outcome, label) in zip(axes, INDEX_COLS.items()):
        g = fitted_all[fitted_all["outcome"] == outcome].copy()

        ax.plot(g["month"], g["observed"], label="Observed", linewidth=1.5)
        ax.plot(g["month"], g["fitted"], linestyle="--", label="Segmented fitted", linewidth=1.8)
        ax.axvline(CUTOFF, linestyle=":", linewidth=1.5)

        ax.set_title(label, loc="center", pad=14)
        ax.set_ylabel("Index value")
        ax.grid(True, alpha=0.25)

    axes[-1].set_xlabel("Month")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)

    fig.suptitle("Q1 Segmented Regression Fit for Function Indices", x=0.5, y=0.98, ha="center")
    fig.tight_layout(rect=[0, 0.06, 1, 0.90])

    out_path = FIG_DIR / "q1_segmented_fit_function_indices.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_segmented_fit_separate(fitted_all: pd.DataFrame):
    for outcome, label in INDEX_COLS.items():
        g = fitted_all[fitted_all["outcome"] == outcome].copy()

        fig, ax = plt.subplots(figsize=(10, 4.5))

        ax.plot(g["month"], g["observed"], label="Observed", linewidth=1.5)
        ax.plot(g["month"], g["fitted"], linestyle="--", label="Segmented fitted", linewidth=1.8)
        ax.axvline(CUTOFF, linestyle=":", linewidth=1.5)

        ax.set_title(f"Segmented Regression Fit: {label}", loc="center", pad=16)
        ax.set_xlabel("Month")
        ax.set_ylabel("Index value")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)

        safe_name = outcome.replace("_index", "")
        out_path = FIG_DIR / f"q1_segmented_fit_{safe_name}.png"
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        fig.savefig(out_path, dpi=300)
        plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    df = prepare_data()

    fitted_list = []
    coef_rows = []

    for outcome in INDEX_COLS:
        model, fitted_df, coef_row = fit_segmented_model(df, outcome)
        fitted_list.append(fitted_df)
        coef_rows.append(coef_row)

    fitted_all = pd.concat(fitted_list, ignore_index=True)
    coef_table = pd.DataFrame(coef_rows)

    fitted_all.to_csv(TABLE_DIR / "q1_segmented_fit_values.csv", index=False)
    coef_table.to_csv(TABLE_DIR / "q1_segmented_fit_coefficients.csv", index=False)

    plot_segmented_fit(fitted_all)
    plot_segmented_fit_separate(fitted_all)

    print("Saved:")
    print(f"  {TABLE_DIR / 'q1_segmented_fit_values.csv'}")
    print(f"  {TABLE_DIR / 'q1_segmented_fit_coefficients.csv'}")
    print(f"  {FIG_DIR / 'q1_segmented_fit_function_indices.png'}")
    print(f"  {FIG_DIR / 'q1_segmented_fit_activity.png'}")
    print(f"  {FIG_DIR / 'q1_segmented_fit_complexity.png'}")
    print(f"  {FIG_DIR / 'q1_segmented_fit_resolution_strain.png'}")


if __name__ == "__main__":
    main()
