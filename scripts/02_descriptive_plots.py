from __future__ import annotations

from pathlib import Path

import pandas as pd

from utils import PROCESSED_DIR, FIG_DIR, TABLE_DIR, setup_matplotlib, save_df


def plot_overall(monthly: pd.DataFrame) -> None:
    plt = setup_matplotlib()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(monthly["month"], monthly["question_count"], label="Questions")
    if "answer_post_count" in monthly.columns:
        ax.plot(monthly["month"], monthly["answer_post_count"], label="Answers")
    ax.axvline(pd.Timestamp("2022-12-01"), linestyle="--", linewidth=1, label="2022-12 cutoff")
    ax.set_title("Monthly Stack Overflow Activity", loc="center", pad=16)
    ax.set_xlabel("Month")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(FIG_DIR / "01_overall_activity.png", dpi=240)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    for c in ["avg_title_length", "avg_body_length", "avg_code_block_count", "avg_answer_count_per_question"]:
        if c in monthly.columns:
            # z-score for common scale
            s = (monthly[c] - monthly[c].mean()) / monthly[c].std(ddof=0)
            ax.plot(monthly["month"], s, label=c)
    ax.axvline(pd.Timestamp("2022-12-01"), linestyle="--", linewidth=1, label="2022-12 cutoff")
    ax.set_title("Monthly Complexity Indicators (z-scored)", loc="center", pad=16)
    ax.set_xlabel("Month")
    ax.set_ylabel("z-score")
    ax.legend()
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(FIG_DIR / "02_complexity_trends.png", dpi=240)
    plt.close(fig)


def plot_tag(tag_panel: pd.DataFrame) -> None:
    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(10, 5))
    for tag, g in tag_panel.groupby("tag"):
        ax.plot(g["month"], g["question_count"], label=tag, linewidth=1.4)
    ax.axvline(pd.Timestamp("2022-12-01"), linestyle="--", linewidth=1)
    ax.set_title("Monthly Question Counts by Tag", loc="center", pad=16)
    ax.set_xlabel("Month")
    ax.set_ylabel("Question count")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(FIG_DIR / "03_tag_question_counts.png", dpi=240)
    plt.close(fig)


def plot_question_sample(qs: pd.DataFrame) -> None:
    plt = setup_matplotlib()
    if "body_length" not in qs.columns:
        return
    plot_df = qs.copy()
    plot_df["period"] = plot_df["post"].map({0: "Pre", 1: "Post"})
    cols = [c for c in ["log_body_length", "code_block_count", "title_length", "answer_count_snapshot"] if c in plot_df.columns]
    for c in cols:
        fig, ax = plt.subplots(figsize=(7, 5))
        plot_df.boxplot(column=c, by="period", ax=ax)
        ax.set_title(f"Pre/Post Distribution: {c}", loc="center", pad=16)
        ax.set_xlabel("Period")
        ax.set_ylabel(c)
        fig.suptitle("")
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        fig.savefig(FIG_DIR / f"04_pre_post_{c}_boxplot.png", dpi=240)
        plt.close(fig)


def main() -> None:
    monthly_path = PROCESSED_DIR / "Q1_monthly_overall_clean.csv"
    if not monthly_path.exists():
        raise FileNotFoundError("Run scripts/01_clean_data.py first.")
    monthly = pd.read_csv(monthly_path, parse_dates=["month"])
    save_df(monthly.describe(include="all").transpose().reset_index().rename(columns={"index": "variable"}), TABLE_DIR / "descriptive_monthly.csv")
    plot_overall(monthly)

    tag_path = PROCESSED_DIR / "Q2_tag_month_panel_clean.csv"
    if tag_path.exists():
        tag_panel = pd.read_csv(tag_path, parse_dates=["month"])
        save_df(tag_panel.groupby("tag").agg({"question_count": ["mean", "std", "min", "max"], "avg_body_length": "mean"}).reset_index(), TABLE_DIR / "descriptive_tag_month.csv")
        plot_tag(tag_panel)

    qs_path = PROCESSED_DIR / "Q3_question_tag_sample_clean.csv"
    if qs_path.exists():
        qs = pd.read_csv(qs_path, parse_dates=["month"])
        save_df(qs.describe(include="all").transpose().reset_index().rename(columns={"index": "variable"}), TABLE_DIR / "descriptive_question_sample.csv")
        plot_question_sample(qs)

    print("Figures saved to", FIG_DIR)


if __name__ == "__main__":
    main()
