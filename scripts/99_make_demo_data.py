from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)
months = pd.date_range("2018-01-01", "2025-12-01", freq="MS")
cutoff = pd.Timestamp("2022-12-01")
time_index = np.arange(len(months))
post = (months >= cutoff).astype(int)
after = np.maximum(0, time_index - np.where(months == cutoff)[0][0] + 1)
season = 0.08 * np.sin(2 * np.pi * np.array([m.month for m in months]) / 12)

# Demo overall: decline accelerates post cutoff; complexity rises.
question_count = np.exp(10.0 - 0.006*time_index - 0.18*post - 0.018*after + season + rng.normal(0, 0.04, len(months))).astype(int)
answer_count = np.exp(10.5 - 0.010*time_index - 0.12*post - 0.023*after + season + rng.normal(0, 0.05, len(months))).astype(int)
monthly = pd.DataFrame({
    "month": months,
    "question_count": question_count,
    "answer_post_count": answer_count,
    "q_to_a_ratio": answer_count / question_count,
    "avg_title_length": 55 + 0.03*time_index + 1.5*post + 0.06*after + rng.normal(0, 1.2, len(months)),
    "avg_body_length": 1250 + 2.5*time_index + 80*post + 10*after + rng.normal(0, 40, len(months)),
    "avg_code_block_count": 1.7 + 0.002*time_index + 0.12*post + 0.008*after + rng.normal(0, 0.04, len(months)),
    "avg_answer_count_per_question": 1.6 - 0.002*time_index - 0.05*post - 0.002*after + rng.normal(0, 0.03, len(months)),
    "accepted_rate_optional": 0.56 - 0.0005*time_index - 0.02*post - 0.0008*after + rng.normal(0, 0.01, len(months)),
    "closed_rate_optional": 0.09 + 0.0005*time_index + 0.003*post + rng.normal(0, 0.003, len(months)),
})
monthly.to_csv(RAW / "monthly_overall.csv", index=False, encoding="utf-8-sig")

# Demo tag panel.
tags = ["python", "javascript", "java", "c#", "c++", "sql", "r", "php"]
rows = []
for j, tag in enumerate(tags):
    base = 8.8 + 0.12*rng.normal()
    decline = -0.005 - 0.002*rng.random()
    post_level = -0.08 - 0.04*rng.random()
    post_slope = -0.010 - 0.010*rng.random()
    if tag in ["python", "javascript", "sql"]:
        post_slope -= 0.008
    for i, m in enumerate(months):
        p = int(m >= cutoff)
        a = max(0, i - np.where(months == cutoff)[0][0] + 1)
        q = np.exp(base + decline*i + post_level*p + post_slope*a + 0.06*np.sin(2*np.pi*m.month/12) + rng.normal(0, .08))
        rows.append({
            "month": m,
            "tag": tag,
            "question_count": int(q),
            "avg_title_length": 50 + 2*p + 0.04*a + rng.normal(0, 1),
            "avg_body_length": 1100 + 25*j + 70*p + 8*a + rng.normal(0, 60),
            "avg_code_block_count": 1.5 + .08*j/len(tags) + 0.10*p + .006*a + rng.normal(0, .05),
            "avg_answer_count_per_question": 1.5 - .03*p - .002*a + rng.normal(0, .04),
            "accepted_rate_optional": 0.55 - .015*p - .001*a + rng.normal(0, .015),
            "closed_rate_optional": 0.08 + .002*p + rng.normal(0, .006),
        })
tag_panel = pd.DataFrame(rows)
tag_panel.to_csv(RAW / "tag_month_panel.csv", index=False, encoding="utf-8-sig")

# Demo question sample.
qrows = []
qid = 1
for tag in tags:
    for m in months:
        p = int(m >= cutoff)
        n = 50
        for _ in range(n):
            body_len = rng.lognormal(mean=7.1 + 0.12*p, sigma=0.55)
            code_blocks = rng.poisson(1.2 + 0.35*p)
            has_acc = rng.random() < (0.55 - 0.04*p - 0.02*min(code_blocks, 5))
            qrows.append({
                "question_id": qid,
                "sample_tag": tag,
                "creation_date": m + pd.Timedelta(days=int(rng.integers(0, 28))),
                "creation_month": m,
                "title_length": max(10, int(rng.normal(55 + 2*p, 12))),
                "body_length": int(body_len),
                "code_block_count": int(code_blocks),
                "answer_count_snapshot": int(rng.poisson(1.4 - 0.1*p + 0.1*code_blocks)),
                "has_accepted": int(has_acc),
                "closed_flag_optional": int(rng.random() < 0.08),
                "score_snapshot_optional": int(rng.normal(2, 4)),
                "view_count_optional": int(rng.lognormal(6.5, 1.1)),
            })
            qid += 1
pd.DataFrame(qrows).to_csv(RAW / "question_tag_sample.csv", index=False, encoding="utf-8-sig")

print("Demo data written to", RAW)
print("Files: monthly_overall.csv, tag_month_panel.csv, question_tag_sample.csv")
