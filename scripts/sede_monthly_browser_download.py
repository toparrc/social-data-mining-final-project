from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path
from typing import Iterable

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PARTS_DIR = RAW_DIR / "monthly_parts"
SEDE_URL = "https://data.stackexchange.com/stackoverflow/query/new"

TAG_SQL_TEMPLATE = """
/* tag_month_panel_full_single_month: {year}-{month:02d} */
DECLARE @start_date DATE = '{start_date}';
DECLARE @end_date   DATE = '{end_date}';

WITH selected_tags AS (
    SELECT Id, TagName
    FROM Tags
    WHERE TagName IN ('python','javascript','java','c#','c++','sql','r','php')
)
SELECT
    DATEFROMPARTS(YEAR(p.CreationDate), MONTH(p.CreationDate), 1) AS month,
    t.TagName AS tag,
    COUNT(*) AS question_count,
    AVG(CAST(LEN(p.Title) AS FLOAT)) AS avg_title_length,
    AVG(CAST(LEN(p.Body) AS FLOAT)) AS avg_body_length,
    AVG(CAST((LEN(p.Body) - LEN(REPLACE(p.Body, '<code>', ''))) / LEN('<code>') AS FLOAT)) AS avg_code_block_count,
    AVG(CAST(
        CASE
            WHEN p.Tags IS NULL OR p.Tags = '' THEN 0
            ELSE LEN(p.Tags) - LEN(REPLACE(p.Tags, '<', ''))
        END
    AS FLOAT)) AS avg_tag_count,
    AVG(CAST(p.AnswerCount AS FLOAT)) AS avg_answer_count_per_question,
    AVG(CAST(CASE WHEN p.AcceptedAnswerId IS NOT NULL THEN 1 ELSE 0 END AS FLOAT)) AS accepted_rate_optional,
    AVG(CAST(CASE WHEN p.ClosedDate IS NOT NULL THEN 1 ELSE 0 END AS FLOAT)) AS closed_rate_optional
FROM Posts p
JOIN PostTags pt ON p.Id = pt.PostId
JOIN selected_tags t ON pt.TagId = t.Id
WHERE p.PostTypeId = 1
  AND p.CreationDate >= @start_date
  AND p.CreationDate <  @end_date
GROUP BY
    DATEFROMPARTS(YEAR(p.CreationDate), MONTH(p.CreationDate), 1),
    t.TagName
ORDER BY month, tag;
"""

QUESTION_SQL_TEMPLATE = """
/* question_tag_sample_full_single_month: {year}-{month:02d} */
DECLARE @start_date DATE = '{start_date}';
DECLARE @end_date   DATE = '{end_date}';

WITH selected_tags AS (
    SELECT Id, TagName
    FROM Tags
    WHERE TagName IN ('python','javascript','java','c#','c++','sql','r','php')
),
base AS (
    SELECT
        p.Id AS question_id,
        st.TagName AS sample_tag,
        p.CreationDate,
        DATEFROMPARTS(YEAR(p.CreationDate), MONTH(p.CreationDate), 1) AS creation_month,
        COUNT(*) OVER (
            PARTITION BY st.TagName,
                         DATEFROMPARTS(YEAR(p.CreationDate), MONTH(p.CreationDate), 1)
        ) AS stratum_n,
        ROW_NUMBER() OVER (
            PARTITION BY st.TagName,
                         DATEFROMPARTS(YEAR(p.CreationDate), MONTH(p.CreationDate), 1)
            ORDER BY ABS(CHECKSUM(CAST(p.Id AS VARCHAR(32))))
        ) AS rn
    FROM Posts p
    JOIN PostTags pt ON p.Id = pt.PostId
    JOIN selected_tags st ON pt.TagId = st.Id
    WHERE p.PostTypeId = 1
      AND p.CreationDate >= @start_date
      AND p.CreationDate <  @end_date
),
sampled AS (
    SELECT
        question_id,
        sample_tag,
        CreationDate,
        creation_month,
        stratum_n,
        rn
    FROM base
    WHERE rn <= CASE
        WHEN CEILING(stratum_n * 0.01) < 20 THEN 20
        WHEN CEILING(stratum_n * 0.01) > 150 THEN 150
        ELSE CEILING(stratum_n * 0.01)
    END
)
SELECT
    s.question_id,
    s.sample_tag,
    s.CreationDate AS creation_date,
    s.creation_month,
    LEN(p.Title) AS title_length,
    LEN(p.Body) AS body_length,
    (LEN(p.Body) - LEN(REPLACE(p.Body, '<code>', ''))) / LEN('<code>') AS code_block_count,
    CASE
        WHEN p.Tags IS NULL OR p.Tags = '' THEN 0
        ELSE LEN(p.Tags) - LEN(REPLACE(p.Tags, '<', ''))
    END AS tag_count,
    p.AnswerCount AS answer_count_snapshot,
    CASE WHEN p.AcceptedAnswerId IS NOT NULL THEN 1 ELSE 0 END AS has_accepted,
    CASE WHEN p.ClosedDate IS NOT NULL THEN 1 ELSE 0 END AS closed_flag_optional,
    p.Score AS score_snapshot_optional,
    p.ViewCount AS view_count_optional,
    s.stratum_n,
    s.rn
FROM sampled s
JOIN Posts p ON p.Id = s.question_id
ORDER BY s.creation_month, s.sample_tag, s.question_id;
"""


def month_iter(start: str, end: str) -> Iterable[tuple[int, int]]:
    sy, sm = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    y, m = sy, sm
    while (y, m) <= (ey, em):
        yield y, m
        m += 1
        if m == 13:
            y += 1
            m = 1


def next_month(year: int, month: int) -> tuple[int, int]:
    return (year + 1, 1) if month == 12 else (year, month + 1)


def render_sql(kind: str, year: int, month: int) -> str:
    ny, nm = next_month(year, month)
    start_date = f"{year:04d}-{month:02d}-01"
    end_date = f"{ny:04d}-{nm:02d}-01"
    template = TAG_SQL_TEMPLATE if kind == "tag" else QUESTION_SQL_TEMPLATE
    return template.format(year=year, month=month, start_date=start_date, end_date=end_date)


def out_path(kind: str, year: int, month: int) -> Path:
    subdir = PARTS_DIR / ("tag_month_panel" if kind == "tag" else "question_tag_sample")
    name = "tag_month_panel_full" if kind == "tag" else "question_tag_sample_full"
    return subdir / f"{name}_{year:04d}_{month:02d}.csv"


def wait_for_manual(page, message: str) -> None:
    print("\n" + "=" * 72)
    print(message)
    print("在打开的浏览器里处理完后，回到终端按 Enter 继续。")
    print("=" * 72)
    input()
    try:
        page.wait_for_load_state("networkidle", timeout=10_000)
    except PlaywrightTimeoutError:
        pass


def fill_editor(page, sql: str) -> None:
    editor = page.locator(".CodeMirror").first
    editor.wait_for(timeout=30_000)
    editor.click()
    page.keyboard.press("Control+A")
    page.keyboard.insert_text(sql)


def click_run(page) -> None:
    candidates = [
        page.get_by_role("button", name=re.compile("run", re.I)),
        page.get_by_role("link", name=re.compile("run", re.I)),
        page.locator("input[type=submit][value*='Run']"),
        page.locator("button:has-text('Run')"),
        page.locator("a:has-text('Run')"),
    ]
    for loc in candidates:
        try:
            if loc.first.is_visible(timeout=2_000):
                loc.first.click()
                return
        except Exception:
            continue
    raise RuntimeError("Could not find Run button/link on SEDE page.")


def download_csv(page, dest: Path, timeout_ms: int) -> None:
    csv_candidates = [
        page.get_by_role("link", name=re.compile("CSV", re.I)),
        page.locator("a[href*='csv']"),
        page.locator("a:has-text('Download CSV')"),
    ]
    deadline = time.time() + timeout_ms / 1000
    while time.time() < deadline:
        text = page.locator("body").inner_text(timeout=5_000)
        if '"captcha"' in text or "captcha" in text.lower():
            wait_for_manual(page, "SEDE 要求 captcha/验证。")
        for loc in csv_candidates:
            try:
                if loc.first.is_visible(timeout=1_000):
                    with page.expect_download(timeout=30_000) as download_info:
                        loc.first.click()
                    download = download_info.value
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    download.save_as(dest)
                    return
            except PlaywrightTimeoutError:
                raise
            except Exception:
                continue
        page.wait_for_timeout(3_000)
    wait_for_manual(page, "没有检测到 CSV 下载链接。请确认查询已完成，必要时手动点一下结果页。")
    download_csv(page, dest, 60_000)


def run_one(page, kind: str, year: int, month: int, timeout_ms: int, force: bool) -> None:
    dest = out_path(kind, year, month)
    if dest.exists() and not force:
        print(f"[SKIP] {dest}")
        return
    sql = render_sql(kind, year, month)
    print(f"[RUN] {kind} {year:04d}-{month:02d} -> {dest}")
    page.goto(SEDE_URL, wait_until="domcontentloaded", timeout=60_000)
    if "captcha" in page.locator("body").inner_text(timeout=10_000).lower():
        wait_for_manual(page, "打开 query 页面时遇到 captcha/验证。")
    fill_editor(page, sql)
    click_run(page)
    download_csv(page, dest, timeout_ms=timeout_ms)
    print(f"[OK] saved {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Semi-automated SEDE monthly CSV downloader for SO AI impact project.")
    parser.add_argument("--kind", choices=["tag", "question", "both"], default="both", help="02 tag panel, 03 question sample, or both.")
    parser.add_argument("--start", default="2018-01", help="Start month YYYY-MM")
    parser.add_argument("--end", default="2025-12", help="End month YYYY-MM")
    parser.add_argument("--profile-dir", default=str(PROJECT_ROOT / ".sede_browser_profile"), help="Persistent browser profile directory.")
    parser.add_argument("--timeout-minutes", type=int, default=8, help="Per-query wait timeout.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing monthly CSVs.")
    parser.add_argument("--pause-first", action="store_true", default=True, help="Pause after opening browser so you can login/pass captcha.")
    args = parser.parse_args()

    kinds = ["tag", "question"] if args.kind == "both" else [args.kind]
    PARTS_DIR.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    conda_prefix = env.get("CONDA_PREFIX")
    if conda_prefix:
        conda_lib = str(Path(conda_prefix) / "lib")
        old_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = conda_lib if not old_ld else conda_lib + ":" + old_ld

    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(
            args.profile_dir,
            headless=False,
            accept_downloads=True,
            viewport={"width": 1400, "height": 950},
            env=env,
        )
        page = context.pages[0] if context.pages else context.new_page()
        page.goto(SEDE_URL, wait_until="domcontentloaded", timeout=60_000)
        if args.pause_first:
            wait_for_manual(page, "请先登录 SEDE / Stack Exchange，并处理可能出现的 captcha。")
        for year, month in month_iter(args.start, args.end):
            for kind in kinds:
                run_one(page, kind, year, month, args.timeout_minutes * 60_000, args.force)
        context.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        raise SystemExit(130)
