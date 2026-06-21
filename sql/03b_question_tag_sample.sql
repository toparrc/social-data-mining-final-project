/*
SEDE SQL: core_question_sample.csv
Export result as CSV and save to data/raw/core_question_sample.csv

Question-level sample from the core technical-question universe used in Q3.
The Q3 analysis window contains every Stack Overflow question from 2021-01
through 2024-12 carrying at least one of these tags:
python, javascript, java, c#, c++, sql, r, php.

The broader 2018-2025 universe is diagnosed separately by
sql/03a_core_universe_coverage.sql. The narrower Q3 window gives near-balanced
pre/post durations, reduces long-run platform drift, and limits the exposure-age
imbalance in snapshot resolution outcomes.

The sampling unit is question_id. Questions are sampled within creation_month,
without tag-specific quotas. Each question therefore appears at most once, and
the observed tag mix follows the natural composition of the core universe.
Within each month, a seeded SHA-256 hash of question_id provides deterministic
pseudo-random ordering, so rerunning the same window returns the same sample.

Default monthly rule:
- sample about 1% of each creation_month stratum
- keep at least 200 rows per non-empty month
- cap each month at 1000 rows
- if a month contains fewer than 200 core-universe questions, keep all of them

The query ranks candidate questions first, then computes Body/code/tag metrics
only for the sampled rows. This keeps the query lighter than calculating Body
metrics before ROW_NUMBER filtering, while preserving question-level complexity
variables for Q3.

Recommended use:
- run by month or quarter on SEDE, then concatenate exported CSVs locally
- use sql/03a_core_universe_coverage.sql before interpreting this sample
- use the eight non-exclusive tag indicators for description or controls
- use sample_weight for pooled distributions and decompositions because the
  monthly minimum/cap can produce different sampling fractions across months

Sampling limitation:
- this represents the eight-tag core technical-question universe, not every
  Stack Overflow question
- coverage of the full site must be established empirically before describing
  the universe as representative of mainstream programming help-seeking
- answer, acceptance, score, and view fields are current snapshots rather than
  fixed-window outcomes; control age_days or use an older-sample robustness check
*/

DECLARE @start_date DATE = '2021-01-01';
DECLARE @end_date   DATE = '2021-02-01';

WITH selected_tags AS (
    SELECT Id, TagName
    FROM Tags
    WHERE TagName IN ('python','javascript','java','c#','c++','sql','r','php')
),
base AS (
    SELECT
        p.Id AS question_id,
        p.CreationDate,
        DATEFROMPARTS(YEAR(p.CreationDate), MONTH(p.CreationDate), 1) AS creation_month,
        COUNT(*) OVER (
            PARTITION BY DATEFROMPARTS(YEAR(p.CreationDate), MONTH(p.CreationDate), 1)
        ) AS stratum_n,
        ROW_NUMBER() OVER (
            PARTITION BY DATEFROMPARTS(YEAR(p.CreationDate), MONTH(p.CreationDate), 1)
            ORDER BY
                HASHBYTES(
                    'SHA2_256',
                    CONCAT('q3-core-v1-', CAST(p.Id AS VARCHAR(32)))
                ),
                p.Id
        ) AS rn
    FROM Posts p
    WHERE p.PostTypeId = 1
      AND p.CreationDate >= @start_date
      AND p.CreationDate <  @end_date
      AND EXISTS (
          SELECT 1
          FROM PostTags pt
          JOIN selected_tags st ON pt.TagId = st.Id
          WHERE pt.PostId = p.Id
      )
),
sampled AS (
    SELECT
        question_id,
        CreationDate,
        creation_month,
        stratum_n,
        CASE
            WHEN stratum_n <= 200 THEN stratum_n
            WHEN CEILING(stratum_n * 0.01) < 200 THEN 200
            WHEN CEILING(stratum_n * 0.01) > 1000 THEN 1000
            ELSE CEILING(stratum_n * 0.01)
        END AS target_n,
        rn
    FROM base
    WHERE rn <= CASE
        WHEN stratum_n <= 200 THEN stratum_n
        WHEN CEILING(stratum_n * 0.01) < 200 THEN 200
        WHEN CEILING(stratum_n * 0.01) > 1000 THEN 1000
        ELSE CEILING(stratum_n * 0.01)
    END
)
SELECT
    s.question_id,
    s.CreationDate AS creation_date,
    s.creation_month,
    CASE WHEN s.CreationDate >= '2022-12-01' THEN 1 ELSE 0 END AS post,
    LEN(p.Title) AS title_length,
    LEN(p.Body) AS body_length,
    (LEN(p.Body) - LEN(REPLACE(p.Body, '<code>', ''))) / LEN('<code>') AS code_block_count,
    CASE
        WHEN p.Tags IS NULL OR p.Tags = '' THEN 0
        ELSE LEN(p.Tags) - LEN(REPLACE(p.Tags, '<', ''))
    END AS tag_count,
    p.Tags AS all_tags,
    CASE WHEN p.Tags LIKE '%<python>%' THEN 1 ELSE 0 END AS has_python,
    CASE WHEN p.Tags LIKE '%<javascript>%' THEN 1 ELSE 0 END AS has_javascript,
    CASE WHEN p.Tags LIKE '%<java>%' THEN 1 ELSE 0 END AS has_java,
    CASE WHEN p.Tags LIKE '%<c#>%' THEN 1 ELSE 0 END AS has_csharp,
    CASE WHEN p.Tags LIKE '%<c++>%' THEN 1 ELSE 0 END AS has_cpp,
    CASE WHEN p.Tags LIKE '%<sql>%' THEN 1 ELSE 0 END AS has_sql,
    CASE WHEN p.Tags LIKE '%<r>%' THEN 1 ELSE 0 END AS has_r,
    CASE WHEN p.Tags LIKE '%<php>%' THEN 1 ELSE 0 END AS has_php,
    p.AnswerCount AS answer_count_snapshot,
    CASE WHEN p.AcceptedAnswerId IS NOT NULL THEN 1 ELSE 0 END AS has_accepted,
    CASE WHEN p.AcceptedAnswerId IS NULL THEN 1 ELSE 0 END AS not_accepted,
    CASE WHEN p.AnswerCount = 0 THEN 1 ELSE 0 END AS no_answer,
    CASE WHEN p.ClosedDate IS NOT NULL THEN 1 ELSE 0 END AS closed_flag_optional,
    p.Score AS score_snapshot_optional,
    p.ViewCount AS view_count_optional,
    DATEDIFF(DAY, p.CreationDate, GETDATE()) AS age_days,
    CAST(p.ViewCount AS FLOAT) / NULLIF(CAST(DATEDIFF(DAY, p.CreationDate, GETDATE()) AS FLOAT), 0.0) AS views_per_day,
    LOG(1.0 + CAST(p.ViewCount AS FLOAT) / NULLIF(CAST(DATEDIFF(DAY, p.CreationDate, GETDATE()) AS FLOAT), 0.0)) AS log_views_per_day,
    s.stratum_n,
    s.target_n,
    CAST(s.stratum_n AS FLOAT) / NULLIF(CAST(s.target_n AS FLOAT), 0.0) AS sample_weight,
    s.rn
FROM sampled s
JOIN Posts p ON p.Id = s.question_id
ORDER BY s.creation_month, s.rn;
