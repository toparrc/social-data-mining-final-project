/*
SEDE SQL: monthly_overall.csv
Paste this into https://data.stackexchange.com/stackoverflow/query/new
Export result as CSV and save to data/raw/monthly_overall.csv

Sample period: 2018-01 to 2025-12
Cutoff in local Python scripts: 2022-12

This lightweight version avoids full Body text scans, which often timeout on
SEDE. Use question_tag_sample.csv for body/code complexity metrics.
*/

WITH q AS (
    SELECT
        DATEFROMPARTS(YEAR(CreationDate), MONTH(CreationDate), 1) AS month,
        COUNT(*) AS question_count,
        AVG(CAST(LEN(Title) AS FLOAT)) AS avg_title_length,
        AVG(CAST(AnswerCount AS FLOAT)) AS avg_answer_count_per_question,
        AVG(CAST(CASE WHEN AcceptedAnswerId IS NOT NULL THEN 1 ELSE 0 END AS FLOAT)) AS accepted_rate_optional,
        AVG(CAST(CASE WHEN ClosedDate IS NOT NULL THEN 1 ELSE 0 END AS FLOAT)) AS closed_rate_optional
    FROM Posts
    WHERE PostTypeId = 1
      AND CreationDate >= '2018-01-01'
      AND CreationDate <  '2026-01-01'
    GROUP BY DATEFROMPARTS(YEAR(CreationDate), MONTH(CreationDate), 1)
),
a AS (
    SELECT
        DATEFROMPARTS(YEAR(CreationDate), MONTH(CreationDate), 1) AS month,
        COUNT(*) AS answer_post_count
    FROM Posts
    WHERE PostTypeId = 2
      AND CreationDate >= '2018-01-01'
      AND CreationDate <  '2026-01-01'
    GROUP BY DATEFROMPARTS(YEAR(CreationDate), MONTH(CreationDate), 1)
)
SELECT
    q.month,
    q.question_count,
    a.answer_post_count,
    CAST(a.answer_post_count AS FLOAT) / NULLIF(q.question_count, 0) AS q_to_a_ratio,
    q.avg_title_length,
    q.avg_answer_count_per_question,
    q.accepted_rate_optional,
    q.closed_rate_optional
FROM q
LEFT JOIN a ON q.month = a.month
ORDER BY q.month;
