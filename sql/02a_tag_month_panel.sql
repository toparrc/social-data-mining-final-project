/*
SEDE SQL: tag_month_panel.csv
Export result as CSV and save to data/raw/tag_month_panel.csv

Full tag-month panel query for the selected Stack Overflow tags.
This version computes title/body/code/tag complexity metrics directly in the
monthly tag aggregates. If the full 2018-2025 query times out on SEDE, run it
by year or by month and concatenate the exported CSV files locally.
*/

DECLARE @start_date DATE = '2018-01-01';
DECLARE @end_date   DATE = '2018-02-01';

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
