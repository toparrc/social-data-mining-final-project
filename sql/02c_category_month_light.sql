/*
SEDE SQL: four-module category_month_light.csv

Export result as CSV and save to:
    data/raw/category_month_light.csv

Purpose:
    Build a four-module category-month panel for Q2b exploratory
    heterogeneity analysis.

Window:
    2021-01-01 <= CreationDate < 2025-01-01

Modules:
    Data_Query
    Web_App
    Tooling_DevOps
    AI_ML

Classification rule:
    A question enters a module if it contains at least one tag in that module.
    Within each module, the same question is counted once even if it matches
    multiple tags in that module.
    Across modules, categories are non-exclusive: one question may enter
    multiple modules.

Notes:
    This version includes body length and code markup count, so it can support
    module-level activity, observable complexity, and answer-state analysis.
    The code count uses '<code>' to keep the same definition as Q1/Q2/Q3.
    If the query times out on SEDE, use the light no-body version instead.
*/

DECLARE @start_date DATE = '2021-01-01';
DECLARE @end_date   DATE = '2025-01-01';
DECLARE @cutoff     DATE = '2022-12-01';

;WITH months AS (
    SELECT @start_date AS month
    UNION ALL
    SELECT DATEADD(MONTH, 1, month)
    FROM months
    WHERE DATEADD(MONTH, 1, month) < @end_date
),
category_tags AS (
    SELECT *
    FROM (VALUES
        ('Data_Query', 'sql'),
        ('Data_Query', 'mysql'),
        ('Data_Query', 'postgresql'),
        ('Data_Query', 'pandas'),
        ('Data_Query', 'regex'),
        ('Data_Query', 'dataframe'),

        ('Web_App', 'html'),
        ('Web_App', 'css'),
        ('Web_App', 'javascript'),
        ('Web_App', 'reactjs'),
        ('Web_App', 'node.js'),
        ('Web_App', 'angular'),
        ('Web_App', 'vue.js'),

        ('Tooling_DevOps', 'git'),
        ('Tooling_DevOps', 'docker'),
        ('Tooling_DevOps', 'npm'),
        ('Tooling_DevOps', 'pip'),
        ('Tooling_DevOps', 'linux'),
        ('Tooling_DevOps', 'bash'),
        ('Tooling_DevOps', 'visual-studio-code'),

        ('AI_ML', 'machine-learning'),
        ('AI_ML', 'deep-learning'),
        ('AI_ML', 'neural-network'),
        ('AI_ML', 'nlp'),
        ('AI_ML', 'tensorflow'),
        ('AI_ML', 'keras'),
        ('AI_ML', 'pytorch'),
        ('AI_ML', 'scikit-learn'),
        ('AI_ML', 'computer-vision'),
        ('AI_ML', 'opencv')
    ) AS v(category, tag_name)
),
categories AS (
    SELECT DISTINCT category
    FROM category_tags
),
category_month_grid AS (
    SELECT
        c.category,
        m.month
    FROM categories c
    CROSS JOIN months m
),
all_monthly_questions AS (
    SELECT
        DATEFROMPARTS(YEAR(p.CreationDate), MONTH(p.CreationDate), 1) AS month,
        COUNT(*) AS all_question_count
    FROM Posts p
    WHERE p.PostTypeId = 1
      AND p.CreationDate >= @start_date
      AND p.CreationDate <  @end_date
    GROUP BY
        DATEFROMPARTS(YEAR(p.CreationDate), MONTH(p.CreationDate), 1)
),
matched_question_categories AS (
    SELECT DISTINCT
        ct.category,
        p.Id AS question_id,
        DATEFROMPARTS(YEAR(p.CreationDate), MONTH(p.CreationDate), 1) AS month
    FROM Posts p
    JOIN PostTags pt ON pt.PostId = p.Id
    JOIN Tags t ON t.Id = pt.TagId
    JOIN category_tags ct ON ct.tag_name = t.TagName
    WHERE p.PostTypeId = 1
      AND p.CreationDate >= @start_date
      AND p.CreationDate <  @end_date
),
question_tag_counts AS (
    SELECT
        mq.question_id,
        COUNT(pt.TagId) AS tag_count
    FROM (
        SELECT DISTINCT question_id
        FROM matched_question_categories
    ) mq
    JOIN PostTags pt ON pt.PostId = mq.question_id
    GROUP BY mq.question_id
),
category_questions AS (
    SELECT
        mq.category,
        mq.month,
        p.Id AS question_id,
        p.Title,
        p.Body,
        COALESCE(p.AnswerCount, 0) AS answer_count,
        p.AcceptedAnswerId,
        p.ClosedDate,
        p.Score,
        p.ViewCount,
        COALESCE(qtc.tag_count, 0) AS tag_count
    FROM matched_question_categories mq
    JOIN Posts p ON p.Id = mq.question_id
    LEFT JOIN question_tag_counts qtc ON qtc.question_id = mq.question_id
),
category_month_stats AS (
    SELECT
        category,
        month,
        COUNT(*) AS question_count,

        AVG(CAST(LEN(Title) AS FLOAT)) AS avg_title_length,
        AVG(CAST(LEN(Body) AS FLOAT)) AS avg_body_length,

        AVG(
            CAST(
                LEN(Body) - LEN(REPLACE(Body, '<code>', ''))
                AS FLOAT
            ) / NULLIF(LEN('<code>'), 0)
        ) AS avg_code_block_count,

        AVG(CAST(tag_count AS FLOAT)) AS avg_tag_count,
        AVG(CAST(answer_count AS FLOAT)) AS avg_answer_count_per_question,

        SUM(CASE WHEN answer_count = 0 THEN 1 ELSE 0 END) AS no_answer_count,
        AVG(CAST(CASE WHEN answer_count = 0 THEN 1 ELSE 0 END AS FLOAT)) AS no_answer_rate,

        SUM(CASE WHEN AcceptedAnswerId IS NOT NULL THEN 1 ELSE 0 END) AS accepted_count,
        AVG(CAST(CASE WHEN AcceptedAnswerId IS NOT NULL THEN 1 ELSE 0 END AS FLOAT)) AS accepted_rate_optional,

        SUM(CASE WHEN ClosedDate IS NOT NULL THEN 1 ELSE 0 END) AS closed_count,
        AVG(CAST(CASE WHEN ClosedDate IS NOT NULL THEN 1 ELSE 0 END AS FLOAT)) AS closed_rate_optional,

        AVG(CAST(Score AS FLOAT)) AS avg_score_snapshot_optional,
        AVG(CAST(ViewCount AS FLOAT)) AS avg_view_count_snapshot_optional
    FROM category_questions
    GROUP BY
        category,
        month
)
SELECT
    g.category,
    g.month,
    CASE WHEN g.month < @cutoff THEN 'pre' ELSE 'post' END AS period,

    COALESCE(s.question_count, 0) AS question_count,
    amq.all_question_count,

    CAST(COALESCE(s.question_count, 0) AS FLOAT)
        / NULLIF(CAST(amq.all_question_count AS FLOAT), 0) AS module_share_of_all_questions,

    s.avg_title_length,
    s.avg_body_length,
    s.avg_code_block_count,
    s.avg_tag_count,

    s.avg_answer_count_per_question,

    s.no_answer_count,
    s.no_answer_rate,

    s.accepted_count,
    s.accepted_rate_optional,

    s.closed_count,
    s.closed_rate_optional,

    s.avg_score_snapshot_optional,
    s.avg_view_count_snapshot_optional
FROM category_month_grid g
LEFT JOIN category_month_stats s
    ON s.category = g.category
   AND s.month = g.month
LEFT JOIN all_monthly_questions amq
    ON amq.month = g.month
ORDER BY
    g.category,
    g.month
OPTION (MAXRECURSION 1000);
