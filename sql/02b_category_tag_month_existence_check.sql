/*
SEDE SQL: four-module tag monthly existence / availability check

Export result as CSV and save to:
    data/raw/category_tag_month_existence_check.csv

Purpose:
    Check whether proposed module tags exist on Stack Overflow and whether
    they have enough monthly observations in the 2021-2024 local window.

Window:
    2021-01-01 <= CreationDate < 2025-01-01

Modules:
    Data_Query
    Web_App
    Tooling_DevOps
    AI_ML

Notes:
    This is a tag-level diagnostic query, not the final category-month panel.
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
monthly_tag_counts AS (
    SELECT
        t.TagName AS tag_name,
        DATEFROMPARTS(YEAR(p.CreationDate), MONTH(p.CreationDate), 1) AS month,
        COUNT(DISTINCT p.Id) AS monthly_question_count
    FROM Posts p
    JOIN PostTags pt ON pt.PostId = p.Id
    JOIN Tags t ON t.Id = pt.TagId
    JOIN category_tags ct ON ct.tag_name = t.TagName
    WHERE p.PostTypeId = 1
      AND p.CreationDate >= @start_date
      AND p.CreationDate <  @end_date
    GROUP BY
        t.TagName,
        DATEFROMPARTS(YEAR(p.CreationDate), MONTH(p.CreationDate), 1)
)
SELECT
    ct.category,
    ct.tag_name,
    CASE WHEN tg.Id IS NULL THEN 0 ELSE 1 END AS tag_exists,
    tg.Count AS current_tag_count,
    m.month,
    CASE WHEN m.month < @cutoff THEN 'pre' ELSE 'post' END AS period,
    COALESCE(mtc.monthly_question_count, 0) AS monthly_question_count,
    CASE
        WHEN tg.Id IS NULL THEN 'missing'
        WHEN tg.Count < 100 THEN 'very_small'
        WHEN tg.Count < 1000 THEN 'small'
        ELSE 'usable'
    END AS tag_status
FROM category_tags ct
CROSS JOIN months m
LEFT JOIN Tags tg ON tg.TagName = ct.tag_name
LEFT JOIN monthly_tag_counts mtc
    ON mtc.tag_name = ct.tag_name
   AND mtc.month = m.month
ORDER BY
    ct.category,
    ct.tag_name,
    m.month
OPTION (MAXRECURSION 1000);