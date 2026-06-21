/*
SEDE SQL: core_universe_coverage.csv
Export result as CSV and save to data/raw/core_universe_coverage.csv

Coverage diagnostic for the Q3 core technical-question universe.
The core universe contains every question with at least one of these tags:
python, javascript, java, c#, c++, sql, r, php.

Outputs one row per month with:
- total Stack Overflow question count
- unique core-universe question count
- core coverage rate
- counts and core-universe shares for each non-exclusive target tag

Tag shares can sum to more than one because questions may carry multiple target
tags. Run the full 2018-2025 window; this query does not scan Posts.Body.
*/

DECLARE @start_date DATE = '2018-01-01';
DECLARE @end_date   DATE = '2026-01-01';

WITH selected_tags AS (
    SELECT Id, TagName
    FROM Tags
    WHERE TagName IN ('python','javascript','java','c#','c++','sql','r','php')
),
monthly_total AS (
    SELECT
        DATEFROMPARTS(YEAR(p.CreationDate), MONTH(p.CreationDate), 1) AS month,
        COUNT(*) AS total_question_count
    FROM Posts p
    WHERE p.PostTypeId = 1
      AND p.CreationDate >= @start_date
      AND p.CreationDate <  @end_date
    GROUP BY DATEFROMPARTS(YEAR(p.CreationDate), MONTH(p.CreationDate), 1)
),
core_questions AS (
    SELECT
        p.Id AS question_id,
        DATEFROMPARTS(YEAR(p.CreationDate), MONTH(p.CreationDate), 1) AS month,
        CASE WHEN p.Tags LIKE '%<python>%' THEN 1 ELSE 0 END AS has_python,
        CASE WHEN p.Tags LIKE '%<javascript>%' THEN 1 ELSE 0 END AS has_javascript,
        CASE WHEN p.Tags LIKE '%<java>%' THEN 1 ELSE 0 END AS has_java,
        CASE WHEN p.Tags LIKE '%<c#>%' THEN 1 ELSE 0 END AS has_csharp,
        CASE WHEN p.Tags LIKE '%<c++>%' THEN 1 ELSE 0 END AS has_cpp,
        CASE WHEN p.Tags LIKE '%<sql>%' THEN 1 ELSE 0 END AS has_sql,
        CASE WHEN p.Tags LIKE '%<r>%' THEN 1 ELSE 0 END AS has_r,
        CASE WHEN p.Tags LIKE '%<php>%' THEN 1 ELSE 0 END AS has_php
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
monthly_core AS (
    SELECT
        month,
        COUNT(*) AS core_question_count,
        SUM(has_python) AS python_count,
        SUM(has_javascript) AS javascript_count,
        SUM(has_java) AS java_count,
        SUM(has_csharp) AS csharp_count,
        SUM(has_cpp) AS cpp_count,
        SUM(has_sql) AS sql_count,
        SUM(has_r) AS r_count,
        SUM(has_php) AS php_count
    FROM core_questions
    GROUP BY month
)
SELECT
    mt.month,
    CASE
        WHEN mt.month < '2021-01-01' OR mt.month >= '2025-01-01' THEN 'coverage_only'
        WHEN mt.month < '2022-12-01' THEN 'q3_pre'
        ELSE 'q3_post'
    END AS analysis_period,
    mt.total_question_count,
    COALESCE(mc.core_question_count, 0) AS core_question_count,
    CAST(COALESCE(mc.core_question_count, 0) AS FLOAT)
        / NULLIF(CAST(mt.total_question_count AS FLOAT), 0.0) AS coverage_rate,
    COALESCE(mc.python_count, 0) AS python_count,
    CAST(COALESCE(mc.python_count, 0) AS FLOAT)
        / NULLIF(CAST(mc.core_question_count AS FLOAT), 0.0) AS python_share_of_core,
    COALESCE(mc.javascript_count, 0) AS javascript_count,
    CAST(COALESCE(mc.javascript_count, 0) AS FLOAT)
        / NULLIF(CAST(mc.core_question_count AS FLOAT), 0.0) AS javascript_share_of_core,
    COALESCE(mc.java_count, 0) AS java_count,
    CAST(COALESCE(mc.java_count, 0) AS FLOAT)
        / NULLIF(CAST(mc.core_question_count AS FLOAT), 0.0) AS java_share_of_core,
    COALESCE(mc.csharp_count, 0) AS csharp_count,
    CAST(COALESCE(mc.csharp_count, 0) AS FLOAT)
        / NULLIF(CAST(mc.core_question_count AS FLOAT), 0.0) AS csharp_share_of_core,
    COALESCE(mc.cpp_count, 0) AS cpp_count,
    CAST(COALESCE(mc.cpp_count, 0) AS FLOAT)
        / NULLIF(CAST(mc.core_question_count AS FLOAT), 0.0) AS cpp_share_of_core,
    COALESCE(mc.sql_count, 0) AS sql_count,
    CAST(COALESCE(mc.sql_count, 0) AS FLOAT)
        / NULLIF(CAST(mc.core_question_count AS FLOAT), 0.0) AS sql_share_of_core,
    COALESCE(mc.r_count, 0) AS r_count,
    CAST(COALESCE(mc.r_count, 0) AS FLOAT)
        / NULLIF(CAST(mc.core_question_count AS FLOAT), 0.0) AS r_share_of_core,
    COALESCE(mc.php_count, 0) AS php_count,
    CAST(COALESCE(mc.php_count, 0) AS FLOAT)
        / NULLIF(CAST(mc.core_question_count AS FLOAT), 0.0) AS php_share_of_core
FROM monthly_total mt
LEFT JOIN monthly_core mc ON mt.month = mc.month
ORDER BY mt.month;
