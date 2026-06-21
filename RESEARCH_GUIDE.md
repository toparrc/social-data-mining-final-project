# 研究设计与实现口径

本文档记录项目当前有效的研究设计。论文、代码和结果解释应以本文件及实际脚本为准，不再沿用早期草案中的旧 Strain、ContentComplexity 或 Closed 机制设定。

## 1. 研究定位

研究问题是：在生成式 AI 工具快速普及所代表的开发者求助环境变化下，Stack Overflow 的公开问答活动、问题可观测复杂度和解决压力是否发生结构变化？

本项目提供描述性结构证据，不识别 ChatGPT 或 AI 工具的严格因果效应。2022-12 是观察分界点，不能被表述为完全外生处理。

## 2. 数据层次

| 分析 | 单位 | 时间范围 | 主要数据 |
|---|---|---|---|
| Q1 | 月份 | 2018-01 至 2025-12 | `monthly_overall.csv` |
| Q2 | 标签×月份 | 2018-01 至 2025-12 | `tag_month_panel.csv` |
| Q2b | 模块×月份 | 2021-01 至 2024-12 | `category_month_light.csv` |
| Q3 coverage | 月份 | 2018-01 至 2025-12 | `core_universe_coverage.csv` |
| Q3 question sample | 问题 | 2021-01 至 2024-12 | `core_question_sample.csv` |

八个核心标签为：

```text
python, javascript, java, c#, c++, sql, r, php
```

Q2b 四模块为：

- `Data_Query`
- `Web_App`
- `Tooling_DevOps`
- `AI_ML`

模块采用 multi-label、非互斥分类；模块份额不能相加解释为 100%。

## 3. 标准化约定

Q1/Q2/Q2b 的月度或面板组成项使用各分析单元的 pre 期均值与总体标准差（`ddof=0`）：

```text
z_pre(X) = [X - mean_pre(X)] / sd_pre(X)
```

固定观察分界点为 `2022-12-01`，因此 pre 期不包含 2022-12。

Q3 有两个不同但互补的复杂度尺度：

1. 分布与 decomposition：使用三个 pre 标准化分量之和；
2. 辅助 Logit：再将复合复杂度按全部问题进行加权标准化，使系数直接对应一个全样本标准差变化。

## 4. 平台功能指数

### 4.1 Activity

Q1：

```text
Activity_t = [z_pre(log(question_count_t+1))
            + z_pre(log(answer_post_count_t+1))] / 2
```

Q2 的 Activity 使用标签内标准化问题量；Q2b 使用模块问题量和模块占全站问题份额。不同层次的 Activity 代理变量不同，但方向统一为“值越高，公开问答活动越活跃”。

### 4.2 Complexity

```text
Complexity = [z_pre(log(avg_body_length+1))
            + z_pre(log(avg_code_block_count+1))
            + z_pre(avg_tag_count)] / 3
```

Complexity 是可观测信息量、代码密度和标签跨度的代理，不等同于真实技术难度。

### 4.3 Resolution Strain

公共实现位于 `scripts/strain_components.py`。原始组成项为：

```text
P_acc_raw   = -log(accepted_rate + 1e-6)
A_ans_raw   =  log(avg_answers + 1)
C_close_raw = -log(1 - closed_rate + 1e-6)
I_disc_raw  = A_ans_raw * P_acc_raw
```

分别做 pre 标准化后：

```text
Strain = [z(P_acc_raw)
        - z(A_ans_raw)
        + z(C_close_raw)
        + z(I_disc_raw)] / 4
```

解释方向：低采纳、高关闭和讨论未收敛提高 Strain；更高回答活跃度降低 Strain。当前定义不使用 `no_answer_rate`，也不把 Complexity 放入 Strain。

## 5. Q1：全站结构变化

对三个功能指数估计：

```text
Y_t ~ time_index + post + after_trend + C(month_num)
```

- `post`：2022-12 当月开始的即时水平变化；
- `after_trend`：断点后的额外斜率变化；
- 使用 HAC 标准误，`maxlags=3`。

辅助分析包括：

- 候选断点网格与 AIC；
- pre 趋势反事实预测；
- 分段拟合图；
- 手工指数与 PCA PC1 的相关性。

AIC 只能比较同一指数、同一样本下的候选模型。不同指数、不同标签或新旧指标定义之间不能直接依据 AIC 排名。

## 6. Q2：八标签异质性

标签面板使用标签内 pre 标准化。主要输出包括：

- Activity、Complexity、Strain 热力图；
- pooled tag fixed-effects 模型；
- 八个标签各自的 ITS；
- `after_trend` 系数比较图。

单标签模型控制日历月份，使用 HC1 稳健标准误；pooled 模型按标签聚类。重点解释标签间方向和显著性差异，不将其视为严格处理效应。

## 7. Q2b：模块异质性

Q2b 是 Q2 后的探索性补充，不是独立因果识别。四模块覆盖 2021-01 至 2024-12，共 `4×48=192` 个 module-month 观测。

每个模块估计：

```text
Y_ct ~ time_index + post + after_trend + C(month_num)
```

单模块 ITS 使用 HAC(3)；pooled category-FE 仅作探索性参考，因为只有四个聚类。保留 month-of-year fixed effects。

## 8. Q3：核心技术问题宇宙

### 8.1 样本与覆盖率

核心宇宙定义为至少命中八个核心标签之一的问题。问题级样本覆盖 2021-01 至 2024-12，一题一行，共 19,839 个问题。抽样按创建月份分层，并通过 `sample_weight` 恢复月份代表性。

### 8.2 QuestionComplexity

用于分布与 decomposition 的复杂度为：

```text
question_complexity = z_pre(log(body_length+1))
                    + z_pre(log(code_block_count+1))
                    + z_pre(tag_count)
```

三个分量的均值和标准差均使用 pre 期问题及样本权重计算。该变量用于：

- KDE、ECDF 和月度分位数；
- Mann–Whitney U 检验；
- 固定 pre 四分位 cutpoints；
- complexity-bin shares；
- accounting decomposition。

### 8.3 分解

对结果 `NotAccepted` 和 `NoAnswer` 分别进行：

```text
total change = composition effect + within-bin effect
```

- composition effect：复杂度组占比变化对应的变化；
- within-bin effect：相同复杂度组内部发生率变化。

Closed 已从 decomposition 主结果和图中删除。该分解是描述性 accounting decomposition，不是因果机制分解。

### 8.4 辅助 Logit/AME

为使连续变量具有直接可比的“一标准差变化”解释，Logit 使用：

```text
question_complexity_full_z
answer_activity_month
```

其中：

- `question_complexity_full_z`：复合复杂度按 19,839 个问题及 `sample_weight` 做全样本加权标准化；
- `answer_activity_month`：`log(answer_post_count+1)` 按 Q3 全部 48 个月标准化；
- `CrossStack=1[core_tag_count>=2]`。

模型为：

```text
outcome ~ question_complexity_full_z
        + has_multiple_core_tags
        + answer_activity_month
        + C(month_num)
        + frac_python + frac_javascript + frac_java + frac_csharp
        + frac_cpp + frac_sql + frac_r
```

`frac_php` 为参考项。模型不使用 `freq_weights`，标准误按 `creation_month` 聚类。结果只包括：

```text
NotAccepted
NoAnswer
```

Closed 不进入辅助机制模型。连续变量系数和 AME 已直接对应一个全样本标准差变化，不再额外乘标准差。

## 9. 输出对应关系

| 分析 | 主要目录 |
|---|---|
| Q1 指数/PCA | `outputs/q1_index_pca/` |
| Q1 ITS | `outputs/models/`、`outputs/q1_analysis/` |
| Q1 反事实 | `outputs/q1_counterfactual/` |
| Q1 分段拟合 | `outputs/q1_segmented_fit/` |
| Q2 | `outputs/q2_tag_function/`、`outputs/models/q2_tag_function/` |
| Q2b | `outputs/q2b_module_heterogeneity/` |
| Q3 | `outputs/q3_core_universe/` |

Git 只上传输出图片，不上传 CSV、模型表、文本摘要或中间数据。

## 10. 解释边界

必须保留以下表述边界：

1. 不把 2022-12 后变化解释为 AI 的严格因果效应；
2. 不把可观测 Complexity 等同于真实技术难度；
3. 不把快照采纳/回答状态解释为完整动态解决过程；
4. 不把 Q2b 四模块份额相加为 100%；
5. 不把 Q3 decomposition 解释为机制识别；
6. 不用跨因变量 AIC 判断哪个指标“更好”；
7. 不再扩展新的 Q3 模型分支，除非研究问题明确改变。

## 11. 论文与代码同步检查

每次修改指标或模型后，应依次确认：

- 公共指标函数与 Q1/Q2/Q2b 调用一致；
- 受影响的表和图片全部重跑；
- Activity/Complexity 未被 Strain 修改误伤；
- Q3 分布、decomposition 和辅助 Logit 的复杂度尺度没有混用；
- README、研究指导和论文公式与代码一致；
- 只提交 `.gitignore` 允许的代码、图片、SQL 和文档。
