# Stack Overflow AI 时代平台功能变化研究

本项目使用 Stack Overflow Data Explorer（SEDE）公开数据，描述 2018–2025 年平台活跃度、问题可观测复杂度和解决压力的结构变化，并以 2022-12 作为观察分界点。研究不将结果解释为 ChatGPT 或生成式 AI 的严格因果效应。

## 当前分析范围

- **Q1：全站月度变化**——三类功能指数的 ITS、候选断点、分段拟合和反事实预测。
- **Q2：八个主流标签**——`python`、`javascript`、`java`、`c#`、`c++`、`sql`、`r`、`php` 的 tag-month 异质性。
- **Q2b：四类技术模块**——`Data_Query`、`Web_App`、`Tooling_DevOps`、`AI_ML` 的探索性异质性检查。
- **Q3：核心技术问题宇宙**——问题复杂度分布、固定复杂度组分解，以及问题级辅助 Logit/AME。

论文证据链为：

```text
全站结构变化
→ 主流标签普遍性与异质性
→ 技术模块画像
→ 核心技术问题的复杂度迁移与解决困难分解
```

## 目录结构

```text
scripts/                 数据清洗、建模与绘图代码
sql/                     SEDE 查询
data/                    本地原始与处理数据（不上传 Git）
outputs/                 运行结果；Git 仅保留图片
README.md                复现入口
RESEARCH_GUIDE.md        当前研究设计、变量口径与解释边界
environment.yml          Conda 环境
requirements.txt         pip 依赖
```

## 环境

推荐使用 Conda：

```bash
conda env create -f environment.yml
conda activate so_ai_impact
```

或使用 pip：

```bash
python -m pip install -r requirements.txt
```

## 本地数据

数据文件不纳入 Git。主要输入为：

```text
data/raw/monthly_overall.csv
data/raw/tag_month_panel.csv
data/raw/category_month_light.csv
data/raw/core_question_sample.csv
data/raw/core_universe_coverage.csv
```

Q2b 与 Q3 的分片下载文件位于 `data/we_get/`，同样只保留在本地。数据需要通过 `sql/` 中的 SEDE 查询获取，或使用已有本地导出。

## 复现顺序

以下命令从项目根目录执行。

### 1. 基础数据检查和清洗

```bash
python scripts/00_check_data.py
python scripts/01_clean_data.py --start 2018-01-01 --end 2025-12-31 --cutoff 2022-12-01
```

`scripts/05_run_all.py` 仅封装早期基础流程，不包含后续 Q1 指数、Q2b 和 Q3 全链路。正式复现建议按本 README 的顺序逐项运行。

### 2. Q1：全站指数与模型

```bash
python scripts/06_q1_index_pca_analysis.py
python scripts/09_q1_function_index_models.py
python scripts/12_q1_counterfactual_prediction.py
python scripts/13_q1_segmented_fit_plot.py
```

### 3. Q2：八标签分析

```bash
python scripts/07_q2_tag_function_analysis.py
```

### 4. Q2b：四模块分析

```bash
python scripts/14_q2b_clean_data.py
python scripts/15_q2b_module_heterogeneity.py
```

### 5. Q3：核心技术问题宇宙

```bash
python scripts/10_prepare_q3_core_universe.py
python scripts/11_q3_core_universe_analysis.py
```

### 6. 汇总图表

```bash
python scripts/16_q2_q2b_model_figures.py
python scripts/17_q2_after_trend_and_pca_figures.py
python scripts/08_polished_figures.py
```

## 核心指标

所有月度和面板组成项均使用各自 pre 期均值和标准差进行标准化。

### Activity

全站月度指标：

```text
Activity = [z_pre(log(question_count+1))
          + z_pre(log(answer_post_count+1))] / 2
```

### Complexity

```text
Complexity = [z_pre(log(avg_body_length+1))
            + z_pre(log(avg_code_block_count+1))
            + z_pre(avg_tag_count)] / 3
```

### Resolution Strain

先构造：

```text
acceptance_pressure = -log(accepted_rate + 1e-6)
answer_activity     =  log(avg_answers + 1)
closure_pressure   = -log(1 - closed_rate + 1e-6)
interaction        = answer_activity * acceptance_pressure
```

四项分别按 pre 期标准化，最终：

```text
Strain = [z(acceptance_pressure)
        - z(answer_activity)
        + z(closure_pressure)
        + z(interaction)] / 4
```

Strain 不包含 `no_answer_rate`，也不混入 Complexity。唯一公共实现位于 `scripts/strain_components.py`。

## Q3 最终口径

- 样本：2021-01 至 2024-12，共 19,839 个问题。
- `QuestionComplexity`：正文长度、代码块数量和标签数量三个 pre 标准化分量之和。
- 分布、分位数组和 decomposition 使用上述 pre 标准化复杂度。
- decomposition 仅分析 `NotAccepted` 和 `NoAnswer`，不分析 Closed。
- 辅助 Logit 将复合复杂度进一步做问题级全样本加权标准化；月度回答活跃度按 Q3 的全部 48 个月标准化。
- `CrossStack=1` 表示问题命中两个及以上核心技术标签。
- Logit 控制日历月份和技术栈组成，省略 PHP 份额作为参考项；标准误按创建月份聚类。
- 辅助模型只提供相关性和机制一致性证据，不作因果解释。

## 输出与版本控制

分析运行后会在 `outputs/` 下生成 CSV、文本和图片。仓库提交规则为：

- 上传：Python 代码、SQL、README/研究说明、环境文件、PNG/SVG/JPG/PDF 图片；
- 不上传：任何原始或处理数据、CSV/模型表、运行日志、备份、浏览器缓存和 Python 缓存。

规则由根目录 `.gitignore` 统一控制。

## 解释边界

- 2022-12 是具有现实意义的观察分界点，不是严格外生处理。
- AIC 仅可在同一因变量、同一样本和可比模型之间比较。
- Q2b 是探索性模块异质性分析，四模块为非互斥分类。
- Q3 decomposition 是 accounting decomposition，不是机制因果分解。
- 采纳、回答和关闭均为 SEDE 数据快照状态，不能还原完整动态过程。
