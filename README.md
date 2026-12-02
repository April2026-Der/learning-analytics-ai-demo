# 学习风险预警 + AI 干预话术生成

> 用真实 MOOC 学习行为数据预测学生退课，并用大模型把「风险信号」翻译成「可执行的干预话术」。
> 回答两个问题：**谁需要帮助？怎么帮助他？**

![特征重要性 Top10](reports/fig2_feature_importance.png)

## 为什么做这个

在线学习中，学生退课（withdrawal）是影响学习完成率的核心问题。传统做法停留在「事后统计」，这个项目把 **预警** 和 **干预** 串成一条闭环：

1. **学习分析**：从行为日志中预测谁可能退课，并解释「为什么」；
2. **AI 教育应用**：把结构化风险画像交给大模型，生成因人而异的干预建议。

## 项目亮点

| 亮点 | 说明 |
|---|---|
| 真实数据 | OULAD 数据集，32,593 条「学生 × 课程」记录，退课率 31.16% |
| 预测效果 | 随机森林分类器，测试集 **AUC = 0.900** |
| 可解释 | 不只输出风险分，还输出「最关键风险因素」 |
| 可干预 | 大模型根据学生画像生成教师 / 学生两套话术 |
| 工程完整 | 一键跑通、一键出图出报告、可复现 |

## 效果展示

### 1. 谁需要帮助？——哪些行为最预测退课

![特征重要性](reports/fig2_feature_importance.png)

**结论：作业平均分、活跃天数、按时提交率是最强预测因子**——比「总点击量」更能说明问题。

### 2. 掉队学生是什么样？

![行为对比](reports/fig3_behavior_contrast.png)

已退课学生在所有维度的投入都只有正常学生的 **17%～42%**，其中「内容点击」「论坛点击」下降最明显。

### 3. 怎么帮助他？——AI 生成干预话术

**模板版（固定话术，千人一面）：**

> 该生作业提交及时率显著偏低，建议本周内安排一次一对一沟通，明确作业截止要求，并为其制定分段提交计划。

**大模型版（基于真实画像，因人而异）：**

> 【给教师的建议】该生退课风险 0.87，作业提交率与均分为 0，活跃天数仅 13 天。请本周内一对一联系，了解其困难；先协商补交一次作业并设定小目标，同时引导其每周至少登录三次、浏览课程内容并参与论坛。
>
> 【给学生的建议】最近作业和登录都有些掉队，别着急，我们一步步来。先补交一次作业，这周登录三次看看课程内容，在论坛留一句话。小目标完成就好，我会陪你一起跟上进度。

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 2. 准备数据

从 [OULAD](https://analyse.kmi.open.ac.uk/open_dataset) 下载，解压后把 5 个 CSV 放进 `data/`（详见 `data/README.md`）。

### 3. 运行

```bash
python run_pipeline.py     # 建模 + 生成干预话术
python make_report.py      # 出 3 张图 + Markdown 报告
streamlit run app/app.py   # 可视化演示（可选）
```

### 4. 配置大模型（可选）

**没有 API Key 也能完整跑通**（自动降级为模板）。要真实输出：

```bash
cp .env.example .env   # 填入 DEEPSEEK_API_KEY=sk-xxxxxxxx
```

## 项目结构

```
learning-analytics-ai/
├── README.md
├── requirements.txt
├── .env.example          # API Key 模板
├── run_pipeline.py       # 一键：建模 + 话术生成
├── make_report.py        # 一键：出图 + 出报告
├── data/                 # OULAD 数据（不提交，自行下载）
├── src/
│   ├── config.py         # 路径与大模型配置
│   ├── data_loader.py    # 加载 OULAD
│   ├── features.py       # 特征工程
│   ├── model.py          # 退课预测模型
│   ├── explain.py        # 风险因素解释
│   └── llm.py            # 大模型话术（失败自动降级）
├── app/app.py            # Streamlit 演示
├── prompts/              # 提示词模板
└── reports/              # 生成的图表与报告
```

## 技术栈

Python · pandas · scikit-learn · matplotlib · DeepSeek API · Streamlit

## 结果

| 指标 | 数值 |
|---|---|
| 样本量 | 32,593 |
| 退课率 | 31.16% |
| 测试集 AUC | 0.900 |
| 特征数 | 12 |

## 局限与改进方向

1. OULAD 为国外开放大学数据，迁移到国内场景需重新验证；
2. 预测基于相关性，不等于因果，不能直接当作「退课原因」；
3. 干预话术尚未经过真实课堂效果验证；
4. 下一步：接入国内平台数据、加入 SHAP 解释、做干预 A/B 实验。

## 参考

- OULAD: <https://analyse.kmi.open.ac.uk/open_dataset>
