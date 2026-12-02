"""一键生成 3 张图和一份 Markdown 报告。

用法（在项目根目录运行）：
    python make_report.py

依赖：matplotlib（若未安装：pip install matplotlib -i https://pypi.tuna.tsinghua.edu.cn/simple）
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")  # 不弹窗，直接保存成图片
import matplotlib.pyplot as plt
import pandas as pd

from src.config import PROJECT_ROOT
from src.data_loader import load_oulad
from src.explain import build_profile_text, global_importance, pick_example_students
from src.features import build_features
from src.model import train_model

# Windows 下让 matplotlib 正常显示中文
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)

# 特征名 -> 中文（画图用）
FEATURE_CN = {
    "click_total": "平台总点击量",
    "click_days": "活跃学习天数",
    "forum_clicks": "论坛点击量",
    "content_clicks": "课程内容点击量",
    "submission_rate": "作业按时提交率",
    "mean_score": "作业平均分",
    "num_of_prev_attempts": "重修次数",
    "studied_credits": "已修学分",
    "imd_band": "地区贫困指数",
    "age_band": "年龄段",
    "highest_education": "最高学历",
    "gender": "性别",
}


def fig_result_distribution(df: pd.DataFrame) -> Path:
    """图1：学生最终结果分布。"""
    counts = df["final_result"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(counts.index, counts.values, color="#4C72B0")
    ax.set_title("学生最终结果分布")
    ax.set_ylabel("人数")
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value}",
                ha="center", va="bottom", fontsize=9)
    path = REPORT_DIR / "fig1_result_distribution.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def fig_feature_importance(result: dict) -> Path:
    """图2：特征重要性 Top10。"""
    items = global_importance(result, top_k=10)
    names = [FEATURE_CN.get(name, name) for name, _ in items][::-1]
    values = [value for _, value in items][::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(names, values, color="#55A868")
    ax.set_title("退课预测：特征重要性 Top10")
    ax.set_xlabel("重要性")
    path = REPORT_DIR / "fig2_feature_importance.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def fig_behavior_contrast(df: pd.DataFrame) -> Path:
    """图3：已退课学生各项投入相对未退课学生的比例。"""
    metrics = {
        "mean_score": "作业平均分",
        "submission_rate": "按时提交率",
        "click_days": "活跃天数",
        "click_total": "平台点击量",
        "forum_clicks": "论坛点击",
        "content_clicks": "内容点击",
    }
    rows = []
    for col, label in metrics.items():
        normal = df[df["label"] == 0][col].mean()
        withdrawn = df[df["label"] == 1][col].mean()
        rows.append({"指标": label, "相对水平": withdrawn / normal if normal else 0})
    table = pd.DataFrame(rows).sort_values("相对水平")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.barh(table["指标"], table["相对水平"], color="#C44E52")
    ax.axvline(1.0, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("已退课学生 / 未退课学生（1.0 = 持平）")
    ax.set_title("已退课学生的学习投入只有未退课学生的几成？")
    for bar, value in zip(bars, table["相对水平"]):
        ax.text(value + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{value:.0%}", va="center", ha="left", fontsize=9)
    path = REPORT_DIR / "fig3_behavior_contrast.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    print("[1/4] 加载数据 + 特征工程...")
    tables = load_oulad()
    df = build_features(tables)
    withdrawal_rate = df["label"].mean()
    print(f"      样本数 {len(df)}，退课率 {withdrawal_rate:.2%}")

    print("[2/4] 训练模型...")
    result = train_model(df, "rf")
    auc = result["auc"]
    print(f"      测试集 AUC = {auc:.3f}")

    print("[3/4] 生成图表...")
    p1 = fig_result_distribution(df)
    p2 = fig_feature_importance(result)
    p3 = fig_behavior_contrast(df)
    print(f"      已保存：{p1.name} / {p2.name} / {p3.name}")

    print("[4/4] 生成报告...")
    importance = global_importance(result, top_k=5)
    importance_text = "\n".join(
        f"{i + 1}. {name}: {value:.3f}" for i, (name, value) in enumerate(importance)
    )

    examples = pick_example_students(df, result, n=1)
    profile = ""
    if examples:
        row, risk = examples[0]
        profile = build_profile_text(df, row, risk)

    report = f"""# 学习风险预警 + AI 干预话术：数据分析报告

## 1. 问题背景

在线学习中，学生退课（withdrawal）是影响学习完成率的主要问题。
本项目用真实 MOOC 学习行为数据构建退课预警模型，并尝试用大模型把「风险」
翻译成「可执行的干预建议」，回答两个问题：

- 谁需要帮助？（预测 + 可解释）
- 怎么帮助他？（大模型生成干预话术）

## 2. 数据

- 数据集：OULAD（Open University Learning Analytics Dataset）
- 样本量：{len(df)} 条（学生 × 课程）
- 退课率：{withdrawal_rate:.2%}

## 3. 方法

- 特征：点击行为、论坛 / 内容参与、作业提交及时率、作业平均分、人口特征等
- 模型：随机森林分类器（测试集 AUC = {auc:.3f}）
- 解释：特征重要性 + 与未退课学生均值对比

## 4. 结果

### 4.1 特征重要性 Top5

{importance_text}

### 4.2 典型案例

```
{profile}
```

## 5. 教育启示

1. **成绩和持续投入比「总点击量」更能预测退课**——教学设计应关注作业完成与学习节奏，而不是单纯看「热闹」；
2. **预警要指向「可干预」的学生**——完全零参与的学生已经流失，干预应聚焦「参与过但正在掉队」的群体；
3. **干预话术需要个性化**——固定模板会脱离学生真实画像，大模型可以做到「因生制宜」。

## 6. 局限

- 数据来自国外开放大学，迁移到国内场景需重新验证；
- 预测是相关性而非因果，不能直接当作「退课原因」；
- 话术质量依赖提示词设计，缺少真实课堂验证。

---

*图表见本目录 fig1 / fig2 / fig3。*
"""

    md_path = REPORT_DIR / "report.md"
    md_path.write_text(report, encoding="utf-8")
    print(f"      已保存：{md_path}")
    print("\n完成！报告和图表都在 reports/ 目录。")


if __name__ == "__main__":
    main()
