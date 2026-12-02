"""把模型结果翻译成「关键风险因素」和「学生画像」。"""
import pandas as pd

from .model import predict_risk

# 特征 -> (中文名, 格式化函数, 是否“越低越危险”)
FEATURE_META: dict = {
    "submission_rate": ("作业按时提交率", lambda v: f"{v:.0%}", True),
    "mean_score": ("作业平均分", lambda v: f"{v:.0f}", True),
    "forum_clicks": ("论坛点击量", lambda v: f"{v:.0f}", True),
    "content_clicks": ("课程内容点击量", lambda v: f"{v:.0f}", True),
    "click_total": ("平台总点击量", lambda v: f"{v:.0f}", True),
    "click_days": ("活跃学习天数", lambda v: f"{v:.0f}", True),
    "num_of_prev_attempts": ("重修次数", lambda v: f"{v:.0f}", False),  # 越高越危险
}


def global_importance(result: dict, top_k: int = 5) -> list[tuple[str, float]]:
    """全局特征重要性（RF 用 feature_importances_，LR 用系数绝对值）。"""
    model = result["model"]
    features = result["features"]
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    else:
        imp = abs(model.coef_[0])
    return sorted(zip(features, imp), key=lambda x: -x[1])[:top_k]


def pick_example_students(df: pd.DataFrame, result: dict, n: int = 1):
    """返回适合做干预演示的 n 个高风险学生：[(row_Series, risk_score)]。

    只挑「有参与、但正在掉队」的学生：
    完全 0 参与的秒退学生虽然风险分最高，但干预已无意义，不适合做案例。
    """
    df = df.dropna(subset=result["features"] + ["label"]).copy()
    df["risk"] = predict_risk(
        result["model"], result["scaler"], result["features"], df
    )
    engaged = df[(df["click_total"] >= 50) & (df["click_days"] >= 3)]
    candidates = engaged if len(engaged) >= n else df
    top = candidates.sort_values("risk", ascending=False).head(n)
    return [(row, float(row["risk"])) for _, row in top.iterrows()]


def build_profile_text(df: pd.DataFrame, row: pd.Series, risk: float) -> str:
    """生成单个学生的画像文本（用于大模型提示词）。"""
    ref = df[df["label"] == 0]  # 以未退课学生为参照
    lines = [f"退课风险分：{risk:.2f}（0=安全，1=高风险）"]

    risk_factors = []
    for feat, (label, fmt, lower_is_risk) in FEATURE_META.items():
        val = float(row[feat])
        mean = float(ref[feat].mean())
        lines.append(f"{label}：{fmt(val)}（未退课学生均值 {fmt(mean)}）")
        if lower_is_risk and val < mean * 0.7:
            risk_factors.append(f"{label}显著偏低")
        elif not lower_is_risk and val > mean * 1.5:
            risk_factors.append(f"{label}显著偏高")

    lines.append(
        "最关键风险因素：" + ("；".join(risk_factors) if risk_factors else "无明显单一因素")
    )
    return "\n".join(lines)
