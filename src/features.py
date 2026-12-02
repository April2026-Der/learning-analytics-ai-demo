"""特征工程：把原始日志聚合为「一个学生一门课一行」的建模表。"""
import pandas as pd

# 参与建模的特征列（与 explain.py 的 FEATURE_META 对应）
FEATURE_COLS = [
    "click_total",      # 平台总点击量
    "click_days",       # 活跃学习天数
    "forum_clicks",     # 论坛点击量
    "content_clicks",   # 课程内容/视频点击量
    "submission_rate",  # 作业按时提交率
    "mean_score",       # 作业平均分
    "num_of_prev_attempts",  # 重修次数
    "studied_credits",  # 已修学分
    "imd_band",         # 地区贫困指数档位（类别，已数值化）
    "age_band",         # 年龄段（类别，已数值化）
    "highest_education",# 最高学历（类别，已数值化）
    "gender",           # 性别（类别，已数值化）
]


def _group_sum(df: pd.DataFrame, agg_col: str, value_col: str = "sum_click") -> pd.DataFrame:
    """按 (module, presentation, student) 分组求和，重命名为 agg_col。"""
    keys = ["code_module", "code_presentation", "id_student"]
    return (
        df.groupby(keys, as_index=False)[value_col]
        .sum()
        .rename(columns={value_col: agg_col})
    )


def build_features(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    info = tables["studentInfo"].copy()
    vle = tables["studentVle"].copy()
    assessments = tables["assessments"].copy()
    student_ass = tables["studentAssessment"].copy()
    vle_site = tables["vle"].copy()

    keys = ["code_module", "code_presentation", "id_student"]

    # ---- 1. 点击行为 ----
    clicks = (
        vle.groupby(keys, as_index=False)
        .agg(click_total=("sum_click", "sum"), click_days=("date", "nunique"))
    )

    # 页面类型：论坛 / 内容页（oucontent + resource 近似课程内容与视频）
    site_type = vle_site[["id_site", "activity_type"]].drop_duplicates()
    vle_typed = vle.merge(site_type, on="id_site", how="left")
    forum = _group_sum(vle_typed[vle_typed["activity_type"] == "forumng"], "forum_clicks")
    content = _group_sum(
        vle_typed[vle_typed["activity_type"].isin(["oucontent", "resource"])],
        "content_clicks",
    )

    # ---- 2. 作业：按时提交率 + 平均分 ----
    due = assessments[["id_assessment", "date", "code_module", "code_presentation"]].copy()
    sa = student_ass.merge(due, on="id_assessment", how="left")
    # OULAD 里 date / date_submitted 都是相对课程开始的天数，直接比大小即可
    sa["on_time"] = (sa["date_submitted"] <= sa["date"]).astype(int)
    sa["score_n"] = pd.to_numeric(sa["score"], errors="coerce")
    assess_agg = (
        sa.groupby(keys, as_index=False)
        .agg(submission_rate=("on_time", "mean"), mean_score=("score_n", "mean"))
    )

    # ---- 3. 逐层合并 ----
    df = info.merge(clicks, on=keys, how="left")
    for part in (forum, content, assess_agg):
        df = df.merge(part, on=keys, how="left")

    for col in ["click_total", "click_days", "forum_clicks",
                "content_clicks", "submission_rate", "mean_score"]:
        df[col] = df[col].fillna(0)

    # ---- 4. 目标：是否退课 ----
    df["label"] = (df["final_result"] == "Withdrawn").astype(int)

    # ---- 5. 类别特征数值化（缺失值会被编码为 -1）----
    for col in ["imd_band", "age_band", "highest_education", "gender"]:
        df[col] = pd.Categorical(df[col]).codes

    return df
