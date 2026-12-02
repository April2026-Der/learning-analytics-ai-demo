"""Streamlit 可视化演示：选一个学生 -> 看风险画像 + AI 干预话术。

用法（在项目根目录运行）：
    streamlit run app/app.py
"""
import sys
from pathlib import Path

# 把项目根目录加入 sys.path，保证能 import src
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from src.data_loader import load_oulad
from src.explain import build_profile_text
from src.features import build_features
from src.llm import generate_intervention
from src.model import predict_risk, train_model


@st.cache_resource
def load_all():
    tables = load_oulad()
    df = build_features(tables)
    result = train_model(df, model_name="rf")
    df = df.dropna(subset=result["features"] + ["label"]).copy()
    df["risk"] = predict_risk(result["model"], result["scaler"], result["features"], df)
    return df, result


st.set_page_config(page_title="学习风险预警 + AI 干预", layout="wide")
st.title("学习风险预警 + AI 干预话术")
st.caption("前半段：模型预测谁可能退课；后半段：大模型生成干预话术")

df, result = load_all()

# ---- 侧边栏：筛选 + 选择学生 ----
with st.sidebar:
    st.subheader("筛选")
    only_engaged = st.toggle(
        "只看有参与的学生",
        value=True,
        help="排除完全零参与、事实上已经流失的学生，聚焦真正可干预的对象",
    )

    pool = df
    if only_engaged:
        pool = df[(df["click_total"] >= 50) & (df["click_days"] >= 3)]
    if pool.empty:
        pool = df

    # 按风险从高到低排序，取前 200 个
    ranked = (
        pool[["id_student", "risk"]]
        .sort_values("risk", ascending=False)
        .drop_duplicates("id_student")
        .head(200)
    )
    risk_map = dict(zip(ranked["id_student"], ranked["risk"]))

    st.subheader("选择学生")
    st.caption(f"已按风险从高到低排序，共 {len(ranked)} 个可选案例")
    selected_id = st.selectbox(
        "学生 ID",
        ranked["id_student"].tolist(),
        format_func=lambda x: f"{x}（风险 {risk_map[x]:.1%}）",
    )

row = df[df["id_student"] == selected_id].sort_values("risk", ascending=False).iloc[0]
profile = build_profile_text(df, row, row["risk"])

col1, col2, col3 = st.columns(3)
col1.metric("退课风险分", f"{row['risk']:.2f}")
col2.metric("作业按时提交率", f"{row['submission_rate']:.0%}")
col3.metric("活跃学习天数", f"{int(row['click_days'])}")

st.subheader("学生画像与风险因素")
st.text(profile)

if st.button("生成 AI 干预话术", type="primary"):
    with st.spinner("大模型正在生成..."):
        text, used_api = generate_intervention(profile)
    st.markdown(text.replace("\n", "  \n"))
    st.caption(
        f"话术来源：{'大模型 API' if used_api else '模板降级（未设置 DEEPSEEK_API_KEY）'}"
    )
