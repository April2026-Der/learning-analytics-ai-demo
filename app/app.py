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
from src.features import build_features
from src.model import predict_risk, train_model
from src.explain import build_profile_text
from src.llm import generate_intervention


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

df, result = load_all()

st.sidebar.subheader("选择学生")
# 学生 ID 可能较多，这里取前 200 个做演示，避免下拉框卡顿
student_ids = sorted(df["id_student"].unique())[:200]
selected_id = st.sidebar.selectbox("学生 ID", student_ids)

row = df[df["id_student"] == selected_id].iloc[0]
profile = build_profile_text(df, row, row["risk"])

st.subheader("学生画像与风险")
st.text(profile)

if st.button("生成 AI 干预话术"):
    text, used_api = generate_intervention(profile)
    st.markdown(text.replace("\n", "  \n"))
    st.caption(
        f"来源：{'大模型 API' if used_api else '模板降级（未设置 DEEPSEEK_API_KEY）'}"
    )
