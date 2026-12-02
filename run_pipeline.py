"""一键运行：数据 -> 特征 -> 建模 -> 解释 -> AI 干预话术。

用法（Windows PowerShell）：
    python run_pipeline.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data_loader import load_oulad
from src.features import build_features
from src.model import train_model
from src.explain import build_profile_text, global_importance, pick_example_students
from src.llm import generate_intervention


def main() -> None:
    print("=" * 60)
    print("[1/5] 加载 OULAD 数据...")
    tables = load_oulad()

    print("[2/5] 特征工程...")
    df = build_features(tables)
    print(f"      样本数：{len(df)}，退课率：{df['label'].mean():.2%}")

    print("[3/5] 训练退课预测模型（随机森林）...")
    result = train_model(df, model_name="rf")
    print(f"      测试集 AUC = {result['auc']:.3f}")
    print("      分类报告：")
    print("      " + result["report"].replace("\n", "\n      "))

    print("[4/5] 全局特征重要性 Top5：")
    for feat, imp in global_importance(result, top_k=5):
        print(f"      - {feat}: {imp:.3f}")

    print("[5/5] 为高风险学生生成 AI 干预话术...")
    for row, risk in pick_example_students(df, result, n=1):
        profile = build_profile_text(df, row, risk)
        text, used_api = generate_intervention(profile)
        print("\n" + profile)
        print("-" * 40)
        print(text)
        source = "大模型 API" if used_api else "模板降级（未设置 DEEPSEEK_API_KEY）"
        print("-" * 40)
        print(f"话术来源：{source}")

    print("\n完成。补上 API Key 或改数据/特征即可继续迭代。")


if __name__ == "__main__":
    main()
