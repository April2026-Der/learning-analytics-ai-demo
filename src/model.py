"""建模：预测学生退课风险，输出 AUC 与风险概率。"""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_COLS


def train_model(df: pd.DataFrame, model_name: str = "rf") -> dict:
    """训练退课预测模型。

    返回 dict：model / scaler / features / auc / report
    """
    df = df.dropna(subset=FEATURE_COLS + ["label"])
    X = df[FEATURE_COLS]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    if model_name == "rf":
        model = RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=42, n_jobs=-1
        )
        scaler = None
        X_train_used, X_test_used = X_train, X_test
    else:
        model = LogisticRegression(max_iter=1000, random_state=42)
        scaler = StandardScaler()
        X_train_used = scaler.fit_transform(X_train)
        X_test_used = scaler.transform(X_test)

    model.fit(X_train_used, y_train)

    proba = model.predict_proba(X_test_used)[:, 1]
    auc = roc_auc_score(y_test, proba)
    report = classification_report(y_test, model.predict(X_test_used))

    return {
        "model": model,
        "scaler": scaler,
        "features": FEATURE_COLS,
        "auc": auc,
        "report": report,
    }


def predict_risk(model, scaler, features, X: pd.DataFrame) -> pd.Series:
    """对整批学生输出退课风险概率（0~1）。"""
    X = X[features].copy()
    if scaler is not None:
        X = scaler.transform(X)
    return pd.Series(model.predict_proba(X)[:, 1], index=X.index)
