"""加载 OULAD 数据集。"""
from pathlib import Path
import pandas as pd

from . import config

REQUIRED_FILES = [
    "studentInfo.csv",
    "studentVle.csv",
    "studentAssessment.csv",
    "assessments.csv",
    "vle.csv",
]


def load_oulad(data_dir: str | Path | None = None) -> dict[str, pd.DataFrame]:
    """读取 OULAD 的 5 张核心表，返回 {表名: DataFrame}。"""
    data_dir = Path(data_dir) if data_dir else config.DATA_DIR
    missing = [f for f in REQUIRED_FILES if not (data_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"缺少数据文件：{missing}\n"
            f"请从 https://analyse.kmi.open.ac.uk/open_dataset 下载 OULAD，"
            f"解压后把 CSV 放到：{data_dir.resolve()}/\n"
            f"详见 data/README.md"
        )

    tables: dict[str, pd.DataFrame] = {}
    for f in REQUIRED_FILES:
        tables[f.replace(".csv", "")] = pd.read_csv(data_dir / f)
    return tables
