"""项目配置：路径 + 大模型参数。"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def _load_env() -> None:
    """极简 .env 加载，避免额外依赖 python-dotenv。"""
    env_file = PROJECT_ROOT / ".env"
    if not env_file.exists():
        return
    # 用 utf-8-sig 读取：兼容 Windows PowerShell 5.1 写出的 BOM 头
    for line in env_file.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


_load_env()

# 大模型配置：默认 DeepSeek（OpenAI 兼容接口）
# 换 Qwen：base_url = https://dashscope.aliyuncs.com/compatible-mode/v1
# 换 GLM：  base_url = https://open.bigmodel.cn/api/paas/v4
LLM_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
LLM_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
LLM_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
