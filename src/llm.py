"""调用大模型生成干预话术；无 API Key 时自动降级为模板，保证链路可跑通。"""
import requests

from . import config


def call_llm(messages: list[dict]) -> str | None:
    """调用 OpenAI 兼容的 chat/completions 接口。失败或无 Key 返回 None。"""
    if not config.LLM_API_KEY:
        return None
    url = f"{config.LLM_BASE_URL.rstrip('/')}/chat/completions"
    try:
        resp = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {config.LLM_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": config.LLM_MODEL,
                "messages": messages,
                "temperature": 0.7,
            },
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
    except Exception as exc:
        # 打印原因，避免 Key 配错时被静默降级掩盖
        print(f"[提示] 大模型调用失败，已降级为模板：{exc}")
        return None


def build_prompt(profile_text: str) -> list[dict]:
    """根据学生画像构造提示词。"""
    system = "你是一名教育技术专家，擅长学习分析与教学干预。"
    user = f"""根据以下学习行为分析结果，为【教师】和【学生本人】各生成一段不超过 80 字的干预建议。

{profile_text}

要求：
1. 教师建议要具体可执行（明确下一步动作）；
2. 学生建议语气温和、有鼓励性、可操作；
3. 避免空话、套话。

输出格式：
【给教师的建议】……
【给学生的建议】……"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def generate_intervention(profile_text: str) -> tuple[str, bool]:
    """返回 (话术文本, 是否来自真实大模型)。"""
    result = call_llm(build_prompt(profile_text))
    if result:
        return result, True

    # 降级模板：让没有 Key 也能完整演示
    fallback = (
        "【给教师的建议】该生作业提交及时率显著偏低，建议本周内安排一次一对一沟通，"
        "明确作业截止要求，并为其制定分段提交计划。\n"
        "【给学生的建议】你的努力老师看到了，只是最近作业提交有些滞后。"
        "我们可以把大作业拆成小步骤，每完成一步就给自己一个小奖励，一步步来。"
    )
    return fallback, False
