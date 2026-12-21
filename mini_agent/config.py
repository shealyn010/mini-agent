"""配置：只从环境变量读取，代码和仓库里不出现任何 API Key。"""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class LLMConfig:
    api_key: str
    base_url: str
    model: str
    timeout: float = 60.0
    max_retries: int = 2  # 交给 openai SDK：连接错误 / 429 / 5xx 自动重试


@dataclass(frozen=True)
class AgentConfig:
    max_steps: int = 8  # 单次用户请求内最多调用几次模型，防止无限循环
    max_history_rounds: int = 12  # Context 最多保留多少轮对话，超过就压缩
    keep_recent_rounds: int = 4  # 压缩时原样保留最近几轮
    max_guard_retries: int = 1  # 最终答案被校验钩子打回的最多次数


def load_llm_config() -> LLMConfig:
    """优先读通用变量 LLM_*，没有就回退到 DEEPSEEK_API_KEY。"""
    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("未找到 API Key：请设置环境变量 LLM_API_KEY 或 DEEPSEEK_API_KEY")
    return LLMConfig(
        api_key=api_key,
        base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
        model=os.getenv("LLM_MODEL", "deepseek-chat"),
    )
