"""LLM 接口层：调用 OpenAI 兼容的 Chat Completions，并把返回解析成统一结构。

解析规则（对应题目"提取思考过程、工具调用或最终答案"）：
- reasoning_content（模型公开返回才有，如 deepseek-reasoner）  -> reasoning
- 带 tool_calls 时附带的 content（模型显式写出的说明）          -> thought
- tool_calls                                                    -> 工具调用
- 不带 tool_calls 时的 content                                  -> 最终答案
模型没有返回的部分就是 None，不做任何编造。
"""

from dataclasses import dataclass, field
from typing import Any, Protocol

import openai

from .config import LLMConfig


class LLMError(Exception):
    """模型调用失败（网络、鉴权、限流在 SDK 重试后仍失败等）。"""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # 模型给出的原始 JSON 字符串，由工具层负责解析和校验


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: str | None = None

    @property
    def thought(self) -> str | None:
        """调用工具前模型显式写出的说明文字。"""
        return self.content if self.tool_calls else None

    @property
    def final_answer(self) -> str | None:
        return None if self.tool_calls else self.content

    def to_message(self) -> dict[str, Any]:
        """转成写回对话历史的 assistant 消息（OpenAI 格式）。"""
        message: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
                for call in self.tool_calls
            ]
        return message


class ChatModel(Protocol):
    """Agent 只依赖这个接口，测试时可以换成脚本化的假模型。"""

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse: ...


def parse_message(message: Any) -> LLMResponse:
    """把 SDK 返回的 message 对象解析成 LLMResponse。"""
    tool_calls = [
        ToolCall(id=call.id, name=call.function.name, arguments=call.function.arguments or "{}")
        for call in (message.tool_calls or [])
    ]
    content = message.content or None  # 空字符串也视为没有内容
    reasoning = getattr(message, "reasoning_content", None) or None
    return LLMResponse(content=content, tool_calls=tool_calls, reasoning=reasoning)


class OpenAICompatibleLLM:
    def __init__(self, config: LLMConfig):
        self.model = config.model
        self._client = openai.OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout,
            max_retries=config.max_retries,
        )

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:  # tools=None 表示本次禁止调用工具（如强制总结）
            kwargs["tools"] = tools
        try:
            response = self._client.chat.completions.create(**kwargs)
        except openai.OpenAIError as exc:
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        return parse_message(response.choices[0].message)
