"""测试公共设施：脚本化的假模型，按预设顺序返回响应，并记录每次收到的请求。"""

import json

import pytest

from mini_agent.agent import Agent
from mini_agent.builtin_tools import build_default_registry
from mini_agent.config import AgentConfig
from mini_agent.llm import LLMError, LLMResponse, ToolCall
from mini_agent.session import SessionStore


def call(name: str, call_id: str = "call_1", **arguments) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=json.dumps(arguments, ensure_ascii=False))


def tools(*calls: ToolCall, thought: str | None = None) -> LLMResponse:
    return LLMResponse(content=thought, tool_calls=list(calls))


def answer(text: str) -> LLMResponse:
    return LLMResponse(content=text)


class ScriptedLLM:
    """script 中的元素：LLMResponse 直接返回；Exception 实例则抛出。"""

    def __init__(self, *script):
        self.script = list(script)
        self.requests: list[dict] = []  # 每次调用收到的 {"messages":..., "tools":...}

    def chat(self, messages, tools=None):
        self.requests.append({"messages": [dict(m) for m in messages], "tools": tools})
        if not self.script:
            raise AssertionError("ScriptedLLM：脚本已用完，模型被多调用了")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def store():
    return SessionStore()  # 纯内存


def make_agent(llm, store, **config) -> Agent:
    return Agent(llm, build_default_registry(), store, AgentConfig(**config))


__all__ = ["call", "tools", "answer", "ScriptedLLM", "make_agent", "LLMError"]
