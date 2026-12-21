"""工具注册与分发。

每个工具 = 名称 + 描述 + 参数 JSON Schema + 实现函数。
Schema 只写一份：既发给模型做决策，也用于执行前校验参数。
所有失败都转成 ToolResult(ok=False)，回填给模型让它自己补救，而不是让 Loop 崩溃。
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jsonschema


class ToolError(Exception):
    """工具在业务上拒绝执行（如待办 ID 不存在）。错误信息会直接回填给模型。"""


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict  # JSON Schema（object 类型）
    func: Callable[..., str]  # 调用方式：func(session, **arguments) -> str

    def to_schema(self) -> dict:
        """OpenAI function calling 的工具描述格式。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ToolResult:
    ok: bool
    output: str  # 成功时是工具结果，失败时是错误说明；两种都会作为 tool 消息回填


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"工具重名：{tool.name}")
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict]:
        return [tool.to_schema() for tool in self._tools.values()]

    def execute(self, name: str, raw_arguments: str, session: Any) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(False, f"Error: 工具 '{name}' 不存在，可用工具：{', '.join(self._tools)}")

        try:
            arguments = json.loads(raw_arguments or "{}")
        except json.JSONDecodeError as exc:
            return ToolResult(False, f"Error: 参数不是合法 JSON（{exc.msg}）：{raw_arguments}")

        try:
            jsonschema.validate(arguments, tool.parameters)  # Schema 的 type=object 也保证了 arguments 是 dict
        except jsonschema.ValidationError as exc:
            return ToolResult(False, f"Error: 参数校验失败：{exc.message}")

        try:
            return ToolResult(True, tool.func(session, **arguments))
        except ToolError as exc:
            return ToolResult(False, f"Error: {exc}")
        except Exception as exc:  # 工具内部的意外错误同样回填，不中断 Loop
            return ToolResult(False, f"Error: 工具执行异常 {type(exc).__name__}: {exc}")
