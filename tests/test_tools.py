"""工具注册、参数校验、分发，以及三个内置工具。"""

import pytest

from mini_agent.builtin_tools import build_default_registry
from mini_agent.session import Session
from mini_agent.tools import Tool, ToolRegistry


@pytest.fixture
def registry():
    return build_default_registry()


@pytest.fixture
def session():
    return Session(id="s1", title="窗口1", created_at="2026-12-21T00:00:00")


def test_schemas_follow_function_calling_format(registry):
    schemas = registry.schemas()
    assert {s["function"]["name"] for s in schemas} == {"calculator", "weather", "todo"}
    for s in schemas:
        assert s["type"] == "function"
        assert s["function"]["description"]
        assert s["function"]["parameters"]["type"] == "object"


def test_duplicate_registration_rejected(registry):
    with pytest.raises(ValueError):
        registry.register(Tool("todo", "dup", {"type": "object"}, lambda s: ""))


def test_unknown_tool(registry, session):
    result = registry.execute("send_email", "{}", session)
    assert not result.ok
    assert "不存在" in result.output and "calculator" in result.output


def test_malformed_json_arguments(registry, session):
    result = registry.execute("calculator", '{"expression": ', session)
    assert not result.ok and "JSON" in result.output


def test_non_object_arguments(registry, session):
    result = registry.execute("calculator", "[1, 2]", session)
    assert not result.ok


def test_schema_validation_missing_required(registry, session):
    result = registry.execute("weather", "{}", session)
    assert not result.ok and "city" in result.output


def test_schema_validation_wrong_enum(registry, session):
    result = registry.execute("todo", '{"action": "archive"}', session)
    assert not result.ok and "校验失败" in result.output


def test_unexpected_exception_is_wrapped(session):
    registry = ToolRegistry()

    def boom(session):
        raise RuntimeError("disk full")

    registry.register(Tool("boom", "always fails", {"type": "object"}, boom))
    result = registry.execute("boom", "{}", session)
    assert not result.ok and "RuntimeError" in result.output


@pytest.mark.parametrize("expr, expected", [
    ("1 + 2 * 3", "7"),
    ("(3 + 5) * 2", "16"),
    ("10 / 4", "2.5"),
    ("-2 ** 2", "-4"),
    ("7 // 2", "3"),
])
def test_calculator(registry, session, expr, expected):
    result = registry.execute("calculator", f'{{"expression": "{expr}"}}', session)
    assert result.ok and result.output.endswith(f"= {expected}")


@pytest.mark.parametrize("expr", ["1 / 0", "__import__('os')", "abc + 1", "1 +"])
def test_calculator_rejects_bad_input(registry, session, expr):
    result = registry.execute("calculator", f'{{"expression": "{expr}"}}', session)
    assert not result.ok


def test_weather_known_and_unknown_city(registry, session):
    assert registry.execute("weather", '{"city": "广州", "day": "明天"}', session).output == "广州明天：小雨，18°C"
    result = registry.execute("weather", '{"city": "拉萨"}', session)
    assert not result.ok and "暂不支持" in result.output


def test_todo_lifecycle(registry, session):
    assert "#1" in registry.execute("todo", '{"action": "add", "content": "带伞"}', session).output
    assert "#2" in registry.execute("todo", '{"action": "add", "content": "写周报"}', session).output
    assert registry.execute("todo", '{"action": "complete", "todo_id": 1}', session).ok
    assert session.todos[0]["done"] is True
    listing = registry.execute("todo", '{"action": "list"}', session).output
    assert listing == "#1 [x] 带伞\n#2 [ ] 写周报"


def test_todo_business_errors(registry, session):
    assert not registry.execute("todo", '{"action": "add"}', session).ok
    assert not registry.execute("todo", '{"action": "complete"}', session).ok
    assert not registry.execute("todo", '{"action": "complete", "todo_id": 99}', session).ok
    assert registry.execute("todo", '{"action": "list"}', session).output == "当前没有待办"
