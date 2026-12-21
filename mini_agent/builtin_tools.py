"""内置工具：calculator、weather（mock）、todo（有状态，按 Session 隔离）。"""

import ast
import operator

from .tools import Tool, ToolError, ToolRegistry

# ---------------------------------------------------------------- calculator

_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval_node(node: ast.AST) -> float:
    """只允许数字和四则运算，拒绝变量、函数调用等，避免 eval 的代码执行风险。"""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        return _BINARY_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    raise ToolError(f"不支持的表达式成分：{type(node).__name__}")


def calculator(session, expression: str) -> str:
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        raise ToolError(f"表达式语法错误：{expression}")
    try:
        result = _eval_node(tree.body)
    except ZeroDivisionError:
        raise ToolError("除数不能为 0")
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return f"{expression} = {result}"


# ---------------------------------------------------------------- weather (mock)

# 固定的模拟数据，保证结果可复现、测试可断言
MOCK_WEATHER = {
    "广州": {"今天": "多云，22°C", "明天": "小雨，18°C"},
    "深圳": {"今天": "晴，23°C", "明天": "晴，24°C"},
    "北京": {"今天": "小雪，-2°C", "明天": "晴，0°C"},
    "上海": {"今天": "阴，12°C", "明天": "中雨，10°C"},
    "杭州": {"今天": "多云，13°C", "明天": "小雨，11°C"},
}


def weather(session, city: str, day: str = "今天") -> str:
    if city not in MOCK_WEATHER:
        raise ToolError(f"暂不支持查询 '{city}'，支持的城市：{'、'.join(MOCK_WEATHER)}")
    return f"{city}{day}：{MOCK_WEATHER[city][day]}"


# ---------------------------------------------------------------- todo


def todo(session, action: str, content: str | None = None, todo_id: int | None = None) -> str:
    """待办存放在 session.todos 中，所以天然按 Session（窗口）隔离。"""
    if action == "add":
        if not content:
            raise ToolError("add 操作需要提供 content")
        item = session.add_todo(content)
        return f"已添加待办 #{item['id']}：{item['content']}"

    if action == "list":
        if not session.todos:
            return "当前没有待办"
        lines = [f"#{t['id']} [{'x' if t['done'] else ' '}] {t['content']}" for t in session.todos]
        return "\n".join(lines)

    # action == "complete"（enum 已在 Schema 校验时限定）
    if todo_id is None:
        raise ToolError("complete 操作需要提供 todo_id")
    item = session.find_todo(todo_id)
    if item is None:
        raise ToolError(f"待办 #{todo_id} 不存在")
    item["done"] = True
    return f"已完成待办 #{todo_id}：{item['content']}"


# ---------------------------------------------------------------- registry


def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(Tool(
        name="calculator",
        description="计算数学表达式，支持 + - * / // % ** 和括号。涉及数值计算时必须使用，不要心算。",
        parameters={
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "数学表达式，如 (3 + 5) * 2"},
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
        func=calculator,
    ))
    registry.register(Tool(
        name="weather",
        description="查询城市今天或明天的天气。",
        parameters={
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "城市名，如 广州"},
                "day": {"type": "string", "enum": ["今天", "明天"], "description": "默认今天"},
            },
            "required": ["city"],
            "additionalProperties": False,
        },
        func=weather,
    ))
    registry.register(Tool(
        name="todo",
        description=(
            "管理当前会话的待办事项。用户要求记下、提醒或之后要做的事情时，用 add 新增待办。"
            "action=add 新增（需 content）；list 查看全部；complete 标记完成（需 todo_id）。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["add", "list", "complete"]},
                "content": {"type": "string", "description": "待办内容，add 时必填"},
                "todo_id": {"type": "integer", "description": "待办编号，complete 时必填"},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
        func=todo,
    ))
    return registry
