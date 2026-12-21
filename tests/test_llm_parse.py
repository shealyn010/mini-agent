"""LLM 输出解析：区分推理、说明文字、工具调用、最终答案。"""

from types import SimpleNamespace as NS

from mini_agent.llm import parse_message


def sdk_message(content=None, tool_calls=None, **extra):
    return NS(content=content, tool_calls=tool_calls, **extra)


def sdk_tool_call(call_id, name, arguments):
    return NS(id=call_id, function=NS(name=name, arguments=arguments))


def test_plain_answer_is_final():
    resp = parse_message(sdk_message("你好"))
    assert resp.final_answer == "你好"
    assert resp.thought is None
    assert resp.tool_calls == []


def test_tool_calls_with_content_become_thought():
    msg = sdk_message("我先查一下天气", [sdk_tool_call("c1", "weather", '{"city": "广州"}')])
    resp = parse_message(msg)
    assert resp.final_answer is None
    assert resp.thought == "我先查一下天气"
    assert resp.tool_calls[0].name == "weather"
    assert resp.tool_calls[0].arguments == '{"city": "广州"}'


def test_reasoning_content_extracted_when_present():
    resp = parse_message(sdk_message("答案", reasoning_content="推理过程"))
    assert resp.reasoning == "推理过程"


def test_missing_reasoning_and_empty_content_are_none():
    resp = parse_message(sdk_message("", [sdk_tool_call("c1", "todo", "")]))
    assert resp.reasoning is None
    assert resp.thought is None
    assert resp.tool_calls[0].arguments == "{}"  # 空参数按空对象处理


def test_to_message_keeps_tool_call_ids():
    resp = parse_message(sdk_message(None, [sdk_tool_call("c9", "calculator", '{"expression": "1+1"}')]))
    message = resp.to_message()
    assert message["role"] == "assistant"
    assert message["tool_calls"][0]["id"] == "c9"
    assert message["tool_calls"][0]["function"]["name"] == "calculator"
