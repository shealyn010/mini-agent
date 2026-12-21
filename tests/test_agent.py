"""Agent Loop：决策、连续工具调用、结果回填、退出条件、异常收尾、校验钩子。"""

import pytest
from conftest import LLMError, ScriptedLLM, answer, call, make_agent, tools

from mini_agent.agent import check_todo_claim
from mini_agent.context import split_rounds
from mini_agent.trace import TurnTrace


def assert_valid_history(messages):
    """每个 assistant.tool_calls 后面紧跟全部对应的 tool 结果，且历史以 assistant 结尾。"""
    i = 0
    while i < len(messages):
        m = messages[i]
        if m["role"] == "assistant" and m.get("tool_calls"):
            expected = [c["id"] for c in m["tool_calls"]]
            actual = [x["tool_call_id"] for x in messages[i + 1 : i + 1 + len(expected)]]
            assert actual == expected, f"tool 结果与调用不匹配：{expected} vs {actual}"
            i += len(expected)
        i += 1
    assert messages[-1]["role"] == "assistant"


def test_direct_reply_without_tools(store):
    llm = ScriptedLLM(answer("你好，有什么可以帮你？"))
    session = store.create()
    trace = make_agent(llm, store).run_turn(session, "你好")

    assert trace.final_answer == "你好，有什么可以帮你？"
    assert (trace.llm_calls, trace.tool_calls, trace.stop_reason) == (1, 0, "final")
    assert llm.requests[0]["tools"]  # 每次决策都把工具 Schema 交给模型
    assert [m["role"] for m in session.messages] == ["user", "assistant"]


def test_rain_then_add_todo_chain(store):
    """验收场景：查天气 -> （模型看到下雨）加待办 -> 最终答案。"""
    llm = ScriptedLLM(
        tools(call("weather", "c1", city="广州", day="明天")),
        tools(call("todo", "c2", action="add", content="明天带伞")),
        answer("广州明天有小雨，已经帮你添加带伞的待办。"),
    )
    session = store.create()
    trace = make_agent(llm, store).run_turn(session, "查一下广州明天的天气，如果下雨就提醒我带伞。")

    assert (trace.llm_calls, trace.tool_calls, trace.stop_reason) == (3, 2, "final")
    assert [a.name for a in trace.all_actions()] == ["weather", "todo"]
    assert session.todos == [{"id": 1, "content": "明天带伞", "done": False}]
    # 第二次请求模型时，天气结果已经按 tool_call_id 回填
    second_request = llm.requests[1]["messages"]
    assert second_request[-1] == {"role": "tool", "tool_call_id": "c1", "content": "广州明天：小雨，18°C"}
    assert_valid_history(session.messages)


def test_sunny_runtime_does_not_add_todo_by_itself(store):
    """晴天时模型不调 todo，runtime 也不会自作主张加待办（没有硬编码业务分支）。"""
    llm = ScriptedLLM(
        tools(call("weather", "c1", city="深圳", day="明天")),
        answer("深圳明天晴，不需要带伞。"),
    )
    session = store.create()
    trace = make_agent(llm, store).run_turn(session, "查一下深圳明天的天气，如果下雨就提醒我带伞。")
    assert trace.tool_calls == 1
    assert session.todos == []


def test_parallel_tool_calls_in_one_step(store):
    llm = ScriptedLLM(
        tools(call("weather", "a", city="广州"), call("weather", "b", city="北京")),
        answer("广州多云，北京小雪。"),
    )
    session = store.create()
    trace = make_agent(llm, store).run_turn(session, "广州和北京今天天气？")
    assert len(trace.steps) == 2 and len(trace.steps[0].actions) == 2
    tool_msgs = [m for m in session.messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["a", "b"]
    assert_valid_history(session.messages)


def test_tool_error_is_fed_back_and_model_recovers(store):
    llm = ScriptedLLM(
        tools(call("weather", "c1", city="拉萨")),
        tools(call("weather", "c2", city="广州")),
        answer("拉萨暂不支持，广州今天多云。"),
    )
    session = store.create()
    trace = make_agent(llm, store).run_turn(session, "拉萨天气怎么样，不行就查广州")
    first, second = trace.all_actions()
    assert not first.ok and "暂不支持" in first.output
    assert second.ok
    assert "暂不支持" in llm.requests[1]["messages"][-1]["content"]  # 错误信息回填给了模型


def test_unknown_tool_and_bad_arguments_do_not_crash(store):
    llm = ScriptedLLM(
        tools(call("send_email", "c1", to="boss")),
        tools(call("todo", "c2", action="add")),  # 缺 content
        answer("抱歉，没能完成。"),
    )
    trace = make_agent(llm, store).run_turn(store.create(), "发邮件并记待办")
    assert [a.ok for a in trace.all_actions()] == [False, False]
    assert trace.stop_reason == "final"


def test_max_steps_triggers_forced_summary_without_tools(store):
    cities = ["广州", "深圳", "北京"]
    llm = ScriptedLLM(
        *[tools(call("weather", f"c{i}", city=c)) for i, c in enumerate(cities)],
        answer("已查询广州、深圳、北京……上海和杭州因步数限制尚未查询。"),
    )
    session = store.create()
    trace = make_agent(llm, store, max_steps=3).run_turn(session, "查五个城市天气并比较")

    assert trace.stop_reason == "max_steps"
    assert trace.finished_by == "forced_summary"
    assert trace.llm_calls == 4 and trace.tool_calls == 3
    assert llm.requests[-1]["tools"] is None  # 强制总结那次禁用了工具
    assert "最大执行步数" in llm.requests[-1]["messages"][-1]["content"]
    assert_valid_history(session.messages)


def test_forced_summary_failure_falls_back_to_execution_record(store):
    llm = ScriptedLLM(
        tools(call("weather", "c1", city="广州")),
        tools(call("weather", "c2", city="深圳")),
        LLMError("timeout"),
    )
    session = store.create()
    trace = make_agent(llm, store, max_steps=2).run_turn(session, "查天气")

    assert trace.finished_by == "fallback"
    assert "达到最大执行步数" in trace.final_answer
    assert "广州今天：多云，22°C" in trace.final_answer and "深圳" in trace.final_answer
    assert_valid_history(session.messages)


def test_llm_error_on_first_call_keeps_session_consistent(store):
    llm = ScriptedLLM(LLMError("401 Unauthorized"))
    session = store.create()
    trace = make_agent(llm, store).run_turn(session, "你好")

    assert trace.stop_reason == "llm_error" and trace.finished_by == "fallback"
    assert "模型调用失败" in trace.final_answer
    assert [m["role"] for m in session.messages] == ["user", "assistant"]


def test_llm_error_mid_chain_keeps_completed_tool_results(store):
    llm = ScriptedLLM(tools(call("todo", "c1", action="add", content="带伞")), LLMError("503"))
    session = store.create()
    trace = make_agent(llm, store).run_turn(session, "记个带伞")
    assert session.todos[0]["content"] == "带伞"  # 已执行的操作不会丢
    assert "已添加待办 #1" in trace.final_answer
    assert_valid_history(session.messages)


def test_guard_rejects_unverified_todo_claim_then_model_fixes_it(store):
    llm = ScriptedLLM(
        tools(call("weather", "c1", city="广州", day="明天")),
        answer("广州明天下雨，已帮你添加带伞的待办。"),  # 幻觉：并没有调用 todo
        tools(call("todo", "c2", action="add", content="明天带伞")),
        answer("广州明天下雨，已帮你添加带伞的待办。"),
    )
    session = store.create()
    trace = make_agent(llm, store).run_turn(session, "广州明天下雨就提醒我带伞")

    assert trace.steps[1].guard_reminder is not None
    assert "[系统校验]" in llm.requests[2]["messages"][-1]["content"]
    assert session.todos[0]["content"] == "明天带伞"
    assert trace.stop_reason == "final"


def test_guard_retries_are_bounded_and_unverified_claim_is_corrected(store):
    """打回次数用完后不再请求模型，但也不能把未经证实的说法原样交给用户。"""
    llm = ScriptedLLM(answer("已添加待办。"), answer("已添加待办。"))
    session = store.create()
    trace = make_agent(llm, store, max_guard_retries=1).run_turn(session, "记待办")
    assert trace.llm_calls == 2 and trace.stop_reason == "final"
    assert "没有成功修改待办" in trace.final_answer
    assert session.messages[-1]["content"] == trace.final_answer
    assert session.todos == []


def test_guard_retry_messages_not_written_to_history(store):
    """被打回的答案和 [系统校验] 提示只用于下一次请求，不进入长期历史。"""
    llm = ScriptedLLM(
        answer("已帮你添加待办。"),
        tools(call("todo", "c1", action="add", content="x")),
        answer("已帮你添加待办 #1。"),
    )
    session = store.create()
    make_agent(llm, store).run_turn(session, "记一个 x")

    assert "[系统校验]" in llm.requests[1]["messages"][-1]["content"]  # 下一次请求里有提示
    assert "[系统校验]" not in str(llm.requests[2]["messages"])  # 用完即丢
    assert [m["role"] for m in session.messages] == ["user", "assistant", "tool", "assistant"]
    assert len(split_rounds(session.messages)) == 1
    assert_valid_history(session.messages)


@pytest.mark.parametrize("text, triggered", [
    ("已完成计算，结果为42", False),
    ("已经记录了你的偏好。", False),
    ("已标记重点。", False),
    ("已帮你添加带伞的待办。", True),
    ("待办已添加。", True),
])
def test_todo_claim_regex_requires_todo_in_same_sentence(text, triggered):
    assert (check_todo_claim(text, TurnTrace("s", "x")) is not None) is triggered


@pytest.mark.parametrize("content", ["", "   ", None])
def test_empty_final_answer_falls_back(store, content):
    llm = ScriptedLLM(answer(content))
    session = store.create()
    trace = make_agent(llm, store).run_turn(session, "你好")
    assert trace.stop_reason == "empty_response" and trace.finished_by == "fallback"
    assert "模型返回了空内容" in trace.final_answer
    assert len(llm.requests) == 1  # 不额外请求模型
    assert_valid_history(session.messages)
