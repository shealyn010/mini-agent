"""Session 隔离与持久化、多轮追问、Context 压缩。"""

import pytest
from conftest import LLMError, ScriptedLLM, answer, call, make_agent, tools

from mini_agent.config import AgentConfig
from mini_agent.context import SYSTEM_PROMPT, compress_if_needed, split_rounds
from mini_agent.session import SessionStore


def test_two_windows_are_isolated(store):
    """窗口1 查天气记待办，窗口2 写周报记待办，互不影响，并且可以随时切回。"""
    llm = ScriptedLLM(
        tools(call("todo", "c1", action="add", content="带伞")),
        answer("已添加带伞。"),
        tools(call("todo", "c2", action="add", content="周五交周报")),
        answer("已添加周报待办。"),
        tools(call("todo", "c3", action="list")),
        answer("你有一个待办：带伞。"),
    )
    agent = make_agent(llm, store)
    w1, w2 = store.create(), store.create()

    agent.run_turn(w1, "记一个带伞")
    agent.run_turn(w2, "记一个周五交周报")
    trace = agent.run_turn(w1, "我有哪些待办？")  # 切回窗口1

    assert [t["content"] for t in w1.todos] == ["带伞"]
    assert [t["content"] for t in w2.todos] == ["周五交周报"]
    assert trace.all_actions()[0].output == "#1 [ ] 带伞"
    # 窗口1 第二轮请求里看不到窗口2 的任何内容
    sent = str(llm.requests[4]["messages"])
    assert "周报" not in sent and "带伞" in sent


def test_pure_chat_follow_up_sees_history(store):
    llm = ScriptedLLM(answer("周报初稿：本周完成了 A 和 B。"), answer("已改为更正式的语气：……"))
    agent = make_agent(llm, store)
    session = store.create()
    agent.run_turn(session, "帮我写周报，本周做了 A 和 B")
    agent.run_turn(session, "语气再正式一点")
    second = llm.requests[1]["messages"]
    assert second[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert [m["role"] for m in second[1:]] == ["user", "assistant", "user"]
    assert "A 和 B" in second[1]["content"]


def test_follow_up_with_tool_uses_previous_tool_result(store):
    llm = ScriptedLLM(
        tools(call("weather", "c1", city="广州", day="明天")),
        answer("广州明天小雨，18°C。"),
        tools(call("calculator", "c2", expression="18 * 9 / 5 + 32")),
        answer("18°C 约等于 64.4°F。"),
    )
    agent = make_agent(llm, store)
    session = store.create()
    agent.run_turn(session, "广州明天天气？")
    trace = agent.run_turn(session, "那换算成华氏度是多少？")
    assert "广州明天：小雨，18°C" in str(llm.requests[2]["messages"])  # 上一轮工具结果仍在 context
    assert trace.all_actions()[0].output == "18 * 9 / 5 + 32 = 64.4"


def test_sessions_persist_and_resume(tmp_path):
    store = SessionStore(tmp_path)
    llm = ScriptedLLM(tools(call("todo", "c1", action="add", content="带伞")), answer("好的"))
    session = store.create("窗口1")
    make_agent(llm, store).run_turn(session, "记一个带伞")

    reloaded = SessionStore(tmp_path).get(session.id)  # 模拟程序重启
    assert reloaded.todos == session.todos
    assert reloaded.messages == session.messages
    assert reloaded.next_todo_id == 2


def _fill_rounds(session, n):
    for i in range(n):
        session.messages += [
            {"role": "user", "content": f"问题{i}"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {"name": "calculator", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": f"c{i}", "content": f"结果{i}"},
            {"role": "assistant", "content": f"回答{i}"},
        ]


def test_compression_keeps_whole_rounds_and_summary(store):
    session = store.create()
    _fill_rounds(session, 6)
    llm = ScriptedLLM(answer("摘要：用户问了问题0-3"))
    config = AgentConfig(max_history_rounds=5, keep_recent_rounds=2)

    assert compress_if_needed(session, llm, config)
    assert session.summary == "摘要：用户问了问题0-3"
    rounds = split_rounds(session.messages)
    assert len(rounds) == 2 and rounds[0][0]["content"] == "问题4"
    assert session.messages[0]["role"] == "user"  # 不会以孤立的 tool 消息开头
    assert llm.requests[0]["tools"] is None
    assert "问题0" in llm.requests[0]["messages"][1]["content"]


def test_summary_is_placed_after_system_prompt(store):
    session = store.create()
    _fill_rounds(session, 6)
    llm = ScriptedLLM(answer("早期摘要"), answer("好的"))
    agent = make_agent(llm, store, max_history_rounds=5, keep_recent_rounds=2)
    trace = agent.run_turn(session, "继续")
    sent = llm.requests[1]["messages"]
    assert trace.compressed
    assert sent[1] == {"role": "system", "content": "【早期对话摘要】\n早期摘要"}
    assert sent[2]["content"] == "问题4"


def test_summary_failure_keeps_full_history(store):
    session = store.create()
    _fill_rounds(session, 6)
    before = list(session.messages)
    config = AgentConfig(max_history_rounds=5, keep_recent_rounds=2)
    assert not compress_if_needed(session, ScriptedLLM(LLMError("down")), config)
    assert session.messages == before and session.summary == ""


@pytest.mark.parametrize("content", [None, "", "   "])
def test_blank_summary_does_not_overwrite_history(store, content):
    session = store.create()
    _fill_rounds(session, 6)
    session.summary = "旧摘要：用户在广州"
    before = list(session.messages)
    config = AgentConfig(max_history_rounds=5, keep_recent_rounds=2)
    assert not compress_if_needed(session, ScriptedLLM(answer(content)), config)
    assert session.summary == "旧摘要：用户在广州"
    assert session.messages == before


def test_summary_request_counted_in_llm_calls(store):
    session = store.create()
    _fill_rounds(session, 6)
    llm = ScriptedLLM(answer("早期摘要"), answer("好的"))
    trace = make_agent(llm, store, max_history_rounds=5, keep_recent_rounds=2).run_turn(session, "继续")
    assert trace.llm_calls == len(llm.requests) == 2


def test_no_compression_when_under_limits(store):
    session = store.create()
    _fill_rounds(session, 2)
    assert not compress_if_needed(session, ScriptedLLM(), AgentConfig())
