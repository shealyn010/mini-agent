"""真实模型验证（默认跳过）。运行：设置 RUN_LIVE=1 且环境变量中有 API Key。

真实模型输出不完全确定，这里只断言"由模型自主决策"后应当成立的状态，不断言具体措辞。
"""

import os

import pytest

from mini_agent.agent import Agent
from mini_agent.builtin_tools import build_default_registry
from mini_agent.config import load_llm_config
from mini_agent.llm import OpenAICompatibleLLM
from mini_agent.session import SessionStore

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("RUN_LIVE") != "1", reason="设置 RUN_LIVE=1 才调用真实模型"),
]


@pytest.fixture(scope="module")
def agent():
    return Agent(OpenAICompatibleLLM(load_llm_config()), build_default_registry(), SessionStore())


def test_rain_adds_todo(agent):
    session = agent.store.create()
    trace = agent.run_turn(session, "查一下广州明天的天气，如果下雨就帮我记一个带伞的待办。")
    names = [a.name for a in trace.all_actions()]
    assert "weather" in names and "todo" in names
    assert any("伞" in t["content"] for t in session.todos)


def test_sunny_does_not_add_todo(agent):
    session = agent.store.create()
    agent.run_turn(session, "查一下深圳明天的天气，如果下雨就帮我记一个带伞的待办。")
    assert session.todos == []


def test_sessions_isolated_and_follow_up(agent):
    w1, w2 = agent.store.create(), agent.store.create()
    agent.run_turn(w1, "帮我记一个待办：周五前交周报")
    agent.run_turn(w2, "帮我记一个待办：买牛奶")
    trace = agent.run_turn(w1, "我现在有哪些待办？")
    assert "周报" in trace.final_answer and "牛奶" not in trace.final_answer


def test_calculator_used(agent):
    trace = agent.run_turn(agent.store.create(), "帮我算一下 (1234 + 5678) * 3 等于多少")
    assert "calculator" in [a.name for a in trace.all_actions()]
    assert "20736" in trace.final_answer
