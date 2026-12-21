"""Context 构建与压缩。

每次请求模型时发送的 messages =
    [system prompt]
  + [system: 早期对话摘要]     <- 压缩后的记忆，每次请求都带上
  + session.messages          <- 近期完整历史（含工具调用与结果）
  + 本轮进行中的消息

压缩以"轮"为单位：一轮从一条 user 消息开始，到下一条 user 消息之前结束。
assistant(tool_calls) 和对应的 tool 结果一定在同一轮里，
所以按轮切分不会产生"有调用没结果"的非法消息序列。
"""

import logging

from .config import AgentConfig
from .llm import ChatModel, LLMError
from .session import Session

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """你是一个可以调用工具的个人助手。
规则：
1. 需要实时信息、数值计算或操作待办时，调用对应工具，不要凭记忆或猜测回答。
2. 回答中陈述的事实和"已完成的操作"，必须来自工具结果；没有执行过的操作不能说已经做了。
3. 工具返回 Error 时，根据错误信息修正参数后重试，或如实告诉用户无法完成。
4. 当前会话的待办只能通过 todo 工具查看和修改。
5. 用简洁的中文回答。"""

SUMMARY_PROMPT = """请把下面的对话压缩成一段简洁的摘要，供后续对话参考。
必须保留：用户的目标和偏好、工具查询得到的关键事实、已经执行的操作（如新增的待办及编号）、尚未完成的事项。
不要编造对话中没有的信息。直接输出摘要正文。"""


def build_messages(session: Session, turn_messages: list[dict]) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if session.summary:
        messages.append({"role": "system", "content": f"【早期对话摘要】\n{session.summary}"})
    return messages + session.messages + turn_messages


def split_rounds(messages: list[dict]) -> list[list[dict]]:
    rounds: list[list[dict]] = []
    for message in messages:
        if message["role"] == "user" or not rounds:
            rounds.append([])
        rounds[-1].append(message)
    return rounds


def compress_if_needed(session: Session, llm: ChatModel, config: AgentConfig) -> bool:
    """历史超过 max_history_rounds 轮时，把较早的轮次交给模型总结进 summary。

    只在新一轮开始前调用，不会打断正在进行的工具调用链。
    摘要失败或为空时本次不压缩（保留完整历史和旧摘要），下一轮再试。
    """
    rounds = split_rounds(session.messages)
    if len(rounds) <= config.max_history_rounds:
        return False

    old = rounds[: -config.keep_recent_rounds]
    recent = rounds[-config.keep_recent_rounds:]
    text = render_transcript([m for r in old for m in r])
    if session.summary:
        text = f"【已有摘要】\n{session.summary}\n\n【新增对话】\n{text}"

    try:
        response = llm.chat(
            [{"role": "system", "content": SUMMARY_PROMPT}, {"role": "user", "content": text}],
            tools=None,
        )
    except LLMError as exc:
        logger.warning("摘要失败，本次不压缩：%s", exc)
        return False

    summary = (response.content or "").strip()
    if not summary:  # 空摘要不能覆盖旧摘要、删除历史
        logger.warning("摘要为空，本次不压缩")
        return False

    session.summary = summary
    session.messages = [m for r in recent for m in r]
    logger.info("压缩上下文：%d 轮 -> 摘要 + %d 轮", len(rounds), len(recent))
    return True


def render_transcript(messages: list[dict]) -> str:
    """把消息列表转成便于模型总结的纯文本。"""
    lines = []
    for m in messages:
        if m["role"] == "user":
            lines.append(f"用户：{m['content']}")
        elif m["role"] == "tool":
            lines.append(f"工具结果：{m['content']}")
        else:
            for call in m.get("tool_calls") or []:
                fn = call["function"]
                lines.append(f"助手调用工具 {fn['name']}({fn['arguments']})")
            if m.get("content"):
                lines.append(f"助手：{m['content']}")
    return "\n".join(lines)
