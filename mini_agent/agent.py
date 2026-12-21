"""Agent Loop。

一次用户请求（turn）的流程：
    用户输入 -> 模型决策 -> [有 tool_calls] 执行工具、回填结果 -> 模型决策 -> ...
                         -> [无 tool_calls] 最终答案（经过校验钩子）-> 返回

Runtime 只做结构判断（有没有 tool_calls、步数是否用完），
"工具结果够不够、下一步做什么"完全由模型决定，代码里不写任何业务分支。

提前结束时的收尾：
- 步数用完：禁用工具，再请求一次模型，基于已有结果总结（强制总结）
- 强制总结失败 / 模型调用失败 / 模型返回空内容：程序根据执行记录直接返回（兜底）
"""

import json
import logging
import re
from collections.abc import Callable
from time import perf_counter

from .config import AgentConfig
from .context import build_messages, compress_if_needed
from .llm import ChatModel, LLMError, ToolCall
from .session import Session, SessionStore
from .tools import ToolRegistry
from .trace import ActionRecord, StepRecord, TurnTrace

logger = logging.getLogger(__name__)

# 校验钩子：输入最终答案和本轮轨迹，返回 None 表示通过，返回字符串表示打回给模型的提示
FinalCheck = Callable[[str, TurnTrace], str | None]

_TODO_ACTION = re.compile(r"(已|已经)(为你|帮你)?(添加|记录|完成|标记)")
_SENTENCE_END = re.compile(r"[。！？!?\n]")

# 打回次数用完后仍未通过校验时，附在答案末尾的更正说明（不再额外请求模型）
UNVERIFIED_NOTE = "\n\n（注意：本轮没有成功修改待办，以上关于待办已执行的说法不成立。）"


def check_todo_claim(answer: str, trace: TurnTrace) -> str | None:
    """答案声称"已添加/已记录……待办"，但本轮没有成功修改过待办 -> 可能是幻觉，打回给模型。

    例：模型查完天气后直接说"已帮你添加带伞的待办"，却没有真正调用 todo。
    只有动作词和"待办"出现在同一句里才算声称，避免"已完成计算"之类的误报。
    """
    claims = any("待办" in s and _TODO_ACTION.search(s) for s in _SENTENCE_END.split(answer))
    if not claims:
        return None
    changed = any(
        a.ok and a.name == "todo" and json.loads(a.arguments).get("action") != "list"
        for a in trace.all_actions()
    )
    if changed:
        return None
    return (
        "你的回答声称已经执行了待办操作，但本轮没有成功调用 todo 工具修改待办。"
        "如果需要执行，请先调用工具；如果是在复述之前的记录，请明确说明是之前的记录。"
    )


FORCE_SUMMARY_PROMPT = (
    "[系统提示] 已达到本次任务的最大执行步数（{max_steps} 步），不能再调用工具。"
    "请只根据上面已经获得的工具结果回答用户：先列出已完成的部分，"
    "再明确说明哪些内容因步数限制尚未完成，并提示结论仅基于已获取的数据。"
)

STOP_REASON_TEXT = {
    "max_steps": "达到最大执行步数",
    "llm_error": "模型调用失败",
    "empty_response": "模型返回了空内容",
}


class Agent:
    def __init__(
        self,
        llm: ChatModel,
        registry: ToolRegistry,
        store: SessionStore,
        config: AgentConfig | None = None,
        final_checks: list[FinalCheck] | None = None,
    ):
        self.llm = llm
        self.registry = registry
        self.store = store
        self.config = config or AgentConfig()
        self.final_checks = [check_todo_claim] if final_checks is None else final_checks

    def run_turn(
        self,
        session: Session,
        user_input: str,
        on_step: Callable[[StepRecord], None] | None = None,
    ) -> TurnTrace:
        trace = TurnTrace(session_id=session.id, user_input=user_input)
        trace.compressed = compress_if_needed(session, self.llm, self.config)
        if trace.compressed:
            # llm_calls 统计本轮成功的模型请求，摘要请求也算（摘要返回空内容时不压缩，也不计入）
            trace.llm_calls += 1

        # 本轮消息先放在局部列表，结束时一次性写回 session
        turn_messages: list[dict] = [{"role": "user", "content": user_input}]
        # 被打回的答案 + [系统校验] 提示：只放进下一次请求，不写入长期历史
        retry_messages: list[dict] = []
        guard_retries = 0

        for index in range(1, self.config.max_steps + 1):
            # 1. 模型决策
            step = StepRecord(index=index)
            started = perf_counter()
            try:
                response = self.llm.chat(
                    build_messages(session, turn_messages + retry_messages), self.registry.schemas()
                )
            except LLMError as exc:
                logger.error("[%s] step %d 模型调用失败：%s", session.id, index, exc)
                trace.stop_reason, trace.error = "llm_error", str(exc)
                break
            retry_messages = []
            step.llm_duration = perf_counter() - started
            step.reasoning, step.thought = response.reasoning, response.thought
            trace.llm_calls += 1
            trace.steps.append(step)

            # 2. 没有调用工具 -> 最终答案（先过校验钩子）
            if not response.tool_calls:
                answer = (response.final_answer or "").strip()
                if not answer:  # 空回答交给程序兜底，不能让用户收到空内容
                    trace.stop_reason = "empty_response"
                    self._notify(on_step, step)
                    break

                reminder = self._run_final_checks(answer, trace)
                if reminder and guard_retries < self.config.max_guard_retries:
                    guard_retries += 1
                    step.guard_reminder = reminder
                    retry_messages = [response.to_message(), {"role": "user", "content": f"[系统校验] {reminder}"}]
                    self._notify(on_step, step)
                    continue
                if reminder:  # 打回次数用完仍未通过：不再请求模型，附上更正说明
                    step.guard_reminder = reminder
                    answer += UNVERIFIED_NOTE

                step.final = answer
                turn_messages.append({"role": "assistant", "content": answer})
                trace.stop_reason, trace.finished_by = "final", "model"
                self._notify(on_step, step)
                return self._commit(session, turn_messages, trace, answer)

            # 3. 调用工具，结果按 tool_call_id 回填，然后回到 1 让模型继续决策
            turn_messages.append(response.to_message())
            for call in response.tool_calls:
                record = self._run_tool(call, session)
                step.actions.append(record)
                turn_messages.append({"role": "tool", "tool_call_id": call.id, "content": record.output})
            self._notify(on_step, step)
        else:
            # for 循环正常跑完（没有 break / return）= 步数用完
            trace.stop_reason = "max_steps"

        answer = self._finish_early(session, turn_messages, trace)
        turn_messages.append({"role": "assistant", "content": answer})  # 保证历史以 assistant 结尾
        return self._commit(session, turn_messages, trace, answer)

    # ------------------------------------------------------------------ helpers

    def _run_tool(self, call: ToolCall, session: Session) -> ActionRecord:
        started = perf_counter()
        result = self.registry.execute(call.name, call.arguments, session)
        duration = perf_counter() - started
        logger.info("[%s] tool %s(%s) ok=%s %.3fs -> %s", session.id, call.name, call.arguments, result.ok, duration, result.output)
        return ActionRecord(call.id, call.name, call.arguments, result.output, result.ok, duration)

    def _run_final_checks(self, answer: str, trace: TurnTrace) -> str | None:
        for check in self.final_checks:
            reminder = check(answer, trace)
            if reminder:
                return reminder
        return None

    def _finish_early(self, session: Session, turn_messages: list[dict], trace: TurnTrace) -> str:
        """步数用完先尝试强制总结；总结失败或模型调用失败，由程序兜底。"""
        if trace.stop_reason == "max_steps":
            prompt = FORCE_SUMMARY_PROMPT.format(max_steps=self.config.max_steps)
            messages = build_messages(session, turn_messages) + [{"role": "user", "content": prompt}]
            try:
                response = self.llm.chat(messages, tools=None)  # 不传 tools，模型无法再调用工具
                trace.llm_calls += 1
                if response.content:
                    trace.finished_by = "forced_summary"
                    return response.content
            except LLMError as exc:
                trace.error = f"强制总结失败：{exc}"
                logger.warning("[%s] %s，使用程序兜底", session.id, trace.error)

        trace.finished_by = "fallback"
        lines = [f"（本次任务提前结束：{STOP_REASON_TEXT[trace.stop_reason]}）"]
        actions = trace.all_actions()
        if actions:
            lines.append("已执行的工具调用：")
            lines += [f"- {a.name} {a.arguments} -> {a.output}" for a in actions]
        else:
            lines.append("本轮没有执行任何工具。")
        return "\n".join(lines)

    def _commit(self, session: Session, turn_messages: list[dict], trace: TurnTrace, answer: str) -> TurnTrace:
        session.messages.extend(turn_messages)
        trace.final_answer = answer
        self.store.save(session)
        logger.info(
            "[%s] turn done: stop=%s by=%s llm_calls=%d tool_calls=%d",
            session.id, trace.stop_reason, trace.finished_by, trace.llm_calls, trace.tool_calls,
        )
        return trace

    @staticmethod
    def _notify(on_step: Callable[[StepRecord], None] | None, step: StepRecord) -> None:
        if on_step is not None:
            on_step(step)
