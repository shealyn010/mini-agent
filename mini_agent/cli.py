"""命令行交互：多窗口（Session）切换 + 逐步展示执行轨迹。"""

import argparse
import json
import logging
import sys
from pathlib import Path

from .agent import STOP_REASON_TEXT, Agent
from .builtin_tools import build_default_registry
from .config import AgentConfig, load_llm_config
from .llm import OpenAICompatibleLLM
from .session import Session, SessionStore
from .trace import StepRecord, TurnTrace

HELP = """命令：
  /new [标题]     新建窗口并切换过去
  /list           列出所有窗口
  /switch <编号>  切换窗口（编号见 /list，也可以用 id）
  /todos          查看当前窗口的待办（直接读状态，不经过模型）
  /help           显示帮助
  /exit           退出
其他输入都会发给 Agent。"""


def format_arguments(raw: str) -> str:
    """合法 JSON 就规范化展示（中文不转义），否则原样展示。"""
    try:
        return json.dumps(json.loads(raw), ensure_ascii=False)
    except (json.JSONDecodeError, TypeError):
        return raw


class StepPrinter:
    def __init__(self, verbose: bool):
        self.verbose = verbose

    def __call__(self, step: StepRecord) -> None:
        print(f"\n──────── Step {step.index} ────────")
        if self.verbose and step.reasoning:
            print(f"[Reasoning] {step.reasoning.strip()}")
        if self.verbose and step.thought:
            print(f"[Thought] {step.thought.strip()}")
        for action in step.actions:
            print(f"[Action] {action.name}")
            print(f"[Arguments] {format_arguments(action.arguments)}")
            print(f"[{'Result' if action.ok else 'Error'}] {action.output}")
            print(f"[Duration] {action.duration:.2f}s")
        if step.guard_reminder and step.final is None:
            print(f"[Check] 答案未通过校验，已打回模型重新回答：{step.guard_reminder}")
        elif step.guard_reminder:
            print("[Check] 答案仍未通过校验，打回次数已用完，已附更正说明")
        if step.final:
            print(f"[Final] {step.final}")
        if self.verbose:
            print(f"[LLM] {step.llm_duration:.2f}s")

    @staticmethod
    def print_summary(trace: TurnTrace) -> None:
        if trace.finished_by != "model":
            print("\n──────── 收尾 ────────")
            print(f"[Stop] {STOP_REASON_TEXT.get(trace.stop_reason, trace.stop_reason)}")
            if trace.error:
                print(f"[Error] {trace.error}")
            print(f"[Final] {trace.final_answer}")
        summary_note = "（含 1 次摘要）" if trace.compressed else ""
        print(f"\n[Trace] {trace.llm_calls} 次模型调用{summary_note} | {trace.tool_calls} 次工具调用\n")


def resolve_session(store: SessionStore, key: str) -> Session | None:
    sessions = store.list()
    if key.isdigit() and 1 <= int(key) <= len(sessions):
        return sessions[int(key) - 1]
    return store.get(key)


def main() -> None:
    parser = argparse.ArgumentParser(description="mini-agent：最小可用 Agent")
    parser.add_argument("--data-dir", default="data", help="Session、trace、日志的存放目录")
    parser.add_argument("--max-steps", type=int, default=AgentConfig.max_steps)
    parser.add_argument("--verbose", action="store_true", help="展示模型公开返回的推理/说明文字和模型耗时")
    args = parser.parse_args()

    # Windows 下输出被重定向时默认是 GBK，遇到模型输出的 emoji 会直接崩溃；改为替换无法编码的字符
    sys.stdout.reconfigure(errors="replace")

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=data_dir / "agent.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        encoding="utf-8",
    )

    store = SessionStore(data_dir / "sessions")
    agent = Agent(
        llm=OpenAICompatibleLLM(load_llm_config()),
        registry=build_default_registry(),
        store=store,
        config=AgentConfig(max_steps=args.max_steps),
    )
    printer = StepPrinter(args.verbose)
    session = (store.list() or [store.create()])[-1]
    print(f"mini-agent 已启动，当前窗口：{session.title} ({session.id})。输入 /help 查看命令。")

    while True:
        try:
            text = input(f"\n({session.title}) [User] ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue

        if text.startswith("/"):
            command, _, arg = text.partition(" ")
            if command == "/exit":
                break
            elif command == "/help":
                print(HELP)
            elif command == "/new":
                session = store.create(arg.strip() or None)
                print(f"已新建并切换到 {session.title} ({session.id})")
            elif command == "/list":
                for i, s in enumerate(store.list(), 1):
                    mark = "*" if s.id == session.id else " "
                    print(f"{mark} {i}. {s.title} ({s.id})  消息 {len(s.messages)} 条，待办 {len(s.todos)} 项")
            elif command == "/switch":
                target = resolve_session(store, arg.strip())
                if target is None:
                    print("找不到该窗口，先用 /list 查看")
                else:
                    session = target
                    print(f"已切换到 {session.title} ({session.id})")
            elif command == "/todos":
                if not session.todos:
                    print("当前窗口没有待办")
                for t in session.todos:
                    print(f"#{t['id']} [{'x' if t['done'] else ' '}] {t['content']}")
            else:
                print("未知命令，输入 /help 查看")
            continue

        trace = agent.run_turn(session, text, on_step=printer)
        printer.print_summary(trace)
