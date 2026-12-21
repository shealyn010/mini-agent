"""执行轨迹：Loop 只产出结构化数据，如何展示由 CLI 决定，测试也直接断言这些数据。"""

from dataclasses import dataclass, field


@dataclass
class ActionRecord:
    call_id: str
    name: str
    arguments: str
    output: str
    ok: bool
    duration: float


@dataclass
class StepRecord:
    """一个 Step = 一次模型调用，以及它触发的 0~n 个工具调用。"""

    index: int
    llm_duration: float = 0.0
    reasoning: str | None = None  # 模型公开返回的推理内容（如果有）
    thought: str | None = None  # 调用工具时模型显式写出的说明（如果有）
    actions: list[ActionRecord] = field(default_factory=list)
    final: str | None = None
    guard_reminder: str | None = None  # 最终答案被校验钩子打回时的提示


@dataclass
class TurnTrace:
    session_id: str
    user_input: str
    steps: list[StepRecord] = field(default_factory=list)
    llm_calls: int = 0  # 本轮成功的模型请求数：决策 + 强制总结 + 上下文摘要
    final_answer: str = ""
    stop_reason: str = ""  # final | max_steps | llm_error | empty_response
    finished_by: str = ""  # model | forced_summary | fallback
    error: str | None = None
    compressed: bool = False

    @property
    def tool_calls(self) -> int:
        return sum(len(step.actions) for step in self.steps)

    def all_actions(self) -> list[ActionRecord]:
        return [action for step in self.steps for action in step.actions]
