# mini-agent

从零实现的最小可用 Agent。主流程（Agent Loop、工具注册与分发、Session、Context 压缩）全部手写，
不依赖 LangGraph / OpenHands 等 Agent 框架。模型通过 OpenAI 兼容接口调用（默认 DeepSeek）。

## 运行方式

需要 Python 3.11+。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install openai jsonschema pytest
```

API Key 只从环境变量读取（见 `.env.example`），代码和仓库中不包含任何密钥：

```powershell
$env:DEEPSEEK_API_KEY = "<你的 key>"     # 或 LLM_API_KEY，可选 LLM_BASE_URL / LLM_MODEL
.\.venv\Scripts\python.exe -m mini_agent
```

可选参数：`--max-steps N`（单次请求最大步数，默认 8）、`--verbose`（展示模型公开返回的推理/说明文字和模型耗时）、`--data-dir`（存档目录，默认 `data/`）。

窗口命令：`/new [标题]` 新建窗口，`/list` 列出窗口，`/switch <编号>` 切换，`/todos` 查看当前窗口待办，`/exit` 退出。

运行测试：

```powershell
.\.venv\Scripts\python.exe -m pytest              # 离线测试，用脚本化的假模型，结果确定
$env:RUN_LIVE = "1"; .\.venv\Scripts\python.exe -m pytest tests/test_live.py   # 调用真实模型
```

### 示例

```
(窗口1) [User] 查一下广州明天的天气，如果下雨就提醒我带伞。

──────── Step 1 ────────
[Action] weather
[Arguments] {"city": "广州", "day": "明天"}
[Result] 广州明天：小雨，18°C
[Duration] 0.00s

──────── Step 2 ────────
[Action] todo
[Arguments] {"action": "add", "content": "明天出门带伞（广州明天小雨，18°C）"}
[Result] 已添加待办 #1：明天出门带伞（广州明天小雨，18°C）
[Duration] 0.00s

──────── Step 3 ────────
[Final] 明天广州有小雨，记得带伞 🌂 已添加待办提醒（编号 #1）。

[Trace] 3 次模型调用 | 2 次工具调用
```

（以上为真实 DeepSeek 运行输出；weather 是 mock 数据，所以耗时接近 0。）

## 系统设计

```
mini_agent/
  config.py         配置（环境变量读取 Key；步数、压缩阈值等参数）
  llm.py            模型接口 + 输出解析（LLMResponse、parse_message）
  tools.py          工具注册与分发（Tool、ToolRegistry、参数校验、错误回填）
  builtin_tools.py  calculator / weather(mock) / todo
  session.py        Session 状态与 JSON 存档
  context.py        Context 构建与压缩
  agent.py          Agent Loop、校验钩子、提前结束的收尾
  trace.py          执行轨迹的数据结构
  cli.py            命令行：多窗口切换、逐步展示轨迹
tests/              离线测试（假模型）+ 真实模型测试
```

### Agent Loop（`agent.py`）

```
用户输入
  -> 构建 Context，带上全部工具 Schema 请求模型
  -> 模型返回 tool_calls？
       是：逐个执行工具，结果以 tool 消息按 tool_call_id 回填，回到上一步让模型继续决策
       否：得到最终答案 -> 校验钩子 -> 返回给用户
```

- **由模型决策**：调不调工具、调哪个、结果够不够都由模型决定。Runtime 只做结构判断（有没有 tool_calls、步数是否用完），不写任何业务分支。
- **最大步数**：单次请求最多 `max_steps` 次模型调用。
- **提前结束的收尾**：
  - 步数用完时，禁用工具（不传 `tools`）再请求一次模型，让它基于已有结果总结，并说明哪些没完成（强制总结）。
  - 强制总结失败或模型调用失败时，由程序根据执行记录直接返回已完成的工具调用和结束原因（兜底）。
- **消息一致性**：本轮消息先放在局部列表，结束时一次性写回 Session，并保证以 assistant 消息结尾，下一轮的消息序列始终合法。
- **校验钩子**：最终答案返回前经过 `final_checks`。内置的 `check_todo_claim` 检查"答案声称已添加/已记录待办，但本轮没有成功修改过待办"这种幻觉。命中后把提示打回给模型重答，最多 `max_guard_retries` 次；被打回的答案和提示只用于下一次请求，不写入历史。次数用完仍不通过时，在答案末尾附更正说明。
- **空回答**：模型既没有调用工具、内容也为空时，由程序兜底回复。

### LLM 输出解析（`llm.py`）

| 模型返回 | 解析为 | 终端展示 |
|---|---|---|
| `reasoning_content`（模型公开返回才有） | `reasoning` | `[Reasoning]`（`--verbose`） |
| 带 `tool_calls` 时附带的 `content` | `thought` | `[Thought]`（`--verbose`） |
| `tool_calls` | 工具调用 | `[Action]` / `[Arguments]` |
| 不带 `tool_calls` 时的 `content` | 最终答案 | `[Final]` |

模型没有返回的部分就是空，不编造思考过程。

### 工具系统（`tools.py`）

- 每个工具 = 名称 + 描述 + 参数 JSON Schema + 实现函数，注册进 `ToolRegistry`（字典，名称重复时报错）。
- Schema 只写一份：既通过 function calling 发给模型，也在执行前用 `jsonschema` 校验参数。
- 工具不存在、参数不是合法 JSON、校验失败、业务错误（`ToolError`）、意外异常，都会转成 `Error: ...` 文本作为工具结果回填给模型，由模型修正或如实告知用户，不会让 Loop 崩溃。
- 工具：
  - `calculator`：用 AST 白名单计算，不用 `eval`。
  - `weather`：mock 数据，结果可复现。
  - `todo`：add / list / complete，数据存在当前 Session 里。

### Session（`session.py`）

- 一个窗口就是一个 Session，包含 `messages`（对话历史）、`summary`（压缩摘要）、`todos`（待办）。
- 不同 Session 不共享可变状态，所以窗口 1 和窗口 2 的对话与待办互不影响，可以随时 `/switch` 回去接着聊。
- 每轮结束存成 `data/sessions/<id>.json`，程序重启后可以恢复。

### Context 管理与压缩（`context.py`）

- 放入 Context 的内容：
  - system prompt
  - 早期对话摘要
  - 近期完整对话，包括用户输入、模型的工具调用、工具结果和最终答案
  - 本轮进行中的消息
- `reasoning_content` 只进 Trace，不写回 Context。它对后续轮次价值低，而且占 token。
- 压缩时机：每轮开始前，如果历史超过 `max_history_rounds` 轮，就把较早的轮次交给模型总结进 `summary`，只保留最近 `keep_recent_rounds` 轮原文。
- **按"轮"切分**（一轮从一条 user 消息开始）：assistant 的 tool_calls 和对应的 tool 结果一定在同一轮，压缩不会产生"有调用没结果"的非法消息序列。
- 摘要失败或摘要为空时本次不压缩，保留完整历史和旧摘要，下一轮再试。

### Memory 的召回时机与放置方式

| 记忆 | 内容 | 召回时机 | 放置位置 |
|---|---|---|---|
| 工作记忆 | 本轮的工具调用和结果 | 本轮 Loop 的每一步 | Context 末尾（最新消息） |
| 短期记忆 | 近期几轮完整对话 | 每次请求模型 | system 消息之后、本轮消息之前 |
| 压缩记忆 | 早期对话摘要 | 每次请求模型 | 第二条 system 消息（`【早期对话摘要】`） |
| 状态记忆 | 当前窗口的待办 | 模型需要时调用 `todo list` 按需召回 | 以 tool 结果的形式出现在 Context 中 |

待办不直接塞进 Context，而是让模型通过工具按需读取。原因：待办是有权威数据源的状态，按需读取能保证模型看到的永远是最新值，避免 Context 里的旧快照和真实状态不一致，也节省 token。

### 异常处理与 Trace

- 模型调用：openai SDK 自带重试（连接错误、429、5xx），仍然失败时抛 `LLMError`，Agent 捕获后走兜底回复。
- 工具调用：所有错误都回填给模型（见工具系统一节）。
- Trace：每一步的模型耗时、说明文字、工具名、参数、结果、耗时、是否成功都记录在 `TurnTrace` 中，由 CLI 逐步展示。同时写入 `data/agent.log`。

## 已知限制

- 工具串行同步执行，没有超时控制和并行。
- 校验钩子是基于关键词的示例实现，只覆盖待办操作，且要求"待办"二字与动作词在同一句中，"已帮你记下带伞"这类说法会漏判。
- 摘要由模型生成，可能丢失细节；没有跨 Session 的长期记忆。
- 默认模型是 `deepseek-chat`。使用推理模型时，`reasoning_content` 只用于展示，不会回传给模型。
- "提醒我带伞"这类说法本身有歧义：模型偶尔会选择在回答里直接提醒，而不是新建待办。

## 其他文档

- [DECISIONS.md](DECISIONS.md)：关键技术决策
- [AI_USAGE.md](AI_USAGE.md)：AI Prompt 与使用记录
- [ISSUES.md](ISSUES.md)：问题解决记录
