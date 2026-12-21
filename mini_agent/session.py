"""Session：一个对话窗口的全部状态。

一个 Session 包含：对话历史 messages、压缩摘要 summary、待办 todos。
不同 Session 之间不共享任何可变对象，所以窗口之间互不影响。
SessionStore 负责创建、查找和 JSON 落盘（每轮结束保存一次），程序重启后可以接着任意窗口继续聊。
"""

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path


@dataclass
class Session:
    id: str
    title: str
    created_at: str
    messages: list[dict] = field(default_factory=list)  # 不含 system prompt 的对话历史
    summary: str = ""  # 被压缩掉的早期对话的摘要
    todos: list[dict] = field(default_factory=list)
    next_todo_id: int = 1

    def add_todo(self, content: str) -> dict:
        item = {"id": self.next_todo_id, "content": content, "done": False}
        self.todos.append(item)
        self.next_todo_id += 1  # 用单独的自增计数器，而不是 len(todos)+1
        return item

    def find_todo(self, todo_id: int) -> dict | None:
        return next((t for t in self.todos if t["id"] == todo_id), None)


class SessionStore:
    """root=None 时只存内存（测试用）；否则每个 Session 存成 <root>/<id>.json。"""

    def __init__(self, root: Path | None = None):
        self.root = root
        self._sessions: dict[str, Session] = {}
        if root is not None:
            root.mkdir(parents=True, exist_ok=True)
            for path in sorted(root.glob("*.json")):
                session = Session(**json.loads(path.read_text(encoding="utf-8")))
                self._sessions[session.id] = session

    def create(self, title: str | None = None) -> Session:
        session = Session(
            id=uuid.uuid4().hex[:8],
            title=title or f"窗口{len(self._sessions) + 1}",
            created_at=datetime.now().isoformat(timespec="seconds"),
        )
        self._sessions[session.id] = session
        self.save(session)
        return session

    def get(self, session_id: str) -> Session | None:
        return self._sessions.get(session_id)

    def list(self) -> list[Session]:
        return sorted(self._sessions.values(), key=lambda s: s.created_at)

    def save(self, session: Session) -> None:
        if self.root is None:
            return
        path = self.root / f"{session.id}.json"
        path.write_text(json.dumps(asdict(session), ensure_ascii=False, indent=2), encoding="utf-8")
