# src/tms/memory/outcomes.py
"""
TMS Task Outcome Tracker
Maintains execution lifecycle records across context resolution, edits,
validations, and task completion metrics.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import time


@dataclass
class TaskSession:
    task_id: str
    task_query: str
    start_time: float = field(default_factory=time.time)
    intent: Optional[str] = None
    files_inspected: List[str] = field(default_factory=list)
    edits_applied: List[Dict[str, Any]] = field(default_factory=list)
    validation_status: Optional[str] = None
    tokens_consumed: int = 0
    completed: bool = False


class TaskOutcomeTracker:
    """Manages active task sessions and tracks development outcomes."""

    def __init__(self):
        self._active_sessions: Dict[str, TaskSession] = {}

    def start_session(self, task_id: str, task_query: str) -> TaskSession:
        session = TaskSession(task_id=task_id, task_query=task_query)
        self._active_sessions[task_id] = session
        return session

    def get_session(self, task_id: str) -> Optional[TaskSession]:
        return self._active_sessions.get(task_id)

    def record_edit(self, task_id: str, edit_details: Dict[str, Any]) -> None:
        session = self.get_session(task_id)
        if session:
            session.edits_applied.append(edit_details)

    def complete_session(
        self, task_id: str, validation_status: str, tokens: int = 0
    ) -> Optional[Dict[str, Any]]:
        session = self.get_session(task_id)
        if not session:
            return None

        session.validation_status = validation_status
        session.tokens_consumed += tokens
        session.completed = True
        duration = time.time() - session.start_time

        return {
            "task_id": session.task_id,
            "task_query": session.task_query,
            "duration_seconds": round(duration, 2),
            "edits_count": len(session.edits_applied),
            "validation_status": session.validation_status,
            "tokens_consumed": session.tokens_consumed,
        }
