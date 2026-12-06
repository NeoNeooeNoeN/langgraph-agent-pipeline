"""Test helpers shared across test modules."""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Sequence

from agent_pipeline.agents import Agents
from agent_pipeline.models import JudgeOpinion, Subtask, SubtaskDraft, WorkerResult

TASK = "Should we move the nightly billing job to event streaming?"
SUBTASK_IDS = ["subtask-1", "subtask-2", "subtask-3"]
FAILING = "subtask-2"


class CallLog:
    """Thread-safe count of how often each agent ran (workers are keyed by subtask id)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._calls: Counter[str] = Counter()

    def record(self, name: str) -> None:
        with self._lock:
            self._calls[name] += 1

    def count(self, name: str) -> int:
        with self._lock:
            return self._calls[name]

    def counts(self) -> dict[str, int]:
        with self._lock:
            return dict(self._calls)


def recording(agents: Agents, log: CallLog) -> Agents:
    """Wrap `agents` so every call (including calls that then fail) lands in `log`."""

    def plan(task: str, max_subtasks: int) -> Sequence[SubtaskDraft]:
        log.record("planner")
        return agents.plan(task, max_subtasks)

    def work(task: str, subtask: Subtask) -> str:
        log.record(subtask["id"])
        return agents.work(task, subtask)

    def judge(task: str, results: Sequence[WorkerResult]) -> JudgeOpinion:
        log.record("judge")
        return agents.judge(task, results)

    return Agents(plan=plan, work=work, judge=judge)
