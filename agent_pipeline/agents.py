"""The contract between the graph and whatever powers the agents.

The graph only knows these three callables. `offline_agents()` and `claude_agents()`
are two interchangeable implementations; `with_faults()` wraps either one.
All three callables signal failure by raising an `AgentError` subclass.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from agent_pipeline.models import JudgeOpinion, Subtask, SubtaskDraft, WorkerResult

# The three roles. The names double as graph node names, as keys for fault injection
# and as labels in the timeline.
PLANNER = "planner"
WORKER = "worker"
JUDGE = "judge"

PlanFn = Callable[[str, int], Sequence[SubtaskDraft]]
"""(task, max_subtasks) -> subtasks that can be worked on independently."""

WorkFn = Callable[[str, Subtask], str]
"""(task, subtask) -> the worker's findings, as text."""

JudgeFn = Callable[[str, Sequence[WorkerResult]], JudgeOpinion]
"""(task, every worker result, failed ones included) -> an assessment."""


@dataclass(frozen=True, slots=True)
class Agents:
    """One planner, one worker role (run once per subtask, in parallel), one judge."""

    plan: PlanFn
    work: WorkFn
    judge: JudgeFn
