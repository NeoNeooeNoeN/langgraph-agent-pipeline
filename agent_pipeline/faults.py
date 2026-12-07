"""Fault injection: make chosen agents fail on purpose.

This is how the demo and the tests produce "one agent fails" deterministically, with
either backend. Nothing in here is needed to run the pipeline for real.
"""

from __future__ import annotations

import itertools
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from agent_pipeline.agents import JUDGE, PLANNER, Agents
from agent_pipeline.errors import AgentError, PermanentAgentError, TransientAgentError
from agent_pipeline.models import JudgeOpinion, Subtask, SubtaskDraft, WorkerResult

OVERLOADED = "upstream overloaded (simulated HTTP 529)"
REJECTED = "request rejected (simulated HTTP 400)"
# How long a held-back fault gives the other workers to return. Generous on purpose:
# with a real model behind them, one worker call can take minutes.
SIBLING_WAIT_SECONDS = 600.0


@dataclass(frozen=True, slots=True)
class Fault:
    """How one agent should misbehave."""

    error: type[AgentError]
    message: str
    # Calls that fail before the agent recovers. None: it never recovers.
    failures: int | None = None
    # Workers only: hold each failure back until every other worker has returned.
    after_siblings: bool = False

    def __post_init__(self) -> None:
        if self.failures is not None and self.failures < 1:
            raise ValueError(
                f"failures must be at least 1, or None for 'every call'; got {self.failures}"
            )


def transient(failures: int | None = None, *, after_siblings: bool = False) -> Fault:
    """An outage that retrying can outlast: the first `failures` calls fail (None: all).

    With `after_siblings=True` a worker's failures are held back until every other worker
    has returned. `with_faults` explains why that matters.
    """
    return Fault(TransientAgentError, OVERLOADED, failures, after_siblings)


def permanent() -> Fault:
    """A rejection that no retry can fix."""
    return Fault(PermanentAgentError, REJECTED)


def with_faults(agents: Agents, faults: Mapping[str, Fault]) -> Agents:
    """Return a copy of `agents` in which the named agents fail.

    The keys of `faults` say who fails: `PLANNER`, `JUDGE`, or the id of a subtask for
    the worker handling it (`"subtask-2"`).

    Three things to keep in mind when writing a test or a demo with it:

    - A failure budget (`transient(failures=2)`) is counted per returned wrapper, across
      every run that uses it. Build a fresh wrapper for each run that should fail.
    - Subtask ids are assigned by the planner node (`subtask-1`, `subtask-2`, ...). An id
      that the plan never produces injects nothing, so assert that the fault happened.
    - If a run fails while another worker is still finishing, LangGraph may shut the run
      down before that worker's result is saved, so what the checkpoint holds is a race.
      `transient(after_siblings=True)` keeps clear of it in practice: that worker only
      fails once all the others have returned.
    """
    # The mapping is copied so that later changes to the caller's dict do not leak in.
    injector = _FaultInjector(agents, dict(faults))
    return Agents(plan=injector.plan, work=injector.work, judge=injector.judge)


class _FaultInjector:
    """Stands in for the three agents and raises a planned fault instead of answering."""

    def __init__(self, agents: Agents, faults: dict[str, Fault]) -> None:
        self._agents = agents
        self._faults = faults
        # One call counter per faulty agent. Each of them is only ever run by one thread
        # at a time (LangGraph retries a node sequentially), so the counters need no lock.
        self._calls = {name: itertools.count(1) for name in faults}
        self._progress = _WorkerProgress()

    def plan(self, task: str, max_subtasks: int) -> Sequence[SubtaskDraft]:
        if (fault := self._due(PLANNER)) is not None:
            raise fault.error(fault.message)
        drafts = self._agents.plan(task, max_subtasks)
        self._progress.planned(len(drafts))
        return drafts

    def work(self, task: str, subtask: Subtask) -> str:
        subtask_id = subtask["id"]
        fault = self._due(subtask_id)
        try:
            if fault is None:
                return self._agents.work(task, subtask)
            if fault.after_siblings:
                self._progress.wait_for_others(subtask_id)
            raise fault.error(fault.message)
        finally:
            # However the call ends, it has ended. A held-back worker must not go on
            # waiting for a sibling that failed.
            self._progress.returned(subtask_id)

    def judge(self, task: str, results: Sequence[WorkerResult]) -> JudgeOpinion:
        if (fault := self._due(JUDGE)) is not None:
            raise fault.error(fault.message)
        return self._agents.judge(task, results)

    def _due(self, name: str) -> Fault | None:
        """The fault planned for `name`, if this call is one that should fail."""
        fault = self._faults.get(name)
        if fault is None:
            return None
        call_number = next(self._calls[name])
        still_failing = fault.failures is None or call_number <= fault.failures
        return fault if still_failing else None


class _WorkerProgress:
    """Which workers have returned, so that a held-back fault can wait for the others."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._workers: int | None = None  # unknown until the planner has run
        self._returned: frozenset[str] = frozenset()
        self._held_back: frozenset[str] = frozenset()

    def planned(self, workers: int) -> None:
        with self._changed:
            self._workers = workers
            self._returned = frozenset()
            self._held_back = frozenset()
            self._changed.notify_all()

    def returned(self, subtask_id: str) -> None:
        with self._changed:
            self._returned = self._returned | {subtask_id}
            self._changed.notify_all()

    def wait_for_others(self, subtask_id: str) -> None:
        """Block until every other worker has returned or is being held back itself.

        Two held-back workers therefore do not wait for each other. Raises RuntimeError
        if the others take longer than SIBLING_WAIT_SECONDS.
        """

        def others_are_out_of_the_way() -> bool:
            if self._workers is None:
                # No plan was seen, as on a resumed run. There is nothing to count, and
                # waiting would never end.
                return True
            others = (self._returned | self._held_back) - {subtask_id}
            return len(others) >= self._workers - 1

        with self._changed:
            self._held_back = self._held_back | {subtask_id}
            self._changed.notify_all()
            if not self._changed.wait_for(others_are_out_of_the_way, timeout=SIBLING_WAIT_SECONDS):
                raise RuntimeError(
                    f"The other workers did not return within {SIBLING_WAIT_SECONDS:.0f} seconds."
                )
