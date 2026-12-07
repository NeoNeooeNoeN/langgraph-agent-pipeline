"""LangGraph's default (no error handler): the run fails, and its checkpoint lets it resume."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import replace

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import RetryPolicy

from agent_pipeline.agents import JUDGE, PLANNER, Agents
from agent_pipeline.errors import PermanentAgentError, TransientAgentError
from agent_pipeline.faults import permanent, transient, with_faults
from agent_pipeline.graph import build_pipeline
from agent_pipeline.models import Subtask
from support import FAILING, SUBTASK_IDS, TASK, CallLog, recording

CONFIG = {"configurable": {"thread_id": "run-1"}}
SIBLING_WORK_SECONDS = 0.2
WAIT_SECONDS = 5  # upper bound for a cross-thread hand-over that normally takes no time
POLL_SECONDS = 0.005


def _crash_once(
    agents: Agents, fast_retry: RetryPolicy, saver: InMemorySaver
) -> CompiledStateGraph:
    """Run the pipeline with one worker down and no isolation; return the crashed graph.

    The broken worker is held back until the checkpointer holds its siblings' results.
    Without that ordering the outcome is a race: LangGraph may shut a failed run down
    before a sibling that is still finishing has been saved.
    """
    broken_agents = with_faults(agents, {FAILING: transient()})
    siblings = len(SUBTASK_IDS) - 1

    def work(task: str, subtask: Subtask) -> str:
        if subtask["id"] == FAILING:
            _wait_until(lambda: _saved_results(saver) >= siblings)
        return broken_agents.work(task, subtask)

    broken = build_pipeline(
        replace(broken_agents, work=work),
        isolate_worker_failures=False,
        retry_policy=fast_retry,
        checkpointer=saver,
    )
    with pytest.raises(TransientAgentError, match="simulated HTTP 529"):
        broken.invoke({"task": TASK}, CONFIG)
    return broken


def _saved_results(saver: InMemorySaver) -> int:
    """How many worker results the checkpointer holds for the step in progress."""
    try:
        saved = saver.get_tuple(CONFIG)
    except RuntimeError:
        return 0  # the saver was being written to at that instant; the caller asks again
    if saved is None:
        return 0
    return sum(1 for _, channel, _ in saved.pending_writes or () if channel == "results")


def _wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + WAIT_SECONDS
    while not condition():
        assert time.monotonic() < deadline, "the siblings' results were never saved"
        time.sleep(POLL_SECONDS)


def test_without_isolation_one_failed_worker_fails_the_whole_run(
    agents: Agents, fast_retry: RetryPolicy
) -> None:
    log = CallLog()
    broken = recording(with_faults(agents, {FAILING: permanent()}), log)
    graph = build_pipeline(broken, isolate_worker_failures=False, retry_policy=fast_retry)

    with pytest.raises(PermanentAgentError, match="simulated HTTP 400"):
        graph.invoke({"task": TASK})

    assert log.count("judge") == 0


def test_running_siblings_of_a_failed_worker_are_not_interrupted(
    agents: Agents, fast_retry: RetryPolicy
) -> None:
    siblings = [subtask_id for subtask_id in SUBTASK_IDS if subtask_id != FAILING]
    running = {subtask_id: threading.Event() for subtask_id in siblings}
    finished: list[str] = []

    def work(task: str, subtask: Subtask) -> str:
        if subtask["id"] == FAILING:
            # Fail only once both siblings are inside their call. From then on LangGraph
            # cannot cancel them any more; it has to wait for them.
            assert all(event.wait(timeout=WAIT_SECONDS) for event in running.values())
            raise PermanentAgentError("request rejected")
        running[subtask["id"]].set()
        time.sleep(SIBLING_WORK_SECONDS)
        finished.append(subtask["id"])
        return "done"

    graph = build_pipeline(
        replace(agents, work=work), isolate_worker_failures=False, retry_policy=fast_retry
    )

    with pytest.raises(PermanentAgentError):
        graph.invoke({"task": TASK})

    # Had LangGraph abandoned them, this list would still be empty here.
    assert sorted(finished) == siblings


def test_crash_leaves_the_finished_siblings_in_the_checkpoint(
    agents: Agents, fast_retry: RetryPolicy
) -> None:
    crashed = _crash_once(agents, fast_retry, InMemorySaver())

    snapshot = crashed.get_state(CONFIG)

    assert snapshot.next == ("worker",)
    assert [r["subtask_id"] for r in snapshot.values["results"]] == ["subtask-1", "subtask-3"]
    assert snapshot.values.get("verdict") is None
    assert [task.error for task in snapshot.tasks if task.error] == [
        "TransientAgentError('upstream overloaded (simulated HTTP 529)')"
    ]


def test_resume_reruns_only_the_failed_worker(agents: Agents, fast_retry: RetryPolicy) -> None:
    saver = InMemorySaver()
    _crash_once(agents, fast_retry, saver)
    log = CallLog()
    healthy = build_pipeline(
        recording(agents, log),
        isolate_worker_failures=False,
        retry_policy=fast_retry,
        checkpointer=saver,
    )

    state = healthy.invoke(None, CONFIG)  # None = "continue the run saved under this thread"

    assert log.counts() == {FAILING: 1, "judge": 1}
    assert [result["subtask_id"] for result in state["results"]] == SUBTASK_IDS
    assert state["verdict"]["decision"] == "approved"


def test_checkpoint_holds_only_plain_data_and_survives_strict_loading(
    agents: Agents, fast_retry: RetryPolicy, caplog: pytest.LogCaptureFixture
) -> None:
    # Strict mode refuses to load any custom class from a checkpoint.
    saver = InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=None))
    healthy = build_pipeline(
        agents, isolate_worker_failures=False, retry_policy=fast_retry, checkpointer=saver
    )

    with caplog.at_level(logging.WARNING):
        _crash_once(agents, fast_retry, saver)
        state = healthy.invoke(None, CONFIG)

    assert [result["subtask_id"] for result in state["results"]] == SUBTASK_IDS
    assert state["verdict"]["decision"] == "approved"
    assert [record.getMessage() for record in caplog.records] == []


def test_new_run_on_a_used_thread_does_not_inherit_old_results(agents: Agents) -> None:
    graph = build_pipeline(agents, checkpointer=InMemorySaver())
    graph.invoke({"task": TASK}, CONFIG)

    state = graph.invoke({"task": "A different question entirely"}, CONFIG)

    assert [result["subtask_id"] for result in state["results"]] == SUBTASK_IDS


def test_failed_run_on_a_used_thread_does_not_report_the_previous_verdict(
    agents: Agents, fast_retry: RetryPolicy
) -> None:
    saver = InMemorySaver()
    build_pipeline(agents, checkpointer=saver).invoke({"task": TASK}, CONFIG)  # approved
    broken = build_pipeline(
        with_faults(agents, {FAILING: permanent()}),
        isolate_worker_failures=False,
        retry_policy=fast_retry,
        checkpointer=saver,
    )

    with pytest.raises(PermanentAgentError):
        broken.invoke({"task": "A different question entirely"}, CONFIG)

    values = broken.get_state(CONFIG).values
    assert values["task"] == "A different question entirely"
    assert values.get("verdict") is None  # not the first run's "approved"


# --- the planner and the judge: where a failure happens decides what a resume repeats ---


def test_resume_after_a_planner_failure_runs_the_whole_pipeline(
    agents: Agents, fast_retry: RetryPolicy
) -> None:
    saver = InMemorySaver()
    broken = build_pipeline(
        with_faults(agents, {PLANNER: permanent()}), retry_policy=fast_retry, checkpointer=saver
    )
    with pytest.raises(PermanentAgentError, match="simulated HTTP 400"):
        broken.invoke({"task": TASK}, CONFIG)
    snapshot = broken.get_state(CONFIG)
    log = CallLog()
    healthy = build_pipeline(recording(agents, log), retry_policy=fast_retry, checkpointer=saver)

    state = healthy.invoke(None, CONFIG)

    assert snapshot.next == ("planner",)
    assert snapshot.values["task"] == TASK  # the input survived, so no one has to resend it
    assert log.counts() == {
        "planner": 1,
        "subtask-1": 1,
        "subtask-2": 1,
        "subtask-3": 1,
        "judge": 1,
    }
    assert state["verdict"]["decision"] == "approved"


def test_resume_after_a_judge_failure_reruns_only_the_judge(
    agents: Agents, fast_retry: RetryPolicy
) -> None:
    saver = InMemorySaver()
    broken = build_pipeline(
        with_faults(agents, {JUDGE: permanent()}), retry_policy=fast_retry, checkpointer=saver
    )
    with pytest.raises(PermanentAgentError, match="simulated HTTP 400"):
        broken.invoke({"task": TASK}, CONFIG)
    snapshot = broken.get_state(CONFIG)
    log = CallLog()
    healthy = build_pipeline(recording(agents, log), retry_policy=fast_retry, checkpointer=saver)

    state = healthy.invoke(None, CONFIG)

    assert snapshot.next == ("judge",)
    assert [result["subtask_id"] for result in snapshot.values["results"]] == SUBTASK_IDS
    assert log.counts() == {"judge": 1}  # no planning and no worker is repeated
    assert state["verdict"]["decision"] == "approved"
