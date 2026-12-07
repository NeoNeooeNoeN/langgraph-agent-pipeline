"""What happens when one agent fails: retry, isolate, or stop the run."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import replace

import pytest
from langgraph.types import RetryPolicy

from agent_pipeline.agents import JUDGE, PLANNER, Agents
from agent_pipeline.errors import PermanentAgentError, TransientAgentError
from agent_pipeline.faults import permanent, transient, with_faults
from agent_pipeline.graph import build_pipeline
from agent_pipeline.models import JudgeOpinion, Subtask, WorkerResult
from support import FAILING, SUBTASK_IDS, TASK, CallLog, recording

# --- layer 1: transient failures are retried -------------------------------------------


def test_transient_failure_is_retried_until_the_worker_recovers(
    agents: Agents, fast_retry: RetryPolicy
) -> None:
    log = CallLog()
    flaky = recording(with_faults(agents, {FAILING: transient(failures=2)}), log)

    state = build_pipeline(flaky, retry_policy=fast_retry).invoke({"task": TASK})

    assert log.count(FAILING) == 3  # two failures, then the attempt that worked
    assert log.count("subtask-1") == 1  # siblings are not dragged into the retry
    assert log.count("subtask-3") == 1
    assert [result["status"] for result in state["results"]] == ["ok", "ok", "ok"]
    assert state["verdict"]["decision"] == "approved"


def test_each_retry_is_visible_on_the_custom_stream(
    agents: Agents, fast_retry: RetryPolicy
) -> None:
    graph = build_pipeline(
        with_faults(agents, {FAILING: transient(failures=1)}), retry_policy=fast_retry
    )

    events = [
        event
        for event in graph.stream({"task": TASK}, stream_mode="custom")
        if event["actor"] == FAILING
    ]

    assert [(event["kind"], event["attempt"]) for event in events] == [
        ("attempt_started", 1),
        ("attempt_failed", 1),
        ("attempt_started", 2),
    ]
    assert events[1]["error"].startswith("TransientAgentError:")


def test_transient_judge_failure_is_retried_without_redoing_the_work(
    agents: Agents, fast_retry: RetryPolicy
) -> None:
    log = CallLog()
    judge_calls = itertools.count(1)

    def judge_with_one_hiccup(task: str, results: Sequence[WorkerResult]) -> JudgeOpinion:
        if next(judge_calls) == 1:
            raise TransientAgentError("judge model overloaded")
        return agents.judge(task, results)

    graph = build_pipeline(
        recording(replace(agents, judge=judge_with_one_hiccup), log), retry_policy=fast_retry
    )

    state = graph.invoke({"task": TASK})

    assert state["verdict"]["decision"] == "approved"
    assert log.count("judge") == 2
    assert [log.count(subtask_id) for subtask_id in SUBTASK_IDS] == [1, 1, 1]


# --- layer 2: a worker that is out of options becomes a recorded failure ---------------


def test_permanent_failure_is_not_retried_and_becomes_a_failed_result(
    agents: Agents, fast_retry: RetryPolicy
) -> None:
    log = CallLog()
    broken = recording(with_faults(agents, {FAILING: permanent()}), log)

    state = build_pipeline(broken, retry_policy=fast_retry).invoke({"task": TASK})

    assert log.count(FAILING) == 1  # retrying a rejected request cannot help
    assert [result["status"] for result in state["results"]] == ["ok", "failed", "ok"]
    failed = state["results"][1]
    assert failed["subtask_id"] == FAILING
    assert failed["output"] == ""
    assert failed["error"].startswith("PermanentAgentError:")


def test_exhausted_retries_end_in_a_failed_result_not_a_crash(
    agents: Agents, fast_retry: RetryPolicy
) -> None:
    log = CallLog()
    down = recording(with_faults(agents, {FAILING: transient()}), log)

    state = build_pipeline(down, retry_policy=fast_retry).invoke({"task": TASK})

    assert log.count(FAILING) == 3  # every allowed attempt was used
    assert state["results"][1]["status"] == "failed"
    assert state["results"][1]["error"].startswith("TransientAgentError:")
    assert log.count("judge") == 1


def test_judge_reports_the_gap_instead_of_approving(
    agents: Agents, fast_retry: RetryPolicy
) -> None:
    broken = with_faults(agents, {FAILING: permanent()})

    verdict = build_pipeline(broken, retry_policy=fast_retry).invoke({"task": TASK})["verdict"]

    assert verdict["decision"] == "partial"
    assert verdict["failed_subtasks"] == [FAILING]


def test_generous_judge_cannot_approve_a_run_with_missing_work(
    agents: Agents, fast_retry: RetryPolicy
) -> None:
    def generous_judge(task: str, results: Sequence[WorkerResult]) -> JudgeOpinion:
        return JudgeOpinion(decision="approved", summary="Looks great.", issues=())

    broken = with_faults(replace(agents, judge=generous_judge), {FAILING: permanent()})

    verdict = build_pipeline(broken, retry_policy=fast_retry).invoke({"task": TASK})["verdict"]

    assert verdict["decision"] == "partial"
    assert verdict["summary"] == "Looks great."
    assert any("capped" in issue for issue in verdict["issues"])


def test_judge_rejection_stands_when_no_worker_failed(agents: Agents) -> None:
    def strict_judge(task: str, results: Sequence[WorkerResult]) -> JudgeOpinion:
        return JudgeOpinion(decision="rejected", summary="Too shallow.", issues=("No numbers.",))

    verdict = build_pipeline(replace(agents, judge=strict_judge)).invoke({"task": TASK})["verdict"]

    assert verdict["decision"] == "rejected"
    assert verdict["issues"] == ["No numbers."]
    assert verdict["failed_subtasks"] == []


def test_run_still_ends_with_a_verdict_when_every_worker_fails(
    agents: Agents, fast_retry: RetryPolicy
) -> None:
    log = CallLog()
    all_broken = recording(
        with_faults(agents, {subtask_id: permanent() for subtask_id in SUBTASK_IDS}), log
    )

    state = build_pipeline(all_broken, retry_policy=fast_retry).invoke({"task": TASK})

    assert state["verdict"]["decision"] == "rejected"
    assert state["verdict"]["failed_subtasks"] == SUBTASK_IDS
    assert log.count("judge") == 0  # nothing to assess, so the judge model is not called


def test_empty_worker_answer_counts_as_a_failure(agents: Agents, fast_retry: RetryPolicy) -> None:
    def sometimes_silent(task: str, subtask: Subtask) -> str:
        return "   " if subtask["id"] == FAILING else agents.work(task, subtask)

    state = build_pipeline(replace(agents, work=sometimes_silent), retry_policy=fast_retry).invoke(
        {"task": TASK}
    )

    assert state["results"][1]["status"] == "failed"
    assert "empty answer" in state["results"][1]["error"]


def test_bug_in_a_worker_is_never_disguised_as_a_failed_result(
    agents: Agents, fast_retry: RetryPolicy
) -> None:
    def buggy_work(task: str, subtask: Subtask) -> str:
        raise KeyError("typo in the worker code")

    graph = build_pipeline(replace(agents, work=buggy_work), retry_policy=fast_retry)

    with pytest.raises(KeyError, match="typo in the worker code"):
        graph.invoke({"task": TASK})


# --- no safety net for the planner or the judge: each is a single point of failure -----


def test_planner_failure_stops_the_run(agents: Agents, fast_retry: RetryPolicy) -> None:
    log = CallLog()

    def planner_down(task: str, max_subtasks: int):
        raise PermanentAgentError("planner model unavailable")

    graph = build_pipeline(
        recording(replace(agents, plan=planner_down), log), retry_policy=fast_retry
    )

    with pytest.raises(PermanentAgentError, match="planner model unavailable"):
        graph.invoke({"task": TASK})

    assert log.counts() == {"planner": 1}


def test_judge_failure_stops_the_run_after_the_work_is_done(
    agents: Agents, fast_retry: RetryPolicy
) -> None:
    log = CallLog()
    graph = build_pipeline(
        recording(with_faults(agents, {JUDGE: permanent()}), log), retry_policy=fast_retry
    )

    with pytest.raises(PermanentAgentError, match="simulated HTTP 400"):
        graph.invoke({"task": TASK})

    assert log.counts() == {
        "planner": 1,
        "subtask-1": 1,
        "subtask-2": 1,
        "subtask-3": 1,
        "judge": 1,  # a permanent error is not retried
    }


def test_planner_and_judge_report_their_attempts_like_workers_do(
    agents: Agents, fast_retry: RetryPolicy
) -> None:
    flaky = with_faults(agents, {PLANNER: transient(failures=1), JUDGE: transient(failures=1)})
    graph = build_pipeline(flaky, retry_policy=fast_retry)

    events = [
        (event["actor"], event["kind"], event["attempt"])
        for event in graph.stream({"task": TASK}, stream_mode="custom")
        if event["actor"] in (PLANNER, JUDGE)
    ]

    assert events == [
        ("planner", "attempt_started", 1),
        ("planner", "attempt_failed", 1),
        ("planner", "attempt_started", 2),
        ("judge", "attempt_started", 1),
        ("judge", "attempt_failed", 1),
        ("judge", "attempt_started", 2),
    ]
