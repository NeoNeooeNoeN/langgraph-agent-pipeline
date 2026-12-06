"""The pipeline when nothing goes wrong: plan, fan out, fan in, judge."""

from __future__ import annotations

import threading
from dataclasses import replace

import pytest
from langgraph.runtime import Runtime
from langgraph.types import RetryPolicy

from agent_pipeline.agents import Agents
from agent_pipeline.errors import TransientAgentError
from agent_pipeline.graph import MAX_TASK_CHARS, _judge, build_pipeline
from agent_pipeline.models import Subtask
from support import SUBTASK_IDS, TASK, CallLog, recording


def test_healthy_run_plans_fans_out_and_gets_approved(agents: Agents) -> None:
    state = build_pipeline(agents).invoke({"task": TASK})

    assert [subtask["id"] for subtask in state["plan"]] == SUBTASK_IDS
    assert [result["subtask_id"] for result in state["results"]] == SUBTASK_IDS
    assert all(result["status"] == "ok" and result["output"] for result in state["results"])
    assert all(result["error"] is None for result in state["results"])
    assert state["verdict"]["decision"] == "approved"
    assert state["verdict"]["failed_subtasks"] == []


def test_every_agent_runs_exactly_once_in_a_healthy_run(agents: Agents) -> None:
    log = CallLog()

    build_pipeline(recording(agents, log)).invoke({"task": TASK})

    assert log.counts() == {
        "planner": 1,
        "subtask-1": 1,
        "subtask-2": 1,
        "subtask-3": 1,
        "judge": 1,
    }


def test_workers_run_concurrently(agents: Agents) -> None:
    all_workers_inside = threading.Barrier(len(SUBTASK_IDS), timeout=5)

    def work(task: str, subtask: Subtask) -> str:
        # Returns only once every worker is in here at the same time. A sequential
        # runner would break the barrier (BrokenBarrierError) and fail the run.
        all_workers_inside.wait()
        return f"done {subtask['id']}"

    state = build_pipeline(replace(agents, work=work)).invoke({"task": TASK})

    assert [result["status"] for result in state["results"]] == ["ok", "ok", "ok"]


def test_max_subtasks_caps_the_fan_out(agents: Agents) -> None:
    state = build_pipeline(agents, max_subtasks=2).invoke({"task": TASK})

    assert len(state["plan"]) == 2
    assert len(state["results"]) == 2


def test_max_subtasks_must_be_at_least_one(agents: Agents) -> None:
    with pytest.raises(ValueError, match="max_subtasks"):
        build_pipeline(agents, max_subtasks=0)


@pytest.mark.parametrize("blank", ["", "   \n"])
def test_blank_task_is_rejected_before_any_agent_runs(agents: Agents, blank: str) -> None:
    log = CallLog()
    graph = build_pipeline(recording(agents, log))

    with pytest.raises(ValueError, match="non-empty"):
        graph.invoke({"task": blank})

    assert log.counts() == {}


def test_overlong_task_is_rejected_before_any_agent_runs(agents: Agents) -> None:
    log = CallLog()
    graph = build_pipeline(recording(agents, log))

    with pytest.raises(ValueError, match="too long"):
        graph.invoke({"task": "x" * (MAX_TASK_CHARS + 1)})

    assert log.counts() == {}


def test_task_at_the_length_limit_is_accepted(agents: Agents) -> None:
    state = build_pipeline(agents).invoke({"task": "x" * MAX_TASK_CHARS})

    assert state["verdict"]["decision"] == "approved"


def test_judge_refuses_to_rule_when_no_worker_reported_anything(agents: Agents) -> None:
    # Unreachable through the graph itself (every worker reports a result or a failure),
    # but state can be edited from outside; an invented verdict would hide that.
    judge = _judge(agents)

    with pytest.raises(RuntimeError, match="without any worker results"):
        judge({"task": TASK, "results": []}, Runtime())


def test_oversized_plan_is_retried_then_fails_loudly(
    agents: Agents, fast_retry: RetryPolicy
) -> None:
    log = CallLog()

    def oversized_plan(task: str, max_subtasks: int):
        return agents.plan(task, max_subtasks + 1)

    graph = build_pipeline(
        recording(replace(agents, plan=oversized_plan), log), retry_policy=fast_retry
    )

    with pytest.raises(TransientAgentError, match="expected 1 to 3"):
        graph.invoke({"task": TASK})

    assert log.counts() == {"planner": 3}


def test_empty_plan_fails_loudly(agents: Agents, fast_retry: RetryPolicy) -> None:
    graph = build_pipeline(
        replace(agents, plan=lambda task, max_subtasks: ()), retry_policy=fast_retry
    )

    with pytest.raises(TransientAgentError, match="returned 0 subtasks"):
        graph.invoke({"task": TASK})


def test_every_agent_reports_its_attempts_on_the_custom_stream(agents: Agents) -> None:
    events = list(build_pipeline(agents).stream({"task": TASK}, stream_mode="custom"))

    assert sorted((event["actor"], event["kind"], event["attempt"]) for event in events) == [
        ("judge", "attempt_started", 1),
        ("planner", "attempt_started", 1),
        ("subtask-1", "attempt_started", 1),
        ("subtask-2", "attempt_started", 1),
        ("subtask-3", "attempt_started", 1),
    ]
