"""Fault injection: the tool the demo and the tests use to make a worker fail on purpose."""

from __future__ import annotations

import threading

import pytest

from agent_pipeline.agents import JUDGE, PLANNER, Agents
from agent_pipeline.errors import AgentError, PermanentAgentError, TransientAgentError
from agent_pipeline.faults import permanent, transient, with_faults
from agent_pipeline.models import Subtask, WorkerResult
from support import TASK


STILL_WAITING_SECONDS = 0.2  # long enough to tell "is waiting" from "has returned"
JOIN_SECONDS = 5  # upper bound for a hand-over between threads that normally takes no time
RESULTS = [
    WorkerResult(
        subtask_id="subtask-1",
        title="Gather the facts",
        status="ok",
        output="Some findings.",
        error=None,
    )
]


def _subtask(subtask_id: str) -> Subtask:
    return Subtask(id=subtask_id, title="Assess the risks", instructions="List the risks.")


def _start_worker(faulty: Agents, subtask_id: str) -> tuple[threading.Thread, list[str]]:
    """Run one worker call in the background; the list records the error it ended with."""
    outcome: list[str] = []

    def run() -> None:
        try:
            faulty.work(TASK, _subtask(subtask_id))
        except AgentError as error:
            outcome.append(type(error).__name__)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, outcome


def test_only_the_targeted_subtask_is_affected(agents: Agents) -> None:
    faulty = with_faults(agents, {"subtask-2": permanent()})

    assert faulty.work(TASK, _subtask("subtask-1")) == agents.work(TASK, _subtask("subtask-1"))
    with pytest.raises(PermanentAgentError, match="simulated HTTP 400"):
        faulty.work(TASK, _subtask("subtask-2"))


def test_fault_with_a_budget_recovers_after_that_many_failures(agents: Agents) -> None:
    faulty = with_faults(agents, {"subtask-2": transient(failures=2)})

    for _ in range(2):
        with pytest.raises(TransientAgentError, match="simulated HTTP 529"):
            faulty.work(TASK, _subtask("subtask-2"))

    assert faulty.work(TASK, _subtask("subtask-2")) == agents.work(TASK, _subtask("subtask-2"))


def test_fault_without_a_budget_never_recovers(agents: Agents) -> None:
    faulty = with_faults(agents, {"subtask-2": transient()})

    for _ in range(5):
        with pytest.raises(TransientAgentError):
            faulty.work(TASK, _subtask("subtask-2"))


def test_planner_can_be_made_to_fail(agents: Agents) -> None:
    faulty = with_faults(agents, {PLANNER: permanent()})

    with pytest.raises(PermanentAgentError, match="simulated HTTP 400"):
        faulty.plan(TASK, 3)


def test_judge_fault_with_a_budget_recovers_afterwards(agents: Agents) -> None:
    faulty = with_faults(agents, {JUDGE: transient(failures=1)})

    with pytest.raises(TransientAgentError, match="simulated HTTP 529"):
        faulty.judge(TASK, RESULTS)

    assert faulty.judge(TASK, RESULTS) == agents.judge(TASK, RESULTS)


def test_fault_can_be_held_back_until_the_other_workers_have_returned(agents: Agents) -> None:
    faulty = with_faults(agents, {"subtask-2": transient(after_siblings=True)})
    faulty.plan(TASK, 3)  # this is how the wrapper learns how many workers there are

    broken_worker, outcome = _start_worker(faulty, "subtask-2")
    broken_worker.join(timeout=STILL_WAITING_SECONDS)
    assert broken_worker.is_alive()  # no sibling has returned yet

    faulty.work(TASK, _subtask("subtask-1"))
    broken_worker.join(timeout=STILL_WAITING_SECONDS)
    assert broken_worker.is_alive()  # one sibling out of two is not enough

    faulty.work(TASK, _subtask("subtask-3"))
    broken_worker.join(timeout=JOIN_SECONDS)
    assert outcome == ["TransientAgentError"]


def test_held_back_fault_does_not_wait_for_a_sibling_that_failed(agents: Agents) -> None:
    faulty = with_faults(
        agents, {"subtask-1": permanent(), "subtask-2": transient(after_siblings=True)}
    )
    faulty.plan(TASK, 3)
    with pytest.raises(PermanentAgentError):
        faulty.work(TASK, _subtask("subtask-1"))  # this sibling fails instead of answering
    faulty.work(TASK, _subtask("subtask-3"))

    broken_worker, outcome = _start_worker(faulty, "subtask-2")
    broken_worker.join(timeout=JOIN_SECONDS)

    assert outcome == ["TransientAgentError"]


def test_two_held_back_faults_do_not_wait_for_each_other(agents: Agents) -> None:
    held_back = transient(after_siblings=True)
    faulty = with_faults(agents, {"subtask-1": held_back, "subtask-2": held_back})
    faulty.plan(TASK, 3)
    first, first_outcome = _start_worker(faulty, "subtask-1")
    second, second_outcome = _start_worker(faulty, "subtask-2")

    faulty.work(TASK, _subtask("subtask-3"))  # the only healthy worker returns
    first.join(timeout=JOIN_SECONDS)
    second.join(timeout=JOIN_SECONDS)

    assert first_outcome == second_outcome == ["TransientAgentError"]


def test_held_back_fault_does_not_wait_when_no_plan_was_made(agents: Agents) -> None:
    # On a resume the planner does not run again, so the wrapper cannot know how many
    # workers there are. Waiting for them would mean waiting forever.
    faulty = with_faults(agents, {"subtask-2": transient(after_siblings=True)})

    with pytest.raises(TransientAgentError):
        faulty.work(TASK, _subtask("subtask-2"))


def test_agents_without_a_fault_behave_as_before(agents: Agents) -> None:
    faulty = with_faults(agents, {"subtask-2": permanent()})

    assert faulty.plan(TASK, 3) == agents.plan(TASK, 3)
    assert faulty.judge(TASK, RESULTS) == agents.judge(TASK, RESULTS)


def test_original_agents_are_left_untouched(agents: Agents) -> None:
    faulty = with_faults(agents, {"subtask-2": permanent(), PLANNER: permanent()})

    assert faulty is not agents
    assert agents.plan(TASK, 3)  # the originals still answer
    assert agents.work(TASK, _subtask("subtask-2"))


def test_later_changes_to_the_fault_mapping_do_not_leak_in(agents: Agents) -> None:
    faults = {"subtask-2": permanent()}
    faulty = with_faults(agents, faults)

    faults.clear()

    with pytest.raises(PermanentAgentError):
        faulty.work(TASK, _subtask("subtask-2"))


@pytest.mark.parametrize("failures", [0, -1])
def test_failure_budget_must_be_positive(failures: int) -> None:
    with pytest.raises(ValueError, match="failures"):
        transient(failures=failures)
