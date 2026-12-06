"""The deterministic stand-in agents that let the pipeline run with no API key."""

from __future__ import annotations

import pytest

from agent_pipeline.agents import Agents
from agent_pipeline.models import Subtask, WorkerResult
from agent_pipeline.offline import offline_agents
from support import TASK

SUBTASK = Subtask(id="subtask-1", title="Gather the facts", instructions="Collect the facts.")


def _result(subtask_id: str, status: str) -> WorkerResult:
    failed = status == "failed"
    return WorkerResult(
        subtask_id=subtask_id,
        title=f"Title of {subtask_id}",
        status="failed" if failed else "ok",
        output="" if failed else "Some findings.",
        error="PermanentAgentError: rejected" if failed else None,
    )


@pytest.mark.parametrize("limit", [1, 2, 3])
def test_plan_respects_the_subtask_limit(agents: Agents, limit: int) -> None:
    assert len(agents.plan(TASK, limit)) == limit


def test_every_planned_subtask_refers_to_the_task(agents: Agents) -> None:
    drafts = agents.plan(TASK, 3)

    assert all(TASK in draft.instructions for draft in drafts)
    assert len({draft.title for draft in drafts}) == 3


def test_task_text_with_braces_is_passed_through_verbatim(agents: Agents) -> None:
    task = "Explain {curly} braces"

    assert all(task in draft.instructions for draft in agents.plan(task, 3))


def test_worker_answer_is_deterministic_and_names_its_subtask(agents: Agents) -> None:
    first = agents.work(TASK, SUBTASK)

    assert first == agents.work(TASK, SUBTASK)
    assert SUBTASK["title"] in first


def test_worker_latency_can_be_simulated(monkeypatch: pytest.MonkeyPatch) -> None:
    naps: list[float] = []
    monkeypatch.setattr("agent_pipeline.offline.time.sleep", naps.append)

    offline_agents(work_seconds=0.25).work(TASK, SUBTASK)

    assert naps == [0.25]


def test_negative_latency_is_rejected() -> None:
    with pytest.raises(ValueError, match="work_seconds"):
        offline_agents(work_seconds=-1)


def test_judge_approves_when_every_subtask_delivered(agents: Agents) -> None:
    opinion = agents.judge(TASK, [_result("subtask-1", "ok"), _result("subtask-2", "ok")])

    assert opinion.decision == "approved"
    assert opinion.issues == ()


def test_judge_flags_missing_work(agents: Agents) -> None:
    opinion = agents.judge(TASK, [_result("subtask-1", "ok"), _result("subtask-2", "failed")])

    assert opinion.decision == "partial"
    assert any("Title of subtask-2" in issue for issue in opinion.issues)
