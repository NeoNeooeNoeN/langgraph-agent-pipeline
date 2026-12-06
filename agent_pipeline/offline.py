"""Deterministic stand-ins for the three agents: no network, no API key, same contract.

They exist so the pipeline, and above all its failure handling, can be run and tested
anywhere. Use `claude_agents()` instead for real LLM output.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

from agent_pipeline.agents import Agents
from agent_pipeline.models import JudgeOpinion, Subtask, SubtaskDraft, WorkerResult

# (title, instruction template): one angle per parallel worker.
_ANGLES: tuple[tuple[str, str], ...] = (
    ("Gather the facts", "Collect the key facts and constraints relevant to: {task}"),
    ("Assess the risks", "Identify the main risks, unknowns and failure modes of: {task}"),
    ("Recommend next steps", "Propose a concrete, prioritised course of action for: {task}"),
    ("Estimate the cost", "Estimate effort, cost and timeline for: {task}"),
)


def offline_agents(*, work_seconds: float = 0.0) -> Agents:
    """Build the offline agents. `work_seconds` simulates how long one worker call takes."""
    if work_seconds < 0:
        raise ValueError(f"work_seconds must be >= 0, got {work_seconds}")

    def work(task: str, subtask: Subtask) -> str:
        time.sleep(work_seconds)
        return f"{subtask['title']}: offline stand-in findings for '{task}'."

    return Agents(plan=_plan, work=work, judge=_judge)


def _plan(task: str, max_subtasks: int) -> tuple[SubtaskDraft, ...]:
    return tuple(
        SubtaskDraft(title=title, instructions=template.format(task=task))
        for title, template in _ANGLES[:max_subtasks]
    )


def _judge(task: str, results: Sequence[WorkerResult]) -> JudgeOpinion:
    missing = [result for result in results if result["status"] == "failed"]
    delivered = len(results) - len(missing)
    if not missing:
        return JudgeOpinion(
            decision="approved",
            summary=f"All {delivered} subtasks delivered usable output.",
            issues=(),
        )
    return JudgeOpinion(
        decision="partial",
        summary=f"{delivered} of {len(results)} subtasks delivered; the answer has a gap.",
        issues=tuple(f"No output for '{result['title']}'." for result in missing),
    )
