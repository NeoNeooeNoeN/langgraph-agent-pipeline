"""Data shapes: what flows through the graph, and what agents must hand back."""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

WorkerStatus = Literal["ok", "failed"]
Decision = Literal["approved", "partial", "rejected"]
EventKind = Literal["attempt_started", "attempt_failed"]


# --- Graph state --------------------------------------------------------------------------
# Plain JSON-native dicts on purpose: any checkpointer can save and reload them without
# custom serialisation, which is what makes "crash, then resume" work.


class Subtask(TypedDict):
    id: str
    title: str
    instructions: str


class WorkerResult(TypedDict):
    subtask_id: str
    title: str
    status: WorkerStatus
    output: str  # "" when the worker failed
    error: str | None  # None when the worker succeeded


class Verdict(TypedDict):
    decision: Decision
    summary: str
    issues: list[str]
    failed_subtasks: list[str]


class PipelineState(TypedDict, total=False):
    task: str
    plan: list[Subtask]
    # Each parallel worker writes one result; the reducer merges those writes into one list.
    results: Annotated[list[WorkerResult], operator.add]
    verdict: Verdict | None  # None until the judge has ruled on the current plan


class WorkerInput(TypedDict):
    """What one worker receives through `Send`: its own slice, not the shared state."""

    task: str
    subtask: Subtask


class AttemptEvent(TypedDict):
    """Progress note an agent emits on LangGraph's custom stream for each attempt."""

    kind: EventKind
    actor: str  # "planner", "judge" or, for a worker, its subtask id
    attempt: int
    error: str | None


# --- Agent answers ------------------------------------------------------------------------
# Validated models, because these come back from an LLM.


class SubtaskDraft(BaseModel):
    model_config = ConfigDict(frozen=True)

    title: str = Field(min_length=1, description="Short name of the subtask.")
    instructions: str = Field(
        min_length=1, description="Self-contained instructions for the one worker doing it."
    )


class PlanDraft(BaseModel):
    model_config = ConfigDict(frozen=True)

    subtasks: tuple[SubtaskDraft, ...] = Field(
        description="Subtasks that can be worked on independently and in parallel."
    )


class JudgeOpinion(BaseModel):
    model_config = ConfigDict(frozen=True)

    decision: Decision = Field(
        description="approved: complete and sound. partial: usable, with gaps. rejected: unusable."
    )
    summary: str = Field(min_length=1, description="One or two sentences justifying the decision.")
    issues: tuple[str, ...] = Field(description="Concrete problems or gaps; empty if none.")
