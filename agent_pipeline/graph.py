"""The pipeline: one planner, a few parallel workers, one judge.

    START -> planner -> worker x N (in parallel, one `Send` each) -> judge -> END

What happens when an agent fails is decided here, in layers:

1. RetryPolicy     LangGraph re-runs a node that raised a *transient* error.
2. error_handler   A worker that is out of retries (or hit a *permanent* error) gets its
                   failure recorded as data. The run goes on and the judge sees the gap.
3. Neither         LangGraph's default: the exception leaves `invoke()` and the run stops.
                   With a checkpointer the finished work is kept and the run can resume.

Only workers get layer 2. Without a plan or a verdict there is nothing useful to
continue with, so a planner or judge that stays broken stops the run.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any, Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import NodeError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, Overwrite, RetryPolicy, Send

from agent_pipeline.agents import JUDGE, PLANNER, WORKER, Agents
from agent_pipeline.errors import AgentError, TransientAgentError, describe_error
from agent_pipeline.models import (
    AttemptEvent,
    EventKind,
    JudgeOpinion,
    PipelineState,
    Subtask,
    Verdict,
    WorkerInput,
    WorkerResult,
)

DEFAULT_MAX_SUBTASKS = 3
# The task text is repeated in every agent's prompt, so its size multiplies the cost of
# a run. Generous for a question or a brief; raise it if you pass whole documents.
MAX_TASK_CHARS = 20_000

DEFAULT_RETRY_POLICY = RetryPolicy(
    max_attempts=3,  # the first try plus two retries
    initial_interval=0.5,  # seconds before the first retry...
    backoff_factor=2.0,  # ...doubling for each one after that
    jitter=True,  # spread retries out so parallel workers do not retry in lockstep
    retry_on=TransientAgentError,  # permanent errors and bugs are never retried
)


def build_pipeline(
    agents: Agents,
    *,
    isolate_worker_failures: bool = True,
    retry_policy: RetryPolicy = DEFAULT_RETRY_POLICY,
    max_subtasks: int = DEFAULT_MAX_SUBTASKS,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """Compile the planner -> workers -> judge graph.

    Args:
        agents: The planner, worker and judge implementations.
        isolate_worker_failures: True records a failed worker and lets the run finish
            (layer 2). False is LangGraph's default: one failed worker stops the run.
        retry_policy: Applied to every node (layer 1).
        max_subtasks: Upper bound on the fan-out, i.e. on parallel workers.
        checkpointer: Saves progress so a stopped run can be resumed.
    """
    if max_subtasks < 1:
        raise ValueError(f"max_subtasks must be at least 1, got {max_subtasks}")

    builder = StateGraph(PipelineState)
    builder.set_node_defaults(retry_policy=retry_policy)
    builder.add_node(PLANNER, _planner(agents, max_subtasks))
    builder.add_node(
        WORKER,
        _worker(agents),
        input_schema=WorkerInput,
        error_handler=_record_worker_failure if isolate_worker_failures else None,
    )
    builder.add_node(JUDGE, _judge(agents))
    builder.add_edge(START, PLANNER)
    builder.add_conditional_edges(PLANNER, _fan_out, [WORKER])
    builder.add_edge(WORKER, JUDGE)
    builder.add_edge(JUDGE, END)
    return builder.compile(checkpointer=checkpointer)


# --- attempt reporting, shared by all three nodes -----------------------------------------


@contextmanager
def _attempt(runtime: Runtime, actor: str) -> Iterator[None]:
    """Report one attempt of an agent on the custom stream: its start, and its failure.

    The failure is re-raised untouched. LangGraph decides what happens next: retry the
    node, call its error handler, or stop the run.
    """
    info = runtime.execution_info
    number = info.node_attempt if info is not None else 1
    runtime.stream_writer(_event("attempt_started", actor, number))
    try:
        yield
    except AgentError as error:
        runtime.stream_writer(_event("attempt_failed", actor, number, error))
        raise


def _event(
    kind: EventKind, actor: str, attempt: int, error: AgentError | None = None
) -> AttemptEvent:
    return AttemptEvent(
        kind=kind,
        actor=actor,
        attempt=attempt,
        error=None if error is None else describe_error(error),
    )


# --- planner ------------------------------------------------------------------------------


def _planner(
    agents: Agents, max_subtasks: int
) -> Callable[[PipelineState, Runtime], dict[str, Any]]:
    def planner(state: PipelineState, runtime: Runtime) -> dict[str, Any]:
        task = _validated_task(state)
        with _attempt(runtime, PLANNER):
            drafts = agents.plan(task, max_subtasks)
            if not 1 <= len(drafts) <= max_subtasks:
                raise TransientAgentError(
                    f"Planner returned {len(drafts)} subtasks; expected 1 to {max_subtasks}."
                )

        plan = [
            Subtask(id=f"subtask-{number}", title=draft.title, instructions=draft.instructions)
            for number, draft in enumerate(drafts, start=1)
        ]
        # A new plan starts a new run. Whatever an earlier run left on the same thread
        # must not leak into this one: not its results (Overwrite bypasses the reducer
        # that would append to them) and not its verdict, which would otherwise be
        # reported for this task if this run stops before the judge.
        return {"plan": plan, "results": Overwrite(value=[]), "verdict": None}

    return planner


def _validated_task(state: PipelineState) -> str:
    """The graph's input boundary: reject a task no agent should be asked to plan for."""
    task = state.get("task")
    if not isinstance(task, str) or not task.strip():
        raise ValueError("The pipeline needs a non-empty 'task' string to plan for.")
    if len(task) > MAX_TASK_CHARS:
        raise ValueError(
            f"The task is too long: {len(task):,} characters; the limit is {MAX_TASK_CHARS:,}."
        )
    return task


def _fan_out(state: PipelineState) -> list[Send]:
    """One `Send` per subtask. LangGraph runs the resulting worker tasks in parallel."""
    return [
        Send(WORKER, WorkerInput(task=state["task"], subtask=subtask)) for subtask in state["plan"]
    ]


# --- workers ------------------------------------------------------------------------------


def _worker(agents: Agents) -> Callable[[WorkerInput, Runtime], dict[str, list[WorkerResult]]]:
    def worker(payload: WorkerInput, runtime: Runtime) -> dict[str, list[WorkerResult]]:
        subtask = payload["subtask"]
        with _attempt(runtime, subtask["id"]):
            output = agents.work(payload["task"], subtask)
            if not output.strip():
                raise TransientAgentError("Worker returned an empty answer.")
        return {"results": [_succeeded(subtask, output)]}

    return worker


def _record_worker_failure(payload: WorkerInput, error: NodeError) -> Command[Literal["judge"]]:
    """Error handler: runs in place of a worker that failed for good.

    It receives the same `Send` payload the worker got, plus the exception.
    """
    failure = error.error
    if not isinstance(failure, AgentError):
        # A bug, not an agent failure. Never dress it up as a "failed" result.
        raise failure
    # `goto` is essential. This handler replaces the failed worker, and the worker's own
    # edge to the judge fires only when the worker succeeds. Without it, a run in which
    # every worker fails would end silently, with no verdict at all.
    return Command(update={"results": [_failed(payload["subtask"], failure)]}, goto=JUDGE)


def _succeeded(subtask: Subtask, output: str) -> WorkerResult:
    return WorkerResult(
        subtask_id=subtask["id"], title=subtask["title"], status="ok", output=output, error=None
    )


def _failed(subtask: Subtask, error: AgentError) -> WorkerResult:
    return WorkerResult(
        subtask_id=subtask["id"],
        title=subtask["title"],
        status="failed",
        output="",
        error=describe_error(error),
    )


# --- judge --------------------------------------------------------------------------------


def _judge(agents: Agents) -> Callable[[PipelineState, Runtime], dict[str, Verdict]]:
    def judge(state: PipelineState, runtime: Runtime) -> dict[str, Verdict]:
        results = state.get("results", [])
        if not results:
            # Every worker reports a result or a recorded failure, so this means the
            # state was edited from outside or the graph was rewired. Do not invent a verdict.
            raise RuntimeError("The judge ran without any worker results; nothing to rule on.")
        failures = [result for result in results if result["status"] == "failed"]
        if len(failures) == len(results):
            return {"verdict": _nothing_to_judge(failures)}
        with _attempt(runtime, JUDGE):
            opinion = agents.judge(state["task"], results)
        return {"verdict": _final_verdict(opinion, failures)}

    return judge


def _nothing_to_judge(failures: Sequence[WorkerResult]) -> Verdict:
    """Every worker failed: reject without spending a judge call on empty input."""
    return Verdict(
        decision="rejected",
        summary=f"All {len(failures)} subtasks failed, so there is no output to judge.",
        issues=[f"{failure['title']}: {failure['error']}" for failure in failures],
        failed_subtasks=[failure["subtask_id"] for failure in failures],
    )


def _final_verdict(opinion: JudgeOpinion, failures: Sequence[WorkerResult]) -> Verdict:
    """Combine the judge's opinion with what is known for certain about failed workers.

    The judge is a model and may be generous. Missing work is a fact, so a run with a
    failed subtask can never come out as 'approved', whatever the judge says.
    """
    capped = bool(failures) and opinion.decision == "approved"
    issues = list(opinion.issues)
    if capped:
        issues.append(
            f"Decision capped at 'partial': {len(failures)} subtask(s) produced no output."
        )
    return Verdict(
        decision="partial" if capped else opinion.decision,
        summary=opinion.summary,
        issues=issues,
        failed_subtasks=[failure["subtask_id"] for failure in failures],
    )
