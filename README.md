# LangGraph agent pipeline: planner → parallel workers → judge

A small multi-agent pipeline built on [LangGraph](https://github.com/langchain-ai/langgraph):

- one **planner** splits a task into subtasks,
- a few **workers** handle the subtasks in parallel,
- one **judge** assesses the combined output.

Its main purpose is to show, reproducibly, **what happens when one agent fails**.

```text
                           +--> worker (subtask-1) --+
START --> planner --Send---+--> worker (subtask-2) --+--> judge --> END
                           +--> worker (subtask-3) --+
                                      |
                                      | fails for good
                                      v
                             error handler: record the failure,
                             then go to the judge anyway
```

## Develop

No API key is needed: the agents are deterministic offline stand-ins.

```powershell
py -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev]"
.\.venv\Scripts\python -m pytest
```

On macOS/Linux use `python3 -m venv .venv` and `.venv/bin/python` instead.

## How the failure handling works

It is all in [agent_pipeline/graph.py](agent_pipeline/graph.py), in three layers.

**1. Retry.** Every node gets a `RetryPolicy` that only matches transient errors:

```python
RetryPolicy(max_attempts=3, initial_interval=0.5, backoff_factor=2.0, jitter=True,
            retry_on=TransientAgentError)
```

LangGraph re-runs just the node that raised. Parallel siblings are not re-run.

**2. Error handler.** The worker node also has an `error_handler`. LangGraph calls it
when the worker is out of retries, or raised an error the policy does not retry:

```python
def _record_worker_failure(payload: WorkerInput, error: NodeError) -> Command[Literal["judge"]]:
    failure = error.error
    if not isinstance(failure, AgentError):
        raise failure                       # a bug: never disguise it as a "failed" result
    return Command(update={"results": [_failed(payload["subtask"], failure)]}, goto=JUDGE)
```

The failure becomes a normal entry in `results` with `status: "failed"`, so the judge
sees which subtask is missing and why.

**3. Neither.** With `build_pipeline(..., isolate_worker_failures=False)` there is no
handler. The exception leaves `graph.invoke()` and the judge never runs. If the graph
has a checkpointer, calling `graph.invoke(None, config)` with the same `thread_id`
continues the run.

The planner and the judge only get layer 1. Without a plan or a verdict there is
nothing useful to continue with, so if either stays broken the run stops.

## Use it from code

```python
from agent_pipeline import build_pipeline, offline_agents

graph = build_pipeline(offline_agents())
state = graph.invoke({"task": "Should we adopt event streaming for billing?"})

print(state["verdict"]["decision"])            # approved | partial | rejected
for result in state["results"]:
    print(result["subtask_id"], result["status"], result["error"])
```

To make an agent fail on purpose, wrap the agents:

```python
from agent_pipeline.agents import JUDGE, PLANNER
from agent_pipeline.faults import permanent, transient, with_faults

flaky_worker = with_faults(offline_agents(), {"subtask-2": transient(failures=2)})
broken_worker = with_faults(offline_agents(), {"subtask-2": permanent()})
broken_planner = with_faults(offline_agents(), {PLANNER: permanent()})
judge_outage = with_faults(offline_agents(), {JUDGE: transient()})
```

## Status

Work in progress.

- [x] project skeleton
- [x] agent contract, data models and error types
- [x] deterministic offline agents
- [x] the planner, parallel workers and judge graph
- [x] fault injection and tests for failure handling
- [ ] crash and resume from a checkpoint
- [ ] run tracing and showcase scenarios
- [ ] Claude-backed agents
- [ ] command-line demo
- [ ] sample output and project layout in this README
