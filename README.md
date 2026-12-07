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

## Behaviour worth knowing

Each of these was checked against LangGraph 1.2.25. All are pinned by a test, except
the shutdown race (it depends on timing) and the remark about async nodes (this project
does not use them).

- **An error handler must route onward itself.** The handler replaces the failed
  worker, and the worker's edge to the judge only fires when the worker succeeds.
  Without `goto=JUDGE`, a run in which *every* worker fails ends silently with no
  verdict. See `test_run_still_ends_with_a_verdict_when_every_worker_fails`.
- **An error handler receives every exception**, including plain bugs. This one
  re-raises anything that is not an `AgentError`, so a `KeyError` in worker code
  still fails the run loudly.
- **A running sibling of a failed worker is not interrupted** in a synchronous graph:
  the run waits for it and then raises. Whether its result still reaches the checkpoint
  is a race inside LangGraph's shutdown: results of siblings that finished *before* the
  failure are saved, one that finishes during the shutdown may be lost and is then run
  again on resume. (With async nodes and `ainvoke`, LangGraph cancels the siblings
  instead. This project uses sync nodes.)
- **The judge cannot approve missing work.** The judge is a model and may be generous,
  so the judge node caps the decision at `partial` whenever a worker failed, and skips
  the judge call entirely when every worker failed.
- **State is plain JSON-style data** (`TypedDict`s of strings and lists). That lets any
  checkpointer save and reload it, even with LangGraph's strict loading that refuses
  custom classes.
- **Where a run fails decides what a resume repeats.** LangGraph checkpoints after every
  step. A resume after a planner failure runs everything; after a worker failure, that
  worker, any sibling whose result was not saved, and the judge; after a judge failure,
  only the judge.
- **A new task on a used thread starts clean.** State outlives a run when you reuse a
  `thread_id`, so the planner resets `results` and `verdict` together with the plan.
  Otherwise a second run that stops early would still show the first run's verdict.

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
- [x] crash and resume from a checkpoint
- [ ] run tracing and showcase scenarios
- [ ] Claude-backed agents
- [ ] command-line demo
- [ ] sample output and project layout in this README
