# LangGraph agent pipeline: planner → parallel workers → judge

A small multi-agent pipeline built on [LangGraph](https://github.com/langchain-ai/langgraph):

- one **planner** splits a task into subtasks,
- a few **workers** handle the subtasks in parallel,
- one **judge** assesses the combined output.

Its main purpose is to show, reproducibly, **what happens when one agent fails**.

## Status

Work in progress.

- [x] project skeleton
- [x] agent contract, data models and error types
- [ ] deterministic offline agents
- [ ] the planner, parallel workers and judge graph
- [ ] fault injection and tests for failure handling
- [ ] crash and resume from a checkpoint
- [ ] run tracing and showcase scenarios
- [ ] Claude-backed agents
- [ ] command-line demo
- [ ] sample output and project layout in this README
