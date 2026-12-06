"""Failure taxonomy shared by every agent backend.

The split matters to the graph: LangGraph's RetryPolicy re-runs a node that raised a
transient error, and never one that raised a permanent error.
"""

from __future__ import annotations


class AgentError(Exception):
    """An agent (planner, worker or judge) could not do its job."""


class TransientAgentError(AgentError):
    """Worth retrying: rate limit, overload, timeout, dropped connection, malformed answer."""


class PermanentAgentError(AgentError):
    """Retrying cannot help: rejected request, bad credentials, refusal, truncated answer."""


def describe_error(error: BaseException) -> str:
    """One line for state and timelines: the error's type and message."""
    return f"{type(error).__name__}: {error}"
