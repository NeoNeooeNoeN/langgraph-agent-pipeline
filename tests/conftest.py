"""Shared fixtures."""

from __future__ import annotations

import pytest
from langgraph.types import RetryPolicy

from agent_pipeline.agents import Agents
from agent_pipeline.errors import TransientAgentError
from agent_pipeline.offline import offline_agents


@pytest.fixture
def agents() -> Agents:
    """Deterministic agents with no artificial latency."""
    return offline_agents()


@pytest.fixture
def fast_retry() -> RetryPolicy:
    """Same shape as the real retry policy, without the waiting."""
    return RetryPolicy(
        max_attempts=3,
        initial_interval=0.0,
        jitter=False,
        retry_on=TransientAgentError,
    )
