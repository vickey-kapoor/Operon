"""KAN-533: a test never sees the machine's run cost cap.

Importing the API server loads the machine's ``.env``, so a ``MAX_RUN_COST_USD`` there reached the benchmark
runner tests, by test order, on a PC and never in CI.
"""

from __future__ import annotations

import os

import pytest


@pytest.fixture(scope="module")
def _cap_already_loaded():
    """The cap an earlier test left behind: module fixtures run before each test's own fixtures."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MAX_RUN_COST_USD", "not-a-number")
        yield


def test_a_cost_cap_loaded_earlier_does_not_reach_a_test(_cap_already_loaded) -> None:
    assert "MAX_RUN_COST_USD" not in os.environ
