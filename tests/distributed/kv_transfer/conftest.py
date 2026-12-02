# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest


@pytest.fixture(autouse=True)
def _restore_tent_selection():
    """The managed Mooncake bindings select TENT in the process environment
    (MC_USE_TENT): put it back after each test."""
    import os

    before = os.environ.get("MC_USE_TENT")
    yield
    if before is None:
        os.environ.pop("MC_USE_TENT", None)
    else:
        os.environ["MC_USE_TENT"] = before
