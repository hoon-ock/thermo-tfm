"""Shared test configuration."""

from __future__ import annotations

import pytest


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    """Skip, rather than fail, where TabPFN's licence has not been accepted.

    TabPFN downloads its weights only after a one-time licence acceptance
    (``TABPFN_TOKEN``, or the browser prompt on first use). A machine without
    it cannot run the TabPFN cases at all, which says nothing about this code.
    The other released models download without one and are not affected.
    """
    try:
        return (yield)
    except Exception as error:
        if type(error).__name__ == "TabPFNLicenseError":
            pytest.skip("TabPFN licence not accepted on this machine (set TABPFN_TOKEN)")
        raise
