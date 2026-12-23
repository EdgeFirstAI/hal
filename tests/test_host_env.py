# SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
# SPDX-License-Identifier: Apache-2.0

"""The GL host check classifies an error listing ``/dev/dri`` by its errno."""

from __future__ import annotations

import errno

import pytest

from tests import host_env


@pytest.fixture
def listing(monkeypatch):
    """Makes listing ``/dev/dri`` raise the ``OSError`` with the errno given."""
    monkeypatch.setattr(host_env.sys, "platform", "linux")

    def fail_with(code):
        def listdir(path):
            raise OSError(code, "listing refused", path)

        monkeypatch.setattr(host_env.os, "listdir", listdir)
        host_env.host.cache_clear()

    yield fail_with
    host_env.host.cache_clear()


@pytest.mark.parametrize(
    ("code", "state"),
    [
        (errno.ENOENT, host_env.ABSENT),
        (errno.EACCES, host_env.DENIED),
        (errno.EPERM, host_env.DENIED),
        (errno.EIO, host_env.FAILING),
    ],
)
def test_a_dri_listing_error_sets_the_gl_state(listing, code, state):
    listing(code)
    assert host_env.host("gl")[0] == state


def test_a_failing_dri_listing_makes_gl_tests_run(listing, monkeypatch):
    monkeypatch.delenv("HAL_TEST_REQUIRE_GL", raising=False)
    listing(errno.EIO)
    assert host_env.requirement("gl") is not None
