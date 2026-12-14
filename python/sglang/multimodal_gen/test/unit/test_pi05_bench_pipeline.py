# SPDX-License-Identifier: Apache-2.0

"""Regression tests for the Pi0.5 benchmark's in-process pipeline build."""

import pytest

from sglang.multimodal_gen.benchmarks.bench_pi05_openpi import (
    _publish_srt_placeholder_if_needed,
)
from sglang.srt.runtime_context import get_context, get_parallel, reset_context


@pytest.fixture(autouse=True)
def _reset_srt_context():
    reset_context()
    yield
    reset_context()


def test_publish_srt_placeholder_makes_parallel_namespace_readable():
    # Building Pi05Pipeline in-process reads get_parallel().tp_size while
    # constructing the SigLIP vision tower; without the placeholder publish
    # that raises "config namespace 'parallel' not published" (#57923).
    _publish_srt_placeholder_if_needed(tp_size=1)

    assert get_parallel().tp_size == 1


def test_publish_srt_placeholder_defaults_tp_size_and_keeps_existing():
    _publish_srt_placeholder_if_needed(tp_size=None)
    published = get_context()._server_args

    assert get_parallel().tp_size == 1

    # A second call must not clobber an already-published config.
    _publish_srt_placeholder_if_needed(tp_size=4)
    assert get_context()._server_args is published
    assert get_parallel().tp_size == 1
