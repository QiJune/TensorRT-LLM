# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``GenerationExecutorProxy.start_profile`` and ``stop_profile`` block until rank 0 has run them.

The contract documented in ``docs/source/commands/trtllm-serve/trtllm-serve.rst`` says::

    The call blocks until ``export_chrome_trace()`` has run on the
    backend thread, so by the time the handler returns the file is
    on disk.

The proxy sends the profile commands to rank 0's Engine service, which runs the worker's
``start_profile`` / ``stop_profile`` before it replies. These tests pin the contract with a real
service on a Unix socket and a worker that records the calls.
"""

import time

import pytest
from test_common.executor.engine_service import Rank0Service

from tensorrt_llm.executor.utils import RequestError
from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy

# The gRPC runtime keeps threads of its own (channel polling, the server's
# completion queue) beyond a test, so pytest-threadleak would blame them on it.
pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


class _ProfilingWorker:
    """The worker methods the profile commands run.

    ``stop_profile`` writes the trace after ``delay`` seconds, and ``start_profile`` refuses with
    ``reject_start`` when set.
    """

    def __init__(self, trace_path, delay: float = 0.3, reject_start=None):
        self.trace_path = trace_path
        self.delay = delay
        self.reject_start = reject_start
        self.calls = []

    def start_profile(self, output_dir=None, num_steps=None, start_step=0, activities=None):
        self.calls.append(("start", output_dir, num_steps, start_step, activities))
        if self.reject_start is not None:
            raise RequestError(self.reject_start)

    def stop_profile(self):
        time.sleep(self.delay)
        self.trace_path.write_text("{}")
        self.calls.append(("stop",))


@pytest.fixture
def profiling(tmp_path):
    """A proxy connected to rank 0's Engine service, and the worker behind it."""
    worker = _ProfilingWorker(tmp_path / "trace.json")
    with Rank0Service(worker) as rank0:
        proxy = object.__new__(GenerationExecutorProxy)
        proxy.workers_started = False
        proxy.doing_shutdown = False
        proxy._engine = rank0.channel
        yield proxy, worker
        assert not rank0.errors


def test_stop_profile_returns_once_the_trace_is_on_disk(profiling):
    proxy, worker = profiling
    proxy.stop_profile()
    assert worker.trace_path.exists()
    assert worker.calls == [("stop",)]


def test_start_profile_blocks_and_passes_its_arguments(profiling, tmp_path):
    proxy, worker = profiling
    proxy.start_profile(output_dir=str(tmp_path), num_steps=5, start_step=2, activities=["CPU"])
    assert worker.calls == [("start", str(tmp_path), 5, 2, ["CPU"])]
    # what the caller left unset reaches the worker unset
    proxy.start_profile()
    assert worker.calls[-1] == ("start", None, None, 0, None)


def test_start_profile_rejection_raises_runtime_error(profiling):
    proxy, worker = profiling
    worker.reject_start = "a profile window is already active"
    with pytest.raises(RuntimeError, match="already active"):
        proxy.start_profile()


@pytest.mark.parametrize("kind", ["start", "stop"])
def test_profile_control_after_shutdown_raises_runtime_error(profiling, kind):
    proxy, _ = profiling
    engine, proxy._engine = proxy._engine, None
    try:
        with pytest.raises(RuntimeError, match="shutting down"):
            getattr(proxy, f"{kind}_profile")()
    finally:
        proxy._engine = engine


@pytest.mark.parametrize("kind", ["start", "stop"])
def test_profile_control_during_pre_shutdown_raises_runtime_error(profiling, kind):
    proxy, worker = profiling
    proxy.doing_shutdown = True
    with pytest.raises(RuntimeError, match="shutting down"):
        getattr(proxy, f"{kind}_profile")()
    assert worker.calls == []


def test_stop_profile_timeout_warns_does_not_hang(profiling, monkeypatch):
    proxy, worker = profiling
    worker.delay = 2.0
    monkeypatch.setattr(proxy, "_STOP_PROFILE_TIMEOUT_S", 0.2)
    start = time.monotonic()
    proxy.stop_profile()
    assert time.monotonic() - start < 1.5
    # the worker still finishes
    deadline = time.monotonic() + 5
    while not worker.trace_path.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert worker.trace_path.exists()
