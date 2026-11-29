# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for a frontend's connection to an Engine service (llmapi/engine_client/engine_channel.py).

The service is a fake on a real Unix socket: it records the calls in the order they arrive, and
can hold a Submit call to keep it in flight.
"""

import threading
import time

import grpc
import pytest
from test_common.executor.engine_service import STREAM_TIMEOUT_S, FakeEngineService, wait_for

from tensorrt_llm.contracts.engine.v1 import engine_pb2 as pb
from tensorrt_llm.executor.wire import SubmitFrame, error_frame
from tensorrt_llm.llmapi.engine_client.engine_channel import EngineChannel, EngineCommandError

# The gRPC runtime keeps threads of its own (channel polling, the server's
# completion queue) beyond a test, so pytest-threadleak would blame them on it.
pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


def _frame(*handles, objects=None) -> SubmitFrame:
    """A SubmitFrame of requests with ``handles``; ``objects`` beside them."""
    batch = pb.SubmitBatch()
    for handle in handles:
        batch.requests.add(handle=handle, prompt=[1, 2, 3])
    return SubmitFrame(batch.SerializeToString(), handles, objects)


class _Channel:
    """An EngineChannel to ``engine`` that keeps what its callbacks get."""

    def __init__(self, engine: FakeEngineService):
        self.rejected = []
        self.errors = []
        self.channel = EngineChannel(
            engine.address, on_rejected=self.rejected.extend, on_error=self.errors.append
        )

    def __enter__(self) -> EngineChannel:
        return self.channel

    def __exit__(self, *exc) -> None:
        self.channel.close()


def test_a_lone_submit_goes_out_at_once():
    with FakeEngineService() as engine, _Channel(engine) as channel:
        channel.submit(_frame(1))
        assert wait_for(lambda: engine.calls)
        assert engine.calls == [("submit", [1])]
        # it went from the caller's thread: no sender thread was needed
        assert channel._sender is None


def test_submits_queued_behind_a_call_in_flight_merge():
    with FakeEngineService() as engine, _Channel(engine) as channel:
        engine.hold_submits.clear()
        channel.submit(_frame(1))
        assert engine.submit_started.wait(5)
        # these wait for the call in flight, then go as one call
        channel.submit(_frame(2))
        channel.submit(_frame(3))
        engine.hold_submits.set()
        assert channel.flush(5)
        assert engine.calls == [("submit", [1]), ("submit", [2, 3])]


def test_a_frame_with_objects_goes_in_a_call_of_its_own_in_order():
    with FakeEngineService() as engine, _Channel(engine) as channel:
        engine.hold_submits.clear()
        channel.submit(_frame(1))
        assert engine.submit_started.wait(5)
        channel.submit(_frame(2))
        channel.submit(_frame(3))
        channel.submit(_frame(4, objects=[{"a": 1}]))
        channel.submit(_frame(5))
        engine.hold_submits.set()
        assert channel.flush(5)
        assert engine.calls == [
            ("submit", [1]),
            ("submit", [2, 3]),
            ("submit", [4]),
            ("submit", [5]),
        ]
        assert len(engine.submits[2].objects) == 1


def test_a_cancel_follows_the_submit_in_flight():
    with FakeEngineService() as engine, _Channel(engine) as channel:
        engine.hold_submits.clear()
        channel.submit(_frame(1))
        assert engine.submit_started.wait(5)
        channel.cancel(1)
        # the cancel waits for the submit's answer
        time.sleep(0.2)
        assert engine.calls == []
        engine.hold_submits.set()
        assert channel.flush(5)
        assert engine.calls == [("submit", [1]), ("cancel", [1])]


def test_submits_and_cancels_keep_their_order():
    with FakeEngineService() as engine, _Channel(engine) as channel:
        engine.hold_submits.clear()
        channel.submit(_frame(1))
        assert engine.submit_started.wait(5)
        channel.submit(_frame(2))
        channel.cancel(2)
        channel.cancel(1)
        channel.submit(_frame(3))
        engine.hold_submits.set()
        assert channel.flush(5)
        assert engine.calls == [
            ("submit", [1]),
            ("submit", [2]),
            ("cancel", [2, 1]),
            ("submit", [3]),
        ]


def test_refused_requests_reach_on_rejected_before_flush_returns():
    with FakeEngineService(reject=lambda handle: "no" if handle % 2 else None) as engine:
        recorder = _Channel(engine)
        with recorder as channel:
            channel.submit(_frame(1, 2, 3))
            assert channel.flush(5)
            assert recorder.rejected == [(1, "no"), (3, "no")]


def test_a_command_sent_without_waiting_reaches_the_engine():
    with FakeEngineService() as engine, _Channel(engine) as channel:
        channel.control_nowait(truncate_kv=pb.TruncateKv(messages=[1, 2], tokens_to_keep=1))
        assert wait_for(lambda: engine.commands)
        assert engine.commands[0].WhichOneof("cmd") == "truncate_kv"


def test_a_submit_after_close_ends_its_requests():
    with FakeEngineService() as engine:
        recorder = _Channel(engine)
        with recorder as channel:
            pass
        channel.submit(_frame(1, 2))
        assert [cid for cid, _ in recorder.rejected] == [1, 2]
        assert not engine.calls


def test_a_frame_the_engine_cannot_read_refuses_its_requests():
    with FakeEngineService() as engine:
        recorder = _Channel(engine)
        with recorder as channel:
            # a SubmitFrame whose batch the service cannot parse
            channel.submit(SubmitFrame(b"\x0a\x05\xff", (5, 6)))
            assert wait_for(lambda: recorder.rejected or recorder.errors)
        assert not recorder.errors
        assert [cid for cid, _ in recorder.rejected] == [5, 6]


def test_a_broken_connection_is_an_error():
    engine = FakeEngineService()
    recorder = _Channel(engine)
    engine.stop()
    with recorder as channel:
        channel.submit(_frame(1))
        assert wait_for(lambda: recorder.errors)
    assert isinstance(recorder.errors[0], grpc.RpcError)
    assert not recorder.rejected


def test_an_error_reply_raises():
    def reply(command):
        return pb.CommandReply(error=pb.Error(code=pb.ERROR_CODE_UNSUPPORTED, message="nope"))

    with FakeEngineService(reply=reply) as engine, _Channel(engine) as channel:
        with pytest.raises(EngineCommandError, match="nope") as error:
            channel.control(health=pb.Empty())
        assert error.value.code == pb.ERROR_CODE_UNSUPPORTED


def test_close_sends_what_is_queued():
    with FakeEngineService() as engine:
        recorder = _Channel(engine)
        channel = recorder.channel
        engine.hold_submits.clear()
        channel.submit(_frame(1))
        assert engine.submit_started.wait(5)
        channel.cancel(1)
        closer = threading.Thread(target=channel.close, kwargs={"timeout": 10})
        closer.start()
        engine.hold_submits.set()
        closer.join(10)
        assert not closer.is_alive()
        assert engine.calls == [("submit", [1]), ("cancel", [1])]
        # nothing goes out after close
        channel.submit(_frame(2))
        channel.cancel(2)
        assert channel.flush(1)
        assert engine.calls == [("submit", [1]), ("cancel", [1])]


def test_steps_reads_the_frames_of_its_frontend():
    with FakeEngineService() as engine, _Channel(engine) as channel:
        call, frames = channel.steps(frontend_id=3, timeout=STREAM_TIMEOUT_S)
        try:
            engine.send(3, error_frame([(7, "boom")]))
            frame = next(frames)
            assert pb.StepOutput.FromString(frame.data).handles == [7]
            assert engine.steps_requests[0].frontend_id == 3
            engine.end_streams()
            assert list(frames) == []
        finally:
            call.cancel()
