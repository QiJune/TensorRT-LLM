# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Engine services (engine.proto) in the test's process.

``FakeEngineService`` records what frontends send and streams them the frames a test gives it.
``CountingEngine`` is a whole engine in a few lines: it answers every request with tokens that
count up from its prompt's last token, which a frontend reaches as it reaches any engine that
serves the Engine service. ``Rank0Service`` is rank 0's own service with a fake rank 0 behind it,
and a frontend's channel to it.
"""

import queue
import shutil
import tempfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional

import grpc
from google.protobuf.message import DecodeError

from tensorrt_llm.contracts.engine.v1 import engine_pb2 as pb
from tensorrt_llm.executor.utils import FRONTEND_ID_SHIFT, engine_service_addr
from tensorrt_llm.executor.wire import ENGINE_SERVICE, GRPC_CHANNEL_OPTIONS, StepFrame

__all__ = ["CountingEngine", "FakeEngineService", "Rank0Service", "socket_dir", "wait_for"]

_POLL_S = 0.05
# How long a test waits for a frame or a state it expects before it fails.
STREAM_TIMEOUT_S = 10.0


def socket_dir(prefix: str) -> str:
    """A new directory for a Unix socket, under /tmp: a socket's path is short."""
    return tempfile.mkdtemp(prefix=prefix, dir="/tmp")


def wait_for(predicate: Callable[[], bool], timeout: float = STREAM_TIMEOUT_S) -> bool:
    """Whether ``predicate`` holds within ``timeout`` seconds, for state with no signal to wait on."""
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


def _frame_bytes(frame: StepFrame) -> bytes:
    """``frame`` as engine.proto's StepFrame."""
    return pb.StepFrame(
        output=pb.StepOutput.FromString(frame.data), buffers=frame.buffers or []
    ).SerializeToString()


class FakeEngineService:
    """An Engine service on a Unix socket in a new directory (``address``).

    ``calls`` are the Submit and Cancel calls in the order they arrived, as ("submit", handles)
    and ("cancel", handles); ``submits`` the SubmitFrames, ``commands`` the Commands, and
    ``steps_requests`` the StepsRequests (``steps_opened`` is set at the first). ``send(key, frame)``
    streams a frame to the Steps stream
    of a frontend id (or ("partition", k) with partitions); ``end_streams`` ends them all. While
    ``hold_submits`` is cleared, Submit waits for it. ``reject`` names the handles a SubmitAck
    refuses, ``reply`` gives a Command's reply (default: ok), and ``info`` is what Hello says.
    """

    def __init__(
        self,
        *,
        reject: Callable[[int], Optional[str]] = lambda handle: None,
        reply: Callable[[pb.Command], pb.CommandReply] = lambda command: pb.CommandReply(
            ok=pb.Ack()
        ),
        info: Optional[pb.EngineInfo] = None,
    ):
        self._dir = socket_dir("fake_engine_")
        self.address = engine_service_addr(self._dir)
        self.reject = reject
        self.reply = reply
        self.info = info or pb.EngineInfo(engine_id="fake", build_id="test")
        self.calls = []
        self.submits = []
        self.commands = []
        self.steps_requests = []
        self.steps_opened = threading.Event()
        self.hold_submits = threading.Event()
        self.hold_submits.set()
        self.submit_started = threading.Event()
        self._lanes = defaultdict(queue.SimpleQueue)
        self._lock = threading.Lock()
        self._stopped = threading.Event()

        handlers = {
            "Hello": grpc.unary_unary_rpc_method_handler(
                self._hello, pb.HelloRequest.FromString, pb.EngineInfo.SerializeToString
            ),
            # Submit takes a SubmitFrame's bytes and Steps gives StepFrames' bytes
            "Submit": grpc.unary_unary_rpc_method_handler(
                self._submit, response_serializer=pb.SubmitAck.SerializeToString
            ),
            "Cancel": grpc.unary_unary_rpc_method_handler(
                self._cancel, pb.CancelBatch.FromString, pb.Ack.SerializeToString
            ),
            "Steps": grpc.unary_stream_rpc_method_handler(
                self._steps, request_deserializer=pb.StepsRequest.FromString
            ),
            "Control": grpc.unary_unary_rpc_method_handler(
                self._control, pb.Command.FromString, pb.CommandReply.SerializeToString
            ),
            "Events": grpc.unary_stream_rpc_method_handler(
                self._events, pb.EventsRequest.FromString, pb.EngineEvent.SerializeToString
            ),
        }
        self._server = grpc.server(ThreadPoolExecutor(max_workers=16), options=GRPC_CHANNEL_OPTIONS)
        self._server.add_generic_rpc_handlers(
            (grpc.method_handlers_generic_handler(ENGINE_SERVICE, handlers),)
        )
        self._server.add_insecure_port(self.address)
        self._server.start()

    def send(self, key, frame) -> None:
        self._lanes[key].put(_frame_bytes(frame) if isinstance(frame, StepFrame) else frame)

    def end_streams(self) -> None:
        for lane in list(self._lanes.values()):
            lane.put(None)

    def stop(self) -> None:
        self._stopped.set()
        self.end_streams()
        self._server.stop(grace=1).wait()
        shutil.rmtree(self._dir, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    # ── handlers ──

    def _hello(self, request: pb.HelloRequest, context) -> pb.EngineInfo:
        return self.info

    def _submit(self, data: bytes, context) -> pb.SubmitAck:
        self.submit_started.set()
        self.hold_submits.wait()
        try:
            frame = pb.SubmitFrame.FromString(data)
        except DecodeError as e:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"cannot read the frame: {e}")
        handles = [request.handle for request in frame.batch.requests]
        with self._lock:
            self.calls.append(("submit", handles))
            self.submits.append(frame)
        ack = pb.SubmitAck()
        for handle in handles:
            if (message := self.reject(handle)) is not None:
                ack.rejected.add(
                    handle=handle,
                    error=pb.Error(code=pb.ERROR_CODE_INVALID_REQUEST, message=message),
                )
        self.submitted(frame, ack)
        return ack

    def submitted(self, frame: pb.SubmitFrame, ack: pb.SubmitAck) -> None:
        """Called after each Submit; an engine starts the requests it took here."""

    def _cancel(self, batch: pb.CancelBatch, context) -> pb.Ack:
        with self._lock:
            self.calls.append(("cancel", [cancel.handle for cancel in batch.cancels]))
        return pb.Ack()

    def _steps(self, request: pb.StepsRequest, context):
        self.steps_requests.append(request)
        self.steps_opened.set()
        key = ("partition", request.partition) if request.partitions else request.frontend_id
        lane = self._lanes[key]
        while context.is_active():
            try:
                data = lane.get(timeout=_POLL_S)
            except queue.Empty:
                continue
            if data is None:
                return
            yield data

    def _control(self, command: pb.Command, context) -> pb.CommandReply:
        self.commands.append(command)
        return self.reply(command)

    def _events(self, request: pb.EventsRequest, context):
        while context.is_active() and not self._stopped.wait(_POLL_S):
            continue
        yield from ()


def _token_frame(rows: list) -> StepFrame:
    """A StepFrame of rows (handle, new tokens, finish reason)."""
    output = pb.StepOutput()
    offset = 0
    output.offsets.append(0)
    for handle, tokens, finish in rows:
        output.handles.append(handle)
        output.tokens.extend(tokens)
        offset += len(tokens)
        output.offsets.append(offset)
        output.finish.append(finish)
    return StepFrame(output.SerializeToString())


class CountingEngine(FakeEngineService):
    """An engine that answers each request with tokens counting up from its prompt's last token.

    It makes one token a step for every running request, until a request has its
    Stopping.max_new_tokens. A streaming request gets a row each step, a non-streaming one a row
    at its end. A request is cancelled with FINISH_REASON_CANCELLED.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._running = {}  # handle -> [request, tokens made]
        self._cancelled = set()
        self._step = threading.Thread(target=self._run, daemon=True, name="counting_engine")
        self._step.start()

    def submitted(self, frame: pb.SubmitFrame, ack: pb.SubmitAck) -> None:
        rejected = {r.handle for r in ack.rejected}
        with self._lock:
            for request in frame.batch.requests:
                if request.handle not in rejected:
                    self._running[request.handle] = [request, []]

    def _cancel(self, batch: pb.CancelBatch, context) -> pb.Ack:
        ack = super()._cancel(batch, context)
        with self._lock:
            self._cancelled.update(cancel.handle for cancel in batch.cancels)
        return ack

    def _run(self) -> None:
        while not self._stopped.wait(0.01):
            rows = defaultdict(list)
            with self._lock:
                for handle, (request, made) in list(self._running.items()):
                    frontend = handle >> FRONTEND_ID_SHIFT
                    if handle in self._cancelled:
                        rows[frontend].append((handle, [], pb.FINISH_REASON_CANCELLED))
                        del self._running[handle]
                        continue
                    token = (made[-1] if made else request.prompt[-1]) + 1
                    made.append(token)
                    done = len(made) >= request.stopping.max_new_tokens
                    if request.stream:
                        finish = pb.FINISH_REASON_LENGTH if done else pb.FINISH_REASON_NOT_FINISHED
                        rows[frontend].append((handle, [token], finish))
                    elif done:
                        rows[frontend].append((handle, list(made), pb.FINISH_REASON_LENGTH))
                    if done:
                        del self._running[handle]
            for frontend, frontend_rows in rows.items():
                self.send(frontend, _token_frame(frontend_rows))


class Rank0Service:
    """Rank 0's Engine service with a fake rank 0, and a frontend's channel to it.

    A context manager. The service is executor/engine_service.py's. The lanes are the frontends'
    (``lanes``), or the postprocess workers' with ``postprocess_workers``. ``worker`` stands in
    for the fake rank 0. ``rejected`` and ``errors`` are what the channel reported.
    """

    def __init__(
        self,
        worker=None,
        *,
        lanes: int = 1,
        postprocess_workers: int = 0,
        max_seq_len: int = 4096,
    ):
        from tensorrt_llm.executor.engine_service import EngineService
        from tensorrt_llm.llmapi.engine_client.engine_channel import EngineChannel
        from test_common.executor.fakes import fake_rank0

        if worker is None:
            if postprocess_workers:
                worker = fake_rank0(
                    postprocess_workers=postprocess_workers, max_seq_len=max_seq_len
                )
                # the rows and the errors both go to the postprocess workers' lanes
                worker.result_queue = None
            else:
                worker = fake_rank0(lanes=lanes, max_seq_len=max_seq_len)
        self.worker = worker
        self._dir = socket_dir("engine_")
        self.address = engine_service_addr(self._dir)
        self.service = EngineService(
            worker,
            self.address,
            postprocess_workers or lanes,
            postprocess=bool(postprocess_workers),
        )
        worker.engine_service = self.service
        if postprocess_workers:
            worker.postproc_queues = self.service.lanes
        else:
            worker.frontend_result_queues = self.service.lanes
        self.rejected = []
        self.errors = []
        self.channel = EngineChannel(
            self.address, on_rejected=self.rejected.extend, on_error=self.errors.append
        )
        self._calls = []

    def steps(self, **request):
        """The frames of a Steps stream, which ends after STREAM_TIMEOUT_S seconds.

        ``request`` are ``EngineChannel.steps``' arguments.
        """
        call, frames = self.channel.steps(timeout=STREAM_TIMEOUT_S, **request)
        self._calls.append(call)
        return frames

    def submit(self, request) -> None:
        """Submit a GenerationRequest, and wait until it reached the worker."""
        from tensorrt_llm.llmapi.engine_client import proto_wire

        self.channel.submit(proto_wire.encode(request, postprocess=False))
        assert self.channel.flush(STREAM_TIMEOUT_S)
        # the service acknowledges a frame as it arrives; the worker takes it after
        assert self.service.drain(STREAM_TIMEOUT_S)

    def respond(self, *responses) -> None:
        """Rank 0 handles ``responses``, with the refusals it queued since the last time."""
        self.worker._await_response_helper.process_and_handle_responses(list(responses))

    def close(self) -> None:
        for call in self._calls:
            call.cancel()
        self.channel.close()
        self.service.stop(0)
        shutil.rmtree(self._dir, ignore_errors=True)

    def __enter__(self) -> "Rank0Service":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
