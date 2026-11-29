# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A frontend's connection to an engine's Engine service (engine.proto) over gRPC.

The engine is TRT-LLM's rank 0 (executor/engine_service.py) or another engine that serves the
service. Requests and cancellations reach the engine in the order they are made. A request made
while nothing else is on its way goes out at once, from the caller's thread, without blocking it.
Otherwise it waits in a queue that one sender thread sends from: what queued up while the
previous calls were in flight goes in order, each run of submit frames that refer to no objects
as one call. Cancellations always take the queue, behind every call made before them.
"""

import queue
import threading
from typing import Callable, Optional

import grpc

from ...contracts.engine.v1 import engine_pb2 as pb
from ...executor.wire import (
    GRPC_CHANNEL_OPTIONS,
    SubmitFrame,
    decode_step_frame,
    encode_submit_frame,
    engine_method,
)
from ...logger import logger

__all__ = ["EngineChannel", "EngineCommandError"]

# How long a new channel waits for the Engine service.
_CONNECT_TIMEOUT_S = 60.0


class EngineCommandError(RuntimeError):
    """The engine's error reply to a command (CommandReply.error)."""

    def __init__(self, error: pb.Error):
        super().__init__(error.message)
        self.code = error.code


class _Submit:
    """A submit frame's bytes, made on the caller's thread, and its requests' client ids."""

    __slots__ = ("data", "client_ids", "merges")

    def __init__(self, frame: SubmitFrame):
        self.data = encode_submit_frame(frame)
        self.client_ids = list(frame.client_ids)
        # its objects' indexes start from 0, so it goes in a call of its own
        self.merges = not frame.objects


class _Flush:
    __slots__ = ("done",)

    def __init__(self):
        self.done = threading.Event()


_STOP = object()


class EngineChannel:
    """A frontend's connection to the Engine service at ``address`` (``unix:<path>`` or host:port).

    ``on_rejected`` gets the (client id, error message) pairs of requests the engine refused, and
    ``on_error`` an error that leaves the connection unusable.
    """

    # the most queued items the sender takes into one round of calls
    MAX_BATCH = 1024

    def __init__(
        self,
        address: str,
        *,
        on_rejected: Callable[[list], None],
        on_error: Callable[[BaseException], None],
    ):
        self.address = address
        self._on_rejected = on_rejected
        self._on_error = on_error
        channel = self._channel = grpc.insecure_channel(address, options=GRPC_CHANNEL_OPTIONS)
        try:
            grpc.channel_ready_future(channel).result(timeout=_CONNECT_TIMEOUT_S)
        except grpc.FutureTimeoutError:
            channel.close()
            raise ConnectionError(f"no Engine service at {address}") from None
        self._hello = channel.unary_unary(
            engine_method("Hello"),
            request_serializer=pb.HelloRequest.SerializeToString,
            response_deserializer=pb.EngineInfo.FromString,
        )
        # Submit takes a SubmitFrame's bytes and Steps gives StepFrames' bytes
        self._submit = channel.unary_unary(
            engine_method("Submit"), response_deserializer=pb.SubmitAck.FromString
        )
        self._cancel = channel.unary_unary(
            engine_method("Cancel"),
            request_serializer=pb.CancelBatch.SerializeToString,
            response_deserializer=pb.Ack.FromString,
        )
        self._steps = channel.unary_stream(
            engine_method("Steps"), request_serializer=pb.StepsRequest.SerializeToString
        )
        self._control = channel.unary_unary(
            engine_method("Control"),
            request_serializer=pb.Command.SerializeToString,
            response_deserializer=pb.CommandReply.FromString,
        )
        self._events = channel.unary_stream(
            engine_method("Events"),
            request_serializer=pb.EventsRequest.SerializeToString,
            response_deserializer=pb.EngineEvent.FromString,
        )

        self._queue = queue.SimpleQueue()
        self._lock = threading.Lock()
        # signalled when the last submit sent from a caller's thread is answered
        self._answered = threading.Condition(self._lock)
        self._queued = 0  # items queued and not yet sent
        self._in_flight = 0  # submits sent from callers' threads, not yet answered
        self._sender: Optional[threading.Thread] = None
        self._closed = False

    # ── calls ──

    def hello(self, frontend_id: int = 0) -> pb.EngineInfo:
        return self._hello(pb.HelloRequest(frontend_id=frontend_id))

    def submit(self, frame: SubmitFrame) -> None:
        """Send ``frame`` to the engine, at once when nothing else is on its way.

        It is encoded here, so objects that cannot be pickled raise in the caller. Once the
        channel is closed, its requests end with an error.
        """
        item = _Submit(frame)
        with self._lock:
            closed = self._closed
            direct = not closed and self._queued == 0 and self._in_flight == 0
            if direct:
                self._in_flight += 1
            elif not closed:
                self._enqueue(item)
        if closed:
            self._on_rejected([(cid, "the engine channel is closed") for cid in item.client_ids])
        elif direct:
            future = self._submit.future(item.data)
            future.add_done_callback(lambda done: self._answer_direct(done, item.client_ids))

    def cancel(self, client_id: int) -> None:
        """Queue the cancellation of a request, after every frame submitted before it."""
        with self._lock:
            if not self._closed:
                self._enqueue(client_id)

    def flush(self, timeout: Optional[float] = None) -> bool:
        """Wait until everything submitted or cancelled before this call has been sent."""
        flush = _Flush()
        with self._lock:
            if self._closed:
                return True
            self._enqueue(flush)
        return flush.done.wait(timeout)

    def steps(
        self,
        *,
        frontend_id: Optional[int] = None,
        partitions: int = 0,
        partition: int = 0,
        timeout: Optional[float] = None,
    ):
        """The Steps stream of the rows this frontend reads, as ``StepFrame``s.

        Returns the gRPC call, which ``cancel()`` ends, and the iterator of its frames. With
        ``timeout``, the stream ends with DEADLINE_EXCEEDED after that many seconds.
        """
        request = pb.StepsRequest(partitions=partitions, partition=partition)
        if frontend_id is not None:
            request.frontend_id = frontend_id
        call = self._steps(request, timeout=timeout, wait_for_ready=True)
        return call, (decode_step_frame(data) for data in call)

    def events(self, timeout: Optional[float] = None):
        """The Events stream: returns the gRPC call and the iterator of its events."""
        call = self._events(pb.EventsRequest(), timeout=timeout, wait_for_ready=True)
        return call, iter(call)

    def control(self, timeout: Optional[float] = None, **command) -> pb.CommandReply:
        """Send one command, e.g. ``control(get_stats=pb.GetStats())``; raises its error reply."""
        reply = self._control(pb.Command(**command), timeout=timeout)
        if reply.WhichOneof("reply") == "error":
            raise EngineCommandError(reply.error)
        return reply

    def control_nowait(self, **command) -> None:
        """Send one command without waiting for its reply; a failure is logged."""
        kind = next(iter(command))

        def done(future: grpc.Future) -> None:
            try:
                reply = future.result()
            except grpc.RpcError as e:
                logger.warning(f"the engine command {kind} failed: {e.details()}")
                return
            if reply.WhichOneof("reply") == "error":
                logger.warning(f"the engine refused {kind}: {reply.error.message}")

        self._control.future(pb.Command(**command)).add_done_callback(done)

    def close(self, timeout: Optional[float] = 5.0) -> None:
        """Send what is queued, then close the channel."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            sender = self._sender
            if sender is not None:
                self._queue.put(_STOP)
        if sender is not None:
            sender.join(timeout)
        with self._lock:
            self._answered.wait_for(lambda: self._in_flight == 0, timeout)
        self._channel.close()

    # ── sending ──

    def _enqueue(self, item) -> None:
        """Queue ``item`` for the sender; the caller holds ``_lock``."""
        if self._sender is None:
            self._sender = threading.Thread(
                target=self._send_loop, daemon=True, name="engine_channel_sender"
            )
            self._sender.start()
        self._queued += 1
        self._queue.put(item)

    def _answer_direct(self, future: grpc.Future, client_ids: list) -> None:
        # in flight until its answer is handled, so what flush() waits for includes it
        try:
            self._acknowledged(future.result())
        except grpc.RpcError as e:
            self._submit_failed(e, client_ids)
        finally:
            with self._lock:
                self._in_flight -= 1
                if self._in_flight == 0:
                    self._answered.notify_all()

    def _send_loop(self) -> None:
        while True:
            items = [self._queue.get()]
            with self._lock:
                # what was sent from callers' threads before these goes first
                self._answered.wait_for(lambda: self._in_flight == 0)
            # with what queued up meanwhile
            while len(items) < self.MAX_BATCH:
                try:
                    items.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            submits, cancels = [], []
            for item in items:
                if isinstance(item, _Submit):
                    if cancels:
                        self._send_cancels(cancels)
                        cancels = []
                    submits.append(item)
                    continue
                if submits:
                    self._send_submits(submits)
                    submits = []
                if isinstance(item, int):
                    cancels.append(item)
                    continue
                if cancels:
                    self._send_cancels(cancels)
                    cancels = []
                if isinstance(item, _Flush):
                    item.done.set()
                elif item is _STOP:
                    return
            if submits:
                self._send_submits(submits)
            if cancels:
                self._send_cancels(cancels)
            # queued until sent, so a submit made meanwhile queues behind these
            with self._lock:
                self._queued -= len(items)

    def _send_submits(self, submits: list) -> None:
        """Send ``submits`` in order: each run of frames that merge as one call."""
        run = []
        for s in submits:
            if s.merges:
                run.append(s)
                continue
            if run:
                self._call_submit(
                    b"".join(r.data for r in run), [c for r in run for c in r.client_ids]
                )
                run = []
            self._call_submit(s.data, s.client_ids)
        if run:
            self._call_submit(b"".join(r.data for r in run), [c for r in run for c in r.client_ids])

    def _call_submit(self, data: bytes, client_ids: list) -> None:
        try:
            ack = self._submit(data)
        except grpc.RpcError as e:
            self._submit_failed(e, client_ids)
            return
        self._acknowledged(ack)

    def _acknowledged(self, ack: pb.SubmitAck) -> None:
        if ack.rejected:
            self._on_rejected([(r.handle, r.error.message) for r in ack.rejected])

    def _submit_failed(self, error: grpc.RpcError, client_ids: list) -> None:
        if error.code() == grpc.StatusCode.INVALID_ARGUMENT:
            # the engine could not read the frame: its requests end with that
            self._on_rejected([(cid, error.details()) for cid in client_ids])
        else:
            self._on_error(error)

    def _send_cancels(self, client_ids: list) -> None:
        try:
            self._cancel(pb.CancelBatch(cancels=[pb.Cancel(handle=cid) for cid in client_ids]))
        except grpc.RpcError as e:
            logger.warning(f"cancelling {len(client_ids)} request(s) failed: {e.details()}")
