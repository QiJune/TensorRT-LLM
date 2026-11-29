# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rank 0's Engine service: the engine contract over gRPC, for the LLM API's frontends.

The service is native (``tensorrt_llm.bindings.internal.engine_service``): gRPC's own threads
serve every call without the GIL. It acknowledges each ``SubmitFrame`` as it arrives and queues
it; one thread here hands the frames and cancellations to the worker in that order, one at a
time and after the engine's intake gate when it has one. A request rank 0 refuses ends with an
error row. Rank 0 publishes each step's rows into lanes, one per frontend or per postprocess
worker, and each Steps stream reads its lane. A few threads here answer Hello and Control.
"""

import contextlib
import json
import pickle  # nosec B403
import threading
import time
import uuid
from typing import TYPE_CHECKING, Callable, Optional

from ..contracts.engine.v1 import engine_pb2 as pb
from ..logger import logger
from . import engine_server
from .request import TruncateKVCacheRequest
from .utils import ErrorResponse, RequestError, get_frontend_id
from .wire import (
    GRPC_MAX_MESSAGE_BYTES,
    StepFrame,
    SubmitFrame,
    encode_disagg_info,
    encode_discovery,
    encode_engine_config,
    encode_kv_capacity,
    encode_kv_events,
    encode_kv_load,
    encode_value,
    error_frame,
)

if TYPE_CHECKING:
    from .base_worker import BaseWorker

# How often a command that waits for stats or KV events looks again.
_POLL_S = 0.1
# The threads that answer Hello and Control calls; a command can wait (stats, a profile's trace).
_CALL_THREADS = 4
# gRPC's status code for a call whose handler raised.
_STATUS_INTERNAL = 13


def _native():
    from ..bindings.internal import engine_service

    return engine_service


def _frame_size(frame: StepFrame) -> int:
    """An upper bound on the bytes of ``frame`` as engine.proto's StepFrame."""
    return (
        len(frame.data)
        + sum(len(buffer) for buffer in frame.buffers or ())
        + 10 * (1 + len(frame.buffers or ()))
    )


class StepLane:
    """One lane of rows: the frames rank 0 publishes into it, for the one stream that reads it.

    It takes what the executor's queues take: a list of ``StepFrame``s and ``ErrorResponse``s, or
    one ``ErrorResponse``. An ErrorResponse becomes a row that ends its request with the error.
    Frames published before a stream opens wait in the lane.
    """

    def __init__(self, server, index: int):
        self._server = server
        self._index = index

    def put(self, items) -> None:
        if not isinstance(items, list):
            items = [items]
        errors = []
        for item in items:
            if isinstance(item, StepFrame):
                self._put(item)
            elif isinstance(item, ErrorResponse):
                errors.append((item.client_id, item.error_msg))
            else:
                raise TypeError(f"a lane takes StepFrames and ErrorResponses, not {type(item)}")
        if errors:
            self._put(error_frame(errors))

    def _put(self, frame: StepFrame) -> None:
        size = _frame_size(frame)
        if size > GRPC_MAX_MESSAGE_BYTES:
            # the rows go, with an error each instead of their outputs
            output = pb.StepOutput.FromString(frame.data)
            message = (
                f"cannot send the response: its step's output takes {size} bytes, "
                f"more than the {GRPC_MAX_MESSAGE_BYTES} a gRPC message holds"
            )
            logger.error(message)
            frame = error_frame([(handle, message) for handle in dict.fromkeys(output.handles)])
        self._server.publish(self._index, frame.data, frame.buffers)


class _Conflict(Exception):
    """A command the engine's state refuses (ERROR_CODE_CONFLICT)."""


@contextlib.contextmanager
def _state_conflicts():
    """Make a RuntimeError of the block a ``_Conflict``.

    The worker's runtime-memory methods raise RuntimeError for a state that does not allow them,
    e.g. sleep while asleep.
    """
    try:
        yield
    except RuntimeError as e:
        raise _Conflict(str(e)) from e


class EngineService:
    """The Engine service of a worker's rank 0, on ``address`` (``unix:<path>`` or host:port).

    ``num_lanes`` lanes: the frontends', or the postprocess workers' with ``postprocess``. Rank 0
    publishes into ``lanes``. ``shutdown_requested`` is set when a frontend sends the shutdown
    command.
    """

    def __init__(
        self,
        worker: "BaseWorker",
        address: str,
        num_lanes: int,
        *,
        postprocess: bool = False,
        intake_gate: Optional[Callable[[], None]] = None,
    ):
        self._worker = worker
        self._intake_gate = intake_gate
        self.shutdown_requested = threading.Event()
        # one request, cancellation or state change reaches the worker at a time
        self._lock = threading.Lock()
        self._profile_lock = threading.Lock()
        self._fatal: Optional[str] = None
        # this run's id, unless OpenEngine discovery gave it one
        self._engine_id = uuid.uuid4().hex
        # how many of what the service received have reached the worker
        self._taken = 0
        self._taken_changed = threading.Condition()
        self._server = _native().GrpcServer(address, num_lanes, postprocess)
        self.lanes = [StepLane(self._server, lane) for lane in range(num_lanes)]
        self._threads = [
            threading.Thread(target=self._intake_loop, daemon=True, name="engine_service_intake")
        ] + [
            threading.Thread(target=self._call_loop, daemon=True, name=f"engine_service_call_{i}")
            for i in range(_CALL_THREADS)
        ]
        for thread in self._threads:
            thread.start()
        logger.info(f"Engine service on {address}")

    def stop(self, grace: Optional[float] = None) -> None:
        """End every stream after the frames already published, then stop the server."""
        self._server.stop(grace or 0.0)
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(timeout=5.0)

    def fatal(self, message: str) -> None:
        """Tell every frontend that the engine cannot go on (EngineEvent.fatal)."""
        if self._fatal is not None:
            return
        self._fatal = message
        event = pb.EngineEvent(fatal=pb.Error(code=pb.ERROR_CODE_ENGINE_DEAD, message=message))
        self._server.fatal(event.SerializeToString())

    def drain(self, timeout: Optional[float] = None) -> bool:
        """Wait until what the service has received so far has reached the worker."""
        received = self._server.received()
        with self._taken_changed:
            return self._taken_changed.wait_for(lambda: self._taken >= received, timeout)

    # ── the worker's side ──

    def _intake_loop(self) -> None:
        native = _native()
        while (items := self._server.take()) is not None:
            for kind, data, objects, handles in items:
                try:
                    if kind == native.CANCEL:
                        self._cancel(pb.CancelBatch.FromString(data))
                    else:
                        self._submit(data, objects, tuple(handles))
                # A failure the worker does not report per request, or a bug: the frame's
                # requests end with it, and the loop goes on with the next frame.
                except Exception as e:
                    logger.error(f"rank 0 failed a frame from a frontend: {e}")
                    for client_id in handles or ():
                        self._worker.return_queue(client_id).put(
                            ErrorResponse(client_id, f"rank 0 failed the request: {e}", client_id)
                        )
            with self._taken_changed:
                self._taken += len(items)
                self._taken_changed.notify_all()

    def _submit(self, data: bytes, objects: list, client_ids: tuple) -> None:
        if self._intake_gate is not None:
            self._intake_gate()
        try:
            frame = SubmitFrame(
                data,
                client_ids,
                [pickle.loads(obj) for obj in objects] or None,  # nosec B301
            )
        # unpickling an object raises whatever rebuilding it raises
        except Exception as e:
            frame = SubmitFrame(data, client_ids, refusal=f"cannot read the frame: {e}")
        # a request rank 0 refuses gets its error as a row
        with self._lock:
            engine_server.submit(self._worker, frame)

    def _call_loop(self) -> None:
        while (call := self._server.next_call()) is not None:
            call_id, method, request = call
            command = None
            try:
                if method == "Hello":
                    reply = self._hello(pb.HelloRequest.FromString(request))
                else:
                    command = pb.Command.FromString(request)
                    reply = self._control(command)
            # the call's failure is its status, whatever the handler raised
            except Exception as e:
                logger.error(f"rank 0 failed {method}: {e}")
                self._server.fail(call_id, _STATUS_INTERNAL, str(e))
                continue
            self._server.reply(call_id, reply.SerializeToString())
            # after the reply: the worker stops the service once it is set
            if command is not None and command.WhichOneof("cmd") == "shutdown":
                self.shutdown_requested.set()

    # ── handlers ──

    def _hello(self, request: pb.HelloRequest) -> pb.EngineInfo:
        from ..version import __version__

        worker = self._worker
        args = worker.llm_args
        info = pb.EngineInfo(build_id=f"tensorrt_llm {__version__}", engine_id=self._engine_id)
        engine = worker.engine
        info.model.is_generation_model = bool(getattr(engine, "is_generation_model", True))
        limits = info.limits
        limits.max_seq_len = getattr(worker, "max_seq_len", None) or 0
        limits.max_num_tokens = getattr(args, "max_num_tokens", None) or 0
        limits.max_batch_size = getattr(args, "max_batch_size", None) or 0
        limits.max_beam_width = getattr(args, "max_beam_width", None) or 0
        mapping = getattr(worker, "mapping", None)
        if mapping is not None:
            info.parallel.tp = mapping.tp_size
            info.parallel.pp = mapping.pp_size
            info.parallel.cp = mapping.cp_size
            info.parallel.ep = mapping.moe_ep_size
            info.parallel.attention_dp = mapping.tp_size if mapping.enable_attention_dp else 1
        encode_engine_config(worker.get_engine_config(), info)
        encode_kv_capacity(worker.fetch_kv_cache_capacity(), info.kv)
        if getattr(engine, "kv_cache_transceiver", None) is not None:
            encode_disagg_info(worker.get_disaggregated_params(), info)
        encode_discovery(worker.fetch_openengine_discovery(), info)
        # as JSON carries them: a stage's metadata can hold enums and the like
        metrics = json.loads(json.dumps(worker.get_startup_metrics(), default=str))
        info.startup.stages.CopyFrom(encode_value(metrics))
        return info

    def _cancel(self, batch: pb.CancelBatch) -> None:
        with self._lock:
            handles = [cancel.handle for cancel in batch.cancels]
            if batch.all:
                frontend = batch.frontend_id if batch.HasField("frontend_id") else None
                handles += [
                    handle
                    for handle in list(self._worker._client_id_to_request_id)
                    if frontend is None or get_frontend_id(handle) == frontend
                ]
            for handle in handles:
                self._worker.abort_request(handle)

    def _control(self, command: pb.Command) -> pb.CommandReply:
        kind = command.WhichOneof("cmd")
        handler = getattr(self, f"_command_{kind}", None)
        if handler is None:
            return pb.CommandReply(
                error=pb.Error(
                    code=pb.ERROR_CODE_UNSUPPORTED, message=f"rank 0 does not serve {kind}"
                )
            )
        try:
            return handler(getattr(command, kind))
        except _Conflict as e:
            code, message = pb.ERROR_CODE_CONFLICT, str(e)
        except (RequestError, ValueError) as e:
            code, message = pb.ERROR_CODE_INVALID_REQUEST, str(e)
        # a command's failure is its reply's error, whatever it raised
        except Exception as e:
            logger.error(f"rank 0 failed {kind}: {e}")
            code, message = pb.ERROR_CODE_INTERNAL, str(e)
        return pb.CommandReply(error=pb.Error(code=code, message=message))

    # ── commands ──

    def _command_get_stats(self, request: pb.GetStats) -> pb.CommandReply:
        worker = self._worker
        deadline = time.monotonic() + request.timeout_ms / 1000
        stats = worker.fetch_stats()
        while not stats and time.monotonic() < deadline:
            time.sleep(_POLL_S)
            stats = worker.fetch_stats()
        return pb.CommandReply(
            stats=pb.Stats(iteration_stats_json=[worker._stats_serializer(s) for s in stats])
        )

    def _command_get_kv_events(self, request: pb.GetKvEvents) -> pb.CommandReply:
        worker = self._worker
        deadline = time.monotonic() + request.timeout_ms / 1000
        events = worker.fetch_kv_cache_events()
        while not events and time.monotonic() < deadline:
            time.sleep(_POLL_S)
            events = worker.fetch_kv_cache_events()
        return pb.CommandReply(kv_events=encode_kv_events(events))

    def _command_get_kv_capacity(self, _) -> pb.CommandReply:
        kv = pb.KvInfo()
        encode_kv_capacity(self._worker.fetch_kv_cache_capacity(), kv)
        return pb.CommandReply(kv_capacity=kv)

    def _command_get_kv_load(self, _) -> pb.CommandReply:
        load = pb.KvLoad()
        encode_kv_load(self._worker.fetch_kv_cache_load(), load)
        return pb.CommandReply(kv_load=load)

    def _command_get_memory_status(self, _) -> pb.CommandReply:
        with _state_conflicts():
            status = self._worker.get_memory_status()
        return pb.CommandReply(
            memory_status=pb.MemoryStatus(state=status["state"], parked_tags=status["parked_tags"])
        )

    def _command_get_memory_report(self, _) -> pb.CommandReply:
        return pb.CommandReply(
            memory_report=pb.MemoryReport(reports=self._worker.get_memory_report())
        )

    def _command_sleep(self, tags: pb.MemoryTags) -> pb.CommandReply:
        with self._lock, _state_conflicts():
            self._worker.sleep(list(tags.tags))
        return pb.CommandReply(ok=pb.Ack())

    def _command_wakeup(self, tags: pb.MemoryTags) -> pb.CommandReply:
        with self._lock, _state_conflicts():
            self._worker.wakeup(list(tags.tags))
        return pb.CommandReply(ok=pb.Ack())

    def _command_start_profile(self, request: pb.StartProfile) -> pb.CommandReply:
        with self._profile_lock:
            self._worker.start_profile(
                output_dir=request.output_dir or None,
                num_steps=request.num_steps or None,
                start_step=request.start_step,
                activities=list(request.activities) or None,
            )
        return pb.CommandReply(ok=pb.Ack())

    def _command_stop_profile(self, _) -> pb.CommandReply:
        # returns once the trace is written
        with self._profile_lock:
            self._worker.stop_profile()
        return pb.CommandReply(ok=pb.Ack())

    def _command_truncate_kv(self, request: pb.TruncateKv) -> pb.CommandReply:
        governor = self._worker.resource_governor_queue
        if governor is None:
            return pb.CommandReply(
                error=pb.Error(
                    code=pb.ERROR_CODE_UNSUPPORTED, message="the resource governor is not enabled"
                )
            )
        # the executor reads only how many tokens the retained messages hold
        governor.put(
            TruncateKVCacheRequest(
                messages_to_retain=range(request.tokens_to_keep), messages=list(request.messages)
            )
        )
        return pb.CommandReply(ok=pb.Ack())

    def _command_get_transceiver_state(self, _) -> pb.CommandReply:
        return pb.CommandReply(transceiver_state=self._worker.get_data_transceiver_state())

    def _command_health(self, _) -> pb.CommandReply:
        error = self._fatal
        if error is None and self._worker.engine is not None:
            loop_error = getattr(self._worker.engine, "_event_loop_error", None)
            error = None if loop_error is None else str(loop_error)
        health = pb.Health(healthy=error is None)
        if error is not None:
            health.fatal.CopyFrom(pb.Error(code=pb.ERROR_CODE_ENGINE_DEAD, message=error))
        return pb.CommandReply(health=health)

    def _command_shutdown(self, _) -> pb.CommandReply:
        # _call_loop sets shutdown_requested once this reply is out
        return pb.CommandReply(ok=pb.Ack())
