# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import atexit
import concurrent.futures
import functools
import json
import os
import shutil
import tempfile
import threading
import time
import weakref
from queue import Empty
from typing import Dict, List, Optional, Union

import grpc
import torch
import zmq

from tensorrt_llm._errors import RuntimeInitError
from tensorrt_llm._startup import _StartupTimer
from tensorrt_llm._startup_errors import (StartupErrorInfo,
                                          is_worker_startup_error,
                                          log_startup_error,
                                          wrap_worker_startup_error)
from tensorrt_llm.logger import logger

from ..._utils import customized_gc_thresholds, mpi_rank, nvtx_range_debug
from ...contracts.engine.v1 import engine_pb2 as pb
from ...executor.ipc import FusedIpcQueue, IpcQueue
from ...executor.mpi_session import (MpiCommSession, MpiPoolSession, MpiSession,
                                     RemoteMpiCommSessionClient,
                                     validate_session_world_size)
from ...executor.request import GenerationRequest, TruncateKVCacheRequest
from ...executor.rpc import RPCClient
from ...executor.rpc.rpc_common import get_unique_ipc_addr
# yapf: disable
from ...executor.utils import (MAX_NUM_FRONTENDS, EngineDeadError,
                               ErrorResponse, PostprocWorkerConfig,
                               RequestError, WorkerCommIpcAddrs,
                               _check_collective_rpc_guard,
                               create_mpi_comm_session, engine_service_addr,
                               get_spawn_proxy_process_env,
                               multi_frontend_result_addr, namespace_client_id,
                               print_alive_threads)
from ...executor.wire import (decode_disagg_info, decode_discovery,
                              decode_engine_config, decode_kv_capacity,
                              decode_kv_events, decode_kv_load, decode_value)
from ...executor.worker import GenerationExecutorWorker, worker_main
from ...executor.worker_process_monitor import (WorkerProcessIdentity,
                                                WorkerProcessMonitor)
# yapf: enable
from ..llm_args import TorchLlmArgs
from ..tracer import enable_llm_tracer, get_tracer
from ..utils import (AsyncQueue, ManagedThread, enable_llm_debug, logger_debug,
                     print_colored)
from . import proto_wire
from .engine_channel import EngineChannel, EngineCommandError
from .executor import GenerationExecutor
from .prompt_tail import PromptTailPolicy
from .result import GenerationResult, IterationResult

__all__ = [
    "GenerationExecutorProxy",
    "GenerationExecutorFrontendProxy",
]


def _command_wait(timeout: Optional[float]) -> tuple:
    """A command's client deadline and the engine's wait in ms, for a wait of ``timeout`` seconds.

    The deadline allows transport overhead beyond the engine's wait, and bounds the client even
    if the engine never replies.
    """
    if timeout is None:
        return None, 0
    return timeout + 1.0, int(timeout * 1000)


class _ResourceGovernorQueue:
    """The resource governor's queue, as serve uses it.

    Each request it takes is the engine's truncate_kv command.
    """

    def __init__(self, engine: EngineChannel):
        self._engine = engine

    def put(self, request: TruncateKVCacheRequest) -> None:
        # the serve event loop puts: it does not wait for the engine's reply
        self._engine.control_nowait(truncate_kv=pb.TruncateKv(
            messages=request.messages,
            tokens_to_keep=len(request.messages_to_retain)))


class GenerationExecutorProxy(GenerationExecutor):
    READY_SIGNAL = b"READY"
    WORKER_PROCESS_IDENTITIES_SIGNAL = b"WORKER_PROCESS_IDENTITIES"
    # The connection to rank 0's Engine service, once rank 0 is ready, and
    # what the engine said of itself (Hello).
    _engine: Optional[EngineChannel] = None
    _engine_info: Optional[pb.EngineInfo] = None
    # The Steps stream of this frontend's rows; None with postprocess workers,
    # which read the rows and push their outputs to ``result_queue``.
    _steps_call = None
    _steps_frames = None
    # Where the rank-0 worker serves the Engine service (a Unix socket in it).
    _engine_dir: Optional[str] = None
    # Total wait for the worker futures in an orderly shutdown. Generous
    # enough for the teardown of a large engine.
    _WORKER_SHUTDOWN_TIMEOUT_S = 180.0
    # Set from gen_prompt_tail_tokens; None sends full prompts.
    _prompt_tail: Optional[PromptTailPolicy] = None

    def __init__(
        self,
        worker_kwargs: dict,
        model_world_size: int = 1,
        mpi_session: Optional[MpiSession] = None,
        *,
        worker_cls: type = GenerationExecutorWorker,
        postproc_worker_config: Optional[PostprocWorkerConfig] = None,
        is_llm_executor: Optional[bool] = None,
    ) -> None:
        proxy_start = time.perf_counter()
        logger.info(f"[startup][pid={os.getpid()}] executor_proxy: start")
        postproc_worker_config = postproc_worker_config or PostprocWorkerConfig(
        )
        super().__init__(
            num_postprocess_workers=postproc_worker_config.
            num_postprocess_workers,
            postprocess_tokenizer_dir=postproc_worker_config.
            postprocess_tokenizer_dir,
            is_llm_executor=is_llm_executor,
        )

        self.workers_started = False
        self.worker_cls = worker_cls

        mpi_process_pre_spawned: bool = get_spawn_proxy_process_env()
        self._owns_mpi_session = mpi_session is None

        with _StartupTimer("mpi_session_setup"):
            if mpi_session is None:
                if mpi_process_pre_spawned:
                    logger_debug('create comm session ...\n', "yellow")
                    self.mpi_session = create_mpi_comm_session(model_world_size)
                else:
                    logger_debug('create pool session ...\n', "yellow")
                    self.mpi_session = MpiPoolSession(
                        n_workers=model_world_size)
            else:
                # submit() launches one worker task per pool worker, so an
                # external session must match the model's world size exactly;
                # fail loudly instead of starting the wrong number of executors.
                validate_session_world_size(mpi_session, model_world_size)
                logger_debug('using external mpi session ...\n', "yellow")
                self.mpi_session = mpi_session

        if isinstance(self.mpi_session,
                      (MpiCommSession, RemoteMpiCommSessionClient)):
            print_colored(
                f"rank {mpi_rank()} using MpiCommSession to bind to external MPI processes\n",
                "yellow")
        else:
            print_colored(
                f"rank {mpi_rank()} using MpiPoolSession to spawn MPI processes\n",
                "yellow")

        self._results: Dict[int, GenerationResult] = {}
        # Sticky engine-dead flag: once a worker death is recorded, pending and
        # new requests fail fast with EngineDeadError instead of blocking on a
        # response queue whose producer is gone.
        self._engine_dead = False

        self.model_world_size = model_world_size

        _llm_args = worker_kwargs.get("llm_args", None)
        self.garbage_collection_gen0_threshold = _llm_args.garbage_collection_gen0_threshold if _llm_args is not None else None
        self._enable_resource_governor = bool(
            getattr(_llm_args, "enable_resource_governor", False))
        prompt_tail = (_llm_args.gen_prompt_tail_tokens if isinstance(
            _llm_args, TorchLlmArgs) else None)
        if prompt_tail:
            self._prompt_tail = PromptTailPolicy(prompt_tail)
            logger.info(f"prompt tail trimming on, tail={prompt_tail}")

        # Multi-frontend serving: this launcher proxy owns the shared ipc
        # dir + HMAC key for the frontends' result lanes, which postprocess
        # workers push to (_setup_queues); trtllm-serve hands them and the
        # Engine service's address to the attached frontends via
        # multi_frontend_attach_info().
        self._num_frontends = (_llm_args.num_serve_frontends
                               if _llm_args is not None else 1)
        self._multi_frontend_ipc_dir: Optional[str] = None
        self._multi_frontend_hmac: Optional[bytes] = None
        if self._num_frontends > 1:
            if self._enable_resource_governor:
                raise ValueError(
                    "Multi-frontend serving does not support "
                    "enable_resource_governor: the resource-governor signal "
                    "only reaches the launcher frontend.")
            self._multi_frontend_ipc_dir = tempfile.mkdtemp(
                prefix="trtllm_frontends_")
            self._multi_frontend_hmac = os.urandom(32)
        # A private directory: whoever can reach the socket can submit work.
        self._engine_dir = tempfile.mkdtemp(prefix="trtllm_engine_")
        self.engine_addr = engine_service_addr(self._engine_dir)

        # Generate RPC address and key for collective_rpc's other methods
        self.rpc_addr = get_unique_ipc_addr()
        self.hmac_key = os.urandom(32)

        worker_kwargs = dict(**worker_kwargs,
                             worker_queues=self._setup_queues(),
                             postproc_worker_config=postproc_worker_config,
                             is_llm_executor=False,
                             rpc_addr=self.rpc_addr,
                             hmac_key=self.hmac_key)

        if "log_level" not in worker_kwargs:
            worker_kwargs["log_level"] = logger.level

        self.dispatch_result_thread: Optional[ManagedThread] = None
        self.rpc_client: Optional[RPCClient] = None
        self._worker_process_monitor = WorkerProcessMonitor()
        logger.info(
            f"[startup][pid={os.getpid()}] executor_proxy/pre_worker_setup: "
            f"done in {time.perf_counter() - proxy_start:.3f}s (includes mpi_session_setup)"
        )
        self._start_executor_workers(worker_kwargs)
        logger.info(
            f"[startup][pid={os.getpid()}] executor_proxy/workers_ready: "
            f"elapsed={time.perf_counter() - proxy_start:.3f}s")

        # Create RPC client after workers are started (worker starts RPC server)
        self.rpc_client = RPCClient(self.rpc_addr, hmac_key=self.hmac_key)
        try:
            self._connect_engine(frontend_id=0)
        except (ConnectionError, grpc.RpcError) as e:
            self._fail_initialization(
                RuntimeInitError(
                    f"cannot connect to the Engine service at {self.engine_addr}"
                ), e)

        # Event used to wake the error monitor thread for a clean shutdown
        # instead of polling with sleep loops.
        self._shutdown_event = threading.Event()

        # Start a background thread that monitors for fatal errors (e.g. MPI
        # worker crash) and triggers shutdown even when no health checks or
        # generate() calls are in flight.
        self._error_monitor_thread = threading.Thread(
            target=self._error_monitor_loop,
            daemon=True,
            name="proxy_error_monitor")
        self._error_monitor_thread.start()

        # MPI registers its joiner using threading._register_atexit if possible.
        # These functions run before atexit.register, so to avoid deadlock,
        # we have to notify workers to exit before MPI starts to wait them.
        try:
            threading._register_atexit(  # type: ignore[attr-defined]
                self.pre_shutdown)
        except AttributeError:
            atexit.register(self.pre_shutdown)

    def _check_mpi_futures(self) -> bool:
        """Check if any MPI worker future has completed (crashed/exited).

        If a dead worker is found, records the fatal error and calls
        ``pre_shutdown()``.

        Returns:
            True if a dead worker was detected.
        """
        if not hasattr(self, 'mpi_futures') or not self.mpi_futures:
            return False
        for f in self.mpi_futures:
            if f.done():
                exc = f.exception() if not f.cancelled() else None
                error = exc or RuntimeError("MPI worker exited unexpectedly")
                self._set_fatal_error(error)
                if not self.doing_shutdown:
                    self.pre_shutdown()
                return True
        return False

    def _check_mpi_workers(self) -> bool:
        """Check OS process handles and MPI futures for worker death."""
        dead_worker = self._worker_process_monitor.find_dead_worker()
        if dead_worker is not None:
            self._set_fatal_error(
                RuntimeError("MPI worker rank "
                             f"{dead_worker.rank} (pid {dead_worker.pid}) "
                             "exited unexpectedly"))
            if not self.doing_shutdown:
                self.pre_shutdown()
            return True
        return self._check_mpi_futures()

    def _drain_error_queue(self) -> bool:
        """Drain all queued errors, skipping per-request errors.

        Sets ``_fatal_error`` and calls ``pre_shutdown()`` on the first
        system-level error found.

        Returns:
            True if any items were drained from the queue.
        """
        drained = False
        while True:
            try:
                e = self._error_queue.get_nowait()
                self._error_queue.task_done()
                drained = True
                if isinstance(e, (str, RequestError)):
                    continue
                self._set_fatal_error(e)
                if not self.doing_shutdown:
                    self.pre_shutdown()
                break
            except Empty:
                break
        return drained

    def check_health(self) -> bool:
        """Check executor health including MPI worker liveness.

        Inlines the base ``check_health()`` logic instead of calling
        ``super().check_health()`` so that fatal queue items trigger
        ``pre_shutdown()`` (non-blocking) rather than ``shutdown()``
        (which blocks on ``f.result()`` for surviving MPI workers).

        Returns:
            True if the executor and all MPI workers are healthy.
        """
        if self.doing_shutdown or self._fatal_error is not None:
            return False

        if self._drain_error_queue():
            return self._fatal_error is None and not self.doing_shutdown

        if self._check_mpi_workers():
            return False

        return True

    def _set_fatal_error(self, error: BaseException) -> None:
        """Record the fatal error, then unblock every pending request.

        Extends the base behavior so that the instant a worker death is
        recorded (from the error monitor, a health check, or a crashed future),
        all pending GenerationResults fail fast with EngineDeadError rather than
        blocking forever on a response queue whose producer is gone.
        """
        super()._set_fatal_error(error)
        self._mark_engine_dead(error)

    def _mark_engine_dead(self, error: Optional[BaseException] = None) -> None:
        """Set the sticky flag and push EngineDeadError onto pending results."""
        if self._engine_dead:
            return
        self._engine_dead = True
        dead_error = EngineDeadError(error)
        # Snapshot to avoid mutation-during-iteration; best-effort per result.
        # Use put() (not put_nowait()) so the async _SyncQueue path also wakes
        # the awaiting event loop, not just the sync Queue path.
        for result in list(self._results.values()):
            try:
                result.queue.put(dead_error)
            except Exception:  # noqa: BLE001 - a full/closed queue must not stop the sweep
                pass
        # Release the session's exit joins here, not at teardown: interpreter
        # exit joins non-daemon threads before any teardown code runs, so a
        # wedged pool manager thread must be deregistered while user code is
        # still alive. Non-destructive, hence safe for unowned sessions.
        release = getattr(getattr(self, 'mpi_session', None),
                          'release_exit_joins', None)
        if release is not None:
            try:
                release()
            except Exception as e:  # noqa: BLE001 - best-effort cleanup
                logger.debug(
                    f"MPI session exit-join release failed (ignored): {e!r}")

    def _handle_worker_death(self, error: BaseException) -> None:
        """Event-driven worker-death handler.

        Runs from the MPI future's done-callback thread the instant a worker
        process exits. Enqueues the error for the monitor loop to record (which
        drives pre_shutdown) and immediately broadcasts EngineDeadError to
        pending requests, so they fail fast without waiting for the next poll
        tick. Propagation is therefore no longer gated by the poll interval.
        """
        self._error_queue.put_nowait(error)
        self._mark_engine_dead(error)

    def _check_remote_worker_death(self) -> bool:
        """Poll a remote (pre-spawned) MPI session for forwarded worker deaths.

        Under ``TLLM_SPAWN_PROXY_PROCESS=1`` / ``trtllm-llmapi-launch`` the
        session is a ``RemoteMpiCommSessionClient`` whose ``submit()`` returns
        no futures, so the ``mpi_done_callback`` path never fires and
        ``_check_mpi_futures()`` has nothing to watch. The remote server
        forwards worker exceptions over its control socket instead
        (``RemoteWorkerDeath``); surface them here into the same fast-death
        path so this deployment mode gets identical EngineDeadError behavior.

        Returns:
            True if a dead worker was detected.
        """
        check = getattr(self.mpi_session, "check_worker_error", None)
        if check is None:
            return False
        try:
            error = check()
        except Exception as exc:  # noqa: BLE001 - monitor must not die
            logger.debug(f"check_worker_error failed (ignored): {exc!r}")
            return False
        if error is None:
            return False
        logger.error(f"Remote MPI worker death reported: {error!r}")
        self._handle_worker_death(error)
        self._set_fatal_error(error)
        if not self.doing_shutdown:
            self.pre_shutdown()
        return True

    def _error_monitor_loop(self) -> None:
        """Background thread that reaps a dead engine and drives pre_shutdown.

        Checks local MPI worker process handles and futures, remote-session
        worker-death notifications, and the error queue using the shared
        ``_check_mpi_workers()``, ``_check_remote_worker_death()`` and
        ``_drain_error_queue()`` helpers.

        Propagation to pending requests is event-driven via
        ``_handle_worker_death`` (the MPI future done-callback) where futures
        exist; for remote sessions it is bounded by this loop's poll interval.
        Uses ``_shutdown_event`` for clean wakeup instead of a sleep loop, so
        shutdown is immediate.
        """
        while not self.doing_shutdown and self._fatal_error is None:
            try:
                if self._check_mpi_workers():
                    logger.error("Error monitor: MPI worker crash detected, "
                                 "shutting down")
                    return

                if self._check_remote_worker_death():
                    logger.error(
                        "Error monitor: remote MPI worker death detected, "
                        "shutting down")
                    return

                self._drain_error_queue()
                if self._fatal_error is not None:
                    return
            except Exception as exc:
                logger.debug(f"Error monitor: unexpected exception (ignored): "
                             f"{exc!r}")

            # Backstop poll only; the latency-sensitive propagation path is
            # event-driven (see _handle_worker_death), so a coarse interval is
            # fine. Wakes immediately if _shutdown_event is set.
            self._shutdown_event.wait(timeout=5.0)

    def _setup_queues(self) -> WorkerCommIpcAddrs:
        """The startup status queue, and the result lanes postprocess workers push to.

        Without postprocess workers, the rows come on the Engine service's
        Steps stream and the frontend has no result queue.
        """
        postproc_result_addrs = None
        self.result_queue = None
        if self.postproc_config.enabled:
            if self._num_frontends > 1:
                # Each frontend (incl. this launcher, frontend 0) binds its
                # own result lane (PULL), which every postprocess worker
                # PUSH-connects to.
                ipc_dir = self._multi_frontend_ipc_dir
                hmac_key = self._multi_frontend_hmac
                postproc_result_addrs = [
                    (multi_frontend_result_addr(ipc_dir, i), hmac_key)
                    for i in range(self._num_frontends)
                ]
                address = postproc_result_addrs[0]
            else:
                address = None
            self.result_queue = FusedIpcQueue(address,
                                              is_server=True,
                                              fuse_message=False,
                                              socket_type=zmq.PULL,
                                              name="proxy_result_queue")
            if postproc_result_addrs is None:
                postproc_result_addrs = [self.result_queue.address]
        self.worker_init_status_queue = IpcQueue(
            is_server=True,
            socket_type=zmq.ROUTER,
            name="worker_init_status_queue")
        return WorkerCommIpcAddrs(
            engine_addr=self.engine_addr,
            worker_init_status_queue_addr=self.worker_init_status_queue.address,
            num_frontends=self._num_frontends,
            postproc_result_addrs=postproc_result_addrs,
        )

    def _connect_engine(self, frontend_id: int) -> None:
        """Connect to the Engine service and open this frontend's Steps stream."""
        self._engine = EngineChannel(self.engine_addr,
                                     on_rejected=self._deliver_errors,
                                     on_error=self._error_queue.put_nowait)
        info = self._engine_info = self._engine.hello(frontend_id)
        logger.info(f"Connected to the Engine service at {self.engine_addr}: "
                    f"{info.engine_id} {info.build_id}")
        if not self.postproc_config.enabled:
            self._steps_call, self._steps_frames = self._engine.steps(
                frontend_id=frontend_id)
        _, events = self._engine.events()
        threading.Thread(target=self._watch_engine,
                         args=(events, ),
                         daemon=True,
                         name="proxy_engine_events").start()

    def _watch_engine(self, events) -> None:
        """Record the engine's fatal error (EngineEvent.fatal) as its death."""
        try:
            for event in events:
                if event.WhichOneof("event") == "fatal":
                    self._handle_worker_death(RuntimeError(event.fatal.message))
                    return
        except grpc.RpcError:
            # the service stopped, at shutdown or with the engine, whose
            # death the Steps stream reports
            return

    def multi_frontend_attach_info(self) -> Optional[dict]:
        """The attach payload consumed by attached serving frontends.

        See GenerationExecutorFrontendProxy and commands/serve.py. Returns
        None unless multi-frontend mode is active.
        """
        if self._num_frontends <= 1:
            return None
        ipc_dir = self._multi_frontend_ipc_dir
        hmac_key = self._multi_frontend_hmac
        return {
            "mode":
            "classic",
            "engine_addr":
            self.engine_addr,
            "num_frontends":
            self._num_frontends,
            # With postprocess workers: the frontends' result lanes, which
            # the workers push their outputs to.
            "result_addrs": [
                multi_frontend_result_addr(ipc_dir, i)
                for i in range(self._num_frontends)
            ],
            "hmac_key":
            hmac_key.hex(),
            # Attached frontends must apply the same collective_rpc guard
            # as the launcher (see _check_collective_rpc_guard).
            "model_world_size":
            self.model_world_size,
            # The rank-0 worker's RPC endpoint, for collective_rpc's other
            # methods (ROUTER socket, natively multi-client).
            "rpc_addr":
            self.rpc_addr,
            "rpc_hmac_key":
            self.hmac_key.hex(),
            "prompt_tail_tokens":
            self._prompt_tail.tail if self._prompt_tail is not None else 0,
        }

    @property
    def resource_governor_queue(self):
        if not self._enable_resource_governor or self._engine is None:
            return None
        return _ResourceGovernorQueue(self._engine)

    def abort_request(self, request_id: int) -> None:
        """Abort a request: the engine cancels it after every request submitted before.

        Args:
            request_id (int): The id of the request to abort.
        """
        # NOTE, the request may take a while to be cancelled in the worker and
        # send back a finished result.
        if self._engine is not None:
            self._engine.cancel(request_id)

    # Per-call timeouts for the engine's profile commands. The stop path can
    # take up to 30s because PyExecutor.stop_profile itself polls
    # ``_profile_enabled`` for that long while the executor loop flushes the
    # chrome trace; we add a small safety margin.
    _START_PROFILE_TIMEOUT_S = 60.0
    _STOP_PROFILE_TIMEOUT_S = 35.0

    def _profile_command(self, kind: str, timeout: float, **command) -> None:
        """Send a profile command and wait for the engine's reply.

        A rejection (e.g. a profile window already active or pending) raises
        ``RuntimeError``, which the HTTP layer maps to 409. On a timeout we
        log a warning and return: the chrome trace may still be flushing on
        the backend, but blocking the caller indefinitely is worse than a
        possibly-stale 200.
        """
        if self.doing_shutdown or self._engine is None:
            raise RuntimeError(
                f"{kind}_profile: the executor proxy is shutting down or "
                "already shut down; profile control is unavailable.")
        try:
            # an EngineCommandError is a RuntimeError
            self._engine.control(timeout=timeout, **command)
        except grpc.RpcError as e:
            if e.code() != grpc.StatusCode.DEADLINE_EXCEEDED:
                raise
            logger.warning(
                f"{kind}_profile: timed out waiting for the engine after "
                f"{timeout:.1f}s. The chrome trace may not be on disk yet.")

    def start_profile(self,
                      output_dir=None,
                      num_steps=None,
                      start_step: int = 0,
                      activities=None) -> None:
        """Start runtime profiling on rank 0.

        Blocks until the engine has processed the command, then raises
        ``RuntimeError`` if ``PyExecutor`` rejected the start (e.g. a profile
        window is already active or pending) so the HTTP /start_profile
        endpoint can return 409.
        """
        self._profile_command("start",
                              self._START_PROFILE_TIMEOUT_S,
                              start_profile=pb.StartProfile(
                                  output_dir=output_dir or "",
                                  num_steps=num_steps or 0,
                                  start_step=start_step,
                                  activities=activities or ()))

    def stop_profile(self) -> None:
        """Stop runtime profiling on rank 0.

        Blocks until the engine has finished flushing the chrome trace, so
        HTTP callers can read the trace file as soon as /stop_profile
        returns 200, as in the in-process and RPC-proxy paths.
        """
        self._profile_command("stop",
                              self._STOP_PROFILE_TIMEOUT_S,
                              stop_profile=pb.Empty())

    def _deliver(self, items) -> None:
        """Hand rows, postprocess outputs and errors to their results."""
        try:
            proto_wire.deliver(items, self._results, instant="IPC.get")
        except AsyncQueue.EventLoopShutdownError:
            logger.warning(
                "proxy.py: EventLoopShutdownError because event loop is not running"
            )

    def _deliver_errors(self, errors: list) -> None:
        """End requests with errors: (client id, message) pairs."""
        self._deliver([
            ErrorResponse(client_id, message, client_id)
            for client_id, message in errors
        ])

    def dispatch_result_task(self) -> bool:
        if self._steps_frames is not None:
            try:
                frame = next(self._steps_frames)
            except StopIteration:
                return False  # rank 0 stopped its service
            except grpc.RpcError as e:
                if self.doing_shutdown or e.code() == grpc.StatusCode.CANCELLED:
                    return False
                raise
            self._deliver(proto_wire.decode(frame, self._results))
            return True

        # postprocess workers' outputs and errors
        if (res := self.result_queue.get()) is None:
            return False  # shutdown the thread
        res = res if isinstance(res, list) else [res]
        if None in res:
            self._deliver(res[:res.index(None)])
            return False
        self._deliver(res)
        return True  # success

    def _start_dispatch_threads(self):
        if self.dispatch_result_thread is None:

            self.dispatch_result_thread = ManagedThread(
                weakref.WeakMethod(self.dispatch_result_task),
                error_queue=self._error_queue,
                name="proxy_dispatch_result_thread",
                context=customized_gc_thresholds(
                    self.garbage_collection_gen0_threshold),
            )

            self.dispatch_result_thread.start()

        self._handle_background_error()

    def _abort_owned_session(self, reason: BaseException) -> None:
        """Force the worker world down, but only if this proxy created it.

        An externally owned (shared) session must stay alive for its owner to
        tear down.
        """
        if self._owns_mpi_session:
            self.mpi_session.shutdown_abort(reason=reason)

    def _fail_initialization(self,
                             error: BaseException,
                             cause: Optional[BaseException] = None):
        """Ordered teardown for every initialization-failure path.

        Abort strictly before marking: shutdown_abort() escalates to
        MPI_Abort only if its own blocking shutdown() overruns the grace
        period, and _mark_engine_dead() -> release_exit_joins() marks the
        pool dead, which forces that shutdown() non-blocking. Marking first
        would defang the abort and leave wedged ranks holding their weights.
        Every initialization failure must come through here so the ordering
        cannot be violated from a side entrance. Marking runs even if the
        abort itself raises, so the engine-dead bookkeeping (and the original
        initialization error) cannot be lost to a teardown failure.
        """
        # The abort can end this process (MPI_Abort) before the error reaches
        # the LLM boundary, so the classified hint is logged first.
        error.__cause__ = cause
        log_startup_error(error, "LLM initialization failed")
        root_cause = cause if cause is not None else error
        try:
            self._abort_owned_session(root_cause)
        except Exception as abort_error:  # noqa: BLE001 - teardown must not mask the init failure
            logger.error(f"Session abort failed during initialization "
                         f"teardown (continuing): {abort_error!r}")
        finally:
            self._set_fatal_error(root_cause)
            if not self.doing_shutdown:
                self.pre_shutdown()
        raise error from cause

    def _detect_worker_death_during_init(self) -> Optional[BaseException]:
        """Detect a worker death without recording or tearing anything down.

        The runtime checks (_check_mpi_workers, _check_remote_worker_death)
        mark the engine dead as a side effect of detection, and marking
        before the abort would defang it (see _fail_initialization), so the
        init wait loop needs detection kept separate from handling.
        """
        dead_worker = self._worker_process_monitor.find_dead_worker()
        if dead_worker is not None:
            return RuntimeInitError(
                f"MPI worker rank {dead_worker.rank} (pid {dead_worker.pid}) "
                "exited unexpectedly",
                reason="worker_died")
        for fut in self.mpi_futures:
            if fut.done():
                # exception() raises CancelledError on a cancelled future,
                # which would escape the init wait loop without the ordered
                # teardown; a cancelled worker future still means this rank
                # can never come up, so report it as a death instead.
                exc = fut.exception() if not fut.cancelled() else None
                return exc or RuntimeInitError("MPI worker exited unexpectedly",
                                               reason="worker_died")
        check = getattr(self.mpi_session, "check_worker_error", None)
        if check is None:
            return None
        try:
            return check()
        except Exception as exc:  # noqa: BLE001 - detection must not die
            logger.debug(f"check_worker_error failed (ignored): {exc!r}")
            return None

    def _start_executor_workers(self, worker_kwargs):

        self_ref = weakref.ref(self)

        def mpi_done_callback(future: concurrent.futures.Future):
            # This is called when the MPI worker is done, so future.exception()
            # will not block.
            if future.exception() is not None:
                if self_ := self_ref():
                    self_._handle_worker_death(future.exception())

        tracer_init_kwargs = get_tracer().init_kwargs if enable_llm_tracer(
        ) else None
        # Only the architectures a worker cannot find for itself, and only as
        # module names. Built-ins come from the worker's own static index, and
        # naming a module rather than sending the class keeps the worker's zoo
        # lazy -- a class in this payload would be resolved while unpickling,
        # importing its module in every worker whether or not it is ever used.
        from tensorrt_llm._torch.models.modeling_utils import \
            export_external_model_modules
        torch.cuda.Stream()

        # Strip the tokenizer from worker_kwargs to avoid MPI pickle failures.
        # Tokenizers using trust_remote_code=True reference classes in the
        # dynamic 'transformers_modules' namespace that cannot be deserialized
        # on remote MPI worker nodes.  The tokenizer is not needed by workers
        # (it is only consumed by the proxy / rank-0 leader).
        mpi_worker_kwargs = {
            k: v
            for k, v in worker_kwargs.items() if k != 'tokenizer'
        }
        worker_process_identities_signal = (
            self.WORKER_PROCESS_IDENTITIES_SIGNAL
            if self._can_monitor_worker_processes() else None)

        with _StartupTimer("worker_submit_to_ready") as startup_timer:
            with startup_timer.phase("worker_submit"):
                self.mpi_futures = self.mpi_session.submit(
                    worker_main,
                    **mpi_worker_kwargs,
                    worker_cls=self.worker_cls,
                    tracer_init_kwargs=tracer_init_kwargs,
                    _torch_external_model_modules=export_external_model_modules(
                    ),
                    ready_signal=GenerationExecutorProxy.READY_SIGNAL,
                    worker_process_identities_signal=
                    worker_process_identities_signal,
                )

            self.workers_started = True

            with startup_timer.phase("worker_initialization_wait"):
                status = self._wait_for_executor_workers_ready()

            ready_signal, error_trace = status[:2]
            if ready_signal != GenerationExecutorProxy.READY_SIGNAL:
                logger.error(
                    f"Executor worker initialization error: {error_trace}")
                # The worker classified the error before pickling dropped its
                # cause chain; carry that onto the error raised here.
                info = status[2] if len(status) > 2 and isinstance(
                    status[2], StartupErrorInfo) else None
                self._fail_initialization(
                    wrap_worker_startup_error("Executor worker returned error",
                                              info), ready_signal)

        # Register the fast-death callback only after the world reported
        # ready: on an already-completed future, add_done_callback() runs the
        # callback synchronously right here, and _handle_worker_death ->
        # _mark_engine_dead() would mark the pool dead BEFORE
        # _fail_initialization's abort, defanging the MPI_Abort escalation.
        # Until this point _detect_worker_death_during_init() covers worker
        # deaths.
        for fut in self.mpi_futures:
            fut.add_done_callback(mpi_done_callback)

    def _wait_for_executor_workers_ready(self) -> tuple:
        """Wait for worker readiness while monitoring published processes."""
        worker_processes_registered = False

        while True:
            if self.worker_init_status_queue.poll(1):
                status = self.worker_init_status_queue.get()
                # Send ACK to the worker
                self.worker_init_status_queue.put("ACK")
                logger.info("get signal from executor worker")

                signal = status[0]
                if signal == self.WORKER_PROCESS_IDENTITIES_SIGNAL:
                    if len(status) != 3:
                        raise RuntimeError(
                            "Executor worker returned invalid process identities"
                        )
                    self._register_worker_processes(status)
                    worker_processes_registered = True
                    continue

                # Backward compatibility for workers that only publish their
                # identities together with READY.
                if (signal == self.READY_SIGNAL
                        and not worker_processes_registered):
                    self._register_worker_processes(status)
                return status

            death = self._detect_worker_death_during_init()
            if death is not None:
                # A non-leader rank that fails here has no status queue, so its
                # peers stay blocked in the init collective still holding their
                # share of the weights. Raising alone leaks them until job end
                # and makes the next blocking shutdown() hang instead of
                # reporting this failure.
                if is_worker_startup_error(death):
                    # The rank raised its classified error, which already names
                    # the rank, stage and root cause.
                    self._fail_initialization(death)
                message = f"Executor worker died during initialization: {death}"
                logger.error(message)
                self._fail_initialization(RuntimeError(message), death)
            self._handle_background_error()

    def _register_worker_processes(self, status: tuple) -> None:
        """Register identities returned by locally spawned MPI workers.

        Test session reuse replaces this module's ``MpiPoolSession`` class
        reference with a factory, so identify pool-backed sessions by excluding
        the external communication session types.
        """
        if self._can_monitor_worker_processes() and len(status) == 3:
            worker_process_identities: List[WorkerProcessIdentity] = status[2]
            self._worker_process_monitor.register(worker_process_identities)

    def _can_monitor_worker_processes(self) -> bool:
        """Return whether the session uses locally spawned MPI workers."""
        return not isinstance(
            self.mpi_session,
            (MpiCommSession, RemoteMpiCommSessionClient),
        )

    def _abort_all_requests(self):
        # The results can be finished during this loop, so self._results may be changed.
        for result in list(self._results.values()):
            result.abort()

    def pre_shutdown(self):
        if not self.workers_started:
            return
        logger_debug('Proxy.pre_shutdown...\n', "yellow")

        if self.doing_shutdown:
            return
        else:
            self.doing_shutdown = True

        self._worker_process_monitor.close()

        # Wake the error monitor thread immediately so it exits cleanly
        if hasattr(self, '_shutdown_event'):
            self._shutdown_event.set()

        self._abort_all_requests()

        # Ask surviving workers to quit, after the cancellations above. Send
        # the shutdown command when:
        #   (a) ``mpi_futures`` is empty -- the
        #       ``RemoteMpiCommSessionClient`` case where workers run in a
        #       separate ``mgmn_leader_node`` process (used by
        #       ``trtllm-llmapi-launch``) and ``submit()`` returns ``[]``.
        #   (b) at least one tracked worker future is still alive (covers
        #       the in-process ``MpiPoolSession`` / ``MpiCommSession`` cases
        #       and the partial-crash scenario where some workers exited
        #       early).
        if self._engine is not None:
            self._engine.flush(timeout=5.0)
            if not self.mpi_futures or any(not f.done()
                                           for f in self.mpi_futures):
                try:
                    self._engine.control(timeout=10.0, shutdown=pb.Empty())
                except grpc.RpcError as e:
                    logger.warning(
                        f"the engine did not take the shutdown command: {e}")

    def _send_request(self, request: GenerationRequest) -> None:
        """Send a request to the engine.

        The frame is encoded here, on the caller's thread, so the engine
        receives the request as it is now, and one whose objects cannot be
        pickled raises here. A request the frontend refuses on sight ends
        with its error without reaching the engine.
        """
        if self._engine is None:
            raise RuntimeError(
                "the executor proxy is shut down: it takes no more requests")
        frame = proto_wire.encode(request, self.postproc_config.enabled)
        if not proto_wire.refuse(frame, self._results):
            self._engine.submit(frame)

    def _get_next_client_id(self) -> int:
        client_id = super()._get_next_client_id()
        if self._num_frontends > 1:
            # Frontend 0 follows the same namespace rule as attached frontends
            # so a long-lived counter can never bleed into the frontend-id
            # bits (a no-op re-encode until the counter wraps).
            client_id = namespace_client_id(0, client_id)
        return client_id

    def _cleanup_multi_frontend_ipc_dir(self):
        """Remove the launcher-owned multi-frontend ipc directory.

        Unlinking ipc socket paths does not disturb established zmq
        connections; it only prevents new connects.
        """
        ipc_dir = getattr(self, "_multi_frontend_ipc_dir", None)
        if ipc_dir is not None:
            shutil.rmtree(ipc_dir, ignore_errors=True)
            self._multi_frontend_ipc_dir = None

    def _cleanup_engine_dir(self):
        if self._engine_dir is not None:
            shutil.rmtree(self._engine_dir, ignore_errors=True)
            self._engine_dir = None

    def shutdown(self):
        if not self.workers_started:
            self._cleanup_multi_frontend_ipc_dir()
            self._cleanup_engine_dir()
            return

        if not self.doing_shutdown:
            self.pre_shutdown()

        logger_debug('Proxy.shutdown...\n', "yellow")

        # An abruptly-killed worker world (MPI_Abort, SIGKILL, OOM) never
        # completes its mpi4py futures: give them one short collective grace
        # instead of blocking on each, and skip the ones still pending.
        if self._engine_dead:
            concurrent.futures.wait(self.mpi_futures, timeout=5.0)
        else:
            # A worker that dies *after* delivering its results (e.g. a segfault
            # in its own teardown) queues no error, so _engine_dead is still
            # False. Bound the wait with one deadline shared by all futures so
            # that cannot wedge shutdown; pre_shutdown has already asked the
            # workers to quit.
            _, pending = concurrent.futures.wait(
                self.mpi_futures, timeout=self._WORKER_SHUTDOWN_TIMEOUT_S)
            if pending:
                stuck = [
                    i for i, f in enumerate(self.mpi_futures) if f in pending
                ]
                logger.warning(
                    f"MPI worker future(s) {stuck} did not complete within "
                    f"{self._WORKER_SHUTDOWN_TIMEOUT_S}s of shutdown; treating "
                    "the worker world as dead")
                # Route the rest of teardown through the dead-engine path:
                # skip the stuck futures, bound the dispatcher join and
                # abandon (rather than join) the session.
                self._mark_engine_dead(
                    TimeoutError(
                        f"MPI worker future(s) {stuck} timed out on shutdown"))

        for f in self.mpi_futures:
            if self._engine_dead and not f.done():
                continue
            try:
                f.result()
            except:
                # The errors are already captured in mpi_done_callback, ignored
                # here
                pass

        # step2: notify the background threads to quit
        if (hasattr(self, '_error_monitor_thread')
                and self._error_monitor_thread.is_alive() and
                threading.current_thread() is not self._error_monitor_thread):
            self._error_monitor_thread.join(timeout=5)

        if self.dispatch_result_thread is not None and self.dispatch_result_thread.is_alive(
        ):
            self.dispatch_result_thread.stop()
            # The dispatcher ends with the Steps stream, when rank 0 stops its
            # service, or with the postprocess workers' last message. With the
            # engine dead neither may come: end the stream, bound the join and
            # leak the daemon thread.
            if self._engine_dead and self._steps_call is not None:
                self._steps_call.cancel()
            self.dispatch_result_thread.join(
                timeout=5.0 if self._engine_dead else None)

        # step3: finish all remaining work

        # close the RPC client
        if self.rpc_client is not None:
            self.rpc_client.close()
            self.rpc_client = None

        if self._engine is not None:
            self._engine.close()
            self._engine = None

        # close all the sockets
        self.worker_init_status_queue.close()
        if self.result_queue is not None:
            self.result_queue.close()
        self._cleanup_multi_frontend_ipc_dir()
        self._cleanup_engine_dir()

        self.workers_started = False
        if self._owns_mpi_session:
            if self._engine_dead:
                # Anything joining a dead worker world blocks forever.
                self.mpi_session.abandon()
            else:
                self.mpi_session.shutdown()

        # Process the errors in-case error during shutting down the threads
        self._handle_background_error()

        if enable_llm_debug():
            print_alive_threads()

    def submit(self, request: GenerationRequest) -> GenerationResult:
        """Low-level API to the executor.

        Returns a "future" GenerationResult which can be waited.
        Sends the request to the engine (Submit).
        """

        # Sticky fast-fail: don't accept new work once the engine is known dead.
        if self._engine_dead or self._fatal_error is not None:
            raise EngineDeadError(self._fatal_error)

        self._start_dispatch_threads()

        request.set_id(self._get_next_client_id())

        result = GenerationResult(
            request,
            background_error_handler=self._handle_background_error,
            executor=self,
            disaggregated_params=request.disaggregated_params)
        self._results[request.id] = result

        # Close the submit-vs-death race: _mark_engine_dead() runs on the
        # error-monitor thread and its one-shot sweep snapshots _results, so a
        # result registered just after that snapshot would never be unblocked
        # and would hang forever on a dead worker. Re-check after registering
        # and fail fast if the engine died in that window.
        if self._engine_dead or self._fatal_error is not None:
            self._results.pop(request.id, None)
            raise EngineDeadError(self._fatal_error)

        # Requests that read their full prompt keep it (see prompt_tail.py).
        if self._prompt_tail is not None:
            tail = self._prompt_tail(request)
            if tail:
                request._prompt_tail_tokens = tail

        with nvtx_range_debug("engine.submit"):
            self._send_request(request)

        self._handle_background_error()

        return result

    def collective_rpc(
        self,
        method: str,
        args: tuple = (),
        kwargs: Optional[dict] = None,
        non_block: bool = False,
        unique_reply_rank: Optional[int] = None,
        target_ranks: Optional[Union[int, List[int]]] = None,
    ) -> List:
        """Execute a method call on the rank-0 GPU worker.

        ``sleep``, ``wakeup``, ``get_memory_status`` and ``get_memory_report``
        are engine commands; the other methods go through the RPC client.
        Rank-0 shim used for uniform dispatch from
        :meth:`~tensorrt_llm.llmapi.llm.LLM._collective_rpc`.  Most methods
        require ``model_world_size == 1``; ``sleep`` and ``wakeup`` are
        explicitly allowed for multi-rank deployments because
        :meth:`~tensorrt_llm.executor.base_worker.BaseWorker.sleep` and
        :meth:`~tensorrt_llm.executor.base_worker.BaseWorker.wakeup` handle
        cross-rank coordination internally via the control communicator.

        Args:
            method: Name of the worker method to invoke.
            args: Positional arguments forwarded to the worker method.
            kwargs: Keyword arguments forwarded to the worker method.
            non_block: If ``True``, return a ``Future`` without waiting.
            unique_reply_rank: Must be ``None``.
            target_ranks: Must be ``None``.

        Returns:
            A list containing the single return value when ``non_block=False``,
            or a list containing the pending
            :class:`~concurrent.futures.Future` when ``non_block=True``.

        Raises:
            RuntimeError: If the engine or the RPC client has not been
                initialised yet, or if an engine command fails other than
                for an invalid request.
            ValueError: If the engine refuses a command as invalid.
            NotImplementedError: If ``model_world_size > 1`` and the method
                is not in the allowed-methods set (currently ``sleep`` and
                ``wakeup``), or if ``unique_reply_rank`` or ``target_ranks``
                are provided.
        """
        _check_collective_rpc_guard(self.model_world_size,
                                    unique_reply_rank,
                                    target_ranks,
                                    method=method)
        kwargs = kwargs or {}
        if method in self._ENGINE_COMMANDS:
            call = functools.partial(self._engine_command, method, *args,
                                     **kwargs)
            if not non_block:
                return [call()]
            runner = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            future = runner.submit(call)
            runner.shutdown(wait=False)
            return [future]
        if self.rpc_client is None:
            raise RuntimeError(
                "RPC client is not initialised — collective_rpc() cannot be "
                "called before the executor workers have started.")
        remote_call = getattr(self.rpc_client, method)(*args, **kwargs)
        if non_block:
            return [remote_call.remote_future()]
        return [remote_call.remote()]

    # The worker methods that are engine commands: their names, and the
    # command and the result of each.
    _ENGINE_COMMANDS = {
        "sleep": (lambda sleep_tags: dict(sleep=pb.MemoryTags(tags=sleep_tags)),
                  lambda reply: None),
        "wakeup":
        (lambda wakeup_tags: dict(wakeup=pb.MemoryTags(tags=wakeup_tags)),
         lambda reply: None),
        "get_memory_status":
        (lambda: dict(get_memory_status=pb.Empty()), lambda reply: {
            "state": reply.memory_status.state,
            "parked_tags": list(reply.memory_status.parked_tags),
        }),
        "get_memory_report": (lambda: dict(get_memory_report=pb.Empty()),
                              lambda reply: list(reply.memory_report.reports)),
    }

    def _engine_command(self, method: str, *args, **kwargs):
        """Run worker ``method`` as the engine command it is.

        Raises what the worker method raised, as the engine's error code says
        it: ValueError for an invalid request, RuntimeError otherwise.
        """
        if self._engine is None:
            raise RuntimeError(
                f"{method}() cannot be called before the engine has started.")
        command, result = self._ENGINE_COMMANDS[method]
        try:
            reply = self._engine.control(**command(*args, **kwargs))
        except EngineCommandError as e:
            if e.code == pb.ERROR_CODE_INVALID_REQUEST:
                raise ValueError(str(e)) from None
            raise
        return result(reply)

    def _fetch_stats(self, timeout: Optional[float]) -> List[str]:
        """The engine's buffered iteration stats as JSON documents.

        With none buffered, the engine waits up to ``timeout`` seconds for one.
        """
        deadline, wait_ms = _command_wait(timeout)
        reply = self._engine.control(timeout=deadline,
                                     get_stats=pb.GetStats(timeout_ms=wait_ms))
        return list(reply.stats.iteration_stats_json)

    def get_stats(self, timeout: float) -> List[dict]:
        """Get iteration statistics from the engine.

        Args:
            timeout (float): Max wait time in seconds for the engine's reply.

        Returns:
            List[dict]: A list of runtime stats as dict.
        """
        if self._engine is None:
            logger.warning("Not connected to the engine, cannot get stats")
            return []
        return [json.loads(s) for s in self._fetch_stats(timeout)]

    def get_kv_cache_capacity(self) -> dict:
        """Get the primary/GPU KV cache capacity as it stands from the engine."""
        if self._engine is None:
            logger.warning(
                "Not connected to the engine, cannot get kv cache capacity")
            return {}
        try:
            kv = self._engine.control(timeout=1.0,
                                      get_kv_capacity=pb.Empty()).kv_capacity
        except (EngineCommandError, grpc.RpcError) as e:
            logger.debug(f"Error fetching kv cache capacity: {e}")
            return {}
        return decode_kv_capacity(kv)

    def get_openengine_discovery(self) -> dict:
        """Get the OpenEngine discovery the engine said at startup (Hello)."""
        if self._engine_info is None:
            return {}
        return decode_discovery(self._engine_info)

    def get_kv_cache_load(self) -> dict:
        """Get a primary/GPU KV cache load snapshot from the engine."""
        if self._engine is None:
            logger.warning(
                "Not connected to the engine, cannot get kv cache load")
            return {}

        try:
            load = self._engine.control(timeout=1.0,
                                        get_kv_load=pb.Empty()).kv_load
        except (EngineCommandError, grpc.RpcError) as e:
            logger.debug(f"Error fetching kv cache load: {e}")
            return {}
        return decode_kv_load(load)

    def get_disaggregated_params(self) -> dict:
        """Get the disaggregated params the engine said at startup (Hello)."""
        if self._engine_info is None:
            logger.warning(
                "Not connected to the engine, cannot get disaggregated params")
            return {}
        return decode_disagg_info(self._engine_info)

    def get_data_transceiver_state(self) -> bytes:
        """Get serialized DataTransceiverState from the engine."""
        if self._engine is None:
            return b""
        try:
            return self._engine.control(
                get_transceiver_state=pb.Empty()).transceiver_state
        except (EngineCommandError, grpc.RpcError) as e:
            logger.error(f"Error fetching data transceiver state: {e}")
            raise

    def get_startup_metrics(self) -> dict | None:
        """Get rank-0 startup metrics, or ``None`` before the engine has started."""
        if self._engine_info is None:
            logger.warning(
                "Not connected to the engine, cannot get startup metrics")
            return None
        return decode_value(self._engine_info.startup.stages) or {}

    def get_engine_config(self) -> dict:
        """Get rank-0 resolved dtypes, as the engine said them at startup (Hello)."""
        if self._engine_info is None:
            return {}
        return decode_engine_config(self._engine_info)

    def aget_stats(self, timeout: float) -> IterationResult:
        """Get iteration statistics from the engine (async).

        Args:
            timeout (float): Max wait time in seconds for the engine's reply.

        Returns:
            IterationResult: An async iterable object containing runtime stats.
        """
        # Initialize iteration result if needed
        self._maybe_initialize_iteration_results()

        if self._iter_stats_result is None:
            logger.warning("Iteration statistics are not available yet.")
            from .executor import empty_async_iterable
            return empty_async_iterable()

        # Fetch stats from the engine and populate the result
        try:
            stats = self._fetch_stats(timeout)
        except (EngineCommandError, grpc.RpcError) as e:
            logger.debug(f"Error fetching stats: {e}")
            stats = []

        for stat in stats:
            self._iter_stats_result.queue.put(stat)

        self._iter_stats_result.set_timeout(timeout)
        return self._iter_stats_result

    def _fetch_kv_events(self, timeout: Optional[float]) -> List[dict]:
        """The engine's buffered KV cache events, as KVCacheEventSerializer says them.

        With none buffered, the engine waits up to ``timeout`` seconds for one.
        """
        deadline, wait_ms = _command_wait(timeout)
        reply = self._engine.control(
            timeout=deadline, get_kv_events=pb.GetKvEvents(timeout_ms=wait_ms))
        return decode_kv_events(reply.kv_events)

    def get_kv_events(self, timeout: float) -> List[dict]:
        """Get iteration KV events from the engine.

        Args:
            timeout (float): Max wait time in seconds for the engine's reply.

        Returns:
            List[dict]: A list of runtime events as dict.
        """
        if self._engine is None:
            logger.warning("Not connected to the engine, cannot get kv events")
            return []
        try:
            return self._fetch_kv_events(timeout)
        except (EngineCommandError, grpc.RpcError) as e:
            logger.error(f"Error fetching kv events: {e}")
            return []

    def aget_kv_events(self, timeout: float) -> IterationResult:
        """Get iteration KV events from the engine (async).

        Args:
            timeout (float): Max wait time in seconds for the engine's reply.

        Returns:
            IterationResult: An async iterable object containing runtime events.
        """
        # Initialize iteration result if needed
        self._maybe_initialize_iteration_results()

        if self._iter_kv_events_result is None:
            from .executor import empty_async_iterable
            return empty_async_iterable()

        try:
            events = self._fetch_kv_events(timeout)
        except (EngineCommandError, grpc.RpcError) as e:
            logger.debug(f"Error fetching kv events: {e}")
            events = []

        for event in events:
            self._iter_kv_events_result.queue.put(json.dumps(event))

        self._iter_kv_events_result.set_timeout(timeout)
        return self._iter_kv_events_result

    def __del__(self):
        self.shutdown()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.shutdown()
        return False  # propagate the exception


class GenerationExecutorFrontendProxy(GenerationExecutorProxy):
    """A frontend attached to an engine that is already running.

    Used for multi-frontend serving (num_serve_frontends > 1), where the
    launcher frontend started TRT-LLM's rank 0, and to reach another engine
    that serves the Engine service (TLLM_ENGINE_ADDRESS). It connects to the
    Engine service and reads the rows whose client ids carry its frontend id
    in their top bits (see utils.namespace_client_id); with postprocess
    workers, it binds its own result lane (PULL) that they push to. It never
    owns the engine: no MPI session, no worker launch, and shutdown never
    sends the engine's shutdown command -- that right is the launcher
    frontend's alone.
    """

    def __init__(
        self,
        attach_info: dict,
        *,
        frontend_id: int,
        postproc_worker_config: Optional[PostprocWorkerConfig] = None,
        is_llm_executor: Optional[bool] = None,
    ) -> None:
        num_frontends = attach_info.get("num_frontends")
        if num_frontends is not None and not 0 < frontend_id < num_frontends:
            raise ValueError(
                f"frontend_id {frontend_id} out of range: attached frontends "
                f"use ids 1..{num_frontends - 1} (id 0 is the launcher)")
        if not 0 <= frontend_id < MAX_NUM_FRONTENDS:
            raise ValueError(f"frontend_id {frontend_id} out of range: ids "
                             f"are 0..{MAX_NUM_FRONTENDS - 1}")
        postproc_worker_config = postproc_worker_config or PostprocWorkerConfig(
        )
        if postproc_worker_config.enabled and "result_addrs" not in attach_info:
            raise ValueError(
                "Postprocess workers need TRT-LLM's rank 0, which starts them; "
                "an engine reached at its address has none")
        # Deliberately skip GenerationExecutorProxy.__init__: it creates an
        # MPI session, launches workers, and registers the pre_shutdown
        # atexit hook that sends the engine shutdown command.
        GenerationExecutor.__init__(
            self,
            num_postprocess_workers=postproc_worker_config.
            num_postprocess_workers,
            postprocess_tokenizer_dir=postproc_worker_config.
            postprocess_tokenizer_dir,
            is_llm_executor=is_llm_executor)

        # State consumed by methods inherited from GenerationExecutorProxy
        # (submit / check_health / collective_rpc). The engine lives with
        # the launcher: there are no local MPI workers, so the monitor
        # stays empty and engine death reaches this frontend through its
        # Steps stream, its Events stream or its error queue instead.
        self._engine_dead = False
        self.model_world_size = attach_info.get("model_world_size", 1)
        self._worker_process_monitor = WorkerProcessMonitor()
        self.mpi_futures = []

        self._frontend_id = frontend_id
        self._num_frontends = num_frontends or 1
        # The launcher's validated prompt-tail setting.
        prompt_tail = attach_info.get("prompt_tail_tokens", 0)
        if prompt_tail:
            self._prompt_tail = PromptTailPolicy(prompt_tail)
            logger.info(f"prompt tail trimming on, tail={prompt_tail} "
                        f"(frontend {frontend_id})")
        self._results: Dict[int, GenerationResult] = {}
        self.garbage_collection_gen0_threshold = None
        self.workers_started = False
        self.dispatch_result_thread: Optional[ManagedThread] = None
        # The governor lives with the launcher only: OpenAIServer reads the
        # resource_governor_queue property at init and must see None.
        self._enable_resource_governor = False

        self.result_queue = None
        if postproc_worker_config.enabled:
            self.result_queue = FusedIpcQueue(
                (attach_info["result_addrs"][frontend_id],
                 bytes.fromhex(attach_info["hmac_key"])),
                is_server=True,
                fuse_message=False,
                socket_type=zmq.PULL,
                name=f"frontend_{frontend_id}_result_queue")

        # The rank0 worker's RPC server (ROUTER socket, multi-client), shared
        # with the launcher, for what the Engine service does not serve.
        self.rpc_client: Optional[RPCClient] = None
        if attach_info.get("rpc_addr"):
            self.rpc_client = RPCClient(attach_info["rpc_addr"],
                                        hmac_key=bytes.fromhex(
                                            attach_info["rpc_hmac_key"]))

        self.engine_addr = attach_info["engine_addr"]
        self._connect_engine(frontend_id)

    def _get_next_client_id(self) -> int:
        # Embed the frontend id in the top bits so the engine routes the
        # rows back to this frontend's Steps stream.
        return namespace_client_id(self._frontend_id,
                                   super()._get_next_client_id())

    def check_health(self) -> bool:
        """Health contract of an attached frontend.

        An attached frontend owns no workers, so there is no process or
        MPI-future liveness to poll: it is healthy while no fatal error
        has been recorded and shutdown has not begun. Engine death
        reaches it through its streams and the dispatch-thread error path,
        which record the fatal error checked here.
        """
        if self.doing_shutdown or self._fatal_error is not None:
            return False

        if self._drain_error_queue():
            return self._fatal_error is None and not self.doing_shutdown

        return True

    def pre_shutdown(self):
        if self.doing_shutdown:
            return
        self.doing_shutdown = True
        # Abort this frontend's in-flight requests so the engine frees their
        # slots. Never send the engine's shutdown command: the launcher
        # frontend owns the engine lifecycle (see the class docstring).
        self._abort_all_requests()

    def shutdown(self):
        self.pre_shutdown()
        if self.rpc_client is not None:
            self.rpc_client.close()
            self.rpc_client = None
        self._worker_process_monitor.close()
        if self._engine is not None:
            # Sends the cancellations queued by pre_shutdown first; the
            # dispatch thread's stream ends with the channel.
            self._engine.close()
            self._engine = None
        # With postprocess workers the dispatch thread blocks on
        # result_queue.get(); it is a daemon ManagedThread that exits with
        # the process or on the workers' last message at engine teardown.
        # Closing its socket from another thread is not ZMQ-safe, so leave
        # the queue to process teardown.
