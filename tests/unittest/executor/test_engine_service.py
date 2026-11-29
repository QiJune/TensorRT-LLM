# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for rank 0's Engine service (executor/engine_service.py and its native server).

Rank 0 is the shared fake (test_common/executor/fakes.py); the service runs on a real Unix
socket, and the frontend's side is the LLM API's ``EngineChannel`` or a bare gRPC call.
"""

import json
import time
from types import SimpleNamespace

import grpc
import pytest
from test_common.executor.engine_service import STREAM_TIMEOUT_S, Rank0Service
from test_common.executor.fakes import executor_requests
from test_common.executor.kv_events import sample_events

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.response_utils import prepare_response
from tensorrt_llm._utils import KVCacheEventSerializer
from tensorrt_llm.bindings import executor as tllm
from tensorrt_llm.contracts.engine.v1 import engine_pb2 as pb
from tensorrt_llm.executor import engine_service as engine_service_module
from tensorrt_llm.executor import wire
from tensorrt_llm.executor.request import GenerationRequest
from tensorrt_llm.executor.utils import ErrorResponse, IntraProcessQueue, namespace_client_id
from tensorrt_llm.executor.wire import StepFrame, engine_method
from tensorrt_llm.llmapi.engine_client import proto_wire
from tensorrt_llm.llmapi.engine_client.engine_channel import EngineCommandError
from tensorrt_llm.llmapi.engine_client.result import GenerationResult
from tensorrt_llm.sampling_params import SamplingParams

__extra_import_path__ = ["."]
import engine_wire_cases as cases  # noqa: E402

# The gRPC runtime keeps threads of its own (channel polling, the server's
# completion queue) beyond a test, so pytest-threadleak would blame them on it.
pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


@pytest.fixture
def rank0():
    with Rank0Service() as r:
        yield r


def _request(client_id: int, prompt=(10, 11, 12), **sampling) -> GenerationRequest:
    params = dict(max_tokens=4, end_id=2, pad_id=0)
    params.update(sampling)
    request = GenerationRequest(list(prompt), SamplingParams(**params), streaming=True)
    request.set_id(client_id)
    return request


def _finish(request, tokens) -> None:
    for token in tokens:
        request.add_new_token(token, 0)
    request.state = LlmRequestState.GENERATION_COMPLETE
    request.set_finished_reason(tllm.FinishReason.LENGTH, 0)


def _submit_bytes(address: str, data: bytes) -> None:
    """Submit a SubmitFrame's bytes as a frontend that is not an ``EngineChannel`` would."""
    with grpc.insecure_channel(address) as channel:
        channel.unary_unary(engine_method("Submit"))(data, timeout=STREAM_TIMEOUT_S)


def _error_row(frames, client_id: int) -> str:
    """The error of ``client_id``'s row, the only one of the next frame."""
    (row,) = proto_wire.decode(next(frames), {})
    assert isinstance(row, proto_wire.StepRowError) and row.client_id == client_id
    return row.error_msg


def test_a_request_comes_back_as_rows(rank0):
    frames = rank0.steps(frontend_id=0)
    request = _request(1)
    result = GenerationResult(request)
    rank0.submit(request)
    (family,) = executor_requests(rank0.worker.engine.enqueued)
    _finish(family[0], [20, 21])
    rank0.respond(prepare_response(family[0]))

    for row in proto_wire.decode(next(frames), {1: result}):
        result._handle_response(row)
    assert result.outputs[0].token_ids == [20, 21]
    assert result._done
    assert not rank0.rejected and not rank0.errors


def test_a_request_rank_0_refuses_ends_with_an_error_row():
    with Rank0Service(max_seq_len=8) as r:
        frames = r.steps(frontend_id=0)
        r.submit(_request(1, prompt=range(1, 11)))
        r.respond()
        assert _error_row(frames, 1)
        assert not r.rejected and not r.worker.engine.enqueued


def test_merged_frames_reach_the_worker_in_order(rank0):
    first = proto_wire.encode(cases.base_request(100), postprocess=False)
    second = proto_wire.encode(cases.base_request(101), postprocess=False)
    _submit_bytes(rank0.address, wire.encode_submit_frame(first) + wire.encode_submit_frame(second))
    assert rank0.service.drain(STREAM_TIMEOUT_S)
    assert [item.request.client_id for item in rank0.worker.engine.enqueued] == [100, 101]


def test_a_frames_objects_reach_the_worker(rank0):
    rank0.submit(cases.base_request(7, logits_processor=cases.keep_logits))
    (enqueued,) = rank0.worker.engine.enqueued
    assert enqueued.inputs.logits_post_processors == [cases.keep_logits]


def test_an_object_rank_0_cannot_unpickle_ends_its_requests(rank0):
    frames = rank0.steps(frontend_id=0)
    frame = proto_wire.encode(_request(7), postprocess=False)
    data = pb.SubmitFrame(
        batch=pb.SubmitBatch.FromString(frame.data), objects=[b"not a pickle"]
    ).SerializeToString()
    _submit_bytes(rank0.address, data)
    assert rank0.service.drain(STREAM_TIMEOUT_S)
    rank0.respond()
    assert "cannot read the frame" in _error_row(frames, 7)
    assert not rank0.worker.engine.enqueued


def test_a_frame_rank_0_fails_ends_its_requests(rank0):
    def start():
        raise RuntimeError("the engine is gone")

    frames = rank0.steps(frontend_id=0)
    rank0.worker.start = start
    rank0.submit(_request(7))
    assert "the engine is gone" in _error_row(frames, 7)


def test_a_frame_rank_0_cannot_read_is_an_invalid_argument(rank0):
    # field 1 says 5 bytes, and 1 follows
    with pytest.raises(grpc.RpcError) as error:
        _submit_bytes(rank0.address, b"\x0a\x05\xff")
    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert "cannot read the frame" in error.value.details()


def test_a_batch_rank_0_cannot_read_rejects_its_requests(rank0):
    rank0.channel.submit(wire.SubmitFrame(b"\xff\xff\xff", (5, 6)))
    assert rank0.channel.flush(STREAM_TIMEOUT_S)
    assert [client_id for client_id, _ in rank0.rejected] == [5, 6]
    assert "cannot read the request" in rank0.rejected[0][1]
    assert not rank0.errors


def test_cancel_aborts_by_handle(rank0):
    rank0.submit(_request(1))
    rank0.channel.cancel(1)
    assert rank0.channel.flush(STREAM_TIMEOUT_S)
    assert rank0.service.drain(STREAM_TIMEOUT_S)
    assert rank0.worker.aborted == [1]


def test_cancel_all_aborts_a_frontends_requests(rank0):
    handles = [namespace_client_id(0, 1), namespace_client_id(1, 1), namespace_client_id(1, 2)]
    rank0.worker._client_id_to_request_id.update({handle: 1 for handle in handles})
    with grpc.insecure_channel(rank0.address) as channel:
        cancel = channel.unary_unary(
            engine_method("Cancel"), request_serializer=pb.CancelBatch.SerializeToString
        )
        cancel(pb.CancelBatch(all=True, frontend_id=1))
        assert rank0.service.drain(STREAM_TIMEOUT_S)
        assert rank0.worker.aborted == handles[1:]
        # without a frontend: every frontend's
        rank0.worker.aborted.clear()
        cancel(pb.CancelBatch(all=True))
        assert rank0.service.drain(STREAM_TIMEOUT_S)
        assert rank0.worker.aborted == handles


def test_an_error_without_a_request_comes_back_as_an_error_row(rank0):
    frames = rank0.steps(frontend_id=0)
    rank0.respond(ErrorResponse(7, "boom", 7))
    assert _error_row(frames, 7) == "boom"


def test_frames_published_before_a_stream_opens_wait_in_its_lane(rank0):
    rank0.respond(ErrorResponse(7, "boom", 7))
    assert _error_row(rank0.steps(frontend_id=0), 7) == "boom"


@pytest.mark.parametrize(
    "request_, code",
    [
        (pb.StepsRequest(frontend_id=0), grpc.StatusCode.ALREADY_EXISTS),  # lane 0 has its reader
        (pb.StepsRequest(frontend_id=1), grpc.StatusCode.INVALID_ARGUMENT),  # one lane
        (pb.StepsRequest(frontend_id=0, source=1), grpc.StatusCode.INVALID_ARGUMENT),
        (pb.StepsRequest(partitions=2, partition=0), grpc.StatusCode.INVALID_ARGUMENT),
    ],
)
def test_a_steps_request_rank_0_cannot_serve_fails(rank0, request_, code):
    frames = rank0.steps(frontend_id=0)
    rank0.respond(ErrorResponse(7, "boom", 7))
    assert _error_row(frames, 7) == "boom"  # this stream reads lane 0
    with grpc.insecure_channel(rank0.address) as channel:
        steps = channel.unary_stream(
            engine_method("Steps"), request_serializer=pb.StepsRequest.SerializeToString
        )
        with pytest.raises(grpc.RpcError) as error:
            next(steps(request_, timeout=STREAM_TIMEOUT_S))
    assert error.value.code() == code


def test_postprocess_workers_read_their_partitions():
    with Rank0Service(postprocess_workers=2) as r:
        with pytest.raises(grpc.RpcError) as error:
            next(r.steps(frontend_id=0))
        assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        with pytest.raises(grpc.RpcError) as error:
            next(r.steps(partitions=3, partition=0))
        assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT

        frames = r.steps(partitions=2, partition=1)
        # client id 3 is partition 1's
        r.respond(ErrorResponse(3, "boom", 3))
        output = pb.StepOutput.FromString(next(frames).data)
        assert list(output.handles) == [3]


def _limits(worker) -> None:
    worker.llm_args = SimpleNamespace(max_num_tokens=8192, max_batch_size=64, max_beam_width=1)


def test_hello_says_the_limits_and_parallelism(rank0):
    _limits(rank0.worker)
    rank0.worker.mapping = SimpleNamespace(
        cp_size=1, tp_size=2, pp_size=1, moe_ep_size=2, enable_attention_dp=False
    )
    info = rank0.channel.hello(0)
    assert info.build_id.startswith("tensorrt_llm ") and info.engine_id
    assert info.limits.max_seq_len == 4096
    assert info.limits.max_num_tokens == 8192
    assert (info.parallel.tp, info.parallel.ep, info.parallel.attention_dp) == (2, 2, 1)
    assert info.model.is_generation_model


def test_hello_says_what_the_executor_says_of_itself(rank0):
    worker = rank0.worker
    _limits(worker)
    # nothing to say before the cache is sized, without discovery or disaggregation
    info = rank0.channel.hello(0)
    assert not info.HasField("node") and not info.HasField("disagg")
    assert wire.decode_kv_capacity(info.kv) == {} and wire.decode_engine_config(info) == {}

    worker.engine_config = {"dtype": "bfloat16", "kv_cache_dtype": "FP8", "quantization": None}
    worker.kv_cache_capacity = {"maxNumBlocks": 10, "tokensPerBlock": 32, "maxNumTokens": 320}
    worker.startup_metrics = {"model_loader": {"load_s": 1.5, "checkpoint_io_policy": None}}
    worker.openengine_discovery = {
        "node": {
            "version": 1,
            "engine_id": "engine-1",
            "node_id": "host-0",
            "leader": True,
            "node_count": 1,
            "kv_block_size": 32,
            "local_dp_ranks": [0],
            "source_owners": {"0": "host-0"},
        },
        "sources": [
            {
                "transport": "zmq",
                "endpoint_addr": {"host": "host-0", "port": 5557, "protocol": "tcp"},
                "topic": "kv",
                "replay_endpoint": None,
                "data_parallel_rank": 0,
                "encoding": "msgpack",
                "schema_version": 1,
                "buffer_steps": 10000,
                "hwm": 100000,
                "max_queue_size": 100000,
            }
        ],
    }
    worker.engine.kv_cache_transceiver = object()
    worker.disaggregated_params = {"ctx_dp_rank": 0, "ctx_info_endpoint": ["tcp://host-0:1"]}
    info = rank0.channel.hello(0)
    assert info.engine_id == "engine-1"
    assert wire.decode_engine_config(info) == worker.engine_config
    assert wire.decode_kv_capacity(info.kv) == worker.kv_cache_capacity
    assert wire.decode_value(info.startup.stages) == worker.startup_metrics
    assert wire.decode_discovery(info) == worker.openengine_discovery
    assert wire.decode_disagg_info(info) == worker.disaggregated_params


def test_a_hello_that_fails_is_an_internal_error(rank0):
    def engine_config():
        raise RuntimeError("no config yet")

    _limits(rank0.worker)
    rank0.worker.get_engine_config = engine_config
    with pytest.raises(grpc.RpcError) as error:
        rank0.channel.hello(0)
    assert error.value.code() == grpc.StatusCode.INTERNAL
    assert "no config yet" in error.value.details()


def test_get_stats_returns_the_buffered_steps(rank0):
    stats = [[{"iter": 1}], []]
    rank0.worker.fetch_stats = lambda: stats.pop(0) if stats else []
    rank0.worker._stats_serializer = json.dumps
    reply = rank0.channel.control(get_stats=pb.GetStats())
    assert list(reply.stats.iteration_stats_json) == ['{"iter": 1}']
    # none buffered: it waits for one up to its timeout
    start = time.monotonic()
    reply = rank0.channel.control(get_stats=pb.GetStats(timeout_ms=300))
    assert list(reply.stats.iteration_stats_json) == []
    assert time.monotonic() - start >= 0.25


def test_get_kv_load_says_each_rank(rank0):
    snapshot = {
        "timestampUnixNanos": 5,
        "usedKvBlocks": 3,
        "totalKvBlocks": 10,
        "ranks": [
            {
                "rank": 0,
                "usedKvBlocks": 3,
                "totalKvBlocks": 10,
                "timestampUnixNanos": 5,
                "runningRequests": 2,
            }
        ],
    }
    rank0.worker.fetch_kv_cache_load = lambda: snapshot
    load = rank0.channel.control(get_kv_load=pb.Empty()).kv_load
    assert wire.decode_kv_load(load) == snapshot


def test_get_kv_events_says_what_the_serializer_says(rank0):
    events = [sample_events(), []]
    rank0.worker.fetch_kv_cache_events = lambda: events.pop(0) if events else []
    batch = rank0.channel.control(get_kv_events=pb.GetKvEvents()).kv_events
    expected = json.loads(json.dumps(KVCacheEventSerializer.serialize(sample_events())))
    assert wire.decode_kv_events(batch) == expected
    # none buffered: it waits for one up to its timeout
    start = time.monotonic()
    batch = rank0.channel.control(get_kv_events=pb.GetKvEvents(timeout_ms=300)).kv_events
    assert not batch.events
    assert time.monotonic() - start >= 0.25


def test_get_kv_capacity_says_the_cache_as_it_stands(rank0):
    rank0.worker.kv_cache_capacity = {"maxNumBlocks": 8, "tokensPerBlock": 64, "maxNumTokens": 512}
    kv = rank0.channel.control(get_kv_capacity=pb.Empty()).kv_capacity
    assert wire.decode_kv_capacity(kv) == rank0.worker.kv_cache_capacity


def test_get_memory_report_returns_the_reports(rank0):
    rank0.worker.get_memory_report = lambda: ["rank 0: weights 1 GiB", "rank 1: not gathered"]
    reply = rank0.channel.control(get_memory_report=pb.Empty())
    assert list(reply.memory_report.reports) == ["rank 0: weights 1 GiB", "rank 1: not gathered"]


@pytest.mark.parametrize(
    "error, code",
    [
        (ValueError("sleep_config is not set"), pb.ERROR_CODE_INVALID_REQUEST),
        (
            RuntimeError("Cannot release runtime memory while state is 'waking'."),
            pb.ERROR_CODE_CONFLICT,
        ),
        (OSError("the device is gone"), pb.ERROR_CODE_INTERNAL),
    ],
)
def test_a_memory_command_that_fails_says_why(rank0, error, code):
    def sleep(tags):
        raise error

    rank0.worker.sleep = sleep
    with pytest.raises(EngineCommandError) as raised:
        rank0.channel.control(sleep=pb.MemoryTags(tags=["kv_cache"]))
    assert raised.value.code == code
    assert str(raised.value) == str(error)


def test_truncate_kv_reaches_the_resource_governor(rank0):
    with pytest.raises(EngineCommandError) as error:
        rank0.channel.control(truncate_kv=pb.TruncateKv(messages=[1, 2], tokens_to_keep=1))
    assert error.value.code == pb.ERROR_CODE_UNSUPPORTED

    rank0.worker._resource_governor_queue = IntraProcessQueue()
    rank0.channel.control(truncate_kv=pb.TruncateKv(messages=[1, 2, 3], tokens_to_keep=2))
    (request,) = rank0.worker._resource_governor_queue.drain()
    assert list(request.messages) == [1, 2, 3]
    assert len(request.messages_to_retain) == 2


def test_a_command_rank_0_does_not_serve_is_unsupported(rank0):
    with pytest.raises(EngineCommandError) as error:
        rank0.channel.control(reset_prefix_cache=pb.Empty())
    assert error.value.code == pb.ERROR_CODE_UNSUPPORTED


def test_shutdown_sets_the_service_shutdown_after_its_reply(rank0):
    assert not rank0.service.shutdown_requested.is_set()
    rank0.channel.control(shutdown=pb.Empty())
    assert rank0.service.shutdown_requested.wait(STREAM_TIMEOUT_S)


def test_a_fatal_error_reaches_health_and_events(rank0):
    assert rank0.channel.control(health=pb.Empty()).health.healthy
    call, events = rank0.channel.events(timeout=STREAM_TIMEOUT_S)
    try:
        rank0.service.fatal("the event loop died")
        assert next(events).fatal.message == "the event loop died"
    finally:
        call.cancel()
    health = rank0.channel.control(health=pb.Empty()).health
    assert not health.healthy and health.fatal.code == pb.ERROR_CODE_ENGINE_DEAD
    # a stream that opens after the error gets it too
    call, events = rank0.channel.events(timeout=STREAM_TIMEOUT_S)
    try:
        assert next(events).fatal.message == "the event loop died"
    finally:
        call.cancel()


def test_a_frame_over_the_message_limit_ends_its_requests(rank0, monkeypatch):
    frames = rank0.steps(frontend_id=0)
    monkeypatch.setattr(engine_service_module, "GRPC_MAX_MESSAGE_BYTES", 10)
    output = pb.StepOutput(handles=[1, 1, 2], offsets=[0, 1, 2, 3], tokens=[5, 6, 7])
    rank0.service.lanes[0].put([StepFrame(output.SerializeToString())])
    rows = proto_wire.decode(next(frames), {})
    assert [row.client_id for row in rows] == [1, 2]
    assert all("cannot send the response" in row.error_msg for row in rows)


def test_a_frames_buffers_reach_the_frontend(rank0):
    frames = rank0.steps(frontend_id=0)
    output = pb.StepOutput(handles=[1], offsets=[0, 1], tokens=[5])
    rank0.service.lanes[0].put([StepFrame(output.SerializeToString(), [b"x", b""])])
    frame = next(frames)
    assert (frame.data, frame.buffers) == (output.SerializeToString(), [b"x", b""])


def test_streams_end_when_the_service_stops():
    with Rank0Service() as r:
        frames = r.steps(frontend_id=0)
        # a first frame: rank 0 serves the stream (a server that stops before then cancels it)
        r.respond(ErrorResponse(7, "boom", 7))
        next(frames)
        r.service.stop(1)
        assert list(frames) == []


def test_calls_after_the_service_stops_are_unavailable(rank0):
    rank0.service.stop(0)
    with pytest.raises(grpc.RpcError) as error:
        rank0.channel.control(timeout=STREAM_TIMEOUT_S, health=pb.Empty())
    assert error.value.code() == grpc.StatusCode.UNAVAILABLE
