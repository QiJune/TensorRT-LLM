# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The LLM API reaches an engine that serves the Engine service (engine.proto).

With TLLM_ENGINE_ADDRESS set, ``GenerationExecutor.create`` attaches to the engine there instead
of launching TRT-LLM's rank 0, and sends it requests as it sends rank 0. The engine here is
``CountingEngine``, a few lines of Python that serve the service.
"""

import contextlib
import json

import pytest
from test_common.executor.engine_service import STREAM_TIMEOUT_S, CountingEngine
from test_common.executor.kv_events import sample_events

from tensorrt_llm._utils import KVCacheEventSerializer
from tensorrt_llm.contracts.engine.v1 import engine_pb2 as pb
from tensorrt_llm.executor import wire
from tensorrt_llm.executor.request import GenerationRequest
from tensorrt_llm.executor.utils import PostprocWorkerConfig, RequestError
from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor
from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorFrontendProxy
from tensorrt_llm.sampling_params import SamplingParams

# The gRPC runtime keeps threads of its own (channel polling, the server's
# completion queue) beyond a test, so pytest-threadleak would blame them on it.
pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


@pytest.fixture
def attach(monkeypatch):
    """A context manager: an executor attached to ``engine``, shut down before the engine stops."""

    @contextlib.contextmanager
    def attach_to(engine, **kwargs):
        monkeypatch.setenv("TLLM_ENGINE_ADDRESS", engine.address)
        executor = GenerationExecutor.create(world_size=1, **kwargs)
        try:
            yield executor
        finally:
            if not executor.doing_shutdown:
                executor.shutdown()

    return attach_to


def test_requests_reach_the_engine_and_come_back(attach):
    with CountingEngine() as engine, attach(engine) as executor:
        assert isinstance(executor, GenerationExecutorFrontendProxy)

        streaming = executor.submit(
            GenerationRequest([5, 6, 7], SamplingParams(max_tokens=3), streaming=True)
        )
        whole = executor.submit(GenerationRequest([1], SamplingParams(max_tokens=2)))
        assert streaming.result(timeout=30).outputs[0].token_ids == [8, 9, 10]
        assert whole.result(timeout=30).outputs[0].token_ids == [2, 3]

        (submit, *_) = engine.submits
        request = submit.batch.requests[0]
        assert list(request.prompt) == [5, 6, 7]
        assert request.stream and request.stopping.max_new_tokens == 3


def test_a_request_the_engine_refuses_ends_with_its_error(attach):
    with (
        CountingEngine(reject=lambda handle: "no room for it") as engine,
        attach(engine) as executor,
    ):
        result = executor.submit(GenerationRequest([1, 2], SamplingParams(max_tokens=2)))
        with pytest.raises(RequestError, match="no room for it"):
            result.result(timeout=30)


def test_shutdown_cancels_its_requests_and_leaves_the_engine_running(attach):
    with CountingEngine() as engine, attach(engine) as executor:
        result = executor.submit(GenerationRequest([1], SamplingParams(max_tokens=10**6)))
        assert engine.submit_started.wait(STREAM_TIMEOUT_S)
        executor.shutdown()
        assert ("cancel", [result.request_id]) in engine.calls
        assert not any(command.HasField("shutdown") for command in engine.commands)


def test_postprocess_workers_need_trtllm_rank_0(attach):
    with CountingEngine() as engine:
        with pytest.raises(ValueError, match="Postprocess workers need TRT-LLM's rank 0"):
            with attach(
                engine,
                postproc_worker_config=PostprocWorkerConfig(
                    num_postprocess_workers=2, postprocess_tokenizer_dir="unused"
                ),
            ):
                pass


def test_the_engine_says_what_it_is_and_answers_commands(attach):
    info = pb.EngineInfo(engine_id="counting", build_id="test")
    wire.encode_kv_capacity({"maxNumBlocks": 4, "tokensPerBlock": 16}, info.kv)
    wire.encode_engine_config({"dtype": "float32"}, info)
    info.startup.stages.CopyFrom(wire.encode_value({"load": {"seconds": 0.5}}))
    events = wire.encode_kv_events(sample_events())

    def reply(command: pb.Command) -> pb.CommandReply:
        kind = command.WhichOneof("cmd")
        if kind == "get_kv_events":
            return pb.CommandReply(kv_events=events)
        if kind == "get_kv_capacity":
            return pb.CommandReply(kv_capacity=info.kv)
        return pb.CommandReply(error=pb.Error(code=pb.ERROR_CODE_UNSUPPORTED, message=kind))

    with CountingEngine(info=info, reply=reply) as engine, attach(engine) as executor:
        assert executor.get_kv_cache_capacity() == {
            "maxNumBlocks": 4,
            "tokensPerBlock": 16,
            "maxNumTokens": 64,
        }
        assert executor.get_engine_config() == {
            "dtype": "float32",
            "kv_cache_dtype": None,
            "quantization": None,
        }
        assert executor.get_startup_metrics() == {"load": {"seconds": 0.5}}
        assert executor.get_disaggregated_params() == {}
        assert executor.get_kv_events(timeout=1) == json.loads(
            json.dumps(KVCacheEventSerializer.serialize(sample_events()))
        )
        # what the engine does not serve raises as it says
        with pytest.raises(RuntimeError, match="get_memory_report"):
            executor.collective_rpc("get_memory_report")
