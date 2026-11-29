# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Iterable as _Iterable, Mapping as _Mapping, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class LogprobMode(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    LOGPROB_MODE_RAW: _ClassVar[LogprobMode]
    LOGPROB_MODE_PROCESSED: _ClassVar[LogprobMode]

class LoraFormat(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    LORA_FORMAT_HF: _ClassVar[LoraFormat]
    LORA_FORMAT_NEMO: _ClassVar[LoraFormat]

class KvTransferMode(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    KV_TRANSFER_MODE_DRAM: _ClassVar[KvTransferMode]
    KV_TRANSFER_MODE_GDS: _ClassVar[KvTransferMode]
    KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK: _ClassVar[KvTransferMode]

class DisaggPhase(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    DISAGG_PHASE_BOTH: _ClassVar[DisaggPhase]
    DISAGG_PHASE_CONTEXT_ONLY: _ClassVar[DisaggPhase]
    DISAGG_PHASE_GENERATION_ONLY: _ClassVar[DisaggPhase]

class DisaggScheduleStyle(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    DISAGG_SCHEDULE_STYLE_CONTEXT_FIRST: _ClassVar[DisaggScheduleStyle]
    DISAGG_SCHEDULE_STYLE_GENERATION_FIRST: _ClassVar[DisaggScheduleStyle]

class CancelReason(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    CANCEL_REASON_UNSPECIFIED: _ClassVar[CancelReason]
    CANCEL_REASON_CLIENT_DISCONNECTED: _ClassVar[CancelReason]
    CANCEL_REASON_STOP_STRING: _ClassVar[CancelReason]
    CANCEL_REASON_TERMINATED: _ClassVar[CancelReason]
    CANCEL_REASON_DEADLINE: _ClassVar[CancelReason]
    CANCEL_REASON_SHUTDOWN: _ClassVar[CancelReason]

class FinishReason(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    FINISH_REASON_NOT_FINISHED: _ClassVar[FinishReason]
    FINISH_REASON_END_ID: _ClassVar[FinishReason]
    FINISH_REASON_STOP_SEQUENCE: _ClassVar[FinishReason]
    FINISH_REASON_LENGTH: _ClassVar[FinishReason]
    FINISH_REASON_TIMED_OUT: _ClassVar[FinishReason]
    FINISH_REASON_CANCELLED: _ClassVar[FinishReason]
    FINISH_REASON_ERROR: _ClassVar[FinishReason]
    FINISH_REASON_CONTEXT_DONE: _ClassVar[FinishReason]

class ErrorCode(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    ERROR_CODE_UNSPECIFIED: _ClassVar[ErrorCode]
    ERROR_CODE_INVALID_REQUEST: _ClassVar[ErrorCode]
    ERROR_CODE_CONTEXT_TOO_LONG: _ClassVar[ErrorCode]
    ERROR_CODE_UNSUPPORTED: _ClassVar[ErrorCode]
    ERROR_CODE_LORA_CONFLICT: _ClassVar[ErrorCode]
    ERROR_CODE_KV_TRANSFER_FAILED: _ClassVar[ErrorCode]
    ERROR_CODE_KV_TRANSFER_TIMEOUT: _ClassVar[ErrorCode]
    ERROR_CODE_INCOMPLETE_CONTEXT_LOGITS: _ClassVar[ErrorCode]
    ERROR_CODE_INTERNAL: _ClassVar[ErrorCode]
    ERROR_CODE_ENGINE_DEAD: _ClassVar[ErrorCode]
    ERROR_CODE_CONFLICT: _ClassVar[ErrorCode]

class DType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    DTYPE_UNSPECIFIED: _ClassVar[DType]
    DTYPE_F32: _ClassVar[DType]
    DTYPE_F16: _ClassVar[DType]
    DTYPE_BF16: _ClassVar[DType]
    DTYPE_FP8_E4M3: _ClassVar[DType]
    DTYPE_I64: _ClassVar[DType]
    DTYPE_I32: _ClassVar[DType]
    DTYPE_I8: _ClassVar[DType]
    DTYPE_U8: _ClassVar[DType]
    DTYPE_BOOL: _ClassVar[DType]
    DTYPE_F64: _ClassVar[DType]
LOGPROB_MODE_RAW: LogprobMode
LOGPROB_MODE_PROCESSED: LogprobMode
LORA_FORMAT_HF: LoraFormat
LORA_FORMAT_NEMO: LoraFormat
KV_TRANSFER_MODE_DRAM: KvTransferMode
KV_TRANSFER_MODE_GDS: KvTransferMode
KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK: KvTransferMode
DISAGG_PHASE_BOTH: DisaggPhase
DISAGG_PHASE_CONTEXT_ONLY: DisaggPhase
DISAGG_PHASE_GENERATION_ONLY: DisaggPhase
DISAGG_SCHEDULE_STYLE_CONTEXT_FIRST: DisaggScheduleStyle
DISAGG_SCHEDULE_STYLE_GENERATION_FIRST: DisaggScheduleStyle
CANCEL_REASON_UNSPECIFIED: CancelReason
CANCEL_REASON_CLIENT_DISCONNECTED: CancelReason
CANCEL_REASON_STOP_STRING: CancelReason
CANCEL_REASON_TERMINATED: CancelReason
CANCEL_REASON_DEADLINE: CancelReason
CANCEL_REASON_SHUTDOWN: CancelReason
FINISH_REASON_NOT_FINISHED: FinishReason
FINISH_REASON_END_ID: FinishReason
FINISH_REASON_STOP_SEQUENCE: FinishReason
FINISH_REASON_LENGTH: FinishReason
FINISH_REASON_TIMED_OUT: FinishReason
FINISH_REASON_CANCELLED: FinishReason
FINISH_REASON_ERROR: FinishReason
FINISH_REASON_CONTEXT_DONE: FinishReason
ERROR_CODE_UNSPECIFIED: ErrorCode
ERROR_CODE_INVALID_REQUEST: ErrorCode
ERROR_CODE_CONTEXT_TOO_LONG: ErrorCode
ERROR_CODE_UNSUPPORTED: ErrorCode
ERROR_CODE_LORA_CONFLICT: ErrorCode
ERROR_CODE_KV_TRANSFER_FAILED: ErrorCode
ERROR_CODE_KV_TRANSFER_TIMEOUT: ErrorCode
ERROR_CODE_INCOMPLETE_CONTEXT_LOGITS: ErrorCode
ERROR_CODE_INTERNAL: ErrorCode
ERROR_CODE_ENGINE_DEAD: ErrorCode
ERROR_CODE_CONFLICT: ErrorCode
DTYPE_UNSPECIFIED: DType
DTYPE_F32: DType
DTYPE_F16: DType
DTYPE_BF16: DType
DTYPE_FP8_E4M3: DType
DTYPE_I64: DType
DTYPE_I32: DType
DTYPE_I8: DType
DTYPE_U8: DType
DTYPE_BOOL: DType
DTYPE_F64: DType

class HelloRequest(_message.Message):
    __slots__ = ("build_id", "frontend_id")
    BUILD_ID_FIELD_NUMBER: _ClassVar[int]
    FRONTEND_ID_FIELD_NUMBER: _ClassVar[int]
    build_id: str
    frontend_id: int
    def __init__(self, build_id: _Optional[str] = ..., frontend_id: _Optional[int] = ...) -> None: ...

class EngineInfo(_message.Message):
    __slots__ = ("build_id", "engine_id", "model", "limits", "kv", "parallel", "features", "disagg", "startup", "kv_event_sources", "output_sources", "node")
    BUILD_ID_FIELD_NUMBER: _ClassVar[int]
    ENGINE_ID_FIELD_NUMBER: _ClassVar[int]
    MODEL_FIELD_NUMBER: _ClassVar[int]
    LIMITS_FIELD_NUMBER: _ClassVar[int]
    KV_FIELD_NUMBER: _ClassVar[int]
    PARALLEL_FIELD_NUMBER: _ClassVar[int]
    FEATURES_FIELD_NUMBER: _ClassVar[int]
    DISAGG_FIELD_NUMBER: _ClassVar[int]
    STARTUP_FIELD_NUMBER: _ClassVar[int]
    KV_EVENT_SOURCES_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_SOURCES_FIELD_NUMBER: _ClassVar[int]
    NODE_FIELD_NUMBER: _ClassVar[int]
    build_id: str
    engine_id: str
    model: ModelInfo
    limits: Limits
    kv: KvInfo
    parallel: Parallelism
    features: Features
    disagg: DisaggInfo
    startup: StartupMetrics
    kv_event_sources: _containers.RepeatedCompositeFieldContainer[KvEventSource]
    output_sources: _containers.RepeatedCompositeFieldContainer[OutputSource]
    node: EngineNode
    def __init__(self, build_id: _Optional[str] = ..., engine_id: _Optional[str] = ..., model: _Optional[_Union[ModelInfo, _Mapping]] = ..., limits: _Optional[_Union[Limits, _Mapping]] = ..., kv: _Optional[_Union[KvInfo, _Mapping]] = ..., parallel: _Optional[_Union[Parallelism, _Mapping]] = ..., features: _Optional[_Union[Features, _Mapping]] = ..., disagg: _Optional[_Union[DisaggInfo, _Mapping]] = ..., startup: _Optional[_Union[StartupMetrics, _Mapping]] = ..., kv_event_sources: _Optional[_Iterable[_Union[KvEventSource, _Mapping]]] = ..., output_sources: _Optional[_Iterable[_Union[OutputSource, _Mapping]]] = ..., node: _Optional[_Union[EngineNode, _Mapping]] = ...) -> None: ...

class ModelInfo(_message.Message):
    __slots__ = ("name", "architecture", "vocab_size", "is_generation_model", "is_encoder_decoder", "encoder_only", "dtype", "quantization")
    NAME_FIELD_NUMBER: _ClassVar[int]
    ARCHITECTURE_FIELD_NUMBER: _ClassVar[int]
    VOCAB_SIZE_FIELD_NUMBER: _ClassVar[int]
    IS_GENERATION_MODEL_FIELD_NUMBER: _ClassVar[int]
    IS_ENCODER_DECODER_FIELD_NUMBER: _ClassVar[int]
    ENCODER_ONLY_FIELD_NUMBER: _ClassVar[int]
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    QUANTIZATION_FIELD_NUMBER: _ClassVar[int]
    name: str
    architecture: str
    vocab_size: int
    is_generation_model: bool
    is_encoder_decoder: bool
    encoder_only: bool
    dtype: str
    quantization: str
    def __init__(self, name: _Optional[str] = ..., architecture: _Optional[str] = ..., vocab_size: _Optional[int] = ..., is_generation_model: bool = ..., is_encoder_decoder: bool = ..., encoder_only: bool = ..., dtype: _Optional[str] = ..., quantization: _Optional[str] = ...) -> None: ...

class Limits(_message.Message):
    __slots__ = ("max_seq_len", "max_num_tokens", "max_batch_size", "max_beam_width", "max_draft_len", "max_logprobs")
    MAX_SEQ_LEN_FIELD_NUMBER: _ClassVar[int]
    MAX_NUM_TOKENS_FIELD_NUMBER: _ClassVar[int]
    MAX_BATCH_SIZE_FIELD_NUMBER: _ClassVar[int]
    MAX_BEAM_WIDTH_FIELD_NUMBER: _ClassVar[int]
    MAX_DRAFT_LEN_FIELD_NUMBER: _ClassVar[int]
    MAX_LOGPROBS_FIELD_NUMBER: _ClassVar[int]
    max_seq_len: int
    max_num_tokens: int
    max_batch_size: int
    max_beam_width: int
    max_draft_len: int
    max_logprobs: int
    def __init__(self, max_seq_len: _Optional[int] = ..., max_num_tokens: _Optional[int] = ..., max_batch_size: _Optional[int] = ..., max_beam_width: _Optional[int] = ..., max_draft_len: _Optional[int] = ..., max_logprobs: _Optional[int] = ...) -> None: ...

class KvInfo(_message.Message):
    __slots__ = ("tokens_per_block", "total_blocks", "total_host_blocks", "event_hash_algo", "events_enabled", "dtype")
    TOKENS_PER_BLOCK_FIELD_NUMBER: _ClassVar[int]
    TOTAL_BLOCKS_FIELD_NUMBER: _ClassVar[int]
    TOTAL_HOST_BLOCKS_FIELD_NUMBER: _ClassVar[int]
    EVENT_HASH_ALGO_FIELD_NUMBER: _ClassVar[int]
    EVENTS_ENABLED_FIELD_NUMBER: _ClassVar[int]
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    tokens_per_block: int
    total_blocks: int
    total_host_blocks: int
    event_hash_algo: str
    events_enabled: bool
    dtype: str
    def __init__(self, tokens_per_block: _Optional[int] = ..., total_blocks: _Optional[int] = ..., total_host_blocks: _Optional[int] = ..., event_hash_algo: _Optional[str] = ..., events_enabled: bool = ..., dtype: _Optional[str] = ...) -> None: ...

class Parallelism(_message.Message):
    __slots__ = ("tp", "pp", "cp", "ep", "attention_dp")
    TP_FIELD_NUMBER: _ClassVar[int]
    PP_FIELD_NUMBER: _ClassVar[int]
    CP_FIELD_NUMBER: _ClassVar[int]
    EP_FIELD_NUMBER: _ClassVar[int]
    ATTENTION_DP_FIELD_NUMBER: _ClassVar[int]
    tp: int
    pp: int
    cp: int
    ep: int
    attention_dp: int
    def __init__(self, tp: _Optional[int] = ..., pp: _Optional[int] = ..., cp: _Optional[int] = ..., ep: _Optional[int] = ..., attention_dp: _Optional[int] = ...) -> None: ...

class Features(_message.Message):
    __slots__ = ("guided_decoding_backend", "logits_processors", "additional_outputs", "routed_experts", "watermark", "lora", "multimodal", "disagg_phases")
    GUIDED_DECODING_BACKEND_FIELD_NUMBER: _ClassVar[int]
    LOGITS_PROCESSORS_FIELD_NUMBER: _ClassVar[int]
    ADDITIONAL_OUTPUTS_FIELD_NUMBER: _ClassVar[int]
    ROUTED_EXPERTS_FIELD_NUMBER: _ClassVar[int]
    WATERMARK_FIELD_NUMBER: _ClassVar[int]
    LORA_FIELD_NUMBER: _ClassVar[int]
    MULTIMODAL_FIELD_NUMBER: _ClassVar[int]
    DISAGG_PHASES_FIELD_NUMBER: _ClassVar[int]
    guided_decoding_backend: str
    logits_processors: _containers.RepeatedScalarFieldContainer[str]
    additional_outputs: _containers.RepeatedScalarFieldContainer[str]
    routed_experts: bool
    watermark: bool
    lora: bool
    multimodal: bool
    disagg_phases: _containers.RepeatedScalarFieldContainer[DisaggPhase]
    def __init__(self, guided_decoding_backend: _Optional[str] = ..., logits_processors: _Optional[_Iterable[str]] = ..., additional_outputs: _Optional[_Iterable[str]] = ..., routed_experts: bool = ..., watermark: bool = ..., lora: bool = ..., multimodal: bool = ..., disagg_phases: _Optional[_Iterable[_Union[DisaggPhase, str]]] = ...) -> None: ...

class DisaggInfo(_message.Message):
    __slots__ = ("ctx_dp_rank", "ctx_info_endpoints")
    CTX_DP_RANK_FIELD_NUMBER: _ClassVar[int]
    CTX_INFO_ENDPOINTS_FIELD_NUMBER: _ClassVar[int]
    ctx_dp_rank: int
    ctx_info_endpoints: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, ctx_dp_rank: _Optional[int] = ..., ctx_info_endpoints: _Optional[_Iterable[str]] = ...) -> None: ...

class StartupMetrics(_message.Message):
    __slots__ = ("stages",)
    STAGES_FIELD_NUMBER: _ClassVar[int]
    stages: Value
    def __init__(self, stages: _Optional[_Union[Value, _Mapping]] = ...) -> None: ...

class KvEventSource(_message.Message):
    __slots__ = ("endpoint", "topic", "replay_endpoint", "attention_dp_rank", "encoding", "transport", "schema_version", "buffer_steps", "hwm", "max_queue_size")
    ENDPOINT_FIELD_NUMBER: _ClassVar[int]
    TOPIC_FIELD_NUMBER: _ClassVar[int]
    REPLAY_ENDPOINT_FIELD_NUMBER: _ClassVar[int]
    ATTENTION_DP_RANK_FIELD_NUMBER: _ClassVar[int]
    ENCODING_FIELD_NUMBER: _ClassVar[int]
    TRANSPORT_FIELD_NUMBER: _ClassVar[int]
    SCHEMA_VERSION_FIELD_NUMBER: _ClassVar[int]
    BUFFER_STEPS_FIELD_NUMBER: _ClassVar[int]
    HWM_FIELD_NUMBER: _ClassVar[int]
    MAX_QUEUE_SIZE_FIELD_NUMBER: _ClassVar[int]
    endpoint: str
    topic: str
    replay_endpoint: str
    attention_dp_rank: int
    encoding: str
    transport: str
    schema_version: int
    buffer_steps: int
    hwm: int
    max_queue_size: int
    def __init__(self, endpoint: _Optional[str] = ..., topic: _Optional[str] = ..., replay_endpoint: _Optional[str] = ..., attention_dp_rank: _Optional[int] = ..., encoding: _Optional[str] = ..., transport: _Optional[str] = ..., schema_version: _Optional[int] = ..., buffer_steps: _Optional[int] = ..., hwm: _Optional[int] = ..., max_queue_size: _Optional[int] = ...) -> None: ...

class EngineNode(_message.Message):
    __slots__ = ("version", "node_id", "leader", "node_count", "kv_block_size", "local_dp_ranks", "source_owners")
    class SourceOwnersEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: int
        value: str
        def __init__(self, key: _Optional[int] = ..., value: _Optional[str] = ...) -> None: ...
    VERSION_FIELD_NUMBER: _ClassVar[int]
    NODE_ID_FIELD_NUMBER: _ClassVar[int]
    LEADER_FIELD_NUMBER: _ClassVar[int]
    NODE_COUNT_FIELD_NUMBER: _ClassVar[int]
    KV_BLOCK_SIZE_FIELD_NUMBER: _ClassVar[int]
    LOCAL_DP_RANKS_FIELD_NUMBER: _ClassVar[int]
    SOURCE_OWNERS_FIELD_NUMBER: _ClassVar[int]
    version: int
    node_id: str
    leader: bool
    node_count: int
    kv_block_size: int
    local_dp_ranks: _containers.RepeatedScalarFieldContainer[int]
    source_owners: _containers.ScalarMap[int, str]
    def __init__(self, version: _Optional[int] = ..., node_id: _Optional[str] = ..., leader: bool = ..., node_count: _Optional[int] = ..., kv_block_size: _Optional[int] = ..., local_dp_ranks: _Optional[_Iterable[int]] = ..., source_owners: _Optional[_Mapping[int, str]] = ...) -> None: ...

class OutputSource(_message.Message):
    __slots__ = ("id", "endpoint")
    ID_FIELD_NUMBER: _ClassVar[int]
    ENDPOINT_FIELD_NUMBER: _ClassVar[int]
    id: int
    endpoint: str
    def __init__(self, id: _Optional[int] = ..., endpoint: _Optional[str] = ...) -> None: ...

class SubmitFrame(_message.Message):
    __slots__ = ("batch", "objects")
    BATCH_FIELD_NUMBER: _ClassVar[int]
    OBJECTS_FIELD_NUMBER: _ClassVar[int]
    batch: SubmitBatch
    objects: _containers.RepeatedScalarFieldContainer[bytes]
    def __init__(self, batch: _Optional[_Union[SubmitBatch, _Mapping]] = ..., objects: _Optional[_Iterable[bytes]] = ...) -> None: ...

class SubmitBatch(_message.Message):
    __slots__ = ("requests",)
    REQUESTS_FIELD_NUMBER: _ClassVar[int]
    requests: _containers.RepeatedCompositeFieldContainer[Request]
    def __init__(self, requests: _Optional[_Iterable[_Union[Request, _Mapping]]] = ...) -> None: ...

class SubmitAck(_message.Message):
    __slots__ = ("rejected",)
    REJECTED_FIELD_NUMBER: _ClassVar[int]
    rejected: _containers.RepeatedCompositeFieldContainer[Rejected]
    def __init__(self, rejected: _Optional[_Iterable[_Union[Rejected, _Mapping]]] = ...) -> None: ...

class Rejected(_message.Message):
    __slots__ = ("handle", "error")
    HANDLE_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    handle: int
    error: Error
    def __init__(self, handle: _Optional[int] = ..., error: _Optional[_Union[Error, _Mapping]] = ...) -> None: ...

class Request(_message.Message):
    __slots__ = ("handle", "prompt", "prompt_trimmed_prefix", "encoder_input", "multimodal", "stream", "sampling", "stopping", "output", "guided", "logits_processors", "thinking_budget", "watermark", "lora", "scheduling", "kv", "disagg", "frontend_context")
    HANDLE_FIELD_NUMBER: _ClassVar[int]
    PROMPT_FIELD_NUMBER: _ClassVar[int]
    PROMPT_TRIMMED_PREFIX_FIELD_NUMBER: _ClassVar[int]
    ENCODER_INPUT_FIELD_NUMBER: _ClassVar[int]
    MULTIMODAL_FIELD_NUMBER: _ClassVar[int]
    STREAM_FIELD_NUMBER: _ClassVar[int]
    SAMPLING_FIELD_NUMBER: _ClassVar[int]
    STOPPING_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_FIELD_NUMBER: _ClassVar[int]
    GUIDED_FIELD_NUMBER: _ClassVar[int]
    LOGITS_PROCESSORS_FIELD_NUMBER: _ClassVar[int]
    THINKING_BUDGET_FIELD_NUMBER: _ClassVar[int]
    WATERMARK_FIELD_NUMBER: _ClassVar[int]
    LORA_FIELD_NUMBER: _ClassVar[int]
    SCHEDULING_FIELD_NUMBER: _ClassVar[int]
    KV_FIELD_NUMBER: _ClassVar[int]
    DISAGG_FIELD_NUMBER: _ClassVar[int]
    FRONTEND_CONTEXT_FIELD_NUMBER: _ClassVar[int]
    handle: int
    prompt: _containers.RepeatedScalarFieldContainer[int]
    prompt_trimmed_prefix: int
    encoder_input: _containers.RepeatedScalarFieldContainer[int]
    multimodal: Multimodal
    stream: bool
    sampling: Sampling
    stopping: Stopping
    output: OutputOptions
    guided: GuidedDecoding
    logits_processors: _containers.RepeatedCompositeFieldContainer[LogitsProcessor]
    thinking_budget: ThinkingBudget
    watermark: bool
    lora: Lora
    scheduling: Scheduling
    kv: KvOptions
    disagg: Disagg
    frontend_context: bytes
    def __init__(self, handle: _Optional[int] = ..., prompt: _Optional[_Iterable[int]] = ..., prompt_trimmed_prefix: _Optional[int] = ..., encoder_input: _Optional[_Iterable[int]] = ..., multimodal: _Optional[_Union[Multimodal, _Mapping]] = ..., stream: bool = ..., sampling: _Optional[_Union[Sampling, _Mapping]] = ..., stopping: _Optional[_Union[Stopping, _Mapping]] = ..., output: _Optional[_Union[OutputOptions, _Mapping]] = ..., guided: _Optional[_Union[GuidedDecoding, _Mapping]] = ..., logits_processors: _Optional[_Iterable[_Union[LogitsProcessor, _Mapping]]] = ..., thinking_budget: _Optional[_Union[ThinkingBudget, _Mapping]] = ..., watermark: bool = ..., lora: _Optional[_Union[Lora, _Mapping]] = ..., scheduling: _Optional[_Union[Scheduling, _Mapping]] = ..., kv: _Optional[_Union[KvOptions, _Mapping]] = ..., disagg: _Optional[_Union[Disagg, _Mapping]] = ..., frontend_context: _Optional[bytes] = ...) -> None: ...

class Sampling(_message.Message):
    __slots__ = ("beam_width", "num_sequences", "beam_width_array", "temperature", "top_k", "top_p", "top_p_min", "top_p_reset_ids", "top_p_decay", "min_p", "seed", "repetition_penalty", "presence_penalty", "frequency_penalty", "prompt_ignore_length", "no_repeat_ngram_size", "length_penalty", "early_stopping", "beam_search_diversity_rate", "embedding_bias", "token_bias")
    BEAM_WIDTH_FIELD_NUMBER: _ClassVar[int]
    NUM_SEQUENCES_FIELD_NUMBER: _ClassVar[int]
    BEAM_WIDTH_ARRAY_FIELD_NUMBER: _ClassVar[int]
    TEMPERATURE_FIELD_NUMBER: _ClassVar[int]
    TOP_K_FIELD_NUMBER: _ClassVar[int]
    TOP_P_FIELD_NUMBER: _ClassVar[int]
    TOP_P_MIN_FIELD_NUMBER: _ClassVar[int]
    TOP_P_RESET_IDS_FIELD_NUMBER: _ClassVar[int]
    TOP_P_DECAY_FIELD_NUMBER: _ClassVar[int]
    MIN_P_FIELD_NUMBER: _ClassVar[int]
    SEED_FIELD_NUMBER: _ClassVar[int]
    REPETITION_PENALTY_FIELD_NUMBER: _ClassVar[int]
    PRESENCE_PENALTY_FIELD_NUMBER: _ClassVar[int]
    FREQUENCY_PENALTY_FIELD_NUMBER: _ClassVar[int]
    PROMPT_IGNORE_LENGTH_FIELD_NUMBER: _ClassVar[int]
    NO_REPEAT_NGRAM_SIZE_FIELD_NUMBER: _ClassVar[int]
    LENGTH_PENALTY_FIELD_NUMBER: _ClassVar[int]
    EARLY_STOPPING_FIELD_NUMBER: _ClassVar[int]
    BEAM_SEARCH_DIVERSITY_RATE_FIELD_NUMBER: _ClassVar[int]
    EMBEDDING_BIAS_FIELD_NUMBER: _ClassVar[int]
    TOKEN_BIAS_FIELD_NUMBER: _ClassVar[int]
    beam_width: int
    num_sequences: int
    beam_width_array: _containers.RepeatedScalarFieldContainer[int]
    temperature: float
    top_k: int
    top_p: float
    top_p_min: float
    top_p_reset_ids: int
    top_p_decay: float
    min_p: float
    seed: int
    repetition_penalty: float
    presence_penalty: float
    frequency_penalty: float
    prompt_ignore_length: int
    no_repeat_ngram_size: int
    length_penalty: float
    early_stopping: int
    beam_search_diversity_rate: float
    embedding_bias: TensorRef
    token_bias: _containers.RepeatedCompositeFieldContainer[TokenBias]
    def __init__(self, beam_width: _Optional[int] = ..., num_sequences: _Optional[int] = ..., beam_width_array: _Optional[_Iterable[int]] = ..., temperature: _Optional[float] = ..., top_k: _Optional[int] = ..., top_p: _Optional[float] = ..., top_p_min: _Optional[float] = ..., top_p_reset_ids: _Optional[int] = ..., top_p_decay: _Optional[float] = ..., min_p: _Optional[float] = ..., seed: _Optional[int] = ..., repetition_penalty: _Optional[float] = ..., presence_penalty: _Optional[float] = ..., frequency_penalty: _Optional[float] = ..., prompt_ignore_length: _Optional[int] = ..., no_repeat_ngram_size: _Optional[int] = ..., length_penalty: _Optional[float] = ..., early_stopping: _Optional[int] = ..., beam_search_diversity_rate: _Optional[float] = ..., embedding_bias: _Optional[_Union[TensorRef, _Mapping]] = ..., token_bias: _Optional[_Iterable[_Union[TokenBias, _Mapping]]] = ...) -> None: ...

class TokenBias(_message.Message):
    __slots__ = ("id", "bias")
    ID_FIELD_NUMBER: _ClassVar[int]
    BIAS_FIELD_NUMBER: _ClassVar[int]
    id: int
    bias: float
    def __init__(self, id: _Optional[int] = ..., bias: _Optional[float] = ...) -> None: ...

class Stopping(_message.Message):
    __slots__ = ("max_new_tokens", "min_new_tokens", "end_id", "ignore_eos", "stop", "bad")
    MAX_NEW_TOKENS_FIELD_NUMBER: _ClassVar[int]
    MIN_NEW_TOKENS_FIELD_NUMBER: _ClassVar[int]
    END_ID_FIELD_NUMBER: _ClassVar[int]
    IGNORE_EOS_FIELD_NUMBER: _ClassVar[int]
    STOP_FIELD_NUMBER: _ClassVar[int]
    BAD_FIELD_NUMBER: _ClassVar[int]
    max_new_tokens: int
    min_new_tokens: int
    end_id: int
    ignore_eos: bool
    stop: _containers.RepeatedCompositeFieldContainer[TokenSeq]
    bad: _containers.RepeatedCompositeFieldContainer[TokenSeq]
    def __init__(self, max_new_tokens: _Optional[int] = ..., min_new_tokens: _Optional[int] = ..., end_id: _Optional[int] = ..., ignore_eos: bool = ..., stop: _Optional[_Iterable[_Union[TokenSeq, _Mapping]]] = ..., bad: _Optional[_Iterable[_Union[TokenSeq, _Mapping]]] = ...) -> None: ...

class TokenSeq(_message.Message):
    __slots__ = ("ids",)
    IDS_FIELD_NUMBER: _ClassVar[int]
    ids: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, ids: _Optional[_Iterable[int]] = ...) -> None: ...

class OutputOptions(_message.Message):
    __slots__ = ("logprobs", "logprobs_mode", "prompt_logprobs", "context_logits", "generation_logits", "additional_outputs", "routed_experts", "perf_metrics", "time_breakdown", "decoding_stats", "logprobs_values_only", "prompt_logprobs_values_only", "encoder_output")
    LOGPROBS_FIELD_NUMBER: _ClassVar[int]
    LOGPROBS_MODE_FIELD_NUMBER: _ClassVar[int]
    PROMPT_LOGPROBS_FIELD_NUMBER: _ClassVar[int]
    CONTEXT_LOGITS_FIELD_NUMBER: _ClassVar[int]
    GENERATION_LOGITS_FIELD_NUMBER: _ClassVar[int]
    ADDITIONAL_OUTPUTS_FIELD_NUMBER: _ClassVar[int]
    ROUTED_EXPERTS_FIELD_NUMBER: _ClassVar[int]
    PERF_METRICS_FIELD_NUMBER: _ClassVar[int]
    TIME_BREAKDOWN_FIELD_NUMBER: _ClassVar[int]
    DECODING_STATS_FIELD_NUMBER: _ClassVar[int]
    LOGPROBS_VALUES_ONLY_FIELD_NUMBER: _ClassVar[int]
    PROMPT_LOGPROBS_VALUES_ONLY_FIELD_NUMBER: _ClassVar[int]
    ENCODER_OUTPUT_FIELD_NUMBER: _ClassVar[int]
    logprobs: int
    logprobs_mode: LogprobMode
    prompt_logprobs: int
    context_logits: bool
    generation_logits: bool
    additional_outputs: _containers.RepeatedScalarFieldContainer[str]
    routed_experts: bool
    perf_metrics: bool
    time_breakdown: bool
    decoding_stats: bool
    logprobs_values_only: bool
    prompt_logprobs_values_only: bool
    encoder_output: bool
    def __init__(self, logprobs: _Optional[int] = ..., logprobs_mode: _Optional[_Union[LogprobMode, str]] = ..., prompt_logprobs: _Optional[int] = ..., context_logits: bool = ..., generation_logits: bool = ..., additional_outputs: _Optional[_Iterable[str]] = ..., routed_experts: bool = ..., perf_metrics: bool = ..., time_breakdown: bool = ..., decoding_stats: bool = ..., logprobs_values_only: bool = ..., prompt_logprobs_values_only: bool = ..., encoder_output: bool = ...) -> None: ...

class GuidedDecoding(_message.Message):
    __slots__ = ("json_schema", "regex", "ebnf_grammar", "json_object", "structural_tag")
    JSON_SCHEMA_FIELD_NUMBER: _ClassVar[int]
    REGEX_FIELD_NUMBER: _ClassVar[int]
    EBNF_GRAMMAR_FIELD_NUMBER: _ClassVar[int]
    JSON_OBJECT_FIELD_NUMBER: _ClassVar[int]
    STRUCTURAL_TAG_FIELD_NUMBER: _ClassVar[int]
    json_schema: str
    regex: str
    ebnf_grammar: str
    json_object: bool
    structural_tag: str
    def __init__(self, json_schema: _Optional[str] = ..., regex: _Optional[str] = ..., ebnf_grammar: _Optional[str] = ..., json_object: bool = ..., structural_tag: _Optional[str] = ...) -> None: ...

class LogitsProcessor(_message.Message):
    __slots__ = ("name", "object", "args")
    NAME_FIELD_NUMBER: _ClassVar[int]
    OBJECT_FIELD_NUMBER: _ClassVar[int]
    ARGS_FIELD_NUMBER: _ClassVar[int]
    name: str
    object: int
    args: bytes
    def __init__(self, name: _Optional[str] = ..., object: _Optional[int] = ..., args: _Optional[bytes] = ...) -> None: ...

class ThinkingBudget(_message.Message):
    __slots__ = ("budget", "start_ids", "end_ids")
    BUDGET_FIELD_NUMBER: _ClassVar[int]
    START_IDS_FIELD_NUMBER: _ClassVar[int]
    END_IDS_FIELD_NUMBER: _ClassVar[int]
    budget: int
    start_ids: _containers.RepeatedScalarFieldContainer[int]
    end_ids: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, budget: _Optional[int] = ..., start_ids: _Optional[_Iterable[int]] = ..., end_ids: _Optional[_Iterable[int]] = ...) -> None: ...

class Lora(_message.Message):
    __slots__ = ("id", "path", "format")
    ID_FIELD_NUMBER: _ClassVar[int]
    PATH_FIELD_NUMBER: _ClassVar[int]
    FORMAT_FIELD_NUMBER: _ClassVar[int]
    id: int
    path: str
    format: LoraFormat
    def __init__(self, id: _Optional[int] = ..., path: _Optional[str] = ..., format: _Optional[_Union[LoraFormat, str]] = ...) -> None: ...

class Scheduling(_message.Message):
    __slots__ = ("priority", "attention_dp_rank", "attention_dp_strict", "agent_hierarchy", "subagent_affinity_id", "arrival_time_ns")
    PRIORITY_FIELD_NUMBER: _ClassVar[int]
    ATTENTION_DP_RANK_FIELD_NUMBER: _ClassVar[int]
    ATTENTION_DP_STRICT_FIELD_NUMBER: _ClassVar[int]
    AGENT_HIERARCHY_FIELD_NUMBER: _ClassVar[int]
    SUBAGENT_AFFINITY_ID_FIELD_NUMBER: _ClassVar[int]
    ARRIVAL_TIME_NS_FIELD_NUMBER: _ClassVar[int]
    priority: float
    attention_dp_rank: int
    attention_dp_strict: bool
    agent_hierarchy: _containers.RepeatedCompositeFieldContainer[AgentHop]
    subagent_affinity_id: str
    arrival_time_ns: int
    def __init__(self, priority: _Optional[float] = ..., attention_dp_rank: _Optional[int] = ..., attention_dp_strict: bool = ..., agent_hierarchy: _Optional[_Iterable[_Union[AgentHop, _Mapping]]] = ..., subagent_affinity_id: _Optional[str] = ..., arrival_time_ns: _Optional[int] = ...) -> None: ...

class AgentHop(_message.Message):
    __slots__ = ("name", "index")
    NAME_FIELD_NUMBER: _ClassVar[int]
    INDEX_FIELD_NUMBER: _ClassVar[int]
    name: str
    index: int
    def __init__(self, name: _Optional[str] = ..., index: _Optional[int] = ...) -> None: ...

class KvOptions(_message.Message):
    __slots__ = ("cache_salt", "conversation_id", "retention", "kv_hints")
    CACHE_SALT_FIELD_NUMBER: _ClassVar[int]
    CONVERSATION_ID_FIELD_NUMBER: _ClassVar[int]
    RETENTION_FIELD_NUMBER: _ClassVar[int]
    KV_HINTS_FIELD_NUMBER: _ClassVar[int]
    cache_salt: str
    conversation_id: str
    retention: KvRetention
    kv_hints: bytes
    def __init__(self, cache_salt: _Optional[str] = ..., conversation_id: _Optional[str] = ..., retention: _Optional[_Union[KvRetention, _Mapping]] = ..., kv_hints: _Optional[bytes] = ...) -> None: ...

class KvRetention(_message.Message):
    __slots__ = ("ranges", "decode_priority", "decode_duration_ms", "transfer_mode", "directory")
    RANGES_FIELD_NUMBER: _ClassVar[int]
    DECODE_PRIORITY_FIELD_NUMBER: _ClassVar[int]
    DECODE_DURATION_MS_FIELD_NUMBER: _ClassVar[int]
    TRANSFER_MODE_FIELD_NUMBER: _ClassVar[int]
    DIRECTORY_FIELD_NUMBER: _ClassVar[int]
    ranges: _containers.RepeatedCompositeFieldContainer[TokenRangeRetention]
    decode_priority: int
    decode_duration_ms: int
    transfer_mode: KvTransferMode
    directory: str
    def __init__(self, ranges: _Optional[_Iterable[_Union[TokenRangeRetention, _Mapping]]] = ..., decode_priority: _Optional[int] = ..., decode_duration_ms: _Optional[int] = ..., transfer_mode: _Optional[_Union[KvTransferMode, str]] = ..., directory: _Optional[str] = ...) -> None: ...

class TokenRangeRetention(_message.Message):
    __slots__ = ("token_start", "token_end", "priority", "duration_ms")
    TOKEN_START_FIELD_NUMBER: _ClassVar[int]
    TOKEN_END_FIELD_NUMBER: _ClassVar[int]
    PRIORITY_FIELD_NUMBER: _ClassVar[int]
    DURATION_MS_FIELD_NUMBER: _ClassVar[int]
    token_start: int
    token_end: int
    priority: int
    duration_ms: int
    def __init__(self, token_start: _Optional[int] = ..., token_end: _Optional[int] = ..., priority: _Optional[int] = ..., duration_ms: _Optional[int] = ...) -> None: ...

class Multimodal(_message.Message):
    __slots__ = ("items", "model_inputs")
    ITEMS_FIELD_NUMBER: _ClassVar[int]
    MODEL_INPUTS_FIELD_NUMBER: _ClassVar[int]
    items: _containers.RepeatedCompositeFieldContainer[MultimodalItem]
    model_inputs: Value
    def __init__(self, items: _Optional[_Iterable[_Union[MultimodalItem, _Mapping]]] = ..., model_inputs: _Optional[_Union[Value, _Mapping]] = ...) -> None: ...

class MultimodalItem(_message.Message):
    __slots__ = ("hash", "uuid", "position", "length", "run_positions", "run_lengths")
    HASH_FIELD_NUMBER: _ClassVar[int]
    UUID_FIELD_NUMBER: _ClassVar[int]
    POSITION_FIELD_NUMBER: _ClassVar[int]
    LENGTH_FIELD_NUMBER: _ClassVar[int]
    RUN_POSITIONS_FIELD_NUMBER: _ClassVar[int]
    RUN_LENGTHS_FIELD_NUMBER: _ClassVar[int]
    hash: _containers.RepeatedScalarFieldContainer[int]
    uuid: str
    position: int
    length: int
    run_positions: _containers.RepeatedScalarFieldContainer[int]
    run_lengths: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, hash: _Optional[_Iterable[int]] = ..., uuid: _Optional[str] = ..., position: _Optional[int] = ..., length: _Optional[int] = ..., run_positions: _Optional[_Iterable[int]] = ..., run_lengths: _Optional[_Iterable[int]] = ...) -> None: ...

class Disagg(_message.Message):
    __slots__ = ("phase", "schedule", "disagg_request_id", "orig_elapsed_s", "kv_import", "prefill_usage", "encoder_import")
    PHASE_FIELD_NUMBER: _ClassVar[int]
    SCHEDULE_FIELD_NUMBER: _ClassVar[int]
    DISAGG_REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    ORIG_ELAPSED_S_FIELD_NUMBER: _ClassVar[int]
    KV_IMPORT_FIELD_NUMBER: _ClassVar[int]
    PREFILL_USAGE_FIELD_NUMBER: _ClassVar[int]
    ENCODER_IMPORT_FIELD_NUMBER: _ClassVar[int]
    phase: DisaggPhase
    schedule: DisaggScheduleStyle
    disagg_request_id: int
    orig_elapsed_s: float
    kv_import: bytes
    prefill_usage: PrefillUsage
    encoder_import: bytes
    def __init__(self, phase: _Optional[_Union[DisaggPhase, str]] = ..., schedule: _Optional[_Union[DisaggScheduleStyle, str]] = ..., disagg_request_id: _Optional[int] = ..., orig_elapsed_s: _Optional[float] = ..., kv_import: _Optional[bytes] = ..., prefill_usage: _Optional[_Union[PrefillUsage, _Mapping]] = ..., encoder_import: _Optional[bytes] = ...) -> None: ...

class PrefillUsage(_message.Message):
    __slots__ = ("prompt_tokens", "cached_tokens")
    PROMPT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    CACHED_TOKENS_FIELD_NUMBER: _ClassVar[int]
    prompt_tokens: int
    cached_tokens: int
    def __init__(self, prompt_tokens: _Optional[int] = ..., cached_tokens: _Optional[int] = ...) -> None: ...

class Value(_message.Message):
    __slots__ = ("none", "flag", "integer", "number", "text", "raw", "tensor", "list", "tuple", "map", "object")
    NONE_FIELD_NUMBER: _ClassVar[int]
    FLAG_FIELD_NUMBER: _ClassVar[int]
    INTEGER_FIELD_NUMBER: _ClassVar[int]
    NUMBER_FIELD_NUMBER: _ClassVar[int]
    TEXT_FIELD_NUMBER: _ClassVar[int]
    RAW_FIELD_NUMBER: _ClassVar[int]
    TENSOR_FIELD_NUMBER: _ClassVar[int]
    LIST_FIELD_NUMBER: _ClassVar[int]
    TUPLE_FIELD_NUMBER: _ClassVar[int]
    MAP_FIELD_NUMBER: _ClassVar[int]
    OBJECT_FIELD_NUMBER: _ClassVar[int]
    none: bool
    flag: bool
    integer: int
    number: float
    text: str
    raw: bytes
    tensor: TensorRef
    list: Values
    tuple: Values
    map: Fields
    object: int
    def __init__(self, none: bool = ..., flag: bool = ..., integer: _Optional[int] = ..., number: _Optional[float] = ..., text: _Optional[str] = ..., raw: _Optional[bytes] = ..., tensor: _Optional[_Union[TensorRef, _Mapping]] = ..., list: _Optional[_Union[Values, _Mapping]] = ..., tuple: _Optional[_Union[Values, _Mapping]] = ..., map: _Optional[_Union[Fields, _Mapping]] = ..., object: _Optional[int] = ...) -> None: ...

class Values(_message.Message):
    __slots__ = ("items",)
    ITEMS_FIELD_NUMBER: _ClassVar[int]
    items: _containers.RepeatedCompositeFieldContainer[Value]
    def __init__(self, items: _Optional[_Iterable[_Union[Value, _Mapping]]] = ...) -> None: ...

class Fields(_message.Message):
    __slots__ = ("fields",)
    FIELDS_FIELD_NUMBER: _ClassVar[int]
    fields: _containers.RepeatedCompositeFieldContainer[Field]
    def __init__(self, fields: _Optional[_Iterable[_Union[Field, _Mapping]]] = ...) -> None: ...

class Field(_message.Message):
    __slots__ = ("key", "value")
    KEY_FIELD_NUMBER: _ClassVar[int]
    VALUE_FIELD_NUMBER: _ClassVar[int]
    key: Value
    value: Value
    def __init__(self, key: _Optional[_Union[Value, _Mapping]] = ..., value: _Optional[_Union[Value, _Mapping]] = ...) -> None: ...

class CancelBatch(_message.Message):
    __slots__ = ("cancels", "all", "all_reason", "frontend_id")
    CANCELS_FIELD_NUMBER: _ClassVar[int]
    ALL_FIELD_NUMBER: _ClassVar[int]
    ALL_REASON_FIELD_NUMBER: _ClassVar[int]
    FRONTEND_ID_FIELD_NUMBER: _ClassVar[int]
    cancels: _containers.RepeatedCompositeFieldContainer[Cancel]
    all: bool
    all_reason: CancelReason
    frontend_id: int
    def __init__(self, cancels: _Optional[_Iterable[_Union[Cancel, _Mapping]]] = ..., all: bool = ..., all_reason: _Optional[_Union[CancelReason, str]] = ..., frontend_id: _Optional[int] = ...) -> None: ...

class Cancel(_message.Message):
    __slots__ = ("handle", "reason")
    HANDLE_FIELD_NUMBER: _ClassVar[int]
    REASON_FIELD_NUMBER: _ClassVar[int]
    handle: int
    reason: CancelReason
    def __init__(self, handle: _Optional[int] = ..., reason: _Optional[_Union[CancelReason, str]] = ...) -> None: ...

class Ack(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class StepsRequest(_message.Message):
    __slots__ = ("frontend_id", "source", "partitions", "partition")
    FRONTEND_ID_FIELD_NUMBER: _ClassVar[int]
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    PARTITIONS_FIELD_NUMBER: _ClassVar[int]
    PARTITION_FIELD_NUMBER: _ClassVar[int]
    frontend_id: int
    source: int
    partitions: int
    partition: int
    def __init__(self, frontend_id: _Optional[int] = ..., source: _Optional[int] = ..., partitions: _Optional[int] = ..., partition: _Optional[int] = ...) -> None: ...

class StepFrame(_message.Message):
    __slots__ = ("output", "buffers")
    OUTPUT_FIELD_NUMBER: _ClassVar[int]
    BUFFERS_FIELD_NUMBER: _ClassVar[int]
    output: StepOutput
    buffers: _containers.RepeatedScalarFieldContainer[bytes]
    def __init__(self, output: _Optional[_Union[StepOutput, _Mapping]] = ..., buffers: _Optional[_Iterable[bytes]] = ...) -> None: ...

class StepOutput(_message.Message):
    __slots__ = ("step", "emit_time_ns", "source", "handles", "seq", "offsets", "tokens", "finish", "stop_index", "replace_from", "logprobs", "cum_logprobs", "decoding_iter", "avg_decoded_tokens_per_iter", "extras")
    STEP_FIELD_NUMBER: _ClassVar[int]
    EMIT_TIME_NS_FIELD_NUMBER: _ClassVar[int]
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    HANDLES_FIELD_NUMBER: _ClassVar[int]
    SEQ_FIELD_NUMBER: _ClassVar[int]
    OFFSETS_FIELD_NUMBER: _ClassVar[int]
    TOKENS_FIELD_NUMBER: _ClassVar[int]
    FINISH_FIELD_NUMBER: _ClassVar[int]
    STOP_INDEX_FIELD_NUMBER: _ClassVar[int]
    REPLACE_FROM_FIELD_NUMBER: _ClassVar[int]
    LOGPROBS_FIELD_NUMBER: _ClassVar[int]
    CUM_LOGPROBS_FIELD_NUMBER: _ClassVar[int]
    DECODING_ITER_FIELD_NUMBER: _ClassVar[int]
    AVG_DECODED_TOKENS_PER_ITER_FIELD_NUMBER: _ClassVar[int]
    EXTRAS_FIELD_NUMBER: _ClassVar[int]
    step: int
    emit_time_ns: int
    source: int
    handles: _containers.RepeatedScalarFieldContainer[int]
    seq: _containers.RepeatedScalarFieldContainer[int]
    offsets: _containers.RepeatedScalarFieldContainer[int]
    tokens: _containers.RepeatedScalarFieldContainer[int]
    finish: _containers.RepeatedScalarFieldContainer[FinishReason]
    stop_index: _containers.RepeatedScalarFieldContainer[int]
    replace_from: _containers.RepeatedScalarFieldContainer[int]
    logprobs: TokenLogprobs
    cum_logprobs: _containers.RepeatedScalarFieldContainer[float]
    decoding_iter: _containers.RepeatedScalarFieldContainer[int]
    avg_decoded_tokens_per_iter: _containers.RepeatedScalarFieldContainer[float]
    extras: _containers.RepeatedCompositeFieldContainer[RowExtra]
    def __init__(self, step: _Optional[int] = ..., emit_time_ns: _Optional[int] = ..., source: _Optional[int] = ..., handles: _Optional[_Iterable[int]] = ..., seq: _Optional[_Iterable[int]] = ..., offsets: _Optional[_Iterable[int]] = ..., tokens: _Optional[_Iterable[int]] = ..., finish: _Optional[_Iterable[_Union[FinishReason, str]]] = ..., stop_index: _Optional[_Iterable[int]] = ..., replace_from: _Optional[_Iterable[int]] = ..., logprobs: _Optional[_Union[TokenLogprobs, _Mapping]] = ..., cum_logprobs: _Optional[_Iterable[float]] = ..., decoding_iter: _Optional[_Iterable[int]] = ..., avg_decoded_tokens_per_iter: _Optional[_Iterable[float]] = ..., extras: _Optional[_Iterable[_Union[RowExtra, _Mapping]]] = ...) -> None: ...

class TokenLogprobs(_message.Message):
    __slots__ = ("logprobs", "ranks", "topk_offsets", "topk_ids", "topk_logprobs", "ids")
    LOGPROBS_FIELD_NUMBER: _ClassVar[int]
    RANKS_FIELD_NUMBER: _ClassVar[int]
    TOPK_OFFSETS_FIELD_NUMBER: _ClassVar[int]
    TOPK_IDS_FIELD_NUMBER: _ClassVar[int]
    TOPK_LOGPROBS_FIELD_NUMBER: _ClassVar[int]
    IDS_FIELD_NUMBER: _ClassVar[int]
    logprobs: _containers.RepeatedScalarFieldContainer[float]
    ranks: _containers.RepeatedScalarFieldContainer[int]
    topk_offsets: _containers.RepeatedScalarFieldContainer[int]
    topk_ids: _containers.RepeatedScalarFieldContainer[int]
    topk_logprobs: _containers.RepeatedScalarFieldContainer[float]
    ids: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, logprobs: _Optional[_Iterable[float]] = ..., ranks: _Optional[_Iterable[int]] = ..., topk_offsets: _Optional[_Iterable[int]] = ..., topk_ids: _Optional[_Iterable[int]] = ..., topk_logprobs: _Optional[_Iterable[float]] = ..., ids: _Optional[_Iterable[int]] = ...) -> None: ...

class RowExtra(_message.Message):
    __slots__ = ("row", "prompt_info", "final_info", "kv_export", "encoder_export", "error", "tensors", "spec", "timing", "request_done", "output_groups", "frontend_context")
    class TensorsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: TensorRef
        def __init__(self, key: _Optional[str] = ..., value: _Optional[_Union[TensorRef, _Mapping]] = ...) -> None: ...
    ROW_FIELD_NUMBER: _ClassVar[int]
    PROMPT_INFO_FIELD_NUMBER: _ClassVar[int]
    FINAL_INFO_FIELD_NUMBER: _ClassVar[int]
    KV_EXPORT_FIELD_NUMBER: _ClassVar[int]
    ENCODER_EXPORT_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    TENSORS_FIELD_NUMBER: _ClassVar[int]
    SPEC_FIELD_NUMBER: _ClassVar[int]
    TIMING_FIELD_NUMBER: _ClassVar[int]
    REQUEST_DONE_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_GROUPS_FIELD_NUMBER: _ClassVar[int]
    FRONTEND_CONTEXT_FIELD_NUMBER: _ClassVar[int]
    row: int
    prompt_info: PromptInfo
    final_info: FinalInfo
    kv_export: bytes
    encoder_export: bytes
    error: Error
    tensors: _containers.MessageMap[str, TensorRef]
    spec: SpecDecodeStats
    timing: RequestTiming
    request_done: bool
    output_groups: _containers.RepeatedScalarFieldContainer[str]
    frontend_context: bytes
    def __init__(self, row: _Optional[int] = ..., prompt_info: _Optional[_Union[PromptInfo, _Mapping]] = ..., final_info: _Optional[_Union[FinalInfo, _Mapping]] = ..., kv_export: _Optional[bytes] = ..., encoder_export: _Optional[bytes] = ..., error: _Optional[_Union[Error, _Mapping]] = ..., tensors: _Optional[_Mapping[str, TensorRef]] = ..., spec: _Optional[_Union[SpecDecodeStats, _Mapping]] = ..., timing: _Optional[_Union[RequestTiming, _Mapping]] = ..., request_done: bool = ..., output_groups: _Optional[_Iterable[str]] = ..., frontend_context: _Optional[bytes] = ...) -> None: ...

class PromptInfo(_message.Message):
    __slots__ = ("cached_tokens", "prompt_logprobs", "ctx_computed_tokens", "ctx_first_begin", "ctx_num_chunks", "prefill_usage")
    CACHED_TOKENS_FIELD_NUMBER: _ClassVar[int]
    PROMPT_LOGPROBS_FIELD_NUMBER: _ClassVar[int]
    CTX_COMPUTED_TOKENS_FIELD_NUMBER: _ClassVar[int]
    CTX_FIRST_BEGIN_FIELD_NUMBER: _ClassVar[int]
    CTX_NUM_CHUNKS_FIELD_NUMBER: _ClassVar[int]
    PREFILL_USAGE_FIELD_NUMBER: _ClassVar[int]
    cached_tokens: int
    prompt_logprobs: TokenLogprobs
    ctx_computed_tokens: int
    ctx_first_begin: int
    ctx_num_chunks: int
    prefill_usage: PrefillUsage
    def __init__(self, cached_tokens: _Optional[int] = ..., prompt_logprobs: _Optional[_Union[TokenLogprobs, _Mapping]] = ..., ctx_computed_tokens: _Optional[int] = ..., ctx_first_begin: _Optional[int] = ..., ctx_num_chunks: _Optional[int] = ..., prefill_usage: _Optional[_Union[PrefillUsage, _Mapping]] = ...) -> None: ...

class FinalInfo(_message.Message):
    __slots__ = ("cached_tokens", "spec", "breakdown", "prefill_usage", "ctx_computed_tokens", "ctx_first_begin", "ctx_num_chunks", "avg_decoded_tokens_per_iter", "decoding_iter")
    CACHED_TOKENS_FIELD_NUMBER: _ClassVar[int]
    SPEC_FIELD_NUMBER: _ClassVar[int]
    BREAKDOWN_FIELD_NUMBER: _ClassVar[int]
    PREFILL_USAGE_FIELD_NUMBER: _ClassVar[int]
    CTX_COMPUTED_TOKENS_FIELD_NUMBER: _ClassVar[int]
    CTX_FIRST_BEGIN_FIELD_NUMBER: _ClassVar[int]
    CTX_NUM_CHUNKS_FIELD_NUMBER: _ClassVar[int]
    AVG_DECODED_TOKENS_PER_ITER_FIELD_NUMBER: _ClassVar[int]
    DECODING_ITER_FIELD_NUMBER: _ClassVar[int]
    cached_tokens: int
    spec: SpecDecodeStats
    breakdown: TimeBreakdown
    prefill_usage: PrefillUsage
    ctx_computed_tokens: int
    ctx_first_begin: int
    ctx_num_chunks: int
    avg_decoded_tokens_per_iter: float
    decoding_iter: int
    def __init__(self, cached_tokens: _Optional[int] = ..., spec: _Optional[_Union[SpecDecodeStats, _Mapping]] = ..., breakdown: _Optional[_Union[TimeBreakdown, _Mapping]] = ..., prefill_usage: _Optional[_Union[PrefillUsage, _Mapping]] = ..., ctx_computed_tokens: _Optional[int] = ..., ctx_first_begin: _Optional[int] = ..., ctx_num_chunks: _Optional[int] = ..., avg_decoded_tokens_per_iter: _Optional[float] = ..., decoding_iter: _Optional[int] = ...) -> None: ...

class SpecDecodeStats(_message.Message):
    __slots__ = ("drafted_per_pos", "accepted_per_pos", "total_drafted", "total_accepted")
    DRAFTED_PER_POS_FIELD_NUMBER: _ClassVar[int]
    ACCEPTED_PER_POS_FIELD_NUMBER: _ClassVar[int]
    TOTAL_DRAFTED_FIELD_NUMBER: _ClassVar[int]
    TOTAL_ACCEPTED_FIELD_NUMBER: _ClassVar[int]
    drafted_per_pos: _containers.RepeatedScalarFieldContainer[int]
    accepted_per_pos: _containers.RepeatedScalarFieldContainer[int]
    total_drafted: int
    total_accepted: int
    def __init__(self, drafted_per_pos: _Optional[_Iterable[int]] = ..., accepted_per_pos: _Optional[_Iterable[int]] = ..., total_drafted: _Optional[int] = ..., total_accepted: _Optional[int] = ...) -> None: ...

class RequestTiming(_message.Message):
    __slots__ = ("arrival_ns", "first_scheduled_ns", "first_token_ns", "last_token_ns", "kv_transfer_start_ns", "kv_transfer_end_ns", "kv_transfer_bytes", "kv_blocks_allocated", "kv_blocks_new", "kv_blocks_reused", "kv_blocks_missed", "first_iter", "last_iter", "kv_cache_hit_rate", "iter", "spec_acceptance_rate", "spec_accepted_tokens", "spec_draft_tokens")
    ARRIVAL_NS_FIELD_NUMBER: _ClassVar[int]
    FIRST_SCHEDULED_NS_FIELD_NUMBER: _ClassVar[int]
    FIRST_TOKEN_NS_FIELD_NUMBER: _ClassVar[int]
    LAST_TOKEN_NS_FIELD_NUMBER: _ClassVar[int]
    KV_TRANSFER_START_NS_FIELD_NUMBER: _ClassVar[int]
    KV_TRANSFER_END_NS_FIELD_NUMBER: _ClassVar[int]
    KV_TRANSFER_BYTES_FIELD_NUMBER: _ClassVar[int]
    KV_BLOCKS_ALLOCATED_FIELD_NUMBER: _ClassVar[int]
    KV_BLOCKS_NEW_FIELD_NUMBER: _ClassVar[int]
    KV_BLOCKS_REUSED_FIELD_NUMBER: _ClassVar[int]
    KV_BLOCKS_MISSED_FIELD_NUMBER: _ClassVar[int]
    FIRST_ITER_FIELD_NUMBER: _ClassVar[int]
    LAST_ITER_FIELD_NUMBER: _ClassVar[int]
    KV_CACHE_HIT_RATE_FIELD_NUMBER: _ClassVar[int]
    ITER_FIELD_NUMBER: _ClassVar[int]
    SPEC_ACCEPTANCE_RATE_FIELD_NUMBER: _ClassVar[int]
    SPEC_ACCEPTED_TOKENS_FIELD_NUMBER: _ClassVar[int]
    SPEC_DRAFT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    arrival_ns: int
    first_scheduled_ns: int
    first_token_ns: int
    last_token_ns: int
    kv_transfer_start_ns: int
    kv_transfer_end_ns: int
    kv_transfer_bytes: int
    kv_blocks_allocated: int
    kv_blocks_new: int
    kv_blocks_reused: int
    kv_blocks_missed: int
    first_iter: int
    last_iter: int
    kv_cache_hit_rate: float
    iter: int
    spec_acceptance_rate: float
    spec_accepted_tokens: int
    spec_draft_tokens: int
    def __init__(self, arrival_ns: _Optional[int] = ..., first_scheduled_ns: _Optional[int] = ..., first_token_ns: _Optional[int] = ..., last_token_ns: _Optional[int] = ..., kv_transfer_start_ns: _Optional[int] = ..., kv_transfer_end_ns: _Optional[int] = ..., kv_transfer_bytes: _Optional[int] = ..., kv_blocks_allocated: _Optional[int] = ..., kv_blocks_new: _Optional[int] = ..., kv_blocks_reused: _Optional[int] = ..., kv_blocks_missed: _Optional[int] = ..., first_iter: _Optional[int] = ..., last_iter: _Optional[int] = ..., kv_cache_hit_rate: _Optional[float] = ..., iter: _Optional[int] = ..., spec_acceptance_rate: _Optional[float] = ..., spec_accepted_tokens: _Optional[int] = ..., spec_draft_tokens: _Optional[int] = ...) -> None: ...

class TimeBreakdown(_message.Message):
    __slots__ = ("steps", "ctx_chunks", "ctx_gpu_forward_ms", "ctx_gpu_sample_ms")
    STEPS_FIELD_NUMBER: _ClassVar[int]
    CTX_CHUNKS_FIELD_NUMBER: _ClassVar[int]
    CTX_GPU_FORWARD_MS_FIELD_NUMBER: _ClassVar[int]
    CTX_GPU_SAMPLE_MS_FIELD_NUMBER: _ClassVar[int]
    steps: _containers.RepeatedCompositeFieldContainer[StepTiming]
    ctx_chunks: _containers.RepeatedCompositeFieldContainer[StepTiming]
    ctx_gpu_forward_ms: float
    ctx_gpu_sample_ms: float
    def __init__(self, steps: _Optional[_Iterable[_Union[StepTiming, _Mapping]]] = ..., ctx_chunks: _Optional[_Iterable[_Union[StepTiming, _Mapping]]] = ..., ctx_gpu_forward_ms: _Optional[float] = ..., ctx_gpu_sample_ms: _Optional[float] = ...) -> None: ...

class StepTiming(_message.Message):
    __slots__ = ("iter", "forward_start_ns", "forward_end_ns", "sample_start_ns", "sample_end_ns", "gpu_forward_ms", "gpu_sample_ms", "token_ns")
    ITER_FIELD_NUMBER: _ClassVar[int]
    FORWARD_START_NS_FIELD_NUMBER: _ClassVar[int]
    FORWARD_END_NS_FIELD_NUMBER: _ClassVar[int]
    SAMPLE_START_NS_FIELD_NUMBER: _ClassVar[int]
    SAMPLE_END_NS_FIELD_NUMBER: _ClassVar[int]
    GPU_FORWARD_MS_FIELD_NUMBER: _ClassVar[int]
    GPU_SAMPLE_MS_FIELD_NUMBER: _ClassVar[int]
    TOKEN_NS_FIELD_NUMBER: _ClassVar[int]
    iter: int
    forward_start_ns: int
    forward_end_ns: int
    sample_start_ns: int
    sample_end_ns: int
    gpu_forward_ms: float
    gpu_sample_ms: float
    token_ns: int
    def __init__(self, iter: _Optional[int] = ..., forward_start_ns: _Optional[int] = ..., forward_end_ns: _Optional[int] = ..., sample_start_ns: _Optional[int] = ..., sample_end_ns: _Optional[int] = ..., gpu_forward_ms: _Optional[float] = ..., gpu_sample_ms: _Optional[float] = ..., token_ns: _Optional[int] = ...) -> None: ...

class Error(_message.Message):
    __slots__ = ("code", "message")
    CODE_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    code: ErrorCode
    message: str
    def __init__(self, code: _Optional[_Union[ErrorCode, str]] = ..., message: _Optional[str] = ...) -> None: ...

class TensorRef(_message.Message):
    __slots__ = ("dtype", "shape", "inline_data", "shm", "cuda_ipc", "buffer", "device")
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    SHAPE_FIELD_NUMBER: _ClassVar[int]
    INLINE_DATA_FIELD_NUMBER: _ClassVar[int]
    SHM_FIELD_NUMBER: _ClassVar[int]
    CUDA_IPC_FIELD_NUMBER: _ClassVar[int]
    BUFFER_FIELD_NUMBER: _ClassVar[int]
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    dtype: DType
    shape: _containers.RepeatedScalarFieldContainer[int]
    inline_data: bytes
    shm: ShmRef
    cuda_ipc: CudaIpcRef
    buffer: int
    device: int
    def __init__(self, dtype: _Optional[_Union[DType, str]] = ..., shape: _Optional[_Iterable[int]] = ..., inline_data: _Optional[bytes] = ..., shm: _Optional[_Union[ShmRef, _Mapping]] = ..., cuda_ipc: _Optional[_Union[CudaIpcRef, _Mapping]] = ..., buffer: _Optional[int] = ..., device: _Optional[int] = ...) -> None: ...

class ShmRef(_message.Message):
    __slots__ = ("name", "offset", "size")
    NAME_FIELD_NUMBER: _ClassVar[int]
    OFFSET_FIELD_NUMBER: _ClassVar[int]
    SIZE_FIELD_NUMBER: _ClassVar[int]
    name: str
    offset: int
    size: int
    def __init__(self, name: _Optional[str] = ..., offset: _Optional[int] = ..., size: _Optional[int] = ...) -> None: ...

class CudaIpcRef(_message.Message):
    __slots__ = ("device", "mem_handle", "offset", "size", "event_handle", "ref_counter_handle", "ref_counter_offset")
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    MEM_HANDLE_FIELD_NUMBER: _ClassVar[int]
    OFFSET_FIELD_NUMBER: _ClassVar[int]
    SIZE_FIELD_NUMBER: _ClassVar[int]
    EVENT_HANDLE_FIELD_NUMBER: _ClassVar[int]
    REF_COUNTER_HANDLE_FIELD_NUMBER: _ClassVar[int]
    REF_COUNTER_OFFSET_FIELD_NUMBER: _ClassVar[int]
    device: int
    mem_handle: bytes
    offset: int
    size: int
    event_handle: bytes
    ref_counter_handle: bytes
    ref_counter_offset: int
    def __init__(self, device: _Optional[int] = ..., mem_handle: _Optional[bytes] = ..., offset: _Optional[int] = ..., size: _Optional[int] = ..., event_handle: _Optional[bytes] = ..., ref_counter_handle: _Optional[bytes] = ..., ref_counter_offset: _Optional[int] = ...) -> None: ...

class Command(_message.Message):
    __slots__ = ("get_stats", "get_kv_events", "get_kv_load", "get_memory_status", "sleep", "wakeup", "update_weights", "reset_prefix_cache", "wait_idle", "start_profile", "stop_profile", "truncate_kv", "get_transceiver_state", "health", "shutdown", "get_kv_capacity", "get_memory_report")
    GET_STATS_FIELD_NUMBER: _ClassVar[int]
    GET_KV_EVENTS_FIELD_NUMBER: _ClassVar[int]
    GET_KV_LOAD_FIELD_NUMBER: _ClassVar[int]
    GET_MEMORY_STATUS_FIELD_NUMBER: _ClassVar[int]
    SLEEP_FIELD_NUMBER: _ClassVar[int]
    WAKEUP_FIELD_NUMBER: _ClassVar[int]
    UPDATE_WEIGHTS_FIELD_NUMBER: _ClassVar[int]
    RESET_PREFIX_CACHE_FIELD_NUMBER: _ClassVar[int]
    WAIT_IDLE_FIELD_NUMBER: _ClassVar[int]
    START_PROFILE_FIELD_NUMBER: _ClassVar[int]
    STOP_PROFILE_FIELD_NUMBER: _ClassVar[int]
    TRUNCATE_KV_FIELD_NUMBER: _ClassVar[int]
    GET_TRANSCEIVER_STATE_FIELD_NUMBER: _ClassVar[int]
    HEALTH_FIELD_NUMBER: _ClassVar[int]
    SHUTDOWN_FIELD_NUMBER: _ClassVar[int]
    GET_KV_CAPACITY_FIELD_NUMBER: _ClassVar[int]
    GET_MEMORY_REPORT_FIELD_NUMBER: _ClassVar[int]
    get_stats: GetStats
    get_kv_events: GetKvEvents
    get_kv_load: Empty
    get_memory_status: Empty
    sleep: MemoryTags
    wakeup: MemoryTags
    update_weights: UpdateWeights
    reset_prefix_cache: Empty
    wait_idle: Empty
    start_profile: StartProfile
    stop_profile: Empty
    truncate_kv: TruncateKv
    get_transceiver_state: Empty
    health: Empty
    shutdown: Empty
    get_kv_capacity: Empty
    get_memory_report: Empty
    def __init__(self, get_stats: _Optional[_Union[GetStats, _Mapping]] = ..., get_kv_events: _Optional[_Union[GetKvEvents, _Mapping]] = ..., get_kv_load: _Optional[_Union[Empty, _Mapping]] = ..., get_memory_status: _Optional[_Union[Empty, _Mapping]] = ..., sleep: _Optional[_Union[MemoryTags, _Mapping]] = ..., wakeup: _Optional[_Union[MemoryTags, _Mapping]] = ..., update_weights: _Optional[_Union[UpdateWeights, _Mapping]] = ..., reset_prefix_cache: _Optional[_Union[Empty, _Mapping]] = ..., wait_idle: _Optional[_Union[Empty, _Mapping]] = ..., start_profile: _Optional[_Union[StartProfile, _Mapping]] = ..., stop_profile: _Optional[_Union[Empty, _Mapping]] = ..., truncate_kv: _Optional[_Union[TruncateKv, _Mapping]] = ..., get_transceiver_state: _Optional[_Union[Empty, _Mapping]] = ..., health: _Optional[_Union[Empty, _Mapping]] = ..., shutdown: _Optional[_Union[Empty, _Mapping]] = ..., get_kv_capacity: _Optional[_Union[Empty, _Mapping]] = ..., get_memory_report: _Optional[_Union[Empty, _Mapping]] = ...) -> None: ...

class CommandReply(_message.Message):
    __slots__ = ("ok", "error", "stats", "kv_events", "kv_load", "memory_status", "transceiver_state", "health", "kv_capacity", "memory_report")
    OK_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    STATS_FIELD_NUMBER: _ClassVar[int]
    KV_EVENTS_FIELD_NUMBER: _ClassVar[int]
    KV_LOAD_FIELD_NUMBER: _ClassVar[int]
    MEMORY_STATUS_FIELD_NUMBER: _ClassVar[int]
    TRANSCEIVER_STATE_FIELD_NUMBER: _ClassVar[int]
    HEALTH_FIELD_NUMBER: _ClassVar[int]
    KV_CAPACITY_FIELD_NUMBER: _ClassVar[int]
    MEMORY_REPORT_FIELD_NUMBER: _ClassVar[int]
    ok: Ack
    error: Error
    stats: Stats
    kv_events: KvEventBatch
    kv_load: KvLoad
    memory_status: MemoryStatus
    transceiver_state: bytes
    health: Health
    kv_capacity: KvInfo
    memory_report: MemoryReport
    def __init__(self, ok: _Optional[_Union[Ack, _Mapping]] = ..., error: _Optional[_Union[Error, _Mapping]] = ..., stats: _Optional[_Union[Stats, _Mapping]] = ..., kv_events: _Optional[_Union[KvEventBatch, _Mapping]] = ..., kv_load: _Optional[_Union[KvLoad, _Mapping]] = ..., memory_status: _Optional[_Union[MemoryStatus, _Mapping]] = ..., transceiver_state: _Optional[bytes] = ..., health: _Optional[_Union[Health, _Mapping]] = ..., kv_capacity: _Optional[_Union[KvInfo, _Mapping]] = ..., memory_report: _Optional[_Union[MemoryReport, _Mapping]] = ...) -> None: ...

class Empty(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class GetStats(_message.Message):
    __slots__ = ("max_iterations", "timeout_ms")
    MAX_ITERATIONS_FIELD_NUMBER: _ClassVar[int]
    TIMEOUT_MS_FIELD_NUMBER: _ClassVar[int]
    max_iterations: int
    timeout_ms: int
    def __init__(self, max_iterations: _Optional[int] = ..., timeout_ms: _Optional[int] = ...) -> None: ...

class Stats(_message.Message):
    __slots__ = ("iteration_stats_json",)
    ITERATION_STATS_JSON_FIELD_NUMBER: _ClassVar[int]
    iteration_stats_json: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, iteration_stats_json: _Optional[_Iterable[str]] = ...) -> None: ...

class GetKvEvents(_message.Message):
    __slots__ = ("timeout_ms",)
    TIMEOUT_MS_FIELD_NUMBER: _ClassVar[int]
    timeout_ms: int
    def __init__(self, timeout_ms: _Optional[int] = ...) -> None: ...

class KvLoad(_message.Message):
    __slots__ = ("time_ns", "used_blocks", "total_blocks", "ranks")
    TIME_NS_FIELD_NUMBER: _ClassVar[int]
    USED_BLOCKS_FIELD_NUMBER: _ClassVar[int]
    TOTAL_BLOCKS_FIELD_NUMBER: _ClassVar[int]
    RANKS_FIELD_NUMBER: _ClassVar[int]
    time_ns: int
    used_blocks: int
    total_blocks: int
    ranks: _containers.RepeatedCompositeFieldContainer[RankLoad]
    def __init__(self, time_ns: _Optional[int] = ..., used_blocks: _Optional[int] = ..., total_blocks: _Optional[int] = ..., ranks: _Optional[_Iterable[_Union[RankLoad, _Mapping]]] = ...) -> None: ...

class RankLoad(_message.Message):
    __slots__ = ("rank", "running_requests", "used_blocks", "total_blocks", "time_ns")
    RANK_FIELD_NUMBER: _ClassVar[int]
    RUNNING_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    USED_BLOCKS_FIELD_NUMBER: _ClassVar[int]
    TOTAL_BLOCKS_FIELD_NUMBER: _ClassVar[int]
    TIME_NS_FIELD_NUMBER: _ClassVar[int]
    rank: int
    running_requests: int
    used_blocks: int
    total_blocks: int
    time_ns: int
    def __init__(self, rank: _Optional[int] = ..., running_requests: _Optional[int] = ..., used_blocks: _Optional[int] = ..., total_blocks: _Optional[int] = ..., time_ns: _Optional[int] = ...) -> None: ...

class MemoryTags(_message.Message):
    __slots__ = ("tags",)
    TAGS_FIELD_NUMBER: _ClassVar[int]
    tags: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, tags: _Optional[_Iterable[str]] = ...) -> None: ...

class MemoryStatus(_message.Message):
    __slots__ = ("state", "parked_tags")
    STATE_FIELD_NUMBER: _ClassVar[int]
    PARKED_TAGS_FIELD_NUMBER: _ClassVar[int]
    state: str
    parked_tags: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, state: _Optional[str] = ..., parked_tags: _Optional[_Iterable[str]] = ...) -> None: ...

class MemoryReport(_message.Message):
    __slots__ = ("reports",)
    REPORTS_FIELD_NUMBER: _ClassVar[int]
    reports: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, reports: _Optional[_Iterable[str]] = ...) -> None: ...

class UpdateWeights(_message.Message):
    __slots__ = ("shards", "finalize")
    SHARDS_FIELD_NUMBER: _ClassVar[int]
    FINALIZE_FIELD_NUMBER: _ClassVar[int]
    shards: _containers.RepeatedCompositeFieldContainer[WeightShard]
    finalize: bool
    def __init__(self, shards: _Optional[_Iterable[_Union[WeightShard, _Mapping]]] = ..., finalize: bool = ...) -> None: ...

class WeightShard(_message.Message):
    __slots__ = ("device_uuid", "params")
    class ParamsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: TensorRef
        def __init__(self, key: _Optional[str] = ..., value: _Optional[_Union[TensorRef, _Mapping]] = ...) -> None: ...
    DEVICE_UUID_FIELD_NUMBER: _ClassVar[int]
    PARAMS_FIELD_NUMBER: _ClassVar[int]
    device_uuid: str
    params: _containers.MessageMap[str, TensorRef]
    def __init__(self, device_uuid: _Optional[str] = ..., params: _Optional[_Mapping[str, TensorRef]] = ...) -> None: ...

class StartProfile(_message.Message):
    __slots__ = ("output_dir", "num_steps", "start_step", "activities")
    OUTPUT_DIR_FIELD_NUMBER: _ClassVar[int]
    NUM_STEPS_FIELD_NUMBER: _ClassVar[int]
    START_STEP_FIELD_NUMBER: _ClassVar[int]
    ACTIVITIES_FIELD_NUMBER: _ClassVar[int]
    output_dir: str
    num_steps: int
    start_step: int
    activities: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, output_dir: _Optional[str] = ..., num_steps: _Optional[int] = ..., start_step: _Optional[int] = ..., activities: _Optional[_Iterable[str]] = ...) -> None: ...

class TruncateKv(_message.Message):
    __slots__ = ("messages", "tokens_to_keep")
    MESSAGES_FIELD_NUMBER: _ClassVar[int]
    TOKENS_TO_KEEP_FIELD_NUMBER: _ClassVar[int]
    messages: _containers.RepeatedScalarFieldContainer[int]
    tokens_to_keep: int
    def __init__(self, messages: _Optional[_Iterable[int]] = ..., tokens_to_keep: _Optional[int] = ...) -> None: ...

class Health(_message.Message):
    __slots__ = ("healthy", "fatal")
    HEALTHY_FIELD_NUMBER: _ClassVar[int]
    FATAL_FIELD_NUMBER: _ClassVar[int]
    healthy: bool
    fatal: Error
    def __init__(self, healthy: bool = ..., fatal: _Optional[_Union[Error, _Mapping]] = ...) -> None: ...

class EventsRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class EngineEvent(_message.Message):
    __slots__ = ("kv", "fatal")
    KV_FIELD_NUMBER: _ClassVar[int]
    FATAL_FIELD_NUMBER: _ClassVar[int]
    kv: KvEventBatch
    fatal: Error
    def __init__(self, kv: _Optional[_Union[KvEventBatch, _Mapping]] = ..., fatal: _Optional[_Union[Error, _Mapping]] = ...) -> None: ...

class KvEventBatch(_message.Message):
    __slots__ = ("time_ns", "events")
    TIME_NS_FIELD_NUMBER: _ClassVar[int]
    EVENTS_FIELD_NUMBER: _ClassVar[int]
    time_ns: int
    events: _containers.RepeatedCompositeFieldContainer[KvEvent]
    def __init__(self, time_ns: _Optional[int] = ..., events: _Optional[_Iterable[_Union[KvEvent, _Mapping]]] = ...) -> None: ...

class KvEvent(_message.Message):
    __slots__ = ("event_id", "window_size", "layer_group", "created", "stored", "removed", "updated", "all_cleared", "hash_algo", "attention_dp_rank")
    EVENT_ID_FIELD_NUMBER: _ClassVar[int]
    WINDOW_SIZE_FIELD_NUMBER: _ClassVar[int]
    LAYER_GROUP_FIELD_NUMBER: _ClassVar[int]
    CREATED_FIELD_NUMBER: _ClassVar[int]
    STORED_FIELD_NUMBER: _ClassVar[int]
    REMOVED_FIELD_NUMBER: _ClassVar[int]
    UPDATED_FIELD_NUMBER: _ClassVar[int]
    ALL_CLEARED_FIELD_NUMBER: _ClassVar[int]
    HASH_ALGO_FIELD_NUMBER: _ClassVar[int]
    ATTENTION_DP_RANK_FIELD_NUMBER: _ClassVar[int]
    event_id: int
    window_size: int
    layer_group: int
    created: KvCreated
    stored: KvStored
    removed: KvRemoved
    updated: KvUpdated
    all_cleared: Empty
    hash_algo: str
    attention_dp_rank: int
    def __init__(self, event_id: _Optional[int] = ..., window_size: _Optional[int] = ..., layer_group: _Optional[int] = ..., created: _Optional[_Union[KvCreated, _Mapping]] = ..., stored: _Optional[_Union[KvStored, _Mapping]] = ..., removed: _Optional[_Union[KvRemoved, _Mapping]] = ..., updated: _Optional[_Union[KvUpdated, _Mapping]] = ..., all_cleared: _Optional[_Union[Empty, _Mapping]] = ..., hash_algo: _Optional[str] = ..., attention_dp_rank: _Optional[int] = ...) -> None: ...

class KvHash(_message.Message):
    __slots__ = ("key", "hex")
    KEY_FIELD_NUMBER: _ClassVar[int]
    HEX_FIELD_NUMBER: _ClassVar[int]
    key: int
    hex: str
    def __init__(self, key: _Optional[int] = ..., hex: _Optional[str] = ...) -> None: ...

class KvCreated(_message.Message):
    __slots__ = ("blocks_per_level",)
    BLOCKS_PER_LEVEL_FIELD_NUMBER: _ClassVar[int]
    blocks_per_level: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, blocks_per_level: _Optional[_Iterable[int]] = ...) -> None: ...

class KvStored(_message.Message):
    __slots__ = ("parent_hash", "blocks")
    PARENT_HASH_FIELD_NUMBER: _ClassVar[int]
    BLOCKS_FIELD_NUMBER: _ClassVar[int]
    parent_hash: KvHash
    blocks: _containers.RepeatedCompositeFieldContainer[KvBlock]
    def __init__(self, parent_hash: _Optional[_Union[KvHash, _Mapping]] = ..., blocks: _Optional[_Iterable[_Union[KvBlock, _Mapping]]] = ...) -> None: ...

class KvBlock(_message.Message):
    __slots__ = ("hash", "tokens", "digest_tokens", "token_extra_ids", "cache_salt", "cache_level", "priority", "lora_id", "mm_keys")
    class DigestTokensEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: int
        value: str
        def __init__(self, key: _Optional[int] = ..., value: _Optional[str] = ...) -> None: ...
    HASH_FIELD_NUMBER: _ClassVar[int]
    TOKENS_FIELD_NUMBER: _ClassVar[int]
    DIGEST_TOKENS_FIELD_NUMBER: _ClassVar[int]
    TOKEN_EXTRA_IDS_FIELD_NUMBER: _ClassVar[int]
    CACHE_SALT_FIELD_NUMBER: _ClassVar[int]
    CACHE_LEVEL_FIELD_NUMBER: _ClassVar[int]
    PRIORITY_FIELD_NUMBER: _ClassVar[int]
    LORA_ID_FIELD_NUMBER: _ClassVar[int]
    MM_KEYS_FIELD_NUMBER: _ClassVar[int]
    hash: KvHash
    tokens: _containers.RepeatedScalarFieldContainer[int]
    digest_tokens: _containers.ScalarMap[int, str]
    token_extra_ids: _containers.RepeatedScalarFieldContainer[int]
    cache_salt: str
    cache_level: int
    priority: int
    lora_id: int
    mm_keys: _containers.RepeatedCompositeFieldContainer[MultimodalKey]
    def __init__(self, hash: _Optional[_Union[KvHash, _Mapping]] = ..., tokens: _Optional[_Iterable[int]] = ..., digest_tokens: _Optional[_Mapping[int, str]] = ..., token_extra_ids: _Optional[_Iterable[int]] = ..., cache_salt: _Optional[str] = ..., cache_level: _Optional[int] = ..., priority: _Optional[int] = ..., lora_id: _Optional[int] = ..., mm_keys: _Optional[_Iterable[_Union[MultimodalKey, _Mapping]]] = ...) -> None: ...

class MultimodalKey(_message.Message):
    __slots__ = ("digest", "start_offset", "uuid", "uuid_additive")
    DIGEST_FIELD_NUMBER: _ClassVar[int]
    START_OFFSET_FIELD_NUMBER: _ClassVar[int]
    UUID_FIELD_NUMBER: _ClassVar[int]
    UUID_ADDITIVE_FIELD_NUMBER: _ClassVar[int]
    digest: bytes
    start_offset: int
    uuid: str
    uuid_additive: bool
    def __init__(self, digest: _Optional[bytes] = ..., start_offset: _Optional[int] = ..., uuid: _Optional[str] = ..., uuid_additive: bool = ...) -> None: ...

class KvRemoved(_message.Message):
    __slots__ = ("hashes",)
    HASHES_FIELD_NUMBER: _ClassVar[int]
    hashes: _containers.RepeatedCompositeFieldContainer[KvHash]
    def __init__(self, hashes: _Optional[_Iterable[_Union[KvHash, _Mapping]]] = ...) -> None: ...

class KvUpdated(_message.Message):
    __slots__ = ("hash", "cache_level", "priority")
    HASH_FIELD_NUMBER: _ClassVar[int]
    CACHE_LEVEL_FIELD_NUMBER: _ClassVar[int]
    PRIORITY_FIELD_NUMBER: _ClassVar[int]
    hash: KvHash
    cache_level: KvChange
    priority: KvChange
    def __init__(self, hash: _Optional[_Union[KvHash, _Mapping]] = ..., cache_level: _Optional[_Union[KvChange, _Mapping]] = ..., priority: _Optional[_Union[KvChange, _Mapping]] = ...) -> None: ...

class KvChange(_message.Message):
    __slots__ = ("old_value", "new_value")
    OLD_VALUE_FIELD_NUMBER: _ClassVar[int]
    NEW_VALUE_FIELD_NUMBER: _ClassVar[int]
    old_value: int
    new_value: int
    def __init__(self, old_value: _Optional[int] = ..., new_value: _Optional[int] = ...) -> None: ...
