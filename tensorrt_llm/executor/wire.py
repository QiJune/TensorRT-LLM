# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The executor's wire (the engine contract, tensorrt_llm/contracts/engine/v1/engine.proto).

What both sides use: the frames that carry the contract's messages, through the Engine service
or the executor's queues; the native codec (tensorrt_llm.bindings.internal.engine_wire, which
holds the GIL only to read and build Python objects); and the conversions both sides make, as
``encode_*``/``decode_*`` pairs. The frontend's half is llmapi/engine_client/proto_wire.py and
engine_channel.py, rank 0's engine_server.py and engine_service.py.
"""

import dataclasses
import functools
import pickle  # nosec B403
import time
from types import ModuleType
from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from ..contracts.engine.v1 import engine_pb2 as pb
from ..disaggregated_params import DisaggregatedParams, DisaggScheduleStyle
from ..sampling_params import LogprobMode, SamplingParams
from .logprobs import Logprob

if TYPE_CHECKING:
    from ..inputs.multimodal import MultimodalParams
    from .request import PostprocParams

# engine.proto's DType values
DTYPES = {
    torch.float32: 1,
    torch.float16: 2,
    torch.bfloat16: 3,
    torch.float8_e4m3fn: 4,
    torch.int64: 5,
    torch.int32: 6,
    torch.int8: 7,
    torch.uint8: 8,
    torch.bool: 9,
    torch.float64: 10,
}
_TORCH_DTYPES = {code: dtype for dtype, code in DTYPES.items()}

# engine.proto's DisaggPhase values, in order
DISAGG_PHASES = ("context_and_generation", "context_only", "generation_only")

# engine.proto's LogprobMode values, in order
LOGPROB_MODES = (LogprobMode.RAW, LogprobMode.PROCESSED)

# a decode part's DisaggregatedParams fields that its prefill part hands over (Disagg.kv_import)
_KV_IMPORT_FIELDS = (
    "ctx_request_id",
    "ctx_info_endpoint",
    "ctx_dp_rank",
    "opaque_state",
    "first_gen_tokens",
    "draft_tokens",
    "first_gen_log_probs",
    "first_gen_logits",
    "remote_tail_start",
)

# a prefill part's that its encoder part hands over, in EPD (Disagg.encoder_import)
_ENCODER_IMPORT_FIELDS = (
    "multimodal_embedding_handles",
    "multimodal_hashes",
    "multimodal_positions",
    "multimodal_lengths",
    "multimodal_input_layout",
)

# the mRoPE handles: they go with the KV to a decode part, with the embeddings otherwise
_MROPE_IMPORT_FIELDS = ("mrope_position_ids_handle", "mrope_position_deltas_handle")


@functools.cache
def native() -> ModuleType:
    """The native codec, with this module's tensor conversions registered."""
    from ..bindings.internal import engine_wire

    engine_wire.set_tensor_codec(torch.Tensor, tensor_ref, device_tensor)
    return engine_wire


class SubmitFrame:
    """A ``SubmitBatch`` from a frontend to rank 0.

    ``client_ids`` are its requests'; ``objects`` the Python objects its messages refer to
    (Value.object), which travel pickled beside them; ``refusal`` the error its requests end with
    instead: the frontend's on sight, or rank 0's for a frame it cannot read.
    """

    __slots__ = ("data", "client_ids", "objects", "refusal")

    def __init__(
        self,
        data: bytes,
        client_ids: tuple,
        objects: Optional[list] = None,
        refusal: Optional[str] = None,
    ):
        self.data = data
        self.client_ids = client_ids
        self.objects = objects
        self.refusal = refusal

    def __reduce__(self):
        return SubmitFrame, (self.data, self.client_ids, self.objects, self.refusal)


class StepFrame:
    """One step's ``StepOutput`` for one frontend, and the tensor bytes it names (TensorRef.buffer)."""

    __slots__ = ("data", "buffers")

    def __init__(self, data: bytes, buffers: Optional[list] = None):
        self.data = data
        self.buffers = buffers

    def __reduce__(self):
        return StepFrame, (self.data, self.buffers)


class FrontendContext(NamedTuple):
    """What a postprocess worker builds a request's record from.

    The frontend sends it with the request (Request.frontend_context), and the request's first
    row brings it back. ``prompt_token_ids`` is the prompt of a request whose outputs start with
    it, else None.
    """

    sampling_params: SamplingParams
    postproc_params: Optional["PostprocParams"]
    streaming: bool
    disaggregated_params: Optional[DisaggregatedParams]
    prompt_token_ids: Optional[list]


def encode_frontend_context(context: FrontendContext) -> bytes:
    """``context`` as Request.frontend_context's bytes."""
    return pickle.dumps(context)


def decode_frontend_context(data: bytes) -> FrontendContext:
    """The inverse of ``encode_frontend_context``."""
    return pickle.loads(data)  # nosec B301


# engine.proto's Engine service, and the options of the channels that carry it: a message is at
# most 2 GiB in gRPC, and the bounds are lifted to that.
ENGINE_SERVICE = "trtllm.engine.v1.Engine"

GRPC_CHANNEL_OPTIONS = (
    ("grpc.max_send_message_length", -1),
    ("grpc.max_receive_message_length", -1),
)
GRPC_MAX_MESSAGE_BYTES = (1 << 31) - 1


def engine_method(name: str) -> str:
    """The gRPC path of the Engine service's method ``name``, e.g. ``engine_method("Steps")``."""
    return f"/{ENGINE_SERVICE}/{name}"


# The frames as the Engine service carries them: engine.proto's SubmitFrame and StepFrame, whose
# fields 1 (the message) and 2 (the side list) are both length-delimited.


def _varint(value: int) -> bytes:
    out = bytearray()
    while value > 0x7F:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _field(number: int, payload: bytes) -> bytes:
    return _varint(number << 3 | 2) + _varint(len(payload)) + payload


def _read_varint(data: bytes, pos: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        if pos >= len(data):
            raise ValueError("a frame that ends inside a varint")
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, pos
        shift += 7


def _frame_fields(data: bytes) -> tuple[list, list]:
    """A frame's field 1 and field 2 payloads, in order; other fields are skipped."""
    first, second = [], []
    pos = 0
    while pos < len(data):
        key, pos = _read_varint(data, pos)
        wire_type = key & 7
        if wire_type == 0:
            _, pos = _read_varint(data, pos)
            continue
        if wire_type in (1, 5):
            pos += 8 if wire_type == 1 else 4
            continue
        if wire_type != 2:
            raise ValueError(f"a frame with wire type {wire_type}")
        length, pos = _read_varint(data, pos)
        if pos + length > len(data):
            raise ValueError("a frame shorter than its fields")
        number = key >> 3
        if number == 1:
            first.append(data[pos : pos + length])
        elif number == 2:
            second.append(data[pos : pos + length])
        pos += length
    if pos != len(data):
        raise ValueError("a frame shorter than its fields")
    return first, second


def encode_submit_frame(frame: SubmitFrame) -> bytes:
    """``frame`` as engine.proto's SubmitFrame: its SubmitBatch and its objects, each pickled.

    A frame without objects merges with another by concatenating their bytes.
    """
    objects = b"".join(_field(2, pickle.dumps(obj)) for obj in frame.objects or ())
    return _field(1, frame.data) + objects


def decode_step_frame(data: bytes) -> StepFrame:
    """The ``StepFrame`` of engine.proto's StepFrame bytes."""
    outputs, buffers = _frame_fields(data)
    if len(outputs) != 1:
        raise ValueError(f"a StepFrame with {len(outputs)} StepOutputs")
    return StepFrame(outputs[0], buffers or None)


def error_frame(errors: list) -> StepFrame:
    """A ``StepFrame`` of rows that end requests with errors.

    ``errors`` are (handle, message) pairs; each row has no tokens and FINISH_REASON_ERROR.
    """
    output = pb.StepOutput()
    output.handles.extend(handle for handle, _ in errors)
    output.offsets.extend([0] * (len(errors) + 1))
    output.finish.extend([pb.FINISH_REASON_ERROR] * len(errors))
    for row, (_, message) in enumerate(errors):
        output.extras.add(row=row, error=pb.Error(code=pb.ERROR_CODE_INTERNAL, message=message))
    return StepFrame(output.SerializeToString())


def to_tensor(dtype: int, shape: list, data: bytes) -> torch.Tensor:
    """A CPU tensor from engine.proto's (dtype, shape, bytes)."""
    torch_dtype = _TORCH_DTYPES.get(dtype)
    if torch_dtype is None:
        raise ValueError(f"engine.proto has no DType {dtype}")
    if not data:
        return torch.empty(shape, dtype=torch_dtype)
    raw = torch.frombuffer(bytearray(data), dtype=torch.uint8)
    return raw.view(torch_dtype).reshape(shape)


def device_tensor(dtype: int, shape: list, data, device: Optional[int]) -> torch.Tensor:
    """A tensor from engine.proto's TensorRef, on the device it came from.

    ``data`` is the TensorRef's bytes, or the tensor itself in a frame that stayed in rank 0's
    process (``tensor_here``).
    """
    if isinstance(data, torch.Tensor):
        return data
    tensor = to_tensor(dtype, shape, data)
    return tensor if device is None else tensor.to(f"cuda:{device}")


def tensor_ref(tensor: torch.Tensor) -> Optional[tuple]:
    """engine.proto's (dtype, shape, bytes, device) of ``tensor``; None for a dtype it has no name for.

    The device is the CUDA device the tensor was on, where the receiver puts it back. The bytes go
    inline in a request, and beside the message in a StepOutput.
    """
    dtype = DTYPES.get(tensor.dtype)
    if dtype is None:
        return None
    device = tensor.device.index if tensor.is_cuda else None
    t = tensor.detach().contiguous().cpu()
    return (dtype, list(t.shape), t.reshape(-1).view(torch.uint8).numpy().tobytes(), device)


def tensor_here(tensor: torch.Tensor) -> Optional[tuple]:
    """``tensor_ref`` for a StepOutput that stays in rank 0's process: the tensor, not its bytes.

    The frontend there gets the tensor as the executor made it, without a copy to the host and
    back, which on a GPU would wait for the device.
    """
    dtype = DTYPES.get(tensor.dtype)
    if dtype is None:
        return None
    device = tensor.device.index if tensor.is_cuda else None
    return (dtype, list(tensor.shape), tensor, device)


def encode_prefill_usage(usage) -> Optional[tuple]:
    """engine.proto's PrefillUsage of a ctx_usage dict: (prompt_tokens, cached_tokens).

    They are the two counts the engine reads from it. None when ``usage`` is not such a dict.
    """
    if not isinstance(usage, dict):
        return None
    details = usage.get("prompt_tokens_details") or {}
    prompt = usage.get("prompt_tokens", 0)
    cached = details.get("cached_tokens", 0) if isinstance(details, dict) else None
    if type(prompt) is not int or type(cached) is not int:
        return None
    return prompt, cached


def decode_prefill_usage(prompt_tokens: int, cached_tokens: int) -> dict:
    """The ctx_usage dict of a PrefillUsage, as the engine builds one from the KV transfer."""
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": 0,
        "total_tokens": prompt_tokens,
        "prompt_tokens_details": {"cached_tokens": cached_tokens},
    }


def encode_first_gen_logprobs(entries: list) -> list:
    """First-token logprobs as plain values.

    A float, or the dict's (token, logprob, rank) in order.
    """
    return [
        entry
        if isinstance(entry, float)
        else [(token, lp.logprob, lp.rank) for token, lp in entry.items()]
        for entry in entries
    ]


def decode_first_gen_logprobs(entries: list) -> list:
    """The inverse of ``encode_first_gen_logprobs``."""
    return [
        entry
        if isinstance(entry, float)
        else {token: Logprob(logprob=lp, rank=rank) for token, lp, rank in entry}
        for entry in entries
    ]


def _set_fields(params: DisaggregatedParams, names: tuple) -> dict:
    """The fields ``names`` of ``params`` that are set."""
    return {name: value for name in names if (value := getattr(params, name)) is not None}


def encode_disagg(params: DisaggregatedParams) -> tuple:
    """engine.proto's Disagg of a request's DisaggregatedParams.

    That is (phase, schedule, disagg_request_id, orig_elapsed_s, kv_import, prefill_usage,
    encoder_import). The imports are dicts of DisaggregatedParams' fields, which the native side
    seals; the mRoPE handles go with the KV to a decode part, with the embeddings otherwise.
    """
    kv = _set_fields(params, _KV_IMPORT_FIELDS)
    encoder = _set_fields(params, _ENCODER_IMPORT_FIELDS)
    if "first_gen_log_probs" in kv:
        kv["first_gen_log_probs"] = encode_first_gen_logprobs(kv["first_gen_log_probs"])
    if "multimodal_input_layout" in encoder:
        encoder["multimodal_input_layout"] = dataclasses.asdict(encoder["multimodal_input_layout"])
    mrope = kv if params.request_type == "generation_only" else encoder
    mrope.update(_set_fields(params, _MROPE_IMPORT_FIELDS))
    return (
        DISAGG_PHASES.index(params.request_type),
        None if params.schedule_style is None else int(params.schedule_style),
        params.disagg_request_id,
        params.orig_elapsed_s,
        kv or None,
        encode_prefill_usage(params.ctx_usage),
        encoder or None,
    )


def decode_disagg(disagg: tuple) -> DisaggregatedParams:
    """The inverse of ``encode_disagg``.

    Its ctx_usage is built as the engine builds one, from the two counts the engine reads.
    """
    phase, schedule, disagg_request_id, orig_elapsed_s, kv, usage, encoder = disagg
    imported = {**(kv or {}), **(encoder or {})}
    if "first_gen_log_probs" in imported:
        imported["first_gen_log_probs"] = decode_first_gen_logprobs(imported["first_gen_log_probs"])
    return DisaggregatedParams(
        request_type=DISAGG_PHASES[phase],
        disagg_request_id=disagg_request_id,
        orig_elapsed_s=orig_elapsed_s,
        schedule_style=None if schedule is None else DisaggScheduleStyle(schedule),
        ctx_usage=None if usage is None else decode_prefill_usage(*usage),
        **imported,
    )


def encode_multimodal(params: "MultimodalParams") -> tuple:
    """engine.proto's Multimodal of a request's MultimodalParams: (items, model inputs).

    An item is (hash, uuid, position, length, run positions, run lengths). The layout goes as
    ``decode_multimodal`` rebuilds it: no items as no layout, uuids that are all None and runs
    that are all empty as none at all.
    """
    mm = params.multimodal_input
    if mm is None:
        return [], params.multimodal_data
    uuids = mm.multimodal_uuids
    offsets = mm.multimodal_item_run_cu_offsets
    run_positions = mm.multimodal_run_positions or []
    run_lengths = mm.multimodal_run_lengths or []
    items = []
    for i, hashes in enumerate(mm.multimodal_hashes):
        runs = slice(offsets[i], offsets[i + 1]) if offsets is not None else slice(0)
        items.append(
            (
                hashes,
                None if uuids is None else uuids[i],
                mm.multimodal_positions[i],
                mm.multimodal_lengths[i],
                run_positions[runs],
                run_lengths[runs],
            )
        )
    return items, params.multimodal_data


def decode_multimodal(multimodal: tuple) -> "MultimodalParams":
    """The inverse of ``encode_multimodal``."""
    from ..inputs.multimodal import MultimodalInput, MultimodalParams

    items, model_inputs = multimodal
    if not items:
        return MultimodalParams(multimodal_input=None, multimodal_data=model_inputs)
    uuids = [item[1] for item in items]
    runs = any(item[4] for item in items)
    offsets = [0]
    for item in items:
        offsets.append(offsets[-1] + len(item[4]))
    return MultimodalParams(
        multimodal_input=MultimodalInput(
            multimodal_hashes=[list(item[0]) for item in items],
            multimodal_positions=[item[2] for item in items],
            multimodal_lengths=[item[3] for item in items],
            multimodal_uuids=uuids if any(u is not None for u in uuids) else None,
            multimodal_item_run_cu_offsets=offsets if runs else None,
            multimodal_run_positions=[p for item in items for p in item[4]] if runs else None,
            multimodal_run_lengths=[n for item in items for n in item[5]] if runs else None,
        ),
        multimodal_data=model_inputs,
    )


# What the Engine service says about the engine (Hello and the commands' replies), from and to the
# dicts and objects the executor's methods return. Each decode_* gives back what the method
# returned, as JSON would carry it.


def _set_value(value, obj) -> None:
    if obj is None:
        value.none = True
    elif isinstance(obj, bool):
        value.flag = obj
    elif isinstance(obj, int):
        value.integer = obj
    elif isinstance(obj, float):
        value.number = obj
    elif isinstance(obj, str):
        value.text = obj
    elif isinstance(obj, bytes):
        value.raw = obj
    elif isinstance(obj, (list, tuple)):
        items = value.list if isinstance(obj, list) else value.tuple
        items.SetInParent()
        for item in obj:
            _set_value(items.items.add(), item)
    elif isinstance(obj, dict):
        value.map.SetInParent()
        for key, item in obj.items():
            field = value.map.fields.add()
            _set_value(field.key, key)
            _set_value(field.value, item)
    else:
        raise TypeError(f"a Value holds plain values, lists, tuples and dicts, not {type(obj)}")


def encode_value(obj) -> pb.Value:
    """``obj``, a tree of None, bools, ints, floats, strings, bytes, lists, tuples and dicts, as a Value."""
    value = pb.Value()
    _set_value(value, obj)
    return value


def decode_value(value: pb.Value):
    """The inverse of ``encode_value``."""
    kind = value.WhichOneof("kind")
    if kind in (None, "none"):
        return None
    if kind == "list":
        return [decode_value(item) for item in value.list.items]
    if kind == "tuple":
        return tuple(decode_value(item) for item in value.tuple.items)
    if kind == "map":
        return {decode_value(f.key): decode_value(f.value) for f in value.map.fields}
    if kind in ("tensor", "object"):
        raise ValueError(f"a Value with a {kind}, which only a request carries")
    return getattr(value, kind)


def _set_kv_hash(out, block_hash) -> None:
    # KV cache manager V2's hashes are digests in hex or 64-bit keys, V1's 64-bit keys
    if isinstance(block_hash, str):
        out.hex = block_hash
    else:
        out.key = block_hash


def _kv_hash(kv_hash):
    return kv_hash.hex if kv_hash.WhichOneof("hash") == "hex" else kv_hash.key


_UINT64 = (1 << 64) - 1


def _encode_kv_block(data, block) -> None:
    _set_kv_hash(block.hash, data.block_hash)
    extra_ids = []
    for index, token in enumerate(data.tokens):
        if isinstance(token.token_id, str):
            block.digest_tokens[index] = token.token_id
            block.tokens.append(0)
        else:
            block.tokens.append(token.token_id)
        extra_ids.append(token.token_extra_id & _UINT64)
    if any(extra_ids):
        block.token_extra_ids.extend(extra_ids)
    if data.cache_salt is not None:
        block.cache_salt = data.cache_salt
    block.cache_level = data.cache_level
    block.priority = data.priority
    lora_id = getattr(data, "lora_id", None)
    if lora_id is not None:
        block.lora_id = lora_id
    for mm_key in getattr(data, "mm_keys", None) or ():
        # (digest, start_offset[, uuid[, the uuid is additive]]), as KVCacheEventSerializer reads it
        key = block.mm_keys.add(digest=bytes(mm_key[0]), start_offset=mm_key[1])
        if len(mm_key) > 2 and mm_key[2] is not None:
            key.uuid = mm_key[2]
        key.uuid_additive = len(mm_key) == 4 and bool(mm_key[3])


def _set_kv_change(change, diff) -> None:
    if diff is not None:
        change.old_value = diff.old_value
        change.new_value = diff.new_value


def encode_kv_events(events: list) -> pb.KvEventBatch:
    """The executor's KV cache events (``get_latest_kv_cache_events``) as a KvEventBatch."""
    batch = pb.KvEventBatch(time_ns=time.time_ns())
    for event in events:
        out = batch.events.add(event_id=event.event_id, window_size=event.window_size)
        data = event.data
        kind = type(data).__name__
        if kind == "KVCacheCreatedData":
            out.created.blocks_per_level.extend(data.num_blocks_per_cache_level)
        elif kind == "KVCacheStoredData":
            out.stored.SetInParent()
            if data.parent_hash is not None:
                _set_kv_hash(out.stored.parent_hash, data.parent_hash)
            for block in data.blocks:
                _encode_kv_block(block, out.stored.blocks.add())
        elif kind == "KVCacheRemovedData":
            out.removed.SetInParent()
            for block_hash in data.block_hashes:
                _set_kv_hash(out.removed.hashes.add(), block_hash)
        elif kind == "KVCacheUpdatedData":
            _set_kv_hash(out.updated.hash, data.block_hash)
            _set_kv_change(out.updated.cache_level, data.cache_level)
            _set_kv_change(out.updated.priority, data.priority)
        else:
            raise ValueError(f"Unknown KVCache event data type: {kind}")
        hash_algo = getattr(event, "hash_algo", None)
        if hash_algo is not None:
            out.hash_algo = hash_algo
        layer_group = getattr(event, "layer_group_id", None)
        if layer_group is not None:
            out.layer_group = layer_group
        if event.attention_dp_rank is not None:
            out.attention_dp_rank = event.attention_dp_rank
    return batch


def _decode_kv_block(block, signed_extra_ids: bool) -> dict:
    extra_ids = list(block.token_extra_ids) or [0] * len(block.tokens)
    if signed_extra_ids:
        extra_ids = [i - (1 << 64) if i >> 63 else i for i in extra_ids]
    digests = block.digest_tokens
    mm_keys = []
    for key in block.mm_keys:
        has_uuid = key.HasField("uuid")
        mm_key = {
            "type": "mm_key",
            "hash": key.uuid if has_uuid and not key.uuid_additive else key.digest.hex(),
            "start_offset": key.start_offset,
        }
        if has_uuid and key.uuid_additive:
            mm_key["uuid"] = key.uuid
        mm_keys.append(mm_key)
    return {
        "type": "stored_block",
        "block_hash": _kv_hash(block.hash),
        "tokens": [
            {
                "type": "unique_token",
                "token_id": digests.get(index, token),
                "token_extra_id": extra_id,
            }
            for index, (token, extra_id) in enumerate(zip(block.tokens, extra_ids))
        ],
        "cache_salt": block.cache_salt if block.HasField("cache_salt") else None,
        "cache_level": block.cache_level,
        "priority": block.priority,
        "mm_keys": mm_keys,
    }


def _kv_change(updated, name: str) -> Optional[dict]:
    if not updated.HasField(name):
        return None
    change = getattr(updated, name)
    return {"type": "event_diff", "new_value": change.new_value, "old_value": change.old_value}


def decode_kv_events(batch: pb.KvEventBatch) -> list:
    """The inverse of ``encode_kv_events``: each event as KVCacheEventSerializer says it."""
    events = []
    for event in batch.events:
        kind = event.WhichOneof("data")
        if kind == "created":
            data = {
                "type": "created",
                "num_blocks_per_cache_level": list(event.created.blocks_per_level),
            }
        elif kind == "stored":
            stored = event.stored
            # KV cache manager V2's events say their hash algorithm, and its extra ids are int64
            signed = event.HasField("hash_algo")
            data = {
                "type": "stored",
                "parent_hash": (
                    _kv_hash(stored.parent_hash) if stored.HasField("parent_hash") else None
                ),
                "blocks": [_decode_kv_block(block, signed) for block in stored.blocks],
            }
        elif kind == "removed":
            data = {
                "type": "removed",
                "block_hashes": [_kv_hash(h) for h in event.removed.hashes],
            }
        elif kind == "updated":
            data = {
                "type": "updated",
                "block_hash": _kv_hash(event.updated.hash),
                "cache_level": _kv_change(event.updated, "cache_level"),
                "priority": _kv_change(event.updated, "priority"),
            }
        else:
            raise ValueError(f"a KV event the executor does not make: {kind}")
        out = {"event_id": event.event_id, "data": data, "window_size": event.window_size}
        if event.HasField("hash_algo"):
            out["hash_algo"] = event.hash_algo
        if event.HasField("layer_group"):
            out["layer_group_id"] = event.layer_group
        if event.HasField("attention_dp_rank"):
            out["attention_dp_rank"] = event.attention_dp_rank
        events.append(out)
    return events


def encode_kv_capacity(capacity: dict, kv: pb.KvInfo) -> None:
    """Set KvInfo ``kv`` from ``get_kv_cache_capacity``'s dict ({} before the cache is sized)."""
    if not capacity:
        return
    kv.tokens_per_block = capacity["tokensPerBlock"]
    kv.total_blocks = capacity["maxNumBlocks"]
    kv.events_enabled = bool(capacity.get("kvEventsEnabled", False))


def decode_kv_capacity(kv: pb.KvInfo) -> dict:
    """The inverse of ``encode_kv_capacity``."""
    if not kv.total_blocks:
        return {}
    capacity = {
        "maxNumBlocks": kv.total_blocks,
        "tokensPerBlock": kv.tokens_per_block,
        "maxNumTokens": kv.total_blocks * kv.tokens_per_block,
    }
    if kv.events_enabled:
        capacity["kvEventsEnabled"] = True
    return capacity


def encode_kv_load(snapshot: dict, load: pb.KvLoad) -> None:
    """Set KvLoad ``load`` from ``fetch_kv_cache_load``'s snapshot ({} before there is one)."""
    if not snapshot:
        return
    load.time_ns = snapshot["timestampUnixNanos"]
    load.used_blocks = snapshot["usedKvBlocks"]
    load.total_blocks = snapshot["totalKvBlocks"]
    for rank in snapshot["ranks"]:
        load.ranks.add(
            rank=rank["rank"],
            running_requests=rank["runningRequests"],
            used_blocks=rank["usedKvBlocks"],
            total_blocks=rank["totalKvBlocks"],
            time_ns=rank["timestampUnixNanos"],
        )


def decode_kv_load(load: pb.KvLoad) -> dict:
    """The inverse of ``encode_kv_load``."""
    if not load.ranks:
        return {}
    return {
        "timestampUnixNanos": load.time_ns,
        "usedKvBlocks": load.used_blocks,
        "totalKvBlocks": load.total_blocks,
        "ranks": [
            {
                "rank": rank.rank,
                "usedKvBlocks": rank.used_blocks,
                "totalKvBlocks": rank.total_blocks,
                "timestampUnixNanos": rank.time_ns,
                "runningRequests": rank.running_requests,
            }
            for rank in load.ranks
        ],
    }


def _endpoint(addr: dict) -> str:
    host = addr["host"]
    if ":" in host:
        host = f"[{host}]"
    return f"{addr['protocol']}://{host}:{addr['port']}"


def _endpoint_addr(endpoint: str) -> dict:
    protocol, _, rest = endpoint.partition("://")
    host, _, port = rest.rpartition(":")
    return {"host": host.strip("[]"), "port": int(port), "protocol": protocol}


def encode_discovery(discovery: dict, info: pb.EngineInfo) -> None:
    """Set EngineInfo ``info``'s node and KV event sources from ``get_openengine_discovery``'s dict.

    Its engine id is ``info.engine_id``.
    """
    if not discovery:
        return
    node = discovery["node"]
    info.engine_id = node["engine_id"]
    out = info.node
    out.version = node["version"]
    out.node_id = node["node_id"]
    out.leader = node["leader"]
    out.node_count = node["node_count"]
    out.kv_block_size = node["kv_block_size"]
    out.local_dp_ranks.extend(node["local_dp_ranks"])
    for rank, host in node["source_owners"].items():
        out.source_owners[int(rank)] = host
    for source in discovery["sources"]:
        info.kv_event_sources.add(
            transport=source["transport"],
            endpoint=_endpoint(source["endpoint_addr"]),
            topic=source["topic"],
            replay_endpoint=source["replay_endpoint"] or "",
            attention_dp_rank=source["data_parallel_rank"],
            encoding=source["encoding"],
            schema_version=source["schema_version"],
            buffer_steps=source["buffer_steps"],
            hwm=source["hwm"],
            max_queue_size=source["max_queue_size"],
        )


def decode_discovery(info: pb.EngineInfo) -> dict:
    """The inverse of ``encode_discovery``."""
    if not info.HasField("node"):
        return {}
    node = info.node
    return {
        "node": {
            "version": node.version,
            "engine_id": info.engine_id,
            "node_id": node.node_id,
            "leader": node.leader,
            "node_count": node.node_count,
            "kv_block_size": node.kv_block_size,
            "local_dp_ranks": list(node.local_dp_ranks),
            "source_owners": {
                str(rank): node.source_owners[rank] for rank in sorted(node.source_owners)
            },
        },
        "sources": [
            {
                "transport": source.transport,
                "endpoint_addr": _endpoint_addr(source.endpoint),
                "topic": source.topic,
                "replay_endpoint": source.replay_endpoint or None,
                "data_parallel_rank": source.attention_dp_rank,
                "encoding": source.encoding,
                "schema_version": source.schema_version,
                "buffer_steps": source.buffer_steps,
                "hwm": source.hwm,
                "max_queue_size": source.max_queue_size,
            }
            for source in info.kv_event_sources
        ],
    }


def encode_disagg_info(params: dict, info: pb.EngineInfo) -> None:
    """Set EngineInfo ``info``'s DisaggInfo from ``get_disaggregated_params``'s dict ({}: none)."""
    if not params:
        return
    info.disagg.SetInParent()
    if params.get("ctx_dp_rank") is not None:
        info.disagg.ctx_dp_rank = params["ctx_dp_rank"]
    info.disagg.ctx_info_endpoints.extend(params.get("ctx_info_endpoint") or ())


def decode_disagg_info(info: pb.EngineInfo) -> dict:
    """The inverse of ``encode_disagg_info``."""
    if not info.HasField("disagg"):
        return {}
    disagg = info.disagg
    return {
        "ctx_dp_rank": disagg.ctx_dp_rank if disagg.HasField("ctx_dp_rank") else None,
        "ctx_info_endpoint": list(disagg.ctx_info_endpoints) or None,
    }


def encode_engine_config(config: dict, info: pb.EngineInfo) -> None:
    """Set EngineInfo ``info``'s dtypes from ``get_engine_config``'s dict."""
    if config.get("dtype") is not None:
        info.model.dtype = config["dtype"]
    if config.get("quantization") is not None:
        info.model.quantization = config["quantization"]
    if config.get("kv_cache_dtype") is not None:
        info.kv.dtype = config["kv_cache_dtype"]


def decode_engine_config(info: pb.EngineInfo) -> dict:
    """The inverse of ``encode_engine_config``; {} when the engine said no dtype."""
    config = {
        "dtype": info.model.dtype if info.model.HasField("dtype") else None,
        "kv_cache_dtype": info.kv.dtype if info.kv.HasField("dtype") else None,
        "quantization": info.model.quantization if info.model.HasField("quantization") else None,
    }
    return config if any(v is not None for v in config.values()) else {}
