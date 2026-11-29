# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KV cache events as the executor's KV cache managers make them, without the managers.

The classes have the names and fields of the bindings' (``KVCacheEventSerializer`` dispatches on
the data's class name). ``sample_events`` are KV cache manager V1's and V2's events of every kind
the serializer reads.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class UniqueToken:
    token_id: object
    token_extra_id: int = 0


@dataclass
class KVCacheCreatedData:
    num_blocks_per_cache_level: list


@dataclass
class KVCacheStoredBlockData:
    block_hash: object
    tokens: list
    cache_level: int
    priority: int
    mm_keys: list = field(default_factory=list)
    cache_salt: Optional[str] = None
    lora_id: Optional[int] = None


@dataclass
class KVCacheStoredData:
    parent_hash: object
    blocks: list


@dataclass
class KVCacheRemovedData:
    block_hashes: list


@dataclass
class KVCacheEventDiff:
    old_value: int
    new_value: int


@dataclass
class KVCacheUpdatedData:
    block_hash: object
    cache_level: Optional[KVCacheEventDiff]
    priority: Optional[KVCacheEventDiff]


@dataclass
class KVCacheEvent:
    """V2's event; V1's has no ``hash_algo`` or ``layer_group_id``, which this leaves None."""

    event_id: int
    data: object
    window_size: int
    attention_dp_rank: Optional[int] = None
    hash_algo: Optional[str] = None
    layer_group_id: Optional[int] = None


_DIGEST = bytes(range(32))
_V2 = dict(hash_algo="v2_sha256", layer_group_id=1)


def sample_events() -> list:
    """V1's events, then V2's, across two attention DP ranks."""
    return [
        # KV cache manager V1: 64-bit hashes and extra ids, digests replaced by their uuid
        KVCacheEvent(0, KVCacheCreatedData([100, 20]), 4096, attention_dp_rank=0),
        KVCacheEvent(
            1,
            KVCacheStoredData(
                None,
                [
                    KVCacheStoredBlockData(
                        (1 << 64) - 3,
                        [UniqueToken(5, 0), UniqueToken(6, (1 << 63) + 1)],
                        0,
                        35,
                        mm_keys=[(_DIGEST, 0, "image-1"), (_DIGEST, 1, None)],
                        lora_id=7,
                    )
                ],
            ),
            4096,
            attention_dp_rank=0,
        ),
        KVCacheEvent(
            2,
            KVCacheStoredData(
                11, [KVCacheStoredBlockData(12, [UniqueToken(7)], 1, -1, cache_salt="salt")]
            ),
            4096,
            attention_dp_rank=1,
        ),
        KVCacheEvent(3, KVCacheRemovedData([11, 12]), 4096, attention_dp_rank=1),
        KVCacheEvent(
            4,
            KVCacheUpdatedData(12, KVCacheEventDiff(0, 1), None),
            4096,
            attention_dp_rank=1,
        ),
        # KV cache manager V2: digests in hex, digest tokens, int64 extra ids, additive uuids
        KVCacheEvent(
            5,
            KVCacheStoredData(
                "ab" * 32,
                [
                    KVCacheStoredBlockData(
                        "cd" * 32,
                        [UniqueToken(8, -5), UniqueToken("ef" * 32), UniqueToken(9)],
                        0,
                        35,
                        mm_keys=[
                            (_DIGEST, 1, "video-2", True),
                            (_DIGEST, 2, None, True),
                            (_DIGEST, 0, "image-3", False),
                            (_DIGEST, 3),
                        ],
                        cache_salt="",
                    )
                ],
            ),
            128,
            attention_dp_rank=0,
            **_V2,
        ),
        KVCacheEvent(6, KVCacheRemovedData(["cd" * 32, 13]), 128, **_V2),
        KVCacheEvent(
            7,
            KVCacheUpdatedData("cd" * 32, None, KVCacheEventDiff(35, 50)),
            128,
            attention_dp_rank=0,
            **_V2,
        ),
    ]
