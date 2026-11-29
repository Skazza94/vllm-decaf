# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared constants, lazy imports and helpers for the NIXL connector."""

import contextlib
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

import regex as re
import zmq

from vllm import envs
from vllm.platforms import current_platform
from vllm.utils.network_utils import make_zmq_socket
from vllm.v1.kv_cache_interface import (
    KVCacheGroupSpec,
    KVCacheSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    UniformTypeKVCacheSpecs,
)

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig, ParallelConfig

# Supported platforms and types of kv transfer buffer.
# {device: tuple of supported kv buffer types}
_NIXL_SUPPORTED_DEVICE = {
    "cuda": (
        "cuda",
        "cpu",
    ),
    "tpu": ("cpu",),
    "xpu": (
        "cpu",
        "xpu",
    ),
    "cpu": ("cpu",),
}
# support for oot platform by providing mapping in current_platform
_NIXL_SUPPORTED_DEVICE.update(current_platform.get_nixl_supported_devices())


# TODO: merge with vllm.utils.network_utils.zmq_socket_ctx
@contextlib.contextmanager
def zmq_ctx(socket_type: Any, addr: str) -> Iterator[zmq.Socket]:
    """Context manager for a ZMQ socket."""
    if socket_type not in (zmq.ROUTER, zmq.REQ):
        raise ValueError(f"Unexpected socket type: {socket_type}")

    ctx: zmq.Context | None = None
    try:
        ctx = zmq.Context()  # type: ignore[attr-defined]
        yield make_zmq_socket(
            ctx=ctx, path=addr, socket_type=socket_type, bind=socket_type == zmq.ROUTER
        )
    finally:
        if ctx is not None:
            ctx.destroy(linger=0)


def nixl_snapshot(agent, requested: dict) -> dict:
    """What the NIXL agent set up (its initialized backends and their options)
    beside what was requested. Imported and run only when a profiler attaches."""
    from vllm.kv_profiling.snapshot import nixl_agent

    return nixl_agent(agent, requested)


def attach_profiler(
    vllm_config,
    role: str,
    engine_id: str,
    rank: int,
    transfer_mode: str,
    side_channel: tuple[str, int] | None = None,
    context: dict | None = None,
    transport_snapshot=None,
    ucx_engine_config=None,
):
    """The KV network profiler of this scheduler or worker, None when off.

    Nothing of ``vllm.kv_profiling`` is imported unless
    ``kv_connector_extra_config["network_profiler"]`` enables a level.
    ``transport_snapshot``, a callable, reports what the transport library set
    up; it runs only when a worker's profiler attaches. ``ucx_engine_config``,
    a callable, gives the UCX backend's NIXL ``engine_config``; it runs only
    when an enabled worker has a UCX backend, and only derivation sees it.
    """
    extra = vllm_config.kv_transfer_config.kv_connector_extra_config.get(
        "network_profiler"
    )
    if extra is None or (
        isinstance(extra, dict) and extra.get("level", "off") == "off"
    ):
        return None
    if not isinstance(extra, dict):
        raise ValueError("network_profiler must be a dict")
    from vllm.kv_profiling.nixl import attach_nixl

    context = {
        "backends": list(
            vllm_config.kv_transfer_config.get_from_extra_config("backends", ["UCX"])
        ),
        **(context or {}),
    }
    return attach_nixl(
        vllm_config,
        role,
        engine_id=engine_id,
        rank=rank,
        transfer_mode=transfer_mode,
        side_channel=side_channel,
        context=context,
        transport_snapshot=transport_snapshot,
        ucx_engine_config=ucx_engine_config,
    )


def side_channel_port(parallel_config: "ParallelConfig") -> int:
    """The NIXL side-channel port of this data-parallel rank."""
    return envs.VLLM_NIXL_SIDE_CHANNEL_PORT + parallel_config.data_parallel_index


def kv_lease_duration(kv_transfer_config: "KVTransferConfig") -> int:
    """Seconds a producer holds a finished request's KV blocks for a consumer."""
    return kv_transfer_config.get_from_extra_config("kv_lease_duration", 30)


def kv_lease_extension(kv_transfer_config: "KVTransferConfig") -> int:
    """Seconds a consumer's heartbeat extends a lease by."""
    # NOTE (NickLucche): For now we use a hardcoded value for a simpler interface.
    return kv_lease_duration(kv_transfer_config) * 2 // 3


def get_representative_spec_type(spec: KVCacheSpec) -> type[KVCacheSpec]:
    if isinstance(spec, UniformTypeKVCacheSpecs):
        # All inner specs are the same type; pick any.
        inner = next(iter(spec.kv_cache_specs.values()))
        return type(inner)
    return type(spec)


def get_dcp_replicated_group_ids(groups: Sequence[KVCacheGroupSpec]) -> set[int]:
    """MLA groups held whole on every DCP rank, e.g. a draft running at DCP=1
    under a DCP target."""
    return {
        i
        for i, group in enumerate(groups)
        if issubclass(
            get_representative_spec_type(group.kv_cache_spec),
            (MLAAttentionSpec, SlidingWindowMLASpec),
        )
        and not group.kv_cache_spec.dcp_sharded
    }


# Trailing 8-hex randomization suffix appended by
# ``input_processor.assign_request_id`` as ``-{random_uuid():.8}``.
_RANDOM_SUFFIX_RE = re.compile(r"-[0-9a-f]{8}$", re.IGNORECASE)


def get_base_request_id(request_id: str) -> str:
    """Strip the per-request ``-<8 hex>`` randomization suffix, if present."""
    return _RANDOM_SUFFIX_RE.sub("", request_id)
