# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Byte-level checks of real KV transfers under simulated compute.

Simulated steps do not write the KV cache, so these checks give it known
content. A prefill instance (`PatternFiller`) writes a deterministic pattern
into each request's blocks as they are allocated. A decode instance
(`PatternChecker`) fills the blocks a remote read will land in with a
sentinel before the read is posted, then compares them with the pattern once
the connector reports the read finished, before any later step touches them.

The pattern of a block is a pseudo-random byte stream seeded by a 128-bit
hash of the prefill request's id, the layer and the block's position in the
request (its logical block), never of physical block ids, which differ
between the instances. Every byte depends on that whole identity, so a block
of another request, layer or position, or a shifted range, does not match
(by chance with negligible probability). Blocks are compared whole, so K
and V (packed in each block) and every layer are covered. Pattern bytes are
never zero and the sentinel is zero, so a block the read did not reach fails.

A model of several KV cache groups (full and sliding-window attention, say)
gives each group its own blocks; groups may share storage, a block being one
group's at a time. A block's bytes are its group's layers', its logical
block its place among the request's blocks of that group, where null blocks
(a sliding window's head, no longer attended) hold their places. The null
block itself holds no request's KV and is neither filled nor checked.

With prefix caching on, a block may hold KV computed for another request, so
its pattern is seeded by its content instead (`TokenChains`): the request's
tokens up to the block's end, which is what native prefix caching keys a full
block by. A hybrid's recurrent state (`mamba_cache_mode` align, which
prefix caching sets) is a block too: the state after the tokens up to its
block's end, or after the request's last token inside it (the running
state), at the block's place among the request's, earlier states null. The
native runner's copies of a state from block to block are not run: a
simulated forward writes no state, so the pattern written is what the copy
and the forward would leave. Pages are written as their tokens land: the
producer's prompt pages as they are allocated, the consumer's pages as its
own steps complete them (generation included), so a page reused later holds
what a request with that prefix expects. Prefix hits are compared read-only on both instances
(`kind` hit), apart from the transferred blocks, after the step's own writes:
the scheduler shares a block as soon as it schedules the tokens that fill it,
so a hit may be a page another request writes in the same step (each write
is recorded with its writer). A received page is compared before any later
write.
"""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import msgspec
import numpy as np
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlAgentMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import (
    get_base_request_id,
)
from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import (
    UnequalTpMtpLayout,
)
from vllm.logger import init_logger
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.worker.simulated.kv_transfer import (
    NixlPreparedReads,
    NixlReadDestinations,
    layer_specs,
    requested_reads,
)
from vllm.v1.worker.simulated.v4_reads import (
    Member,
    RowAccount,
    expected_rows,
    owner_rank,
    read_problems,
)
from vllm.v1.worker.simulated import state_layout as sl

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheSpec
    from vllm.v1.outputs import KVConnectorOutput

logger = init_logger(__name__)

SENTINEL = 0
_NO_BYTES = np.empty(0, dtype=np.int64)


def dcp_page(place: int, dcp_size: int, dcp_rank: int) -> int:
    """The global page a decode context parallel rank's block holds, the
    block at `place` among its request's blocks: vLLM's DCP interleave, which
    NIXL resolves to the local page, gives rank r every DCP-th page from r."""
    return place * dcp_size + dcp_rank


def block_views(
    kv_caches: dict[str, torch.Tensor],
    num_blocks: int,
    page_bytes: Mapping[str, int] | None = None,
) -> dict[str, torch.Tensor]:
    """Each layer's KV cache as `[num_blocks, page]` raw bytes.

    A block's page is what a connector moves of it: `page_bytes[layer]`
    (a gated delta-net's state padded to the attention page), at the
    tensor's block stride and storage offset, never beyond the page (the
    stride may cover another layer's). Without `page_bytes`, a block-major
    contiguous tensor's rows."""
    views = {}
    for name, tensor in kv_caches.items():
        if tensor.shape[0] != num_blocks or (
            page_bytes is None and not tensor.is_contiguous()
        ):
            raise ValueError(
                f"KV pattern checks need block-major contiguous KV tensors; "
                f"layer {name} has shape {tuple(tensor.shape)} for {num_blocks} "
                "blocks."
            )
        size = tensor.element_size()
        stride = tensor.stride(0) * size
        page = (
            page_bytes[name] if page_bytes is not None else tensor[0].numel() * size
        )
        storage = tensor.untyped_storage()
        offset = tensor.storage_offset() * size
        end = offset + (num_blocks - 1) * stride + page
        if stride < page or end > storage.nbytes():
            raise ValueError(
                f"KV pattern checks need each block's {page}-byte page within "
                f"its layer's {stride}-byte block stride and its storage; layer "
                f"{name} starts at byte {offset} of {storage.nbytes()}."
            )
        views[name] = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
            storage, offset, (num_blocks, page), (stride, 1)
        )
    return views


def pattern(
    request_id: str,
    layer: str,
    logical_block: int,
    size: int,
    tp_rank: int = 0,
    identity: str | None = None,
) -> torch.Tensor:
    """The expected bytes of a request's logical block in one layer of a
    tensor-parallel rank (its KV heads): never zero, and another rank's
    differ, so a block delivered to the wrong rank fails. `identity` (a
    block's content, with prefix caching) stands for the request.

    PCG64 (numpy's portable generator) seeded by the identity's 128-bit
    BLAKE2b hash; both instances run the same numpy, so they agree."""
    base = identity if identity is not None else get_base_request_id(request_id)
    return _stream(f"{base}|tp{tp_rank}|{layer}|{logical_block}", size)


def _stream(name: str, size: int) -> torch.Tensor:
    seed = int.from_bytes(
        hashlib.blake2b(name.encode(), digest_size=16).digest(), "little"
    )
    stream = np.random.Generator(np.random.PCG64(seed)).integers(
        1, 256, size, dtype=np.uint8
    )
    return torch.from_numpy(stream)


HEAD_PATTERN = "head-v1"
"""A layer's page as its KV heads' slabs, each its global head's pattern."""
RANK_PATTERN = "rank-v0"
"""A layer's page as one pattern of its tensor-parallel rank (`pattern`)."""

HeadMap = Mapping[str, tuple[tuple[int, ...], int]]
"""Each layer's global KV heads, in their order in its page, and one head's
bytes (its slab: every token's K and V in the block); a layer absent keeps
its rank's pattern."""


def head_pattern(
    request_id: str,
    layer: str,
    logical_block: int,
    size: int,
    heads: tuple[tuple[int, ...], int],
    tp_rank: int = 0,
    identity: str | None = None,
) -> torch.Tensor:
    """A layer's page of `size` bytes holding global KV heads `heads[0]`,
    `heads[1]` bytes each: each slab its head's pattern, whichever rank holds
    it and however the connector re-shards it (a head held by several ranks,
    the same bytes on each); bytes past them (a page's padding), the rank's."""
    global_heads, slab = heads
    base = identity if identity is not None else get_base_request_id(request_id)
    parts = [_stream(f"{base}|h{head}|{layer}|{logical_block}", slab) for head in global_heads]
    rest = size - slab * len(global_heads)
    if rest < 0:
        raise ValueError(
            f"{layer}: {len(global_heads)} heads of {slab} bytes exceed its {size}-byte page"
        )
    if rest:
        parts.append(_stream(f"{base}|tp{tp_rank}|pad|{layer}|{logical_block}", rest))
    return torch.cat(parts)


def layer_pattern(
    request_id: str,
    layer: str,
    logical_block: int,
    size: int,
    tp_rank: int,
    identity: str | None,
    heads: "HeadMap | None",
) -> torch.Tensor:
    """A layer's expected page: its heads' (`heads`), else its rank's."""
    if heads is not None and layer in heads:
        return head_pattern(
            request_id, layer, logical_block, size, heads[layer], tp_rank, identity
        )
    return pattern(request_id, layer, logical_block, size, tp_rank, identity)


def group_pattern(views: Mapping[str, object], heads: "HeadMap | None") -> dict:
    """A group's pattern scheme and the global KV heads its layers hold: one
    scheme for all its layers, or "mixed"."""
    schemes = {HEAD_PATTERN if heads and layer in heads else RANK_PATTERN for layer in views}
    covered = {heads[layer][0] for layer in views if heads and layer in heads}
    return {
        "pattern": schemes.pop() if len(schemes) == 1 else "mixed",
        "global_heads": list(covered.pop()) if len(covered) == 1 else None,
    }


def uniform_heads(
    heads: "HeadMap | None", layers: Sequence[str]
) -> tuple[int, ...] | None:
    """The global KV heads every one of `layers` holds, when they all hold
    the same (head patterns, each page its heads' slabs); None otherwise
    (a layer without a head pattern, or layers of different heads)."""
    if not heads or not layers or any(layer not in heads for layer in layers):
        return None
    held = {heads[layer][0] for layer in layers}
    return held.pop() if len(held) == 1 else None


def native_group_heads(
    layer_heads: "HeadMap | None",
    groups: Sequence[Sequence[str]],
    hybrid: bool,
    state_groups: frozenset[int] = frozenset(),
) -> tuple[tuple[int, ...], ...] | None:
    """What decides whether NIXL's selection of several groups is seeded by
    global heads: for each transfer group, the heads all its layers hold;
    every group must have them and the model must hold no recurrent state,
    else None (the rank's patterns, and the state-geometry guard). A hybrid
    whose every state group is in `state_groups` (its states eligible for
    state-v1, decided by the caller from the layout) holds `()` for those
    groups and is not refused by `hybrid`. It reads the model's heads at this
    TP size only, never the pattern flags."""
    if (hybrid and not state_groups) or not groups:
        return None
    if not layer_heads and len(state_groups) != len(groups):
        return None
    held = tuple(
        () if i in state_groups else uniform_heads(layer_heads or {}, list(names))
        for i, names in enumerate(groups)
    )
    return held if all(h is not None for h in held) else None


def native_state_heads(vllm_config, groups, layer_heads, layers):
    """(per-group heads, the state layout) of NIXL's selection of a model
    whose transfer groups are all attention with uniform heads, or a hybrid
    whose state groups are all Mamba2/GDN states equal to the model's layout
    at this TP size (`state_layout.check_spec`, field by field); (None, None)
    otherwise (the rank's patterns and the foreign-state guard). Decided from
    the model and this rank's registrations only: never the pattern flags,
    never the peer, whose TP size is not known when pages are filled."""
    from vllm.v1.kv_cache_interface import MambaSpec

    model = vllm_config.model_config
    if not model.is_hybrid:
        return native_group_heads(layer_heads, layers, False), None
    layout = sl.layout_for(vllm_config)
    if layout is None:
        return None, None
    tp = vllm_config.parallel_config.tensor_parallel_size
    state_groups = set()
    for index, group in enumerate(groups):
        specs = list(layer_specs([group]).values())
        kinds = {isinstance(spec, MambaSpec) for spec in specs}
        if kinds == {True}:
            if any(sl.check_spec(layout, spec, tp) for spec in specs):
                return None, None
            state_groups.add(index)
        elif True in kinds:
            return None, None
    if not state_groups:
        return None, None
    heads = native_group_heads(layer_heads, layers, True, frozenset(state_groups))
    return (heads, layout) if heads is not None else (None, None)


def _group_heads(heads, group: int):
    """`heads` of one transfer group: a tuple of heads (the same in every
    group), a per-group sequence of them, or None."""
    if not heads:
        return None
    return heads if isinstance(heads[0], int) else heads[group]


def row_pattern(
    request_id: str,
    name: str,
    logical_block: int,
    size: int,
    tp_rank: int = 0,
    identity: "str | tuple[str | None, ...] | None" = None,
    heads: Sequence[int] | None = None,
    sub_blocks: tuple[int, range] = (1, range(1)),
) -> torch.Tensor:
    """A selected span's expected bytes: with `heads` (the global heads every
    attention layer holds) its heads' slabs in order, each one's stream the
    same on any TP size, as a head-v1 layer's page; else (a state's span, or
    a span its heads do not divide) the rank's pattern. `sub_blocks` (R,
    covered): a block of R producer blocks (NIXL's block-size ratio), each
    head's slab their R slabs in token order, those outside the `covered`
    range zero (NIXL zeroes what it did not transfer). An `identity` of pieces
    (`kv_pattern_grain`) gives each slab's R pieces their own content, a
    piece None zero, whatever `sub_blocks` says."""
    ratio, covered = sub_blocks
    if isinstance(identity, tuple):
        # A block of grain-sized pieces (`TokenChains._pieces`): piece k is
        # the producer's block `logical_block * ratio + k`, by its content.
        pieces = identity
        ratio = len(pieces)
        if not heads or size % (len(heads) * ratio):
            raise ValueError(
                f"{name}: a block of {ratio} pieces needs head patterns "
                f"({len(heads or ())} heads in {size} bytes)"
            )
        slab = size // len(heads) // ratio
        return torch.cat(
            [
                _stream(f"{piece}|h{head}|{name}|{logical_block * ratio + k}", slab)
                if piece is not None
                else torch.zeros(slab, dtype=torch.uint8)
                for head in heads
                for k, piece in enumerate(pieces)
            ]
        )
    if heads and size % (len(heads) * ratio) == 0:
        base = identity if identity is not None else get_base_request_id(request_id)
        slab = size // len(heads) // ratio
        return torch.cat(
            [
                _stream(f"{base}|h{head}|{name}|{logical_block * ratio + k}", slab)
                if k in covered
                else torch.zeros(slab, dtype=torch.uint8)
                for head in heads
                for k in range(ratio)
            ]
        )
    if ratio > 1:
        raise ValueError(
            f"{name}: a block of {ratio} producer blocks needs head patterns "
            f"({len(heads or ())} heads in {size} bytes)"
        )
    return pattern(request_id, name, logical_block, size, tp_rank, identity)


def layer_total_heads(model_config, layers) -> dict[str, int]:
    """Each named layer's own total KV heads, where the model gives layers
    their own (`per_layer_config`, Gemma4's global layers): the layer's
    `num_key_value_heads`, indexed as the model builds it. Layers of a model
    without one are absent: the model's total applies."""
    per_layer = getattr(model_config.hf_text_config, "per_layer_config", None)
    if not per_layer:
        return {}
    from vllm.model_executor.models.utils import extract_layer_index

    totals = {}
    for layer in layers:
        index = extract_layer_index(layer)
        if 0 <= index < len(per_layer):
            totals[layer] = int(per_layer[index].num_key_value_heads)
    return totals


def head_map(
    specs: Mapping[str, "KVCacheSpec"],
    total_num_kv_heads: int,
    tp_rank: int,
    tp_size: int,
    layer_totals: Mapping[str, int] | None = None,
    packed_latent: bool = False,
    replicated_mla: bool = False,
) -> dict[str, tuple[tuple[int, ...], int]]:
    """Each attention layer's global KV heads and slab, from its own spec:
    one slot per KV head of plain states (`num_kv_heads`, `head_size`), the
    heads vLLM gives this rank (rank r of tp <= K heads: K/tp from r*K/tp;
    of tp > K: head r*K/tp, replicated); an MLA layer one latent, global
    head 0, on every rank. A layer whose page packs otherwise (head slots,
    packed content, compressed states), a state or a layer whose heads do
    not match that sharding keeps its rank's pattern (absent); with
    `packed_latent` (sparse MLA: `rank_kv.sparse_mla`) a packed MLA latent of
    a state a token is head 0 too, whole on every rank as the dense one. A
    layer's total is `layer_totals`' where the model gives layers their own
    (`layer_total_heads`), else the model's `total_num_kv_heads`."""
    from vllm.v1.kv_cache_interface import AttentionSpec, MLAAttentionSpec

    heads = {}
    for layer, spec in specs.items():
        if replicated_mla:
            # DeepSeek-V4: every cache layer is one replicated shard, packed
            # content, compressed states and windows alike.
            if isinstance(spec, AttentionSpec) and spec.num_kv_heads == 1:
                heads[layer] = ((0,), spec.real_page_size_bytes)
            continue
        if (
            not isinstance(spec, AttentionSpec)
            or spec.num_head_slots is not None
            or spec.tokens_per_state != 1
        ):
            continue
        if spec.state_content_bytes is not None and not (
            packed_latent and isinstance(spec, MLAAttentionSpec)
        ):
            continue
        if isinstance(spec, MLAAttentionSpec):
            if spec.num_kv_heads == 1:
                heads[layer] = ((0,), spec.unpadded_page_size_bytes)
            continue
        local = spec.num_kv_heads
        total = (layer_totals or {}).get(layer, total_num_kv_heads)
        if tp_size <= total:
            first = tp_rank * total // tp_size
            expected = total // tp_size
            global_heads = tuple(range(first, first + local))
        else:
            expected = 1
            global_heads = (tp_rank * total // tp_size,)
        if local != expected:
            continue
        heads[layer] = (global_heads, spec.unpadded_page_size_bytes // local)
    return heads


class OutsideLifecycle(ValueError):
    """A block whose content the token chains cannot name."""


STATE_IDENTITY = "state|"
"""Prefix of a state's content keyed by its endpoint (`TokenChains._state`):
its pattern takes no block index."""


def _digest(previous: bytes, tokens: Sequence[int]) -> bytes:
    data = previous + np.asarray(tokens, dtype=np.int64).tobytes()
    return hashlib.blake2b(data, digest_size=16).digest()


class TokenChains:
    """With prefix caching: each request's token chain (its prompt, then the
    tokens this worker sampled for it) and its blocks' content identities.
    A full block's is that of its tokens and every earlier one, as native
    prefix caching keys it, so requests sharing a prefix expect the same bytes
    in its blocks, whichever request computed them; a partial block's names
    its tokens so far."""

    def __init__(
        self,
        block_sizes: Sequence[int],
        backoff: int = 0,
        grain: int | None = None,
        state_groups: Sequence[int] = (),
        endpoint_states: bool = False,
    ) -> None:
        self.block_sizes = list(block_sizes)
        """Each KV cache group's (allocation: block tables index by them)."""
        self.backoff = backoff
        """The trailing prompt tokens a producer leaves to the consumer (a
        hybrid's last one, a bounded window replay's): a pull's content ends
        before them."""
        self.grain = grain
        """`kv_pattern_grain`: attention content keyed in pieces of this many
        tokens (the producer's block size), so a block larger than it holds
        the same bytes on either side of a pair whether pulled, computed or
        hit; states keyed by their endpoint alone. None: by block."""
        self.state_groups = frozenset(state_groups)
        self.endpoint_states = endpoint_states
        """A hybrid's MTP with prefix caching: each state keyed by its endpoint
        (`_state`), as with a grain, so a pulled state is the producer's at the
        handoff whichever slot NIXL writes (the scheduler moves it to the
        running slot when it admits the request)."""
        self.tokens: dict[str, list[int] | None] = {}
        self.prompt_lens: dict[str, int] = {}
        # Each request's full blocks' chained digests, by block size.
        self._full: dict[tuple[str, int], list[bytes]] = {}

    def admit(self, req_id: str, prompt_token_ids: Sequence[int] | None) -> None:
        """A request's first scheduling (a resumed one keeps its chain: the
        scheduler sends it as new again, after freeing it on preemption)."""
        if req_id in self.tokens:
            return
        self.tokens[req_id] = (
            None if prompt_token_ids is None else list(prompt_token_ids)
        )
        self.prompt_lens[req_id] = len(prompt_token_ids or ())

    def extend(self, req_id: str, tokens: Sequence[int]) -> None:
        if (chain := self.tokens.get(req_id)) is not None:
            chain.extend(tokens)

    def drop(self, req_id: str) -> None:
        self.tokens.pop(req_id, None)
        self.prompt_lens.pop(req_id, None)
        for size in {*self.block_sizes, self.grain}:
            self._full.pop((req_id, size), None)

    def identity(
        self, req_id: str, group: int, logical: int, n: int
    ) -> "str | tuple[str | None, ...]":
        """The content of a group's logical block holding its first `n`
        tokens. With a grain or `endpoint_states`, a state's is its
        endpoint's (`_state`); with a grain, an attention block larger than
        the grain is its pieces' (`_pieces`)."""
        size = self.block_sizes[group]
        keyed = self.grain is not None or self.endpoint_states
        if group in self.state_groups and keyed:
            return self._state(req_id, logical * size + n, size)
        if self.grain is not None and size != self.grain:
            return self._pieces(req_id, size, logical, logical * size + n)
        return self._at(req_id, size, logical, n)

    def _pieces(
        self, req_id: str, size: int, logical: int, end: int
    ) -> tuple[str | None, ...]:
        """A block's grain-sized pieces: each one's content (its tokens and
        every earlier one, keyed at the grain, as the producer's own block
        is), None for a piece starting at or past `end`."""
        grain = self.grain
        assert grain is not None
        ratio = size // grain
        first = logical * ratio
        return tuple(
            self._at(req_id, grain, k, min(grain, end - k * grain))
            if k * grain < end
            else None
            for k in range(first, first + ratio)
        )

    def _state(self, req_id: str, end: int, size: int) -> str:
        """A state's content: its endpoint and every token before it, keyed
        at the grain (else at the group's block size), whatever block holds
        it on either instance."""
        grain = self.grain if self.grain is not None else size
        if end == 0:
            return f"{STATE_IDENTITY}empty"
        last = (end - 1) // grain
        piece = self._at(req_id, grain, last, end - last * grain)
        return f"{STATE_IDENTITY}end{end}|{piece}"

    def _at(self, req_id: str, size: int, logical: int, n: int) -> str:
        end = logical * size + n
        tokens = self._known(req_id, end)
        full = self._full.setdefault((req_id, size), [])
        while len(full) < logical + (n == size):
            k = len(full)
            full.append(_digest(full[-1] if full else b"", tokens[k * size : (k + 1) * size]))
        if n == size:
            digest = full[logical]
        else:
            digest = _digest(full[logical - 1] if logical else b"", tokens[logical * size : end])
        return f"content|B{size}|n{n}|{digest.hex()}"

    def _known(self, req_id: str, end: int) -> list[int]:
        """A request's tokens, known up to `end`; raises OutsideLifecycle."""
        tokens = self.tokens.get(req_id)
        if tokens is None or end > len(tokens):
            known = "no prompt token ids" if tokens is None else f"{len(tokens)} known"
            raise OutsideLifecycle(
                f"request {req_id}'s tokens up to {end} are unknown ({known})"
            )
        return tokens

    def padding(
        self, req_id: str, group: int, logical: int, end: int
    ) -> "str | tuple[None, ...]":
        """A block starting at or past a content's end (`end` tokens: an
        allocation's padding, or a block awaiting tokens): its place and the
        content it follows, read no further than that end. With a grain, an
        attention block of pieces holds none (each zero when pulled)."""
        size = self.block_sizes[group]
        self._known(req_id, end)
        if (
            self.grain is not None
            and group not in self.state_groups
            and size != self.grain
        ):
            return (None,) * (size // self.grain)
        if end == 0:
            return f"content|B{size}|pad|i{logical}|empty"
        last = (end - 1) // size
        before = self.identity(req_id, group, last, end - last * size)
        return f"content|B{size}|pad|i{logical}|{before}"

    def prompt_content(self, req_id: str, group: int, logical: int) -> str:
        """A block as the producer computes it: its prompt tokens (native
        NIXL truncates a producer's prompt to its handoff)."""
        return self._content(req_id, group, logical, self.prompt_lens.get(req_id, 0))

    def pulled_content(self, req_id: str, group: int, logical: int) -> str:
        """A block as the consumer pulls it: the producer's prompt content,
        which stops `backoff` tokens short of the consumer's prompt."""
        end = self.prompt_lens.get(req_id, 0) - self.backoff
        if self.endpoint_states and group in self.state_groups:
            # NIXL moves the producer's running state, the one at its handoff,
            # into whichever slot the read names.
            return self._state(req_id, end, self.block_sizes[group])
        return self._content(req_id, group, logical, end)

    def _content(self, req_id: str, group: int, logical: int, end: int) -> str:
        """A block of a content of `end` tokens: its tokens, or, past the
        end, its padding identity."""
        size = self.block_sizes[group]
        if logical * size >= end:
            return self.padding(req_id, group, logical, end)
        return self.identity(req_id, group, logical, min(size, end - logical * size))


def state_group_indices(groups) -> list[int]:
    """The KV cache groups holding recurrent states (Mamba2 / GDN)."""
    from vllm.v1.kv_cache_interface import MambaSpec

    return [
        index
        for index, group in enumerate(groups)
        if all(isinstance(spec, MambaSpec) for spec in layer_specs([group]).values())
    ]


def check_pattern_grain(chains: TokenChains, producer: bool) -> None:
    """`kv_pattern_grain` against this instance's attention block sizes: a
    producer's own (its blocks are the pieces), a consumer's a multiple."""
    grain = chains.grain
    sizes = {
        size
        for group, size in enumerate(chains.block_sizes)
        if group not in chains.state_groups
    }
    bad = {size for size in sizes if size != grain} if producer else {
        size for size in sizes if size % grain
    }
    if not sizes or bad:
        want = "equal to" if producer else "a multiple of"
        raise ValueError(
            f"kv_pattern_grain {grain} needs attention block sizes {want} it on "
            f"the {'producer' if producer else 'consumer'}, not {sorted(sizes)}."
        )


def _lifecycle_failure(req_id: str, kind: str, error: Exception) -> dict:
    return {
        "req_id": req_id,
        "kind": kind,
        "ok": False,
        "error": f"outside the prefix-caching pattern lifecycle: {error}",
    }


class _ContentPages:
    """The lifecycle a filler and a checker share with prefix caching on
    (`chains` set): each request's block table, its prefix hits compared
    read-only, and (consumer) the pages its own steps complete written. A
    subclass writes and compares a block (`_write_block`, `_compare_block`)."""

    chains: "TokenChains | None"
    tables: dict[str, list[list[int]]]
    results: list[dict]
    # Decode context parallelism: a rank's block k holds global page
    # `dcp_page(k)`, the content's tokens [page * size, (page + 1) * size).
    dcp_size: int = 1
    dcp_rank: int = 0
    # This step's writes (block: writing request) and the prefix hits to
    # compare once they are done.
    step_writes: dict[int, str]
    hits_due: list[tuple[str, list[int]]]

    def _write_block(
        self, req_id: str, group: int, logical: int, block: int, identity: str
    ) -> None:
        raise NotImplementedError

    def _compare_block(
        self, req_id: str, group: int, logical: int, block: int, identity: str
    ) -> tuple[int, int, list]:
        """(bytes compared, bytes wrong, mismatched entries)."""
        raise NotImplementedError

    def _page(self, logical: int) -> int:
        """A block's global page (its content's block of page tokens)."""
        return dcp_page(logical, self.dcp_size, self.dcp_rank)

    def _full_blocks(self, tokens: int, size: int) -> int:
        """This rank's leading blocks whose global pages `tokens` fill."""
        pages = tokens // size
        return max(0, (pages - self.dcp_rank - 1) // self.dcp_size + 1)

    def take_results(self) -> list[dict]:
        results, self.results = self.results, []
        for result in results:
            if not result["ok"]:
                logger.error("KV pattern check failed: %s", result)
        return results

    def _track(
        self, req_id: str, block_ids: Sequence[Sequence[int]], replace: bool
    ) -> None:
        known = None if replace else self.tables.get(req_id)
        if known is None:
            known = [[] for _ in block_ids]
        for held, new_ids in zip(known, block_ids):
            held.extend(new_ids)
        self.tables[req_id] = known

    def _prefix_hits(self, req_id: str, num_computed_tokens: int) -> list[int]:
        """The full blocks of a request's prefix hit, by group; queued for
        comparison after the step's writes. A hit ending inside a block (a
        partial hit, copied on write) is outside this lifecycle and reported
        as such: native caching shares one only for an aligned Mamba group
        whose hits are finer than its blocks."""
        assert self.chains is not None
        # A scheduler block spans DCP pages.
        sizes = [size * self.dcp_size for size in self.chains.block_sizes]
        if any(num_computed_tokens % size for size in sizes):
            self.results.append(
                _lifecycle_failure(
                    req_id,
                    "hit",
                    OutsideLifecycle(
                        f"a prefix hit of {num_computed_tokens} tokens ends inside a "
                        f"block of {sizes} tokens (a partial hit)"
                    ),
                )
            )
        hits = [
            self._full_blocks(num_computed_tokens, size)
            for size in self.chains.block_sizes
        ]
        self.hits_due.append((req_id, hits))
        return hits

    def _record_writes(self, req_id: str, blocks: Sequence[int]) -> None:
        if self.chains is not None:
            for block in blocks:
                self.step_writes[block] = req_id

    def _verify_due(self) -> None:
        """Compare the prefix hits found in this step, its writes done."""
        due, self.hits_due = self.hits_due, []
        for req_id, hits in due:
            if req_id in self.tables:
                self._verify_hits(req_id, hits)
        self.step_writes = {}

    def _verify_hits(self, req_id: str, hits: Sequence[int]) -> None:
        """Compare a request's leading `hits[g]` blocks of each group (prefix
        hits, never written by it): full blocks of its prompt's content,
        noting those another request wrote in this step."""
        assert self.chains is not None
        table = self.tables[req_id]
        groups, mismatched = [], []
        for group, count in enumerate(hits):
            ids, logicals, compared, wrong, written = [], [], 0, 0, []
            for logical in range(min(count, len(table[group]))):
                block = table[group][logical]
                if block == NULL_BLOCK_ID:
                    continue
                size = self.chains.block_sizes[group]
                try:
                    identity = self.chains.identity(
                        req_id, group, self._page(logical), size
                    )
                except OutsideLifecycle as e:
                    self.results.append(_lifecycle_failure(req_id, "hit", e))
                    return
                b, w, entries = self._compare_block(req_id, group, logical, block, identity)
                if (writer := self.step_writes.get(block)) is not None:
                    written.append([block, writer])
                ids.append(block)
                logicals.append(logical)
                compared += b
                wrong += w
                mismatched.extend(entries)
            if ids:
                groups.append(
                    {
                        "group": group,
                        "logical_blocks": logicals,
                        "block_ids": ids,
                        "blocks": len(ids),
                        "bytes": compared,
                        "mismatched_bytes": wrong,
                        # Hits on pages written in this step, and by whom.
                        "written_this_step": written,
                    }
                )
        if groups:
            wrong = sum(g["mismatched_bytes"] for g in groups)
            self.results.append(
                {
                    "req_id": req_id,
                    "kind": "hit",
                    "blocks": sum(g["blocks"] for g in groups),
                    "bytes": sum(g["bytes"] for g in groups),
                    "groups": groups,
                    "mismatched_bytes": wrong,
                    "mismatched_blocks": mismatched[:16],
                    "ok": wrong == 0,
                }
            )



def group_views(
    views: dict[str, torch.Tensor], groups: Sequence[Sequence[str]] | None
) -> list[dict[str, torch.Tensor]]:
    """Each KV cache group's layer views, `groups` naming each group's
    layers; None: one group of every layer."""
    if groups is None:
        return [views]
    return [{name: views[name] for name in names if name in views} for names in groups]


def _after_update(filler, scheduler_output: "SchedulerOutput") -> None:
    """A filler's step: each new request's blocks (a resumed one arrives as a
    new request too), a running one's new blocks; with prefix caching, a
    request's prefix hits are not written but compared, after every write of
    the step (a hit may be a page another request of the step fills)."""
    chains = filler.chains
    for new in scheduler_output.scheduled_new_reqs:
        hits = None
        if chains is not None:
            chains.admit(new.req_id, new.prompt_token_ids)
            filler._track(new.req_id, new.block_ids, replace=True)
            hits = filler._prefix_hits(new.req_id, new.num_computed_tokens)
        filler._extend(new.req_id, new.block_ids, replace=True, hits=hits)
    cached = scheduler_output.scheduled_cached_reqs
    for req_id, new_ids in zip(cached.req_ids, cached.new_block_ids):
        if new_ids is not None:
            if chains is not None:
                filler._track(req_id, new_ids, replace=False)
            filler._extend(req_id, new_ids, replace=False, hits=None)
    if chains is not None:
        filler._verify_due()
    for req_id in scheduler_output.finished_req_ids:
        filler.blocks.pop(req_id, None)
        filler.tables.pop(req_id, None)
        if chains is not None:
            chains.drop(req_id)


def _fill_identity(filler, req_id: str, group: int, logical: int) -> str | None:
    """A new block's identity: the request's (prefix caching off) or its
    prompt content's; raises OutsideLifecycle."""
    if filler.chains is None:
        return None
    return filler.chains.prompt_content(req_id, group, filler._page(logical))


@dataclass
class PatternFiller(_ContentPages):
    """Prefill side: fills each request's blocks with its pattern as the
    scheduler allocates them (after the runner zeroed new blocks)."""

    views: dict[str, torch.Tensor]
    tp_rank: int = 0
    groups: Sequence[Sequence[str]] | None = None
    """Each KV cache group's layers; None: one group of every layer."""
    chains: TokenChains | None = None
    """With prefix caching: blocks seeded by their content."""
    heads: HeadMap | None = None
    """Each attention layer's global KV heads (`head_map`): its page their
    pattern; other layers their rank's."""
    blocks: dict[str, list[list[int]]] = field(default_factory=dict)
    """Each request's blocks by group, null ones included."""
    tables: dict[str, list[list[int]]] = field(default_factory=dict)
    results: list[dict] = field(default_factory=list)
    step_writes: dict[int, str] = field(default_factory=dict)
    hits_due: list[tuple[str, list[int]]] = field(default_factory=list)
    dcp_size: int = 1
    dcp_rank: int = 0
    """This rank's decode context parallelism: its blocks hold global pages
    (`dcp_page`), each one's pattern that page's."""

    def __post_init__(self) -> None:
        self._groups = group_views(self.views, self.groups)

    def after_update(self, scheduler_output: "SchedulerOutput") -> None:
        _after_update(self, scheduler_output)

    def _write_block(self, req_id, group, logical, block, identity) -> None:
        page = dcp_page(logical, self.dcp_size, self.dcp_rank)
        for layer, view in self._groups[group].items():
            view[block].copy_(
                layer_pattern(
                    req_id,
                    layer,
                    page,
                    view.shape[1],
                    self.tp_rank,
                    identity,
                    self.heads,
                )
            )

    def _compare_block(self, req_id, group, logical, block, identity):
        return _compare_views(
            self._groups[group],
            req_id,
            dcp_page(logical, self.dcp_size, self.dcp_rank),
            block,
            self.tp_rank,
            identity,
            self.heads,
        )

    def _extend(
        self,
        req_id: str,
        block_ids: Sequence[Sequence[int]],
        replace: bool,
        hits: Sequence[int] | None = None,
    ) -> None:
        known = None if replace else self.blocks.get(req_id)
        if known is None:
            known = [[] for _ in self._groups]
        for group, (held, new_ids) in enumerate(zip(known, block_ids)):
            start = len(held)
            held.extend(new_ids)
            for offset, block_id in enumerate(new_ids):
                logical = start + offset
                if block_id == NULL_BLOCK_ID or (hits and logical < hits[group]):
                    continue
                try:
                    identity = _fill_identity(self, req_id, group, logical)
                except OutsideLifecycle as e:
                    self.results.append(_lifecycle_failure(req_id, "fill", e))
                    break
                self._write_block(req_id, group, logical, block_id, identity)
                self._record_writes(req_id, [block_id])
        self.blocks[req_id] = known


def _compare_views(
    views: dict[str, torch.Tensor],
    req_id: str,
    logical: int,
    block: int,
    tp_rank: int,
    identity: str | None,
    heads: HeadMap | None = None,
) -> tuple[int, int, list]:
    compared = wrong = 0
    entries = []
    for layer, view in views.items():
        want = layer_pattern(req_id, layer, logical, view.shape[1], tp_rank, identity, heads)
        bad = int((view[block] != want).sum())
        compared += view.shape[1]
        if bad:
            wrong += bad
            entries.append([layer, logical, block, bad])
    return compared, wrong, entries


@dataclass
class _ExpectedGroup:
    group: int
    """Its KV cache group."""
    first_logical_block: int
    block_ids: list[int]
    remote_blocks: int | None = None
    """The producer's blocks the read covers (NIXL), when known."""


@dataclass
class _Expected:
    remote_request_id: str
    groups: list[_ExpectedGroup]
    remote_engine_id: str | None = None
    """The producer engine (NIXL), whose block size may be a divisor of
    this instance's."""
    remote_dcp_size: int = 1
    """The producer's decode context parallel size (NIXL)."""
    remote_num_tokens: int | None = None
    """The tokens whose KV the producer hands off (NIXL)."""
    remote_block_ids: tuple[tuple[int, ...], ...] | None = None
    """The producer's original scheduler block lists, before native pairing."""

    @property
    def block_ids(self) -> list[int]:
        """Its blocks that hold KV, every group's."""
        return [
            block_id
            for group in self.groups
            for block_id in group.block_ids
            if block_id != NULL_BLOCK_ID
        ]


class _ConsumerPages(_ContentPages):
    """A checker's part of the lifecycle with prefix caching: a pull's
    blocks are compared once the request runs (its prompt tokens arrive with
    its first scheduling, after the pull), before any write of that step;
    the pages its steps complete are written, never a block a check still
    waits for; then its prefix hits are compared."""

    pending: dict[str, "_Expected"]
    awaiting: dict[str, "_Expected"]
    abandoned: set[str]
    """Requests reported finished while their pull was in flight (aborted
    while waiting for it): the pull still completes, and is not compared."""
    pull_starts: dict[str, dict[int, int]]

    def _record_pull_start(self, req_id: str, groups: Sequence["_ExpectedGroup"]) -> None:
        if self.chains is not None:
            # Where each group's pulled blocks start among the request's:
            # the blocks before them are its local prefix hit (or a window's
            # clipped head, null). With endpoint-keyed states a state group
            # the pull fills has none: the scheduler admits the pulled state
            # as the running slot, which a slot index before the pull's may
            # name (`endpoint_states`).
            chains = self.chains
            self.pull_starts[req_id] = {
                g.group: 0
                if chains.endpoint_states
                and g.group in chains.state_groups
                and any(b != NULL_BLOCK_ID for b in g.block_ids)
                else g.first_logical_block
                for g in groups
            }

    def _admit_scheduled(self, scheduler_output: "SchedulerOutput") -> None:
        chains = self.chains
        if chains is None:
            return
        for new in scheduler_output.scheduled_new_reqs:
            chains.admit(new.req_id, new.prompt_token_ids)
            self._track(new.req_id, new.block_ids, replace=True)
            self._reset_written(new.req_id, new.num_computed_tokens)
            starts = self.pull_starts.pop(new.req_id, None)
            if starts is None:
                self._prefix_hits(new.req_id, new.num_computed_tokens)
            else:
                # Before the pull: decode's own hit (or a window's null head).
                self.hits_due.append(
                    (new.req_id, [starts.get(g, 0) for g in range(len(chains.block_sizes))])
                )
            if (expected := self.awaiting.pop(new.req_id, None)) is not None:
                self.results.append(self._compare_pull(new.req_id, expected))
        cached = scheduler_output.scheduled_cached_reqs
        for req_id, new_ids in zip(cached.req_ids, cached.new_block_ids):
            if new_ids is not None:
                self._track(req_id, new_ids, replace=False)
        for req_id in scheduler_output.finished_req_ids:
            if (expected := self.awaiting.pop(req_id, None)) is not None:
                self._drop(req_id, expected)
                self.results.append(_uncompared(req_id, expected))
            elif req_id in self.pending:
                # Aborted while its pull is in flight: the scheduler frees its
                # blocks once the pull ends, and the request never runs.
                self.abandoned.add(req_id)
            self.tables.pop(req_id, None)
            self.pull_starts.pop(req_id, None)
            self.written.pop(req_id, None)
            chains.drop(req_id)

    def _drop(self, req_id: str, expected: "_Expected") -> None:
        """A pull that is never compared: what was kept for its comparison
        is released."""
        if (destinations := getattr(self, "destinations", None)) is not None:
            destinations.take(req_id)
        if (prepared := getattr(self, "prepared", None)) is not None:
            prepared.take(expected.remote_request_id)

    def _reset_written(self, req_id: str, computed: int) -> None:
        """A request's table set or replaced: its leading blocks up to its
        computed tokens (prefix hits, pulled blocks) are not its to write."""
        assert self.chains is not None
        self.written[req_id] = [
            self._full_blocks(computed, size) for size in self.chains.block_sizes
        ]

    def _compare_pull(self, req_id: str, expected: "_Expected") -> dict:
        """A finished pull, against its blocks' content as the producer
        computed it."""
        chains = self.chains
        assert chains is not None
        try:
            for group in expected.groups:
                for offset, block in enumerate(group.block_ids):
                    if block != NULL_BLOCK_ID:
                        chains.pulled_content(
                            req_id,
                            group.group,
                            self._page(group.first_logical_block + offset),
                        )
        except OutsideLifecycle as e:
            self._drop(req_id, expected)
            return {
                **_lifecycle_failure(req_id, "transfer", e),
                "remote_request_id": expected.remote_request_id,
            }
        result = self._compare(
            req_id,
            expected,
            lambda group, logical: chains.pulled_content(
                req_id, group, self._page(logical)
            ),
        )
        return result

    def after_update(self, scheduler_output: "SchedulerOutput") -> None:
        """Write the pages this step completes with tokens known before it
        (after the runner zeroed the step's new blocks): each group's full
        blocks from the request's watermark up to its computed tokens plus
        the step's, no further than its known tokens (its prompt and accepted
        samples: a draft's is not known yet). Then compare the step's prefix
        hits, which may be pages written here."""
        chains = self.chains
        if chains is None:
            return
        computed = {new.req_id: new.num_computed_tokens for new in scheduler_output.scheduled_new_reqs}
        cached = scheduler_output.scheduled_cached_reqs
        computed.update(zip(cached.req_ids, cached.num_computed_tokens))
        for req_id, start in computed.items():
            if req_id not in self.written and req_id in self.tables:
                self._reset_written(req_id, start)
            end = start + scheduler_output.num_scheduled_tokens.get(req_id, 0)
            self._materialize(req_id, end, "step")
        self._verify_due()

    def completed(self, endpoints: Mapping[str, int]) -> None:
        """A step's accepted KV, once acceptance is known and before the
        scheduler sees the step's output: each request's full blocks from
        its watermark up to its computed tokens after the step (the worker's
        own count, rejected drafts left out; a sampled token's KV is a later
        step's), no further than its known tokens. These are the pages
        accepted drafts complete, written before the scheduler can cache
        them or free the request."""
        if self.chains is None:
            return
        for req_id, endpoint in endpoints.items():
            self._materialize(req_id, endpoint, "completion")

    def take_write_events(self) -> list[dict]:
        events, self.write_events = self.write_events, []
        return events

    def _materialize(self, req_id: str, end: int, phase: str) -> None:
        """Write a request's full blocks of each group from its watermark up
        to `end` tokens, capped at its known tokens. The watermark advances
        over each block written (or null), never past one it could not
        write. A step write is noted for that step's hit comparisons."""
        chains = self.chains
        assert chains is not None
        table, written = self.tables.get(req_id), self.written.get(req_id)
        if table is None or written is None:
            return
        tokens = chains.tokens.get(req_id)
        limit = end if tokens is None else min(end, len(tokens))
        waiting = {
            block
            for expected in (*self.pending.values(), *self.awaiting.values())
            for block in expected.block_ids
        }
        for group, size in enumerate(chains.block_sizes):
            # Full pages only (completed payload, never padding).
            stop = min(self._full_blocks(limit, size), len(table[group]))
            for logical in range(written[group], stop):
                block = table[group][logical]
                if block != NULL_BLOCK_ID:
                    if block in waiting:
                        raise RuntimeError(
                            f"Request {req_id} would write block {block}, whose "
                            "pulled bytes are not compared yet."
                        )
                    try:
                        identity = chains.identity(
                            req_id, group, self._page(logical), size
                        )
                    except OutsideLifecycle as e:
                        self.results.append(_lifecycle_failure(req_id, "write", e))
                        break
                    self._write_block(req_id, group, logical, block, identity)
                    if phase == "step":
                        self._record_writes(req_id, [block])
                    self.write_events.append(
                        {"req_id": req_id, "phase": phase, "group": group,
                         "logical_block": logical, "block_id": block, "end": limit}
                    )
                written[group] = logical + 1

    def sampled(self, req_ids: Sequence[str], tokens: Sequence[Sequence[int]]) -> None:
        """The tokens this step sampled, each request's chain's next."""
        if self.chains is not None:
            for req_id, new in zip(req_ids, tokens):
                self.chains.extend(req_id, new)

    def _finish(self, req_id: str, expected: "_Expected") -> dict | None:
        """A finished pull: compared now, or (prefix caching) once its
        request runs; never, if its request finished meanwhile (its tokens
        do not arrive, and its blocks go back to the pool)."""
        if self.chains is None:
            return self._compare(req_id, expected)
        if req_id in self.abandoned:
            self.abandoned.discard(req_id)
            self._drop(req_id, expected)
            return _uncompared(req_id, expected)
        self.awaiting[req_id] = expected
        return None


def _uncompared(req_id: str, expected: "_Expected") -> dict:
    return {
        "req_id": req_id,
        "remote_request_id": expected.remote_request_id,
        "ok": False,
        "error": "finished before its pulled blocks were compared",
    }


def mtp_read_coverage(wanted, records, engine_id) -> dict:
    """One completed READ of the expected regions, from the chosen producer."""
    problems = []
    if len(records) != 1:
        problems.append(f"Expected one MLA MTP READ, got {len(records)}.")
    if any(r.engine != engine_id for r in records):
        problems.append("An MLA MTP READ used a different producer engine.")
    usable = [r for r in records if r.pieces is not None]
    if len(usable) != len(records):
        problems.append("An MLA MTP READ had no resolved prepared descriptor list.")
    problems += sl.coverage_problems(wanted, usable)
    return {
        "problems": problems[:8],
        "problem_count": len(problems),
        "reads": [
            {
                "rank": r.rank,
                "completed": r.done,
                "descriptors": len(r.pieces),
                "bytes": sum(piece[3] for piece in r.pieces),
            }
            for r in usable
        ],
    }


@dataclass
class PatternChecker(_ConsumerPages):
    """Decode side: sentinel before each remote read, comparison after it."""

    views: dict[str, torch.Tensor]
    tp_rank: int = 0
    groups: Sequence[Sequence[str]] | None = None
    """Each KV cache group's layers; None: one group of every layer."""
    transfer_group_ids: Sequence[int] | None = None
    """The KV cache groups a read's blocks are listed by (those that
    transfer KV); None: every group, in order."""
    chains: TokenChains | None = None
    """With prefix caching: blocks seeded by their content."""
    heads: HeadMap | None = None
    """Each attention layer's global KV heads (`head_map`): its page their
    pattern, whichever producer ranks wrote it; other layers their rank's."""
    pending: dict[str, _Expected] = field(default_factory=dict)
    # Pending reads whose blocks the connector reported invalid.
    lost: set[str] = field(default_factory=set)
    awaiting: dict[str, _Expected] = field(default_factory=dict)
    abandoned: set[str] = field(default_factory=set)
    pull_starts: dict[str, dict[int, int]] = field(default_factory=dict)
    tables: dict[str, list[list[int]]] = field(default_factory=dict)
    results: list[dict] = field(default_factory=list)
    step_writes: dict[int, str] = field(default_factory=dict)
    hits_due: list[tuple[str, list[int]]] = field(default_factory=list)
    written: dict[str, list[int]] = field(default_factory=dict)
    write_events: list[dict] = field(default_factory=list)
    dcp_size: int = 1
    dcp_rank: int = 0
    """This rank's decode context parallelism: its blocks hold global pages
    (`dcp_page`)."""
    page_tokens: Sequence[int] | None = None
    """Each group's tokens a block (this rank's page): with decode context
    parallelism on either side, the handoff's pages are the payload, a page
    past them padding."""
    prepared: NixlPreparedReads | None = None
    mtp_layout: UnequalTpMtpLayout | None = None
    split_sentinel: int = SENTINEL
    destinations: NixlReadDestinations | None = None
    """The blocks NIXL's READs write (with decode context parallelism, those
    a check expects moved)."""

    def __post_init__(self) -> None:
        self._groups = group_views(self.views, self.groups)

    def _write_block(self, req_id, group, logical, block, identity) -> None:
        page = dcp_page(logical, self.dcp_size, self.dcp_rank)
        for layer, view in self._groups[group].items():
            view[block].copy_(
                layer_pattern(
                    req_id,
                    layer,
                    page,
                    view.shape[1],
                    self.tp_rank,
                    identity,
                    self.heads,
                )
            )

    def _compare_block(self, req_id, group, logical, block, identity):
        return _compare_views(
            self._groups[group],
            req_id,
            dcp_page(logical, self.dcp_size, self.dcp_rank),
            block,
            self.tp_rank,
            identity,
            self.heads,
        )

    def watch_prepared_reads(self, worker) -> None:
        self._nixl = worker
        if (
            getattr(worker.vllm_config.simulation_config, "kv_kernel_backend", None)
            is not None
        ):
            self.split_sentinel = POISON
        names = (
            worker.region_names
            if self.mtp_layout is not None
            else list(self.views)
        )
        regions = {}
        for i, name in enumerate(names):
            if name not in self.views:
                continue
            view = self.views[name]
            regions[i] = (view.data_ptr(), view.shape[0], *view.stride(), view.shape[1])

        def piece(address, length):
            for i, (base, rows, stride, _, size) in regions.items():
                block, offset = divmod(address - base, stride)
                if 0 <= block < rows and offset + length <= size:
                    return i, block, offset, length
            return -1, -1, address, length

        def request(notif):
            if isinstance(notif, bytes):
                notif = notif.decode()
            return notif.rsplit(":", 1)[0]

        self.prepared = NixlPreparedReads(worker, request, piece)
        self._native_regions = {name: i for i, name in enumerate(names)}

    def _prepared_dcp(self, expected, records):
        """Expect every whole local payload page and any page the producer
        allocated in its final interleave cycle, from its actual owning rank.
        The logical pages beyond that allocation must have no descriptors.
        """
        worker = self._nixl
        info = worker.transfer_topo.get_engine_info(expected.remote_engine_id)
        remote_size, local_size = info.remote_dcp_size, self.dcp_size
        if remote_size > 1:
            sources = [
                rank
                for rank in range(info.remote_tp_size)
                if rank % min(local_size, remote_size)
                == self.dcp_rank % min(local_size, remote_size)
            ]
        else:
            sources = [self.tp_rank * info.remote_tp_size // worker.world_size]
        wanted, pages_written = {}, []
        for group in expected.groups:
            tokens = self.page_tokens[group.group]
            pages = -(-expected.remote_num_tokens // tokens)
            allocated = -(-pages // remote_size) * remote_size
            written = set()
            for offset, block in enumerate(group.block_ids):
                page = dcp_page(
                    group.first_logical_block + offset, local_size, self.dcp_rank
                )
                if block == NULL_BLOCK_ID or page >= allocated:
                    continue
                source = next(
                    rank for rank in sources if rank % remote_size == page % remote_size
                )
                wanted.setdefault(source, []).extend(
                    (self._native_regions[layer], block, 0, view.shape[1])
                    for layer, view in self._groups[group.group].items()
                )
                written.add(block)
            pages_written.append(written)
        usable = [r for r in records if r.pieces is not None]
        problems = sl.coverage_problems(wanted, usable)
        if len(usable) != len(records):
            problems.append("A READ had no resolved prepared descriptor list.")
        if any(r.engine != expected.remote_engine_id for r in records):
            problems.append("A READ used a different producer engine.")
        return pages_written, {
            "problems": problems[:8],
            "problem_count": len(problems),
            "reads": [
                {
                    "rank": r.rank,
                    "completed": r.done,
                    "descriptors": len(r.pieces),
                    "bytes": sum(p[3] for p in r.pieces),
                }
                for r in usable
            ],
        }

    def before_step(self, scheduler_output: "SchedulerOutput") -> None:
        """Fill the blocks of the reads this step will post (call before the
        connector sees the step's metadata); with prefix caching, compare the
        requests that run for the first time (prefix hits, finished pulls)."""
        self._admit_scheduled(scheduler_output)
        for read in requested_reads(scheduler_output.kv_connector_metadata):
            if not read.blocks:
                continue
            groups = []
            for index, (first, block_ids) in enumerate(
                zip(read.first_logical_blocks, read.block_ids)
            ):
                group = (
                    self.transfer_group_ids[index]
                    if self.transfer_group_ids is not None
                    else index
                )
                held = [b for b in block_ids if b != NULL_BLOCK_ID]
                for view in self._groups[group].values():
                    view[held] = self.split_sentinel
                groups.append(_ExpectedGroup(group, first, list(block_ids)))
            self.pending[read.req_id] = _Expected(
                read.remote_request_id,
                groups,
                read.remote_engine_id,
                read.remote_dcp_size,
                read.remote_num_tokens,
            )
            self._record_pull_start(read.req_id, groups)

    def after_step(self, kv_output: "KVConnectorOutput | None") -> list[dict]:
        """Compare the reads the connector reported finished or failed. A read
        reported finished whose blocks were reported invalid, in this poll or
        an earlier one, failed (Mooncake reports failed loads that way)."""
        ready = self.take_results()
        if kv_output is None:
            return ready
        if invalid := kv_output.invalid_block_ids:
            self.lost.update(
                req_id
                for req_id, expected in self.pending.items()
                if invalid & set(expected.block_ids)
            )
        results = []
        destinations = getattr(self, "destinations", None)
        for req_id in kv_output.failed_recving or set():
            expected = self.pending.pop(req_id, None)
            self.lost.discard(req_id)
            self.abandoned.discard(req_id)
            if destinations is not None:
                destinations.take(req_id)
            if expected is not None:
                self._drop(req_id, expected)
                results.append(
                    {"req_id": req_id, "ok": False, "error": "receive failed"}
                )
        for req_id in kv_output.finished_recving or set():
            expected = self.pending.pop(req_id, None)
            if expected is None:
                continue
            if req_id in self.lost:
                self.lost.discard(req_id)
                self.abandoned.discard(req_id)
                self._drop(req_id, expected)
                results.append({"req_id": req_id, "ok": False, "error": "receive failed"})
            elif (result := self._finish(req_id, expected)) is not None:
                results.append(result)
        for result in results:
            if not result["ok"]:
                logger.error("KV pattern check failed: %s", result)
        return ready + results

    def _compare(self, req_id: str, expected: _Expected, identity_of=None) -> dict:
        """One request's result, its groups' nested: each group's blocks are
        compared over the group's layers, each (layer, block) once.
        `identity_of(group, logical)`: a block's content (prefix caching)."""
        written = self.destinations.take(req_id) if self.destinations else None
        if self.dcp_size > 1 or expected.remote_dcp_size > 1:
            if self.prepared is not None:
                records = self.prepared.take(expected.remote_request_id)
                worker = self._nixl
                remote = worker.transfer_topo.get_engine_info(expected.remote_engine_id)
                if (
                    worker._physical_blocks_per_logical_kv_block > 1
                    or remote.remote_physical_blocks_per_logical > 1
                ):
                    written, coverage = self._prepared_dcp(expected, records)
                    result = _compare_dcp_reads(
                        self, req_id, expected, written, identity_of
                    )
                    result["coverage"] = coverage
                    result["ok"] = result["ok"] and not coverage["problems"]
                    return result
            return _compare_dcp_reads(self, req_id, expected, written, identity_of)
        mtp_audit = None
        layout = self.mtp_layout
        if self.prepared is not None:
            records = self.prepared.take(expected.remote_request_id)
            remote = self._nixl.transfer_topo.get_engine_info(expected.remote_engine_id)
            if layout is not None and remote.remote_tp_size != self._nixl.world_size:
                expected, mtp_audit = self._check_mtp_read(expected, records, remote)
            if mtp_audit is None and (
                remote.remote_physical_blocks_per_logical > 1
                or self._nixl._physical_blocks_per_logical_kv_block > 1
            ):
                # The same logical-page oracle also covers dense MLA at DCP1.
                written, coverage = self._prepared_dcp(expected, records)
                result = _compare_dcp_reads(
                    self, req_id, expected, written, identity_of
                )
                result["coverage"] = coverage
                result["ok"] = result["ok"] and not coverage["problems"]
                return result
        groups = []
        mismatched_blocks = []
        draft_regions = (
            layout.draft_regions if mtp_audit is not None and layout is not None else ()
        )
        draft_checked = dict.fromkeys(draft_regions, 0)
        draft_bad = dict.fromkeys(draft_regions, 0)
        for group in expected.groups:
            views = self._groups[group.group]
            group_mismatched = 0
            blocks = 0
            for offset, block_id in enumerate(group.block_ids):
                if block_id == NULL_BLOCK_ID:
                    continue
                blocks += 1
                logical = group.first_logical_block + offset
                identity = identity_of(group.group, logical) if identity_of else None
                for layer, view in views.items():
                    want = layer_pattern(
                        expected.remote_request_id,
                        layer,
                        logical,
                        view.shape[1],
                        self.tp_rank,
                        identity,
                        self.heads,
                    )
                    wrong = int((view[block_id] != want).sum())
                    if layer in draft_checked:
                        draft_checked[layer] += view.shape[1]
                        draft_bad[layer] += wrong
                    if wrong:
                        group_mismatched += wrong
                        mismatched_blocks.append([layer, logical, block_id, wrong])
            groups.append(
                {
                    "group": group.group,
                    "first_logical_block": group.first_logical_block,
                    "blocks": blocks,
                    "layers": len(views),
                    "block_bytes": sum(view.shape[1] for view in views.values()),
                    "bytes": blocks * sum(view.shape[1] for view in views.values()),
                    "mismatched_bytes": group_mismatched,
                    **group_pattern(views, self.heads),
                }
            )
        mismatched_bytes = sum(group["mismatched_bytes"] for group in groups)
        evidence = {}
        if mtp_audit is not None:
            coverage, draft_read = mtp_audit
            evidence["coverage"] = coverage
            evidence["target"] = {
                "checked_bytes": sum(g["bytes"] for g in groups)
                - sum(draft_checked.values()),
                "read_bytes": sum(r["bytes"] for r in coverage["reads"])
                - sum(draft_read.values()),
                "mismatched_bytes": mismatched_bytes - sum(draft_bad.values()),
            }
            draft_stats = {
                layer: {
                    "layer": layer,
                    "checked_bytes": draft_checked[layer],
                    "read_bytes": draft_read[layer],
                    "mismatched_bytes": draft_bad[layer],
                }
                for layer in draft_regions
            }
            if len(draft_regions) == 2:
                latent, indexer = draft_regions
                evidence["draft"] = {
                    "latent": draft_stats[latent],
                    "indexer": draft_stats[indexer],
                }
            else:
                evidence["draft"] = draft_stats[draft_regions[0]]
        return {
            **evidence,
            "req_id": req_id,
            "remote_request_id": expected.remote_request_id,
            "blocks": sum(group["blocks"] for group in groups),
            # Decode's physical blocks: shows block reuse across requests.
            "block_ids": expected.block_ids,
            "layers": sum(group["layers"] for group in groups),
            "bytes": sum(group["bytes"] for group in groups),
            "groups": groups,
            "mismatched_bytes": mismatched_bytes,
            "mismatched_blocks": mismatched_blocks[:16],
            "ok": mismatched_bytes == 0
            and (mtp_audit is None or not mtp_audit[0]["problems"]),
        }

    def _check_mtp_read(self, expected, records, remote):
        layout = self.mtp_layout
        assert layout is not None
        pages = -(-(expected.remote_num_tokens or 0) // layout.page_size)
        producer = self.tp_rank * remote.remote_tp_size // self._nixl.world_size
        # Views resolve prepared kernel intervals into logical pages. Cached
        # prefix and decode-only lookahead may not be written by a READ.
        groups = [
            replace(
                group,
                block_ids=group.block_ids[: max(0, pages - group.first_logical_block)],
            )
            for group in expected.groups
        ]
        wanted = {
            producer: [
                (self._native_regions[layer], block, 0, view.shape[1])
                for group in groups
                for block in group.block_ids
                if block != NULL_BLOCK_ID
                for layer, view in self._groups[group.group].items()
            ]
        }
        coverage = mtp_read_coverage(wanted, records, expected.remote_engine_id)
        coverage["destination_pieces"] = [r.pieces for r in records]
        if (
            pages < 1
            or len(groups) != 1
            or not 0 <= groups[0].first_logical_block < pages
            or len(groups[0].block_ids) != pages - groups[0].first_logical_block
            or len(set(groups[0].block_ids) - {NULL_BLOCK_ID})
            != len(groups[0].block_ids)
        ):
            coverage["problems"] = [
                "Scheduler blocks do not cover the MLA MTP handoff.",
                *coverage["problems"][:7],
            ]
            coverage["problem_count"] += 1
        lookahead_bad = sum(
            int((view[block] != SENTINEL).sum())
            for group in expected.groups
            for block in group.block_ids[max(0, pages - group.first_logical_block) :]
            if block != NULL_BLOCK_ID
            for view in self._groups[group.group].values()
        )
        if lookahead_bad:
            coverage["problems"] = [
                "An MLA MTP READ changed decode-only lookahead bytes.",
                *coverage["problems"][:7],
            ]
            coverage["problem_count"] += 1
        draft_read = {
            name: sum(
                length
                for record in records
                if record.done
                for region, _, _, length in record.pieces or ()
                if region == self._native_regions[name]
            )
            for name in layout.draft_regions
        }
        return replace(expected, groups=groups), (coverage, draft_read)


# Reads under decode context parallelism, classified by each block's global page.
DCP_PAYLOAD, DCP_PADDING, DCP_UNTOUCHED = "payload", "padding", "untouched"


def _dcp_block(view, block_id, want, written, sentinel=SENTINEL):
    """Wrong bytes of a block of one layer: a block NIXL wrote must hold its
    page's pattern, any other the sentinel."""
    got = view[block_id]
    return int((got != (want if written else sentinel)).sum())


def _compare_dcp_reads(
    checker,
    req_id: str,
    expected: "_Expected",
    written: list[set[int]] | None,
    identity_of=None,
) -> dict:
    """A read with decode context parallelism on either side, each local block
    against its global page (`dcp_page`): the pages of the producer's
    handoff (its tokens over this rank's page size) are the payload, each one
    NIXL must write; a later page is the producer's allocation padding. A
    block NIXL wrote (`written`, its READs' destinations by group) must hold
    its page's pattern (with prefix caching, its content's: `identity_of`,
    padding's included); any other, the sentinel: untouched padding,
    counted apart. Payload and written padding are the bytes checked."""
    if expected.remote_num_tokens is None or checker.page_tokens is None:
        return {
            "req_id": req_id,
            "remote_request_id": expected.remote_request_id,
            "ok": False,
            "error": "a read with decode context parallelism names no handoff "
            "token count or page size",
        }
    if written is None:
        return {
            "req_id": req_id,
            "remote_request_id": expected.remote_request_id,
            "ok": False,
            "error": "NIXL posted no READ of this request's blocks by group",
        }
    groups = []
    mismatched_blocks = []
    for index, group in enumerate(expected.groups):
        views = checker._groups[group.group]
        tokens = checker.page_tokens[group.group]
        pages = -(-expected.remote_num_tokens // tokens)
        block_bytes = sum(view.shape[1] for view in views.values())
        selected = written[index] if index < len(written) else set()
        counts = {DCP_PAYLOAD: 0, DCP_PADDING: 0, DCP_UNTOUCHED: 0}
        group_mismatched = 0
        held = {b for b in group.block_ids if b != NULL_BLOCK_ID}
        if stray := sorted(selected - held):
            group_mismatched += len(stray)
            mismatched_blocks.append(["*", None, stray[:16], "not this read's"])
        for offset, block_id in enumerate(group.block_ids):
            if block_id == NULL_BLOCK_ID:
                continue
            page = dcp_page(
                group.first_logical_block + offset, checker.dcp_size, checker.dcp_rank
            )
            moved = block_id in selected
            if page < pages:
                kind = DCP_PAYLOAD
                if not moved:
                    group_mismatched += 1
                    mismatched_blocks.append(["*", page, block_id, "not moved"])
            else:
                kind = DCP_PADDING if moved else DCP_UNTOUCHED
            logical = group.first_logical_block + offset
            identity = identity_of(group.group, logical) if identity_of else None
            for layer, view in views.items():
                want = layer_pattern(
                    expected.remote_request_id,
                    layer,
                    page,
                    view.shape[1],
                    checker.tp_rank,
                    identity,
                    checker.heads,
                )
                if wrong := _dcp_block(
                    view,
                    block_id,
                    want,
                    moved,
                    getattr(checker, "split_sentinel", SENTINEL),
                ):
                    group_mismatched += wrong
                    mismatched_blocks.append([layer, page, block_id, wrong])
            counts[kind] += 1
        moved = counts[DCP_PAYLOAD] + counts[DCP_PADDING]
        groups.append(
            {
                "group": group.group,
                "first_logical_block": group.first_logical_block,
                "blocks": moved,
                "layers": len(views),
                "block_bytes": block_bytes,
                "bytes": moved * block_bytes,
                "payload_blocks": counts[DCP_PAYLOAD],
                "padding_blocks": counts[DCP_PADDING],
                "padding_bytes": counts[DCP_PADDING] * block_bytes,
                "untouched_blocks": counts[DCP_UNTOUCHED],
                "untouched_bytes": counts[DCP_UNTOUCHED] * block_bytes,
                "handoff_pages": pages,
                "mismatched_bytes": group_mismatched,
                **group_pattern(views, checker.heads),
            }
        )
    mismatched_bytes = sum(group["mismatched_bytes"] for group in groups)
    return {
        "req_id": req_id,
        "remote_request_id": expected.remote_request_id,
        "blocks": sum(group["blocks"] for group in groups),
        "block_ids": expected.block_ids,
        "layers": sum(group["layers"] for group in groups),
        "bytes": sum(group["bytes"] for group in groups),
        "groups": groups,
        "dcp": {
            "size": checker.dcp_size,
            "rank": checker.dcp_rank,
            "remote_size": expected.remote_dcp_size,
            "remote_num_tokens": expected.remote_num_tokens,
        },
        "padding_bytes": sum(group["padding_bytes"] for group in groups),
        "untouched_bytes": sum(group["untouched_bytes"] for group in groups),
        "mismatched_bytes": mismatched_bytes,
        "mismatched_blocks": mismatched_blocks[:16],
        "ok": mismatched_bytes == 0,
    }


# A model of several KV cache groups over NIXL (a hybrid's, or attention groups,
# whose layers may be unequal): what the native worker moves of a request's
# blocks, not each layer's page. NIXL registers deduplicated regions (a
# backing slot shared by one layer of each group), moves a state as its conv
# sub-projections and SSM state (not the page's padding), and moves each of a
# group's blocks in the regions of its own layers (it pairs regions by
# layer; a pairing selecting a region of none of them is reported apart as
# transfer-only). The filler and the checker follow the native descriptor
# selection itself.

STATE_ORIGIN = 0
"""Where a state page's conv and SSM bytes start in a region's page."""

POISON = 0xA5
"""What a producer writes into a state page's padding, which no transfer
moves: a receiver's padding keeps its sentinel, or the padding was copied."""


@dataclass(frozen=True)
class _Row:
    """One native local strided descriptor: a span of each block of a
    region."""

    view: torch.Tensor
    """`[num_blocks, length]` bytes at the native block stride."""
    region: int
    offset: int
    """Within the region's block."""
    state: bool
    """A recurrent state's (conv or SSM), past the attention descriptors."""
    span: "sl.Span | None" = None
    """With a state layout: the layout's span this row is."""


@dataclass(frozen=True)
class _Padding:
    view: torch.Tensor
    region: int


def _byte_view(
    storages: Sequence[torch.UntypedStorage],
    address: int,
    rows: int,
    length: int,
    stride: int,
) -> torch.Tensor:
    """`[rows, length]` bytes at `address`, `stride` apart, within one of the
    registered storages."""
    for storage in storages:
        start = storage.data_ptr()
        end = address + (rows - 1) * stride + length
        if start <= address and end <= start + storage.nbytes():
            return torch.empty(0, dtype=torch.uint8).set_(
                storage, address - start, (rows, length), (stride, 1)
            )
    raise ValueError(
        f"A native NIXL descriptor ({rows} blocks of {length} bytes from "
        f"{address:#x}, {stride} apart) lies outside the registered KV storage."
    )


def native_self_pairs(worker) -> tuple[list[int], list[int]]:
    """The (regions, groups) `_compute_desc_ids` takes for this worker's own
    regions: NIXL's pairing (`_pair_regions`) of the regions a peer holding
    the same layers advertises, as this worker's metadata does."""
    payload = worker.xfer_handshake_metadata
    metadata = msgspec.msgpack.Decoder(NixlAgentMetadata).decode(
        payload.agent_metadata_bytes
    )
    pairs = worker._pair_regions(metadata)
    return pairs.local, pairs.group


class NativeSelection:
    """A native NIXL worker's selection of a request's blocks: its local
    strided descriptors (`src_blocks_data`) and the descriptor ids
    `_compute_desc_ids` picks for a transfer group's blocks, in its order.
    Read once the worker registered the KV caches. Without a state layout P
    and D have the same geometry (equal TP, block sizes and one physical block
    a logical one); with one (a hybrid) the TP sizes may differ, each READ's
    pieces reconciled with ownership (`state_layout.expected_pieces`). A
    remote outside these is refused."""

    def __init__(
        self,
        worker,
        kv_caches: dict[str, torch.Tensor],
        groups: Sequence[Sequence[str]],
        transfer_group_ids: Sequence[int] | None = None,
        layout: "sl.StateLayout | None" = None,
        *,
        layer_identity: bool = False,
        pairs: tuple[list[int], list[int]] | None = None,
    ) -> None:
        if transfer_group_ids is not None and list(transfer_group_ids) != list(
            range(len(groups))
        ):
            raise ValueError(
                "Pattern checks of several KV cache groups over NIXL need every KV cache "
                f"group transferred, not groups {list(transfer_group_ids)} of "
                f"{len(groups)}."
            )
        self.factor = worker._physical_blocks_per_logical_kv_block
        self.worker = worker
        self.pairs = native_self_pairs(worker) if pairs is None else pairs
        self.groups = [list(names) for names in groups]
        storages = list(
            {
                t.untyped_storage().data_ptr(): t.untyped_storage()
                for t in kv_caches.values()
            }.values()
        )
        bases = list(worker.kv_caches_base_addr[worker.engine_id][worker.tp_rank])
        strides = [stride * self.factor for stride in worker.block_stride_per_layer]
        num_blocks = worker.num_blocks // self.factor

        self.bases, self.strides, self.num_blocks = bases, strides, num_blocks

        def region_of(address: int) -> int:
            candidates = [
                (base, index)
                for index, (base, stride) in enumerate(zip(bases, strides))
                if base <= address < base + stride
            ]
            if candidates:
                return max(candidates)[1]
            raise ValueError(f"No native region holds {address:#x}.")

        data = np.asarray(worker.src_blocks_data, dtype=np.int64)
        self.starts = np.cumsum(data[:, 4]) - data[:, 4]
        # Native order: every region's attention descriptors, then the states'.
        attention_descs = sum(worker.region_num_blocks)
        self.rows = []
        for (address, length, _, stride, count), start in zip(
            data.tolist(), self.starts.tolist()
        ):
            region = region_of(address)
            self.rows.append(
                _Row(
                    _byte_view(storages, address, count, length, stride),
                    region,
                    address - bases[region],
                    start >= attention_descs,
                )
            )
        # A region holds a group's layer when one of its layers' tensors
        # starts within the region's first block.
        self.members = [
            {
                region_of(kv_caches[name].data_ptr())
                for name in names
                if name in kv_caches
            }
            for names in self.groups
        ]
        # A geometry declaration on single-group attention keeps the
        # layer-name seeds used by PatternFiller and PatternChecker.
        self.layer_names = worker.region_names if layer_identity else None
        self.layout = layout
        self.state_layer: dict[tuple[int, int], str] = {}
        if layout is not None:
            self._bind_state(kv_caches, region_of)
        # A state region's page beyond its conv and SSM spans: padding.
        self.padding: dict[int, _Padding] = {}
        for region in sorted(set(worker._ssm_region_indices)):
            end = max(
                row.offset + row.view.shape[1]
                for row in self.rows
                if row.region == region and row.state
            )
            page = worker.block_len_per_layer[region] * self.factor
            if page > end:
                self.padding[region] = _Padding(
                    _byte_view(
                        storages,
                        bases[region] + end,
                        num_blocks,
                        page - end,
                        strides[region],
                    ),
                    region,
                )

    def _bind_state(self, kv_caches, region_of) -> None:
        """Each state row is the layout's span at this rank, by region: the
        native decomposition must be the layout's (offsets and lengths), else
        it is refused, never trusted. Each (group, region) gets the model's
        layer name of the group's layer there, or its own transfer-only
        identity."""
        tp = self.worker.transfer_topo.tp_size
        want = self.layout.spans(self.worker.tp_rank, tp)
        by_region: dict[int, list[int]] = {}
        for index, row in enumerate(self.rows):
            if row.state:
                by_region.setdefault(row.region, []).append(index)
        for region, indices in sorted(by_region.items()):
            indices.sort(key=lambda i: self.rows[i].offset)
            # Absolute offsets within the region's page, against the layout's:
            # a state starts at the page's origin (offset 0, the supported
            # state pages'), never normalized to wherever the descriptors
            # begin, so a common shift of every span fails. Transfer-only
            # regions are included (every region with state rows).
            got = [(self.rows[i].offset, self.rows[i].view.shape[1]) for i in indices]
            exp = [(w.offset + STATE_ORIGIN, w.length) for w in want]
            if got != exp:
                raise ValueError(
                    f"NIXL's state descriptors of region {region} (offset, length) {got} are not the "
                    f"{self.layout.family} layout's spans {exp} at TP {tp} (a state starts at "
                    f"page offset {STATE_ORIGIN})."
                )
            for i, w in zip(indices, want):
                self.rows[i] = _Row(
                    self.rows[i].view, self.rows[i].region, self.rows[i].offset, True, w
                )
        for group, names in enumerate(self.groups):
            for name in names:
                if name not in kv_caches:
                    continue
                region = region_of(kv_caches[name].data_ptr())
                if region in by_region:
                    if (group, region) in self.state_layer:
                        raise ValueError(
                            f"Group {group} holds two state layers in region {region}."
                        )
                    self.state_layer[(group, region)] = name

    def piece(self, address: int, length: int) -> "sl.Piece":
        """Where a local descriptor's bytes land: (region, block, offset in
        the region's page, length)."""
        for region, (base, stride) in enumerate(zip(self.bases, self.strides)):
            if base <= address < base + self.num_blocks * stride:
                block, offset = divmod(address - base, stride)
                return (region, int(block), int(offset), int(length))
        raise ValueError(f"No native region holds {address:#x}.")

    def state_identity(self, group: int, region: int) -> str:
        """A state span's layer: the model's layer name, or the transfer-only
        region's own identity (a region the group holds no layer in)."""
        return self.state_layer.get((group, region), f"xfer.g{group}.r{region}")

    def select(
        self, group: int, block_ids: Sequence[int]
    ) -> list[tuple[int, int, int]]:
        """The native selection of a transfer group's blocks: (descriptor
        row, block id, the block's place among the request's), in the native
        order, duplicates included."""
        if NULL_BLOCK_ID in block_ids:
            raise ValueError("A selection of NIXL blocks holds no null block.")
        lists: list[list[int]] = [[] for _ in self.groups]
        lists[group] = list(block_ids)
        physical = self.physical_ids(lists)
        ids = self.worker._compute_desc_ids(
            physical,
            self.worker.num_blocks,
            None,
            self.factor,
            pairs=self.pairs,
        )
        rows = np.searchsorted(self.starts, ids, side="right") - 1
        selected = []
        for index, (desc, row) in enumerate(zip(ids.tolist(), rows.tolist())):
            block = desc - int(self.starts[row])
            place = (
                (index % len(physical[group])) * len(block_ids) // len(physical[group])
            )
            if block != physical[group][index % len(physical[group])]:
                raise ValueError(
                    f"The native selection of group {group} put block {block} "
                    f"where block {block_ids[place]} was expected."
                )
            selected.append((row, block, place))
        # Apart from the selection itself: each region that holds one of the
        # group's layers moves every one of the blocks. A selection that
        # leaves one out would be neither filled nor compared.
        moved: dict[int, set[int]] = {}
        for row, block, _ in selected:
            moved.setdefault(self.rows[row].region, set()).add(block)
        wanted = set(physical[group])
        missing = {
            region: sorted(wanted - moved.get(region, set()))
            for region in sorted(self.members[group])
            if not wanted <= moved.get(region, set())
        }
        if missing:
            raise ValueError(
                f"The native selection of group {group} leaves out blocks of "
                f"regions that hold its layers (region: blocks): {missing}."
            )
        return selected

    def physical_ids(self, groups):
        if self.factor == 1:
            return groups
        return self.worker._logical_to_kernel_block_ids(groups, self.factor)

    def order(self, block_ids: Mapping[int, Sequence[int]]) -> list[int]:
        """The native descriptor ids of several groups' blocks moved
        together, in the native order."""
        lists = [list(block_ids.get(group, ())) for group in range(len(self.groups))]
        if not any(lists):
            return []
        return [
            int(d)
            for d in self.worker._compute_desc_ids(
                self.physical_ids(lists),
                self.worker.num_blocks,
                None,
                self.factor,
                pairs=self.pairs,
            )
        ]

    def name(self, group: int, row: int) -> str:
        """The layer or native span that seeds this span's pattern."""
        r = self.rows[row]
        if self.layer_names is not None:
            return self.layer_names[r.region]
        return f"g{group}.r{r.region}.o{r.offset}"

    def state_regions(self, selected) -> set[int]:
        """The regions whose state a selection moves: their padding is not
        moved."""
        rows = self.rows
        return {rows[row].region for row, _, _ in selected if rows[row].state}

    def regions(self, selected) -> set[int]:
        return {self.rows[row].region for row, _, _ in selected}

    def describe(self) -> list[dict]:
        """Each transfer group's selected spans a block, for the layout
        record: logical (a region holding one of its layers) or transfer-only."""
        groups = []
        for group in range(len(self.groups)):
            spans = []
            for row, block, _ in self.select(group, [NULL_BLOCK_ID + 1]):
                r = self.rows[row]
                spans.append(
                    {
                        "row": row,
                        "region": r.region,
                        "offset": (
                            r.offset
                            if r.state
                            else r.offset + block % self.factor * r.view.stride(0)
                        ),
                        "bytes": r.view.shape[1],
                        "logical": r.region in self.members[group],
                    }
                )
            padded = sorted(
                {s["region"] for s in spans if self.rows[s["row"]].state}
                & set(self.padding)
            )
            groups.append(
                {
                    "regions": len({s["region"] for s in spans}),
                    "transfer_only_regions": len(
                        {s["region"] for s in spans if not s["logical"]}
                    ),
                    "descriptors_per_block": len(spans),
                    "bytes_per_block": sum(s["bytes"] for s in spans),
                    "transfer_only_bytes_per_block": sum(
                        s["bytes"] for s in spans if not s["logical"]
                    ),
                    "padding_bytes_per_block": sum(
                        self.padding[r].view.shape[1] for r in padded
                    ),
                    "spans": spans,
                }
            )
        return groups


def _expected_bytes(
    s,
    group: int,
    row: int,
    request_id: str,
    logical: int,
    tp_rank: int,
    identity: str | None,
    heads,
    sub_blocks: tuple[int, range] = (1, range(1)),
    block: int | None = None,
) -> torch.Tensor:
    """The expected bytes of a request's logical block in one selected span:
    a state span's from the layout's global coordinates (state-v1) when the
    selection has a layout, else `row_pattern` (head patterns for attention,
    the rank's for any other)."""
    r = s.rows[row]
    # A state keyed by its endpoint takes no block index (either instance's
    # would differ).
    endpoint = r.state and isinstance(identity, str) and identity.startswith(
        STATE_IDENTITY
    )
    if r.state and getattr(s, "layout", None) is not None:
        base = identity if identity is not None else get_base_request_id(request_id)
        place = 0 if endpoint else logical
        return sl.state_span_pattern(
            base, s.state_identity(group, r.region), place, s.layout, r.span
        )
    if not r.state and getattr(s, "factor", 1) > 1:
        return _attention_slice(
            request_id,
            s.name(group, row),
            logical,
            r.view.shape[1] * s.factor,
            tp_rank,
            identity,
            _group_heads(heads, group),
            block % s.factor,
            r.view.shape[1],
            s.factor,
        )
    return row_pattern(
        request_id, s.name(group, row), 0 if endpoint else logical,
        r.view.shape[1], tp_rank, identity,
        None if r.state else _group_heads(heads, group),
        (1, range(1)) if r.state else sub_blocks,
    )


def pull_covered_tokens(
    start: int,
    tokens: int,
    handoff: int,
    remote_sub: int,
    remote_page: int,
    remote_blocks: int,
) -> range:
    """The tokens of a local block of `tokens` tokens from token `start` that
    a pull of unequal block sizes writes, relative to its start. The
    producer's `remote_blocks` retained blocks of `remote_page` tokens end at
    the last block holding the `handoff`'s tokens; its sub-blocks of
    `remote_sub` tokens end with the one holding the last token. NIXL pairs
    the two sides' sub-blocks from that last token backwards, so it writes
    where they overlap; the rest of the block is zeroed."""
    retained_start = (-(-handoff // remote_page) - remote_blocks) * remote_page
    handoff_end = -(-handoff // remote_sub) * remote_sub
    first = max(start, retained_start)
    last = min(start + tokens, handoff_end)
    return range(first - start, last - start) if first < last else range(0)


def attention_zeros(
    size: int, ratio: int, covered: range, identity=None
) -> tuple[int, int]:
    """A block's attention span of `size` bytes read as `ratio` producer
    sub-blocks: (the bytes NIXL zeroes, outside the `covered` sub-blocks its
    pairing wrote; the bytes its content expects zero, the pieces of a
    `kv_pattern_grain` identity past the handoff, else the same)."""
    native = size * (ratio - len(covered)) // ratio
    if isinstance(identity, tuple):
        return native, size * identity.count(None) // len(identity)
    return native, native


def _attention_slice(
    request, name, page, page_bytes, rank, identity, heads, first, size, pieces
):
    """Read head/token intervals of a logical head-major pattern."""
    full = row_pattern(request, name, page, page_bytes, rank, identity, heads)
    slabs = full.reshape(len(heads) if heads else 1, pieces, -1)
    return slabs[:, first:].reshape(len(slabs), -1)[:, : size // len(slabs)].flatten()


def _write_selected(
    selection, req_id, group, logical, block, tp_rank, identity, heads=None
):
    s = selection
    for row, b, _ in s.select(group, [block]):
        r = s.rows[row]
        view = r.view
        view[b].copy_(
            _expected_bytes(
                s, group, row, req_id, logical, tp_rank, identity, heads, block=b
            )
        )


def _compare_selected(selection, req_id, group, logical, block, tp_rank, identity, heads=None):
    s = selection
    compared = wrong = 0
    entries = []
    for row, b, _ in s.select(group, [block]):
        r = s.rows[row]
        view = r.view
        want = _expected_bytes(
            s, group, row, req_id, logical, tp_rank, identity, heads, block=b
        )
        bad = int((view[b] != want).sum())
        compared += view.shape[1]
        if bad:
            wrong += bad
            entries.append([s.name(group, row), logical, b, bad])
    return compared, wrong, entries


@dataclass
class NativeFiller(_ContentPages):
    """Prefill side over NIXL: fills each selected span of a request's new
    blocks with its pattern and its state pages' padding with POISON."""

    selection: NativeSelection
    tp_rank: int = 0
    chains: TokenChains | None = None
    """With prefix caching: blocks seeded by their content."""
    blocks: dict[str, list[list[int]]] = field(default_factory=dict)
    tables: dict[str, list[list[int]]] = field(default_factory=dict)
    results: list[dict] = field(default_factory=list)
    step_writes: dict[int, str] = field(default_factory=dict)
    hits_due: list[tuple[str, list[int]]] = field(default_factory=list)
    heads: tuple | None = None
    """Global KV heads: a tuple of them (every group's) or one tuple a
    transfer group (`native_group_heads`); its spans are head patterns."""

    def after_update(self, scheduler_output: "SchedulerOutput") -> None:
        _after_update(self, scheduler_output)

    def _write_block(self, req_id, group, logical, block, identity) -> None:
        _write_selected(
            self.selection, req_id, group, logical, block, self.tp_rank, identity, self.heads
        )

    def _compare_block(self, req_id, group, logical, block, identity):
        return _compare_selected(
            self.selection, req_id, group, logical, block, self.tp_rank, identity, self.heads
        )

    def _extend(self, req_id, block_ids, replace: bool, hits=None) -> None:
        s = self.selection
        known = None if replace else self.blocks.get(req_id)
        if known is None:
            known = [[] for _ in s.groups]
        for group, (held, new_ids) in enumerate(zip(known, block_ids)):
            start = len(held)
            held.extend(new_ids)
            # Each block's place among the request's, null blocks (a window's
            # head) and prefix hits holding theirs.
            places = [
                i
                for i, b in enumerate(new_ids)
                if b != NULL_BLOCK_ID and not (hits and start + i < hits[group])
            ]
            new_ids = [new_ids[i] for i in places]
            if not new_ids:
                continue
            selected = s.select(group, new_ids)
            try:
                identities = [
                    _fill_identity(self, req_id, group, start + i) for i in places
                ]
            except OutsideLifecycle as e:
                self.results.append(_lifecycle_failure(req_id, "fill", e))
                continue
            for row, block, place in selected:
                r = s.rows[row]
                view = r.view
                view[block].copy_(
                    _expected_bytes(
                        s,
                        group,
                        row,
                        req_id,
                        start + places[place],
                        self.tp_rank,
                        identities[place],
                        self.heads,
                        block=block,
                    )
                )
            for region in s.state_regions(selected) & set(s.padding):
                s.padding[region].view[new_ids] = POISON
            self._record_writes(req_id, new_ids)
        self.blocks[req_id] = known


@dataclass
class NativeChecker(_ConsumerPages):
    """Decode side over NIXL: sentinel over each selected span and padding
    of a read's blocks before it is posted; after it, the spans must hold
    the pattern and the padding its sentinel."""

    selection: NativeSelection
    tp_rank: int = 0
    transfer_group_ids: Sequence[int] | None = None
    chains: TokenChains | None = None
    """With prefix caching: blocks seeded by their content."""
    pending: dict[str, _Expected] = field(default_factory=dict)
    lost: set[str] = field(default_factory=set)
    # The local descriptors of the READs NIXL posted, by producer request.
    posted: dict[str, list[int]] = field(default_factory=dict)
    # The same, one list a READ (a page gathered from several producers is
    # several READs of the same local blocks).
    reads: dict[str, list[list[int]]] = field(default_factory=dict)
    awaiting: dict[str, _Expected] = field(default_factory=dict)
    abandoned: set[str] = field(default_factory=set)
    pull_starts: dict[str, dict[int, int]] = field(default_factory=dict)
    tables: dict[str, list[list[int]]] = field(default_factory=dict)
    results: list[dict] = field(default_factory=list)
    step_writes: dict[int, str] = field(default_factory=dict)
    hits_due: list[tuple[str, list[int]]] = field(default_factory=list)
    written: dict[str, list[int]] = field(default_factory=dict)
    write_events: list[dict] = field(default_factory=list)
    heads: tuple | None = None
    """Global KV heads, as the filler's: its spans are head patterns,
    whichever ranks NIXL reads them from."""
    # With a state layout: each READ normalized (producer, destination pieces
    # through its own prepared list, completion), by producer request.
    records: dict[str, list] = field(default_factory=dict)
    prepared: NixlPreparedReads | None = None
    v4: "Sequence[Sequence[Member]] | None" = None
    """DeepSeek-V4's packed rows: each group's layers' registered slices. Its
    READ is then checked by `v4_reads.read_problems` and a row's bad bytes
    are classified (`RowAccount`)."""

    def _write_block(self, req_id, group, logical, block, identity) -> None:
        _write_selected(
            self.selection, req_id, group, logical, block, self.tp_rank, identity, self.heads
        )

    def _compare_block(self, req_id, group, logical, block, identity):
        return _compare_selected(
            self.selection, req_id, group, logical, block, self.tp_rank, identity, self.heads
        )

    def watch_reads(self) -> None:
        """Record each READ's local descriptors as NIXL posts it (its
        notification names the producer's request): the blocks it writes,
        which must be the checked ones, never a state's scratch slot. With a
        state layout also each READ's producer, destination pieces (resolved
        through the prepared list of the handle it names, not by raw ids) and
        completion (`check_xfer_state` DONE). A split producer can need this
        observation even when the consumer keeps its logical blocks whole."""
        worker = self.selection.worker
        wrapper = worker.nixl_wrapper
        make = wrapper.make_prepped_xfer

        def producer_request(notif):
            if isinstance(notif, bytes):
                notif = notif.decode()
            return notif.rsplit(":", 1)[0]

        if (
            getattr(self.selection, "layout", None) is not None
            or getattr(self.selection, "factor", 1) > 1
            or getattr(self.selection, "layer_names", None) is not None
            or self.v4 is not None
        ):
            self.prepared = NixlPreparedReads(
                worker, producer_request, self.selection.piece
            )
            make = wrapper.make_prepped_xfer
            self.records = self.prepared.records

        def make_prepped_xfer(op, local, local_ids, remote, remote_ids, *args, **kw):
            request = producer_request(kw.get("notif_msg", args[0] if args else b""))
            self.posted.setdefault(request, []).extend(int(i) for i in local_ids)
            self.reads.setdefault(request, []).append([int(i) for i in local_ids])
            return make(op, local, local_ids, remote, remote_ids, *args, **kw)

        wrapper.make_prepped_xfer = make_prepped_xfer

    def before_step(self, scheduler_output: "SchedulerOutput") -> None:
        self._admit_scheduled(scheduler_output)
        for read in requested_reads(scheduler_output.kv_connector_metadata):
            if read.blocks:
                self.expect(
                    read.req_id,
                    read.remote_request_id,
                    read.first_logical_blocks,
                    read.block_ids,
                    read.remote_engine_id,
                    read.remote_block_counts,
                    read.remote_num_tokens,
                    read.remote_block_ids,
                )

    def expect(
        self,
        req_id: str,
        remote_request_id: str,
        first_logical_blocks: Sequence[int],
        block_ids: Sequence[Sequence[int]],
        remote_engine_id: str | None = None,
        remote_block_counts: Sequence[int] | None = None,
        remote_num_tokens: int | None = None,
        remote_block_ids: tuple[tuple[int, ...], ...] | None = None,
    ) -> None:
        """A read about to be posted into a request's own new blocks: their
        selected spans and padding take the sentinel."""
        s = self.selection
        groups = []
        for index, (first, ids) in enumerate(zip(first_logical_blocks, block_ids)):
            group = (
                self.transfer_group_ids[index]
                if self.transfer_group_ids is not None
                else index
            )
            held = [b for b in ids if b != NULL_BLOCK_ID]
            if held:
                selected = s.select(group, held)
                for row, block, _ in selected:
                    r = s.rows[row]
                    r.view[block] = POISON if not r.state and s.factor > 1 else SENTINEL
                for region in s.state_regions(selected) & set(s.padding):
                    s.padding[region].view[held] = SENTINEL
            remote = None if remote_block_counts is None else remote_block_counts[index]
            groups.append(_ExpectedGroup(group, first, list(ids), remote))
        self.pending[req_id] = _Expected(
            remote_request_id,
            groups,
            remote_engine_id,
            remote_num_tokens=remote_num_tokens,
            remote_block_ids=remote_block_ids,
        )
        self._record_pull_start(req_id, groups)

    def after_step(self, kv_output: "KVConnectorOutput | None") -> list[dict]:
        """PatternChecker's, then each ended receive's posted descriptors
        released (a failed or lost read's too, never compared), another
        pending read's kept, and a read awaiting its comparison's
        (prefix caching) kept until it is compared."""
        ended = {}
        if kv_output is not None:
            for req_id in (kv_output.failed_recving or set()) | (
                kv_output.finished_recving or set()
            ):
                if (expected := self.pending.get(req_id)) is not None:
                    ended[req_id] = expected.remote_request_id
        results = PatternChecker.after_step(self, kv_output)
        for req_id, remote_request_id in ended.items():
            if req_id not in self.awaiting:
                self._release(remote_request_id)
        return results

    def _release(self, remote_request_id: str) -> None:
        self.posted.pop(remote_request_id, None)
        self.reads.pop(remote_request_id, None)
        self.records.pop(remote_request_id, None)
        if self.prepared is not None:
            self.prepared.take(remote_request_id)

    def _drop(self, req_id: str, expected: _Expected) -> None:
        super()._drop(req_id, expected)
        self._release(expected.remote_request_id)

    def _check_geometry(self) -> None:
        """The selection is the local one: a remote read whole by the same
        rank, at the same block size. NIXL's other geometries (split reads,
        another block size) are refused, not assumed; with head patterns
        (`heads`) any TP size's reads are checked, and a remote block size
        dividing this instance's (NIXL's block-size ratio: each block
        gathered from several remote ones, `_covered_sub_blocks`) too, without
        prefix caching."""
        w = self.selection.worker
        if self.heads is not None:
            sizes = set(w.src_xfer_handles_by_block_size) - {w.block_size}
            grain = self.chains.grain if self.chains else None
            if grain is not None:
                remote = sizes or {w.block_size}
                if remote != {grain} or w.block_size % grain:
                    raise ValueError(
                        f"kv_pattern_grain {grain} must be the producer's attention "
                        f"block size, dividing this instance's {w.block_size}, "
                        f"not a producer of {sorted(remote)}."
                    )
                return
            if any(w.block_size % size for size in sizes) or (sizes and self.chains):
                raise ValueError(
                    "Pattern checks of several KV cache groups over NIXL need a "
                    "remote of equal block size, or one dividing this instance's "
                    f"{w.block_size} without prefix caching (or with "
                    f"kv_pattern_grain), not {sorted(sizes)}."
                )
            return
        other = {
            engine: plan
            for engine, plan in w.tp_mappings.items()
            if engine != w.engine_id
            and (plan.all_source_ranks != (w.tp_rank,) or plan.local_consumers != 1)
        }
        sizes = set(w.src_xfer_handles_by_block_size) - {w.block_size}
        if other or sizes or w.src_xfer_handles_by_tp_ratio:
            raise ValueError(
                "Pattern checks of several KV cache groups over NIXL need a remote of "
                "equal TP and block size, not "
                f"source ranks {[p.all_source_ranks for p in other.values()]}, "
                f"block sizes {sorted(sizes)}, "
                f"split reads {sorted(w.src_xfer_handles_by_tp_ratio)}."
            )

    def _sub_block_pieces(
        self, by_producer, expected, group, ratio, row_of
    ) -> dict:
        """Ownership's pieces of a group's attention blocks read at a
        producer's smaller block size: NIXL writes block b's `covered`
        sub-blocks (`_covered_sub_blocks`) as that span of its page, nothing
        to a block none covers; its states 1:1, as ownership says.
        Adjacent head pieces from one producer must first own the whole row
        exactly once; wire chunks precede the native head-major conversion."""
        index = {b: i for i, b in enumerate(group.block_ids) if b != NULL_BLOCK_ID}
        result = {}
        for p, pieces in by_producer.items():
            kept = []
            rows = {}
            for region, block, offset, length in pieces:
                entry = next(
                    (
                        entry
                        for (g, _), entry in row_of.get(region, {}).items()
                        if g == group.group
                        and entry["offset"] <= offset < entry["offset"] + entry["length"]
                    ),
                    None,
                )
                if entry is None or entry["state"]:
                    kept.append((region, block, offset, length))
                    continue
                key = (region, block, entry["offset"])
                _, ranges = rows.setdefault(key, (entry, []))
                ranges.append((offset, length))
            for (region, block, offset), (entry, ranges) in rows.items():
                covered = self._covered_sub_blocks(expected, group, index[block])[1]
                offset, length = sl.attention_wire_prefix(
                    region, ranges, offset, entry["length"], ratio, covered
                )
                if length:
                    kept.append((region, block, offset, length))
            result[p] = kept
        return result

    def _split_attention_rows(self, expected):
        s = self.selection
        info = s.worker.transfer_topo.get_engine_info(expected.remote_engine_id)
        remote_kernel = info.remote_block_size
        remote_factor = info.remote_physical_blocks_per_logical
        local_kernel = s.worker.block_size
        local_page = local_kernel * s.factor
        remote_page = remote_kernel * remote_factor
        # With prefix caching, the native handshake must first admit the
        # geometry. Unequal logical content identities are still issue 24.
        if remote_kernel > local_kernel or local_kernel % remote_kernel:
            raise ValueError("the native READ requires an integral kernel size ratio")
        if self.chains and local_page != remote_page:
            raise ValueError(
                "Pattern checks of several KV cache groups over NIXL need "
                "equal logical pages with prefix caching."
            )
        return local_page, remote_page, local_kernel, remote_kernel

    def _covered_tokens(self, expected, group, start: int, tokens: int) -> range:
        """The tokens of a local block (or kernel row) of `tokens` tokens from
        token `start` that a pull of unequal block sizes writes, relative to
        its start. NIXL pairs the producer's retained sub-blocks and the
        consumer's from the handoff's last token backwards, so it writes
        where they overlap, up to the end of the last producer sub-block
        holding a handoff token; the rest of the block is zeroed. A pull of equal
        geometry pairs nothing: every kernel block of the producer's blocks moves."""
        worker = self.selection.worker
        engine = expected.remote_engine_id
        info = None if engine is None else worker.transfer_topo.get_engine_info(engine)
        if (
            info is not None
            and info.remote_block_size == worker.block_size
            and info.remote_physical_blocks_per_logical == self.selection.factor
        ):
            return range(tokens)
        if (
            info is None
            or group.remote_blocks is None
            or expected.remote_num_tokens is None
        ):
            raise ValueError(
                "a pull of unequal block sizes is missing its handoff geometry"
            )
        return pull_covered_tokens(
            start,
            tokens,
            expected.remote_num_tokens,
            info.remote_block_size,
            info.remote_block_size * info.remote_physical_blocks_per_logical,
            group.remote_blocks,
        )

    @staticmethod
    def _cold_k3_aperture(expected, peers, pages, unit, heads, num_blocks):
        """Check the original apertures, independent of native descriptor IDs."""
        handoff = expected.remote_num_tokens
        exported = expected.remote_block_ids
        if (
            handoff is None
            or handoff <= 0
            or exported is None
            or len(exported) != len(expected.groups)
            or len(exported) != 4
        ):
            raise ValueError("missing or incompatible cold Kimi-K3 handoff")
        p_page, d_page = pages
        p_blocks = -(-handoff // p_page)
        d_blocks = -(-handoff // d_page)
        for group, remote in zip(expected.groups, exported, strict=True):
            local = group.block_ids
            state = not _group_heads(heads, group.group)
            if not (
                len(remote) == len(set(remote)) == (1 if state else p_blocks)
                and all(0 < b < peer.num_blocks for peer in peers.values()
                        for b in remote)
                and len(local) == len(set(local)) == (1 if state else d_blocks)
                and all(0 < b < num_blocks for b in local)
                and (state or group.first_logical_block == 0)
            ):
                raise ValueError(f"invalid cold Kimi-K3 page lists: {group.group}")
        # Both lists start at token 0: NIXL pairs the sub-blocks up to the one
        # holding the handoff's last token.
        return -(-handoff // unit)

    @staticmethod
    def _cold_k3_pairs(
        expected, peers, remote_tp, pages, unit, copied,
        *, local_tp, local_rank, layout, heads, members,
    ):
        """Expected paired spans from registration and request positions."""
        p_page, d_page = pages
        p_factor, d_factor = p_page // unit, d_page // unit
        width = unit * 1152
        want = {}
        for rank, peer in sorted(peers.items()):
            pairs = want.setdefault(rank, {})
            parent_spans = {
                span.component: span for span in layout.spans(rank, remote_tp)
            }
            for group, remote in zip(
                expected.groups, expected.remote_block_ids, strict=True
            ):
                state = not _group_heads(heads, group.group)
                for region in sorted(members[group.group]):
                    if state:
                        for child in layout.spans(local_rank, local_tp):
                            parent = parent_spans[child.component]
                            first = max(parent.first, child.first)
                            end = min(parent.first + parent.count,
                                      child.first + child.count)
                            if first >= end:
                                continue
                            size = (end - first) * child.unit_bytes
                            p_offset = parent.offset + (
                                first - parent.first
                            ) * parent.unit_bytes
                            d_offset = child.offset + (
                                first - child.first
                            ) * child.unit_bytes
                            dest = (region, group.block_ids[0], d_offset, size)
                            addr = peer.bases[region] + remote[0] * peer.stride
                            pairs[dest] = (addr + p_offset, size)
                    elif rank == min(peers):
                        for j in range(copied):
                            pblock = remote[j // p_factor]
                            dest = (
                                region, group.block_ids[j // d_factor],
                                (j % d_factor) * width, width,
                            )
                            addr = peer.bases[region] + pblock * peer.stride
                            pairs[dest] = (addr + (j % p_factor) * width, width)
        return want

    def _cold_k3_source_audit(self, expected, records, engine_id, remote_tp):
        """Reconcile actual READ pairs against original physical block IDs."""
        from math import gcd

        from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import (
            kimi_k3_cold_pair,
        )

        w = self.selection.worker
        config = getattr(w, "vllm_config", None)
        pages = config and kimi_k3_cold_pair(config, remote_tp)
        if pages is None:
            return None
        peers = getattr(w, "kimi_k3_cold_peers", {}).get(engine_id, {})
        local_tp = w.world_size
        first = self.tp_rank * remote_tp // local_tp
        ranks = set(range(first, first + max(1, remote_tp // local_tp)))
        p_page, d_page = pages
        unit = gcd(p_page, d_page)
        try:
            if peers.keys() != ranks or self._split_attention_rows(expected) != (
                d_page, p_page, d_page, unit
            ):
                raise ValueError("missing cold Kimi-K3 producer or normalized geometry")
            s = self.selection
            copied = self._cold_k3_aperture(
                expected, peers, pages, unit, self.heads, s.num_blocks
            )
            want = self._cold_k3_pairs(
                expected, peers, remote_tp, pages, unit, copied,
                local_tp=local_tp, local_rank=self.tp_rank, layout=s.layout,
                heads=self.heads, members=s.members,
            )
        except ValueError as error:
            return {"problems": [str(error)]}

        def observed(read):
            peer = peers[read.rank]
            return [
                (*dest, *divmod(source - peer.bases[dest[0]], peer.stride))
                for dest, (source, _) in zip(
                    read.pieces, read.source_ranges, strict=True
                )
            ]

        problems = sl.paired_k3_read_problems(want, records, engine_id)
        report = {
            "problems": problems,
            "handoff_tokens": expected.remote_num_tokens,
            "raw_producer_page": p_page,
            "read_unit": unit,
            "producer_factor": p_page // unit,
            "producer_blocks": expected.remote_block_ids,
            "consumer_blocks": [group.block_ids for group in expected.groups],
        }
        if (remote_tp, local_tp) == (4, 8):
            # Preserve the reviewed single-source evidence for this pair.
            report["rank"] = first
            if not problems:
                report["pairs"] = observed(records[0])
        elif not problems:
            report["consumer_factor"] = d_page // unit
            report["pairs_by_rank"] = {r.rank: observed(r) for r in records}
        return report

    def _coverage(self, expected: "_Expected", records: list) -> dict:
        """Ownership against the request's READs (`sl.coverage_problems`),
        with each READ's bytes by group, component and class."""
        s = self.selection
        w = s.worker
        # A request reads from one producer engine; the consumer may have met
        # several (each DP rank of a producer is an engine of its own). READs
        # whose engine is unknown fall back to the consumer's only remote.
        engines = sorted({r.engine for r in records if r.engine is not None})
        if not engines:
            others = [e for e in w.tp_mappings if e != w.engine_id]
            engines = others if len(others) == 1 else []
        engine_id = getattr(expected, "remote_engine_id", None)
        if len(engines) != 1:
            return {
                "problems": [
                    f"the request's READs name {len(engines)} producer engines, "
                    "one expected"
                ],
                "reads": [],
            }
        if engine_id is not None and engines[0] != engine_id:
            return {
                "problems": [
                    f"the request's READs name producer engines {engines}, "
                    f"expected {engine_id}"
                ],
                "reads": [],
            }
        remote_tp = w.transfer_topo.get_engine_info(engines[0]).remote_tp_size
        local_tp = w.transfer_topo.tp_size
        kv_heads = w.transfer_topo.total_num_kv_heads
        ratio = self._ratio(expected)
        split = self._uses_kernel_rows(expected)
        want: dict[int, list] = {}
        owner: dict[tuple[int, int], int] = {}
        row_of: dict[int, dict] = {}
        for group in expected.groups:
            held = [b for b in group.block_ids if b != NULL_BLOCK_ID]
            if not held:
                continue
            rows = {}
            selected = s.select(group.group, held)
            mine = _group_heads(self.heads, group.group)
            if split and selected and not s.rows[selected[0][0]].state:
                lp, _, lk, rk = self._split_attention_rows(expected)
                places = [
                    i for i, b in enumerate(group.block_ids) if b != NULL_BLOCK_ID
                ]
                for row, block, place in selected:
                    r = s.rows[row]
                    logical_id, sub = divmod(block, s.factor)
                    page = (group.first_logical_block + places[place]) * lp
                    covered = self._covered_tokens(
                        expected, group, page + sub * lk, lk
                    )
                    off = r.offset + sub * r.view.stride(0)
                    size = r.view.shape[1]
                    for k in range(covered.start, covered.stop, rk):
                        # The prepared smaller-K handle is laid out in wire
                        # order before native receive conversion.
                        entry = {
                            "region": r.region,
                            "offset": off + k * size // lk,
                            "length": size * rk // lk,
                            "state": False,
                            "heads": tuple(mine),
                            "span": None,
                            "logical": r.region in s.members[group.group],
                        }
                        pieces = sl.expected_pieces(
                            [entry],
                            [logical_id],
                            self.tp_rank,
                            local_tp,
                            remote_tp,
                            s.layout,
                            kv_heads,
                        )
                        key = (group.group, entry["offset"])
                        row_of.setdefault(r.region, {})[key] = entry
                        for p, spans in pieces.items():
                            want.setdefault(p, []).extend(spans)
                    owner[(r.region, logical_id)] = group.group
                continue
            for row, block, _ in selected:
                rows[row] = block
                owner.update({(s.rows[row].region, b): group.group for b in held})
            mine = _group_heads(self.heads, group.group)
            described = []
            for row in rows:
                r = s.rows[row]
                entry = {
                    "region": r.region, "offset": r.offset, "length": r.view.shape[1],
                    "state": r.state, "heads": tuple(mine) if not r.state else None,
                    "span": r.span, "group": group.group,
                    "logical": r.region in s.members[group.group],
                }
                described.append(entry)
                row_of.setdefault(r.region, {})[(group.group, r.offset)] = entry
            try:
                expected_by_producer = sl.expected_pieces(
                    described, held, self.tp_rank, local_tp, remote_tp, s.layout, kv_heads
                )
            except ValueError as error:
                # Ownership the rows cannot express (heads a producer supplies
                # that the page does not hold): a coverage problem, not a crash.
                return {"problems": [f"group {group.group}: {error}"], "reads": []}
            if ratio > 1 and not split:
                try:
                    expected_by_producer = self._sub_block_pieces(
                        expected_by_producer, expected, group, ratio, row_of
                    )
                except ValueError as error:
                    return {"problems": [f"group {group.group}: {error}"], "reads": []}
            for p, pieces in expected_by_producer.items():
                want.setdefault(p, []).extend(pieces)
        problems = []
        unresolved = [r for r in records if r.pieces is None]
        if unresolved:
            problems.append(
                f"{len(unresolved)} READs' descriptors could not be resolved through their prepared lists"
            )
        records = [r for r in records if r.pieces is not None]
        problems += sl.coverage_problems(want, records)
        source = self._cold_k3_source_audit(expected, records, engines[0], remote_tp)
        if source is not None:
            problems.extend(source["problems"])
        reads = []
        for record in records:
            classes: dict[str, list[int]] = {}
            for region, block, offset, length in record.pieces:
                group = owner.get((region, block))
                entry = next(
                    (
                        e for (g, o), e in row_of.get(region, {}).items()
                        if g == group and o <= offset < o + e["length"]
                    ),
                    None,
                )
                if entry is None:
                    key = f"unattributed.r{region}"
                else:
                    span = entry["span"]
                    kind = "attention" if span is None else f"{span.kind}.{span.component}"
                    key = f"g{group}.{kind}.{'logical' if entry['logical'] else 'transfer-only'}"
                slot = classes.setdefault(key, [0, 0])
                slot[0] += 1
                slot[1] += length
            reads.append(
                {
                    "rank": record.rank,
                    "completed": record.done,
                    "descriptors": len(record.pieces),
                    "bytes": sum(p[3] for p in record.pieces),
                    "classes": classes,
                }
            )
        return {
            "problems": problems[:8],
            "problem_count": len(problems),
            "reads": reads,
            **({"cold_k3_sources": source} if source is not None else {}),
        }

    def _v4_coverage(self, expected: "_Expected", records: list) -> dict:
        """The one READ a DeepSeek-V4 request pulls, against what the request
        allocated and the registered rows (`v4_reads.read_problems`): the
        owner is the native rule of the two TP sizes, the engine the
        handoff's, neither read from the connector's plan."""
        s = self.selection
        w = s.worker
        topo = w.transfer_topo
        engine = getattr(expected, "remote_engine_id", None)
        rank = -1
        if engine is not None:
            info = topo.get_engine_info(engine)
            rank = owner_rank(self.tp_rank, topo.tp_size, info.remote_tp_size)
        held = {
            g.group: [b for b in g.block_ids if b != NULL_BLOCK_ID]
            for g in expected.groups
        }
        regions = {g: sorted(s.members[g]) for g in held}
        region_bytes = {
            r: w.block_len_per_layer[r] * s.factor
            for rs in regions.values()
            for r in rs
        }
        pieces = expected_rows(held, regions, region_bytes)
        problems = read_problems(engine, rank, pieces, records)
        return {
            "problems": problems[:8],
            "problem_count": len(problems),
            "owner_rank": rank,
            "expected_rows": len(pieces),
            "reads": [
                {
                    "rank": r.rank,
                    "engine": r.engine,
                    "completed": r.done,
                    "descriptors": len(r.pieces or ()),
                    "bytes": sum(p[3] for p in r.pieces or ()),
                }
                for r in records
            ],
        }

    def _uses_kernel_rows(self, expected: _Expected) -> bool:
        s = self.selection
        if getattr(s, "factor", 1) > 1:
            return True
        if (engine_id := getattr(expected, "remote_engine_id", None)) is None:
            return False
        topo = getattr(s.worker, "transfer_topo", None)
        if topo is None:
            return False
        return (
            getattr(
                topo.get_engine_info(engine_id),
                "remote_physical_blocks_per_logical",
                1,
            )
            > 1
        )

    def _ratio(self, expected: _Expected) -> int:
        """This instance's blocks per its producer's (NIXL's block-size
        ratio), 1 when the producer is not known."""
        w = self.selection.worker
        topo = getattr(w, "transfer_topo", None)
        engine = getattr(expected, "remote_engine_id", None)
        if engine is None or topo is None:
            return 1
        info = topo.get_engine_info(engine)
        return topo.block_size_ratio(info.remote_block_size)

    def _covered_sub_blocks(
        self, expected: _Expected, group: _ExpectedGroup, index: int
    ) -> tuple[int, range]:
        """The producer sub-blocks the read put in the group's `index`-th
        block (counting a window's null places): (ratio, the range of its
        ratio sub-blocks NIXL wrote), by tokens (`_covered_tokens`)."""
        ratio = self._ratio(expected)
        if ratio == 1 or group.remote_blocks is None:
            return ratio, range(ratio)
        page = self.selection.worker.block_size
        tokens = self._covered_tokens(
            expected, group, (group.first_logical_block + index) * page, page
        )
        sub = page // ratio
        return ratio, range(tokens.start // sub, tokens.stop // sub)

    def _compare(self, req_id: str, expected: _Expected, identity_of=None) -> dict:
        s = self.selection
        self._check_geometry()
        ratio = self._ratio(expected)
        split = self._uses_kernel_rows(expected)
        account = RowAccount(self.v4) if self.v4 is not None else None
        groups = []
        mismatched_blocks = []
        for group in expected.groups:
            places = [i for i, b in enumerate(group.block_ids) if b != NULL_BLOCK_ID]
            held = [group.block_ids[i] for i in places]
            selected = s.select(group.group, held) if held else []
            # A state group moves its running slot only: NIXL drops a native
            # MTP's trailing scratch slots and keeps the one before them
            # (`blocks[:-k][-1:]`, the first). Its place is that slot's, not
            # the index the consumer's clipped-read metadata gives (k). With
            # prefix caching a state is its block's (align mode): the place
            # the metadata gives, the producer's too.
            first = (
                0
                if identity_of is None
                and selected
                and all(s.rows[row].state for row, _, _ in selected)
                else group.first_logical_block
            )
            payload = transfer_only = wrong_total = zeroed = 0
            expected_zero = 0
            # `kv_pattern_grain`: wrong bytes by logical block and piece.
            piece_wrong: dict[int, list[int]] = {}
            for row, block, place in selected:
                r = s.rows[row]
                view = r.view
                logical = first + places[place]
                sub_blocks = self._covered_sub_blocks(expected, group, places[place])
                identity = identity_of(group.group, logical) if identity_of else None
                if split and not r.state:
                    lp, rp, lk, rk = self._split_attention_rows(expected)
                    token = logical * lp + block % s.factor * lk
                    covered = self._covered_tokens(expected, group, token, lk)
                    mine = _group_heads(self.heads, group.group)
                    stride = view.shape[1] // lk
                    slices = []
                    for off in range(0, lk, rk):
                        if off not in covered:
                            data = torch.zeros(rk * stride, dtype=torch.uint8)
                        else:
                            src_page, start = divmod(token + off, rp)
                            data = _attention_slice(
                                expected.remote_request_id,
                                s.name(group.group, row),
                                src_page,
                                rp * stride,
                                self.tp_rank,
                                identity,
                                mine,
                                start // rk,
                                rk * stride,
                                rp // rk,
                            )
                        slices.append(data.reshape(len(mine) if mine else 1, -1))
                    want = torch.cat(slices, dim=1).flatten()
                    zeroed += (lk - len(covered)) * stride
                else:
                    want = _expected_bytes(
                        s,
                        group.group,
                        row,
                        expected.remote_request_id,
                        logical,
                        self.tp_rank,
                        identity,
                        self.heads,
                        sub_blocks,
                        block=block,
                    )
                    if not r.state:
                        native, due = attention_zeros(
                            view.shape[1], ratio, sub_blocks[1], identity
                        )
                        zeroed += native
                        expected_zero += due
                differs = view[block] != want
                wrong = int(differs.sum())
                if account is not None:
                    account.add(
                        group.group,
                        r.region,
                        block,
                        view.shape[1],
                        differs.nonzero().flatten().numpy() if wrong else _NO_BYTES,
                    )
                payload += view.shape[1]
                if r.region not in s.members[group.group]:
                    transfer_only += view.shape[1]
                if wrong:
                    wrong_total += wrong
                    mismatched_blocks.append(
                        [s.name(group.group, row), logical, block, wrong]
                    )
                    if isinstance(identity, tuple) and not r.state:
                        # Each piece's, in token order (every head slab's
                        # share summed).
                        heads = len(_group_heads(self.heads, group.group))
                        by_piece = differs.reshape(heads, len(identity), -1)
                        counts = piece_wrong.setdefault(logical, [0] * len(identity))
                        for k, n in enumerate(by_piece.sum(dim=(0, 2)).tolist()):
                            counts[k] += n
            padding = padding_wrong = 0
            for region in s.state_regions(selected) & set(s.padding):
                view = s.padding[region].view
                padding += view.shape[1] * len(held)
                bad = int((view[held] != SENTINEL).sum())
                if bad:
                    padding_wrong += bad
                    mismatched_blocks.append([f"padding.r{region}", None, held, bad])
            # The scheme these spans' bytes were checked under: head patterns
            # for attention spans, the rank's for a state's.
            holds_state = any(s.rows[row].state for row, _, _ in selected)
            mine = _group_heads(self.heads, group.group)
            groups.append(
                {
                    "group": group.group,
                    **(
                        {"pattern": HEAD_PATTERN, "global_heads": list(mine)}
                        if mine and not holds_state
                        else {"pattern": sl.STATE_PATTERN, "global_heads": None}
                        if holds_state and getattr(s, "layout", None) is not None
                        else {"pattern": "mixed" if mine else RANK_PATTERN, "global_heads": None}
                    ),
                    # Where the pull's metadata placed the blocks among the
                    # request's (a state's clipped running slot: index k, its
                    # slot physically before the scratch ones), and the
                    # producer's place their pattern is of.
                    "first_logical_block": group.first_logical_block,
                    "pattern_first_block": first,
                    "block_ids": held,
                    "blocks": len(held),
                    "layers": len(s.groups[group.group]),
                    "regions": len(s.regions(selected)),
                    "descriptors": len(selected),
                    "bytes": payload,
                    "transfer_only_bytes": transfer_only,
                    **(
                        {
                            "block_size_ratio": ratio,
                            "zeroed_bytes": zeroed,
                        }
                        if ratio > 1 or split
                        else {}
                    ),
                    "padding_bytes": padding,
                    "mismatched_bytes": wrong_total + padding_wrong,
                    "padding_mismatched_bytes": padding_wrong,
                    **(
                        {
                            "expected_zero_bytes": expected_zero,
                            "mismatched_pieces": piece_wrong,
                        }
                        if self.chains is not None and self.chains.grain is not None
                        else {}
                    ),
                }
            )
        mismatched_bytes = sum(g["mismatched_bytes"] for g in groups)
        # The READs wrote these descriptors' blocks and no others (a
        # state's scratch slots included), in the native order of every
        # group's blocks together (region by region, then group by group).
        checked = s.order(
            {
                group.group: [b for b in group.block_ids if b != NULL_BLOCK_ID]
                for group in expected.groups
            }
        )
        posted = self.posted.pop(expected.remote_request_id, None)
        reads = self.reads.pop(expected.remote_request_id, [])
        records = (
            self.prepared.take(expected.remote_request_id)
            if self.prepared is not None
            else self.records.pop(expected.remote_request_id, [])
        )
        coverage = None
        v4_report = None
        if account is not None:
            coverage = self._v4_coverage(expected, records)
            pieces = [p for r in records for p in r.pieces or ()]
            v4_report = account.report(pieces)
            if not v4_report["reconciled"]:
                coverage["problems"].append("a row's layer slices exceed the row")
                coverage["problem_count"] += 1
            posted_ok = not coverage["problems"] and (
                posted == checked
                or (bool(reads) and all(read == checked for read in reads))
            )
        elif getattr(s, "layout", None) is not None or split:
            # A page may come from several producers in several READs, each
            # carrying part of the blocks (an attention READ, then a state
            # one): the union of the READs must be what ownership says, once,
            # and each must have completed.
            coverage = self._coverage(expected, records)
            posted_ok = not coverage["problems"]
        else:
            # With head patterns a page may be read from several producers, each
            # READ writing the same local blocks: every READ is the checked ones.
            posted_ok = posted == checked or (
                self.heads is not None and bool(reads) and all(read == checked for read in reads)
            )
        return {
            **({"coverage": coverage} if coverage is not None else {}),
            **(
                {"rows": v4_report, "draft": v4_report.pop("draft")}
                if v4_report is not None and "draft" in v4_report
                else {"rows": v4_report}
                if v4_report is not None
                else {}
            ),
            "req_id": req_id,
            "remote_request_id": expected.remote_request_id,
            "blocks": sum(g["blocks"] for g in groups),
            "block_ids": expected.block_ids,
            "layers": sum(g["layers"] for g in groups),
            "bytes": sum(g["bytes"] for g in groups),
            "groups": groups,
            "posted_descriptors": None if posted is None else len(posted),
            "posted_matches_checked": posted_ok,
            "mismatched_bytes": mismatched_bytes,
            "mismatched_blocks": mismatched_blocks[:16],
            "ok": mismatched_bytes == 0 and posted_ok,
        }
