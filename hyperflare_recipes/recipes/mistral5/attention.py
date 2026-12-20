# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared Sparse MQA + FP8 block-128 KV + DSA lightning indexer layers for Mistral 5."""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
import triton
import triton.language as tl
from b12x.attention import dsa_indexer
from b12x.attention.qsa import write_fp8_block128_kv
from b12x.preparation import (
    CompileJob,
    MemoryRequirements,
    PreparationSession,
    PreparedCall,
    compile_only_launches,
    custom_plan,
    make_fixed_contract,
    program_cache,
)

from hyperflare_recipes.components import side_streams
from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.indexer import PreparedSparseIndexer
from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
from hyperflare_recipes.components.selected_attention import (
    PreparedSelectedAttention,
    metadata_tensor,
    tensor_facts,
)
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import launch_triton, prepare_triton
from ignition.preparation.tuning import declare

from .config import DSAConfig, Mistral5Config
from .pool import PAGE_TOKENS, SparseMQACacheView
from .weights import DSAIndexerWeights, SparseMQAWeights

MQA_KV_STREAM_PURPOSE = "mistral5-mqa-kv"
_DSA_AMAX_FLOOR = 1e-10


@dataclass(frozen=True)
class _FP8KVWriteQuery:
    """Normalized operand facts retaining b12x's public FP8 block-128 KV writer."""

    operands: tuple


_FP8_KV_WRITE_CONTRACT = make_fixed_contract(
    component_id="mistral5.fp8_block128_kv_write",
    query_type=_FP8KVWriteQuery,
    backend="triton",
)


class _FP8KVWriteState:
    def __init__(self, programs) -> None:
        self.__b12x_programs__ = tuple(sorted(programs, key=lambda p: (p.dialect, p.key)))


def _unit_leading_facts(tensor: torch.Tensor):
    shape, stride, dtype = tensor_facts(tensor)
    return (1, *shape[1:]), stride, dtype


@program_cache(scope="preparation")
def compile_fp8_block128_kv_write(operands: tuple, ordinal: int) -> _FP8KVWriteState:
    """Compile b12x's public FP8 block-128 KV writer from metadata tensors."""
    tensors = tuple(metadata_tensor(facts) for facts in operands)
    with torch.cuda.device(ordinal), compile_only_launches() as programs:
        write_fp8_block128_kv(*tensors)
    return _FP8KVWriteState(programs)


def _fp8_kv_write_plan(
    k_view: torch.Tensor,
    v_view: torch.Tensor,
    cache: SparseMQACacheView,
    slots: torch.Tensor,
    *,
    device: torch.device,
):
    """Build the session-managed plan retaining b12x's public FP8 block-128 KV writer."""
    assert cache.key_scales is not None and cache.value_scales is not None
    # Normalize leading token and page counts to 1 so all capacities share one compile job;
    # token count only sizes the launch grid and total_slots is unspecialized in b12x.
    fp8_query = _FP8KVWriteQuery(
        operands=tuple(
            _unit_leading_facts(t)
            for t in (
                k_view,
                v_view,
                cache.key_cache,
                cache.value_cache,
                cache.key_scales,
                cache.value_scales,
                slots,
            )
        )
    )

    def _materialize_fp8_kv(_sel, dev) -> _FP8KVWriteState:
        state = compile_fp8_block128_kv_write(fp8_query.operands, dev.ordinal)
        # write_fp8_block128_kv returns None rather than the CompiledKernel carrier, so
        # load_programs cannot load it directly. A 1-row inactive-slot (-1) call loads the
        # precompiled Triton module handle into b12x residency before session.freeze()
        # without compiling or mutating the cache.
        inactive_slots = torch.full((1,), -1, dtype=slots.dtype, device=device)
        write_fp8_block128_kv(
            k_view[:1],
            v_view[:1],
            cache.key_cache,
            cache.value_cache,
            cache.key_scales,
            cache.value_scales,
            inactive_slots,
        )
        return state

    return custom_plan(
        contract=_FP8_KV_WRITE_CONTRACT,
        query=fp8_query,
        compile_jobs=lambda _config, dev: (
            CompileJob.create(
                "hyperflare_recipes.recipes.mistral5.attention:compile_fp8_block128_kv_write",
                fp8_query.operands,
                dev.ordinal,
            ),
        ),
        memory_requirements=lambda _t, _d: MemoryRequirements(),
        materialize=_materialize_fp8_kv,
        device=device,
    )


@triton.jit
def _layer_norm_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    x_row_stride: tl.constexpr,
    out_row_stride: tl.constexpr,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < DIM
    x = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / DIM
    centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(centered * centered, axis=0) / DIM
    inv_std = tl.rsqrt(var + EPS)
    w = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = (centered * inv_std * w + b).to(tl.bfloat16)
    tl.store(out_ptr + row * out_row_stride + cols, y, mask=mask)


@triton.jit
def _quantize_dsa_queries_and_weights_kernel(
    q_ptr,
    raw_w_ptr,
    q_fp8_u8_ptr,
    w_out_ptr,
    q_row_stride: tl.constexpr,
    raw_w_row_stride: tl.constexpr,
    WEIGHTS_SCALE: tl.constexpr,
    AMAX_FLOOR: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, HEAD_DIM)
    q_off = row * q_row_stride + head * HEAD_DIM + cols
    x = tl.load(q_ptr + q_off).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=0), AMAX_FLOOR)
    scale = amax / 448.0
    scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(tl.float32, bitcast=True)
    inv = tl.where(scale > 0.0, 1.0 / scale, 0.0)
    q_fp8 = tl.clamp(x * inv, -448.0, 448.0).to(tl.float8e4nv)
    dst_off = (row * HEADS + head) * HEAD_DIM + cols
    tl.store(q_fp8_u8_ptr + dst_off, q_fp8.to(tl.uint8, bitcast=True))

    raw_w = tl.load(raw_w_ptr + row * raw_w_row_stride + head).to(tl.float32)
    tl.store(w_out_ptr + row * HEADS + head, raw_w * (scale * WEIGHTS_SCALE))


@triton.jit(do_not_specialize=["total_slots"])
def _norm_and_write_dsa_index_keys_kernel(
    k_raw_ptr,
    weight_ptr,
    bias_ptr,
    slots_ptr,
    cache_u8_ptr,
    total_slots,
    k_row_stride: tl.constexpr,
    cache_page_stride: tl.constexpr,
    EPS: tl.constexpr,
    AMAX_FLOOR: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    if slot < 0 or slot >= total_slots.to(tl.int64):
        return
    cols = tl.arange(0, HEAD_DIM)
    x = tl.load(k_raw_ptr + row * k_row_stride + cols).to(tl.float32)
    mean = tl.sum(x, axis=0) / HEAD_DIM
    centered = x - mean
    var = tl.sum(centered * centered, axis=0) / HEAD_DIM
    inv_std = tl.rsqrt(var + EPS)
    w = tl.load(weight_ptr + cols).to(tl.float32)
    b = tl.load(bias_ptr + cols).to(tl.float32)
    # Round after LayerNorm to BF16 to match reference layer_norm_ref precision.
    normed = (centered * inv_std * w + b).to(tl.bfloat16).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(normed), axis=0), AMAX_FLOOR)
    scale = amax / 448.0
    scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(tl.float32, bitcast=True)
    inv = tl.where(scale > 0.0, 1.0 / scale, 0.0)
    k_fp8 = tl.clamp(normed * inv, -448.0, 448.0).to(tl.float8e4nv)

    page = slot // PAGE_SIZE
    off = slot - page * PAGE_SIZE
    page_base = cache_u8_ptr + page * cache_page_stride
    tl.store(page_base + off * HEAD_DIM + cols, k_fp8.to(tl.uint8, bitcast=True))
    scale_ptr = (page_base + PAGE_SIZE * HEAD_DIM + off * 4).to(tl.pointer_type(tl.float32))
    tl.store(scale_ptr, scale)


@triton.jit(do_not_specialize=["total_slots"])
def _write_bf16_kv_kernel(
    key_ptr,
    value_ptr,
    key_cache_ptr,
    value_cache_ptr,
    slots_ptr,
    total_slots,
    key_tok_stride: tl.constexpr,
    key_head_stride: tl.constexpr,
    value_tok_stride: tl.constexpr,
    value_head_stride: tl.constexpr,
    kc_page_stride: tl.constexpr,
    kc_tok_stride: tl.constexpr,
    kc_head_stride: tl.constexpr,
    vc_page_stride: tl.constexpr,
    vc_tok_stride: tl.constexpr,
    vc_head_stride: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1).to(tl.int64)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    if slot < 0 or slot >= total_slots.to(tl.int64):
        return
    page = slot // PAGE_SIZE
    off = slot - page * PAGE_SIZE
    cols = tl.arange(0, HEAD_DIM)
    k_val = tl.load(key_ptr + row * key_tok_stride + kv_head * key_head_stride + cols)
    v_val = tl.load(value_ptr + row * value_tok_stride + kv_head * value_head_stride + cols)
    tl.store(
        key_cache_ptr + page * kc_page_stride + off * kc_tok_stride + kv_head * kc_head_stride + cols,
        k_val,
    )
    tl.store(
        value_cache_ptr + page * vc_page_stride + off * vc_tok_stride + kv_head * vc_head_stride + cols,
        v_val,
    )


@dataclass(frozen=True)
class SparseMQAMetadata:
    """Fixed-address paged metadata for Sparse MQA KV updates, DSA indexing, and attention."""

    page_table: torch.Tensor
    token_page_table: torch.Tensor
    request_ids: torch.Tensor
    positions: torch.Tensor
    slots: torch.Tensor
    cache_lengths: torch.Tensor
    active_width: torch.Tensor | None = None
    prompt_page_table: torch.Tensor | None = None
    decode_tokens: int | None = None
    prompt_offset: int | None = None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        max_seqs: int,
        max_pages_per_seq: int,
        device: torch.device | str,
        *,
        shared_page_table: bool = False,
        use_active_width: bool = False,
    ) -> SparseMQAMetadata:
        """Allocate fixed-address metadata buffers for ``tokens`` query rows."""
        if any(type(v) is not int or v <= 0 for v in (tokens, max_seqs, max_pages_per_seq)):
            raise ValueError("SparseMQAMetadata capacities must be positive integers")
        page_table = torch.zeros((max_seqs, max_pages_per_seq), dtype=torch.int32, device=device)
        if shared_page_table:
            if max_seqs != 1:
                raise ValueError("shared_page_table=True requires max_seqs=1")
            token_page_table = page_table[:1].expand(tokens, max_pages_per_seq)
        else:
            token_page_table = torch.zeros((tokens, max_pages_per_seq), dtype=torch.int32, device=device)
        return cls(
            page_table=page_table,
            token_page_table=token_page_table,
            request_ids=torch.zeros((tokens,), dtype=torch.int32, device=device),
            positions=torch.full((tokens,), -1, dtype=torch.int64, device=device),
            slots=torch.full((tokens,), -1, dtype=torch.int64, device=device),
            cache_lengths=torch.zeros((tokens,), dtype=torch.int32, device=device),
            active_width=(
                torch.zeros((1,), dtype=torch.int32, device=device) if use_active_width else None
            ),
        )

    @classmethod
    def allocate_mixed(
        cls,
        *,
        decode_seqs: int,
        decode_tokens: int,
        prompt_offset: int,
        prompt_tokens: int,
        max_pages_per_seq: int,
        device: torch.device | str,
        use_active_width: bool = False,
    ) -> SparseMQAMetadata:
        """Allocate fixed-address mixed metadata with disjoint decode and shared-table prompt slices.

        ``page_table`` has ``decode_seqs + 1`` rows: rows ``0 .. decode_seqs - 1`` hold
        decode/verify request tables, and row ``decode_seqs`` holds the prompt request table
        expanded as ``prompt_page_table`` so prompt DSA indexing uses the packed-contiguous route.
        """
        if any(
            type(v) is not int or v <= 0
            for v in (decode_seqs, decode_tokens, prompt_offset, prompt_tokens, max_pages_per_seq)
        ):
            raise ValueError("SparseMQAMetadata mixed capacities must be positive integers")
        if prompt_offset < decode_tokens:
            raise ValueError(
                f"SparseMQAMetadata prompt_offset={prompt_offset} must be at least decode_tokens={decode_tokens}"
            )
        total_tokens = prompt_offset + prompt_tokens
        page_table = torch.zeros((decode_seqs + 1, max_pages_per_seq), dtype=torch.int32, device=device)
        token_page_table = torch.zeros((decode_tokens, max_pages_per_seq), dtype=torch.int32, device=device)
        prompt_page_table = page_table[decode_seqs : decode_seqs + 1].expand(prompt_tokens, max_pages_per_seq)
        return cls(
            page_table=page_table,
            token_page_table=token_page_table,
            request_ids=torch.zeros((total_tokens,), dtype=torch.int32, device=device),
            positions=torch.full((total_tokens,), -1, dtype=torch.int64, device=device),
            slots=torch.full((total_tokens,), -1, dtype=torch.int64, device=device),
            cache_lengths=torch.zeros((total_tokens,), dtype=torch.int32, device=device),
            active_width=(
                torch.zeros((1,), dtype=torch.int32, device=device) if use_active_width else None
            ),
            prompt_page_table=prompt_page_table,
            decode_tokens=decode_tokens,
            prompt_offset=prompt_offset,
        )

    @property
    def is_mixed(self) -> bool:
        return self.prompt_page_table is not None

    @property
    def shared_page_table(self) -> bool:
        return self.token_page_table.stride(0) == 0

    def clear(self) -> None:
        """Reset per-token descriptors to inactive padded values."""
        self.page_table.zero_()
        if not self.shared_page_table:
            self.token_page_table.zero_()
        self.request_ids.zero_()
        self.positions.fill_(-1)
        self.slots.fill_(-1)
        self.cache_lengths.zero_()
        if self.active_width is not None:
            self.active_width.zero_()


@dataclass(frozen=True)
class DSAIndexerScratch:
    """Caller-owned scratch buffers for one ``PreparedDSAIndexer`` invocation."""

    q_normed: torch.Tensor
    q_raw: torch.Tensor
    kw_raw: torch.Tensor
    q_fp8: torch.Tensor
    query_weights: torch.Tensor
    selected_positions: torch.Tensor

    @classmethod
    def allocate(
        cls,
        tokens: int,
        hidden: int,
        dsa: DSAConfig,
        device: torch.device | str,
        *,
        buffers=None,
    ) -> DSAIndexerScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("DSAIndexerScratch tokens must be a positive integer")

        def make(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            if buffers is None:
                return torch.zeros(shape, dtype=dtype, device=device)
            return buffers.zeros(shape, dtype)

        return cls(
            q_normed=make((tokens, hidden), torch.bfloat16),
            q_raw=make((tokens, dsa.n_heads * dsa.head_dim), torch.bfloat16),
            kw_raw=make((tokens, dsa.head_dim + dsa.n_heads), torch.bfloat16),
            q_fp8=make((tokens, dsa.n_heads, dsa.head_dim), torch.float8_e4m3fn),
            query_weights=make((tokens, dsa.n_heads), torch.float32),
            selected_positions=make((tokens, dsa.topk), torch.int32),
        )

    def rows(self, tokens: int) -> DSAIndexerScratch:
        if type(tokens) is not int or not 0 < tokens <= self.q_normed.shape[0]:
            raise ValueError("DSAIndexerScratch rows exceed allocated capacity")
        return DSAIndexerScratch(*(getattr(self, field.name)[:tokens] for field in fields(self)))


class PreparedDSAIndexer:
    """Prepared Mistral 5 NoPE FP8 DSA lightning indexer (``n_heads=4, head_dim=128, topk=2048``)."""

    def __init__(
        self,
        weights: DSAIndexerWeights,
        dsa: DSAConfig,
        source: torch.Tensor,
        scratch: DSAIndexerScratch,
        index_k_cache: torch.Tensor,
        metadata: SparseMQAMetadata,
        *,
        mode: str,
        session: PreparationSession,
        name: str,
        workspace: ScratchArena | torch.Tensor | None,
        activation_mode: str = "auto",
    ) -> None:
        if mode not in ("prefill", "decode"):
            raise ValueError(f"PreparedDSAIndexer mode must be 'prefill' or 'decode', got {mode!r}")
        if not dsa.fp8_indexer:
            raise ValueError("PreparedDSAIndexer requires dsa.fp8_indexer=True")
        if source.ndim != 2 or source.dtype != torch.bfloat16 or not source.is_contiguous():
            raise ValueError("PreparedDSAIndexer source must be contiguous BF16 [tokens, dim]")
        if index_k_cache.ndim != 2 or index_k_cache.dtype != torch.uint8:
            raise ValueError("index_k_cache must be uint8 [pages, page_tokens * (head_dim + 4)]")

        self.weights = weights
        self.dsa = dsa
        self.mode = mode
        self.device = source.device
        self.tokens = int(source.shape[0])
        self.hidden = int(source.shape[1])
        self.n_heads = dsa.n_heads
        self.head_dim = dsa.head_dim
        self.weights_scale = float(dsa.weights_scale)
        self.norm_eps = float(dsa.norm_eps)
        self.index_k_cache = index_k_cache
        self.metadata = metadata
        self.scratch = scratch

        for tensor in (
            weights.q_input_norm_weight,
            weights.q_input_norm_bias,
            weights.k_norm_weight,
            weights.k_norm_bias,
        ):
            record_numeric_tensor(tensor)

        if isinstance(weights.wq_b, torch.Tensor):
            self.proj_q = UnquantizedProjection(
                scratch.q_normed,
                weights.wq_b,
                scratch.q_raw,
                session=session,
                name=f"{name}.wq_b",
            )
        else:
            self.proj_q = QuantizedProjection(
                scratch.q_normed,
                weights.wq_b,
                scratch.q_raw,
                session=session,
                name=f"{name}.wq_b",
                workspace=workspace,
                activation_mode=activation_mode,
            )
        self.proj_kw = UnquantizedProjection(
            source,
            weights.wk_weights_proj,
            scratch.kw_raw,
            session=session,
            name=f"{name}.wk_weights_proj",
        )

        # Warm up LayerNorm, query/weight quantization, and index-K write kernels.
        self._ln_block = triton.next_power_of_2(self.hidden)
        self._ln_grid = (self.tokens, 1, 1)
        self._ln_options = dict(
            x_row_stride=int(source.stride(0)),
            out_row_stride=int(scratch.q_normed.stride(0)),
            DIM=self.hidden,
            EPS=self.norm_eps,
            BLOCK=self._ln_block,
            num_warps=4,
        )
        self._ln_compiled = prepare_triton(
            _layer_norm_kernel,
            (
                source,
                weights.q_input_norm_weight,
                weights.q_input_norm_bias,
                scratch.q_normed,
            ),
            self._ln_grid,
            **self._ln_options,
        ).compiled

        self._qw_grid = (self.tokens, self.n_heads, 1)
        self._qw_options = dict(
            q_row_stride=int(scratch.q_raw.stride(0)),
            raw_w_row_stride=int(scratch.kw_raw.stride(0)),
            WEIGHTS_SCALE=self.weights_scale,
            AMAX_FLOOR=_DSA_AMAX_FLOOR,
            HEADS=self.n_heads,
            HEAD_DIM=self.head_dim,
            num_warps=2,
        )
        self._qw_compiled = prepare_triton(
            _quantize_dsa_queries_and_weights_kernel,
            (
                scratch.q_raw,
                scratch.kw_raw[:, self.head_dim :],
                scratch.q_fp8.view(torch.uint8),
                scratch.query_weights,
            ),
            self._qw_grid,
            **self._qw_options,
        ).compiled

        self._kw_grid = (self.tokens, 1, 1)
        self._kw_options = dict(
            k_row_stride=int(scratch.kw_raw.stride(0)),
            cache_page_stride=int(index_k_cache.stride(0)),
            EPS=self.norm_eps,
            AMAX_FLOOR=_DSA_AMAX_FLOOR,
            HEAD_DIM=self.head_dim,
            PAGE_SIZE=PAGE_TOKENS,
            num_warps=2,
        )
        self._kw_compiled = prepare_triton(
            _norm_and_write_dsa_index_keys_kernel,
            (
                scratch.kw_raw,
                weights.k_norm_weight,
                weights.k_norm_bias,
                metadata.slots,
                index_k_cache,
                int(index_k_cache.shape[0] * PAGE_TOKENS),
            ),
            self._kw_grid,
            **self._kw_options,
        ).compiled

        if metadata.is_mixed:
            assert (
                metadata.prompt_page_table is not None
                and metadata.decode_tokens is not None
                and metadata.prompt_offset is not None
            )
            d_end = metadata.decode_tokens
            p_off = metadata.prompt_offset
            p_tokens = self.tokens - p_off
            if p_tokens <= 0 or int(metadata.prompt_page_table.shape[0]) != p_tokens:
                raise ValueError("Mixed SparseMQAMetadata prompt_page_table disagrees with source token capacity")
            decode_caps = dsa_indexer.Caps(
                device=self.device,
                num_q_heads=self.n_heads,
                max_q_rows=d_end,
                max_page_table_width=int(metadata.token_page_table.shape[1]),
                topk=dsa.topk,
                mode="decode",
                page_size=PAGE_TOKENS,
                cache_format="fp8",
            )
            self.selection = PreparedSparseIndexer(
                scratch.q_fp8[:d_end],
                scratch.query_weights[:d_end],
                index_k_cache,
                metadata.token_page_table,
                metadata.cache_lengths[:d_end],
                metadata.active_width,
                scratch.selected_positions[:d_end],
                caps=decode_caps,
                session=session,
                name=f"{name}.decode.select",
                workspace=workspace,
            )
            prompt_caps = dsa_indexer.Caps(
                device=self.device,
                num_q_heads=self.n_heads,
                max_q_rows=p_tokens,
                max_page_table_width=int(metadata.prompt_page_table.shape[1]),
                topk=dsa.topk,
                mode="prefill",
                page_size=PAGE_TOKENS,
                cache_format="fp8",
            )
            self.prompt_selection: PreparedSparseIndexer | None = PreparedSparseIndexer(
                scratch.q_fp8[p_off:],
                scratch.query_weights[p_off:],
                index_k_cache,
                metadata.prompt_page_table,
                metadata.cache_lengths[p_off:],
                metadata.active_width,
                scratch.selected_positions[p_off:],
                caps=prompt_caps,
                session=session,
                name=f"{name}.prompt.select",
                workspace=workspace,
            )
        else:
            indexer_mode = "prefill" if (mode == "prefill" and metadata.shared_page_table) else "decode"
            caps = dsa_indexer.Caps(
                device=self.device,
                num_q_heads=self.n_heads,
                max_q_rows=self.tokens,
                max_page_table_width=int(metadata.token_page_table.shape[1]),
                topk=dsa.topk,
                mode=indexer_mode,
                page_size=PAGE_TOKENS,
                cache_format="fp8",
            )
            self.selection = PreparedSparseIndexer(
                scratch.q_fp8,
                scratch.query_weights,
                index_k_cache,
                metadata.token_page_table,
                metadata.cache_lengths,
                metadata.active_width,
                scratch.selected_positions,
                caps=caps,
                session=session,
                name=f"{name}.select",
                workspace=workspace,
            )
            self.prompt_selection = None
        self._functional_mode = False

    def functional(self, *, session: PreparationSession) -> PreparedDSAIndexer:
        if self.prompt_selection is not None:
            raise ValueError("Mixed PreparedDSAIndexer supports bound execution only")
        if not self._functional_mode:
            self._functional_mode = True
            self.proj_q.functional(session=session)
            self.proj_kw.functional(session=session)
            self.selection.functional(session=session)
            self.scratch = None
        return self

    def __call__(
        self,
        source: torch.Tensor,
        *,
        metadata: SparseMQAMetadata | None = None,
    ) -> torch.Tensor:
        meta = self.metadata if metadata is None else metadata
        if self._functional_mode:
            q_normed = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=source.device)
            launch_triton(
                _layer_norm_kernel,
                self._ln_compiled,
                (source, self.weights.q_input_norm_weight, self.weights.q_input_norm_bias, q_normed),
                self._ln_grid,
                **self._ln_options,
            )
            q_raw = self.proj_q(q_normed)
            kw_raw = self.proj_kw(source)
            total_slots = int(self.index_k_cache.shape[0] * PAGE_TOKENS)
            launch_triton(
                _norm_and_write_dsa_index_keys_kernel,
                self._kw_compiled,
                (
                    kw_raw,
                    self.weights.k_norm_weight,
                    self.weights.k_norm_bias,
                    meta.slots,
                    self.index_k_cache,
                    total_slots,
                ),
                self._kw_grid,
                **self._kw_options,
            )
            q_fp8 = torch.empty(
                (self.tokens, self.n_heads, self.head_dim), dtype=torch.float8_e4m3fn, device=source.device
            )
            query_weights = torch.empty((self.tokens, self.n_heads), dtype=torch.float32, device=source.device)
            launch_triton(
                _quantize_dsa_queries_and_weights_kernel,
                self._qw_compiled,
                (q_raw, kw_raw[:, self.head_dim :], q_fp8.view(torch.uint8), query_weights),
                self._qw_grid,
                **self._qw_options,
            )
            return self.selection(
                q_fp8,
                query_weights,
                meta.token_page_table,
                meta.cache_lengths,
                meta.active_width,
            )

        assert self.scratch is not None
        launch_triton(
            _layer_norm_kernel,
            self._ln_compiled,
            (
                source,
                self.weights.q_input_norm_weight,
                self.weights.q_input_norm_bias,
                self.scratch.q_normed,
            ),
            self._ln_grid,
            **self._ln_options,
        )
        self.proj_q(self.scratch.q_normed)
        self.proj_kw(source)
        total_slots = int(self.index_k_cache.shape[0] * PAGE_TOKENS)
        launch_triton(
            _norm_and_write_dsa_index_keys_kernel,
            self._kw_compiled,
            (
                self.scratch.kw_raw,
                self.weights.k_norm_weight,
                self.weights.k_norm_bias,
                meta.slots,
                self.index_k_cache,
                total_slots,
            ),
            self._kw_grid,
            **self._kw_options,
        )
        launch_triton(
            _quantize_dsa_queries_and_weights_kernel,
            self._qw_compiled,
            (
                self.scratch.q_raw,
                self.scratch.kw_raw[:, self.head_dim :],
                self.scratch.q_fp8.view(torch.uint8),
                self.scratch.query_weights,
            ),
            self._qw_grid,
            **self._qw_options,
        )
        if self.prompt_selection is not None:
            self.selection()
            self.prompt_selection()
            return self.scratch.selected_positions
        return self.selection()


@dataclass(frozen=True)
class SparseMQAScratch:
    """Caller-owned graph scratch reusable across serialized Sparse MQA layers."""

    qkv: torch.Tensor
    query: torch.Tensor
    attn_out: torch.Tensor
    output: torch.Tensor
    reduced_output: torch.Tensor
    indexer: DSAIndexerScratch | None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        config: Mistral5Config,
        device: torch.device | str,
        *,
        dsa: DSAConfig | None = None,
        world_size: int = 1,
        has_indexer: bool = True,
        buffers=None,
        output: torch.Tensor | None = None,
    ) -> SparseMQAScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("SparseMQAScratch token capacity must be a positive integer")
        if world_size <= 0 or config.n_heads % world_size:
            raise ValueError(f"n_heads={config.n_heads} must be divisible by world_size={world_size}")
        dsa_cfg = config.dsa if dsa is None else dsa
        local_q_heads = config.n_heads // world_size
        q_size = local_q_heads * config.head_dim
        kv_size = config.n_kv_heads * config.head_dim

        def make(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            if buffers is None:
                return torch.zeros(shape, dtype=dtype, device=device)
            return buffers.zeros(shape, dtype)

        local_out = make((tokens, config.dim), torch.bfloat16) if output is None else output
        reduced_out = local_out if world_size == 1 else make((tokens, config.dim), torch.bfloat16)
        idx_scratch = (
            DSAIndexerScratch.allocate(tokens, config.dim, dsa_cfg, device, buffers=buffers)
            if has_indexer
            else None
        )
        return cls(
            qkv=make((tokens, q_size + 2 * kv_size), torch.bfloat16),
            query=make((tokens, local_q_heads, config.head_dim), torch.bfloat16),
            attn_out=make((tokens, local_q_heads, config.head_dim), torch.bfloat16),
            output=local_out,
            reduced_output=reduced_out,
            indexer=idx_scratch,
        )

    def rows(self, tokens: int) -> SparseMQAScratch:
        if type(tokens) is not int or not 0 < tokens <= self.qkv.shape[0]:
            raise ValueError("SparseMQAScratch rows exceed allocated capacity")
        return SparseMQAScratch(
            qkv=self.qkv[:tokens],
            query=self.query[:tokens],
            attn_out=self.attn_out[:tokens],
            output=self.output[:tokens],
            reduced_output=self.reduced_output[:tokens],
            indexer=None if self.indexer is None else self.indexer.rows(tokens),
        )


class PreparedSparseMQA:
    """Prepared Mistral 5 Sparse MQA mixer with FP8 block-128 or BF16 KV cache and DSA indexer."""

    def __init__(
        self,
        weights: SparseMQAWeights,
        config: Mistral5Config,
        source: torch.Tensor,
        scratch: SparseMQAScratch,
        cache: SparseMQACacheView,
        metadata: SparseMQAMetadata,
        *,
        mode: str,
        session: PreparationSession,
        name: str,
        workspace: ScratchArena | torch.Tensor | None,
        dsa: DSAConfig | None = None,
        encoded=None,
        activation_mode: str = "auto",
        selected_positions: torch.Tensor | None = None,
        runtime=None,
        coordinator=None,
    ) -> None:
        if mode not in ("prefill", "decode"):
            raise ValueError(f"PreparedSparseMQA mode must be 'prefill' or 'decode', got {mode!r}")
        if source.ndim != 2 or source.dtype != torch.bfloat16 or not source.is_contiguous():
            raise ValueError("PreparedSparseMQA source must be contiguous BF16 [tokens, dim]")

        self.weights = weights
        self.config = config
        self.dsa = config.dsa if dsa is None else dsa
        self.mode = mode
        self.device = source.device
        self.tokens = int(source.shape[0])
        self.local_q_heads = weights.local_q_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.q_size = weights.q_size
        self.kv_size = weights.kv_size
        self.cache = cache
        self.metadata = metadata
        self.scratch = scratch
        self.last_selected_positions: torch.Tensor | None = None

        if isinstance(weights.qkv_proj, torch.Tensor):
            if encoded is not None:
                raise ValueError(f"{name}.qkv_proj: unquantized projection does not accept pre-encoded MXFP8 input")
            self.proj_qkv = UnquantizedProjection(
                source,
                weights.qkv_proj,
                scratch.qkv,
                session=session,
                name=f"{name}.qkv_proj",
            )
        else:
            self.proj_qkv = QuantizedProjection(
                source,
                weights.qkv_proj,
                scratch.qkv,
                session=session,
                name=f"{name}.qkv_proj",
                workspace=workspace,
                activation_mode=activation_mode,
                encoded=encoded,
            )

        if weights.indexer is not None:
            if cache.index_k_cache is None or scratch.indexer is None:
                raise ValueError(f"{name}: DSA indexer requires index_k_cache and DSAIndexerScratch")
            self.indexer: PreparedDSAIndexer | None = PreparedDSAIndexer(
                weights.indexer,
                self.dsa,
                source,
                scratch.indexer,
                cache.index_k_cache,
                metadata,
                mode=mode,
                session=session,
                name=f"{name}.indexer",
                workspace=workspace,
                activation_mode=activation_mode,
            )
            decl_selected = scratch.indexer.selected_positions
        else:
            self.indexer = None
            if selected_positions is None:
                raise ValueError(f"{name}: Sparse MQA without indexer requires selected_positions declaration")
            decl_selected = selected_positions
        self._decl_selected = decl_selected

        self._bf16_kv_compiled = None
        k_view = scratch.qkv[:, self.q_size : self.q_size + self.kv_size].view(
            self.tokens, self.n_kv_heads, self.head_dim
        )
        v_view = scratch.qkv[:, self.q_size + self.kv_size :].view(
            self.tokens, self.n_kv_heads, self.head_dim
        )
        if cache.fp8_kv_cache:
            # Retain b12x's public FP8 block-128 KV Triton kernel across session.tune() and session.freeze().
            fp8_kv_plan = _fp8_kv_write_plan(k_view, v_view, cache, metadata.slots, device=self.device)
            declare(
                session,
                (
                    fp8_kv_plan.request(
                        name=f"{name}.fp8_kv_write",
                        prepare_call=lambda _st: PreparedCall(run=lambda: None, output=cache.key_cache),
                    ),
                ),
            )
        else:
            self._bf16_kv_grid = (self.tokens, self.n_kv_heads, 1)
            self._bf16_kv_options = dict(
                key_tok_stride=int(k_view.stride(0)),
                key_head_stride=int(k_view.stride(1)),
                value_tok_stride=int(v_view.stride(0)),
                value_head_stride=int(v_view.stride(1)),
                kc_page_stride=int(cache.key_cache.stride(0)),
                kc_tok_stride=int(cache.key_cache.stride(1)),
                kc_head_stride=int(cache.key_cache.stride(2)),
                vc_page_stride=int(cache.value_cache.stride(0)),
                vc_tok_stride=int(cache.value_cache.stride(1)),
                vc_head_stride=int(cache.value_cache.stride(2)),
                PAGE_SIZE=PAGE_TOKENS,
                HEAD_DIM=self.head_dim,
                num_warps=4,
            )
            self._bf16_kv_compiled = prepare_triton(
                _write_bf16_kv_kernel,
                (
                    k_view,
                    v_view,
                    cache.key_cache,
                    cache.value_cache,
                    metadata.slots,
                    int(cache.key_cache.shape[0] * PAGE_TOKENS),
                ),
                self._bf16_kv_grid,
                **self._bf16_kv_options,
            ).compiled

        self.attention = PreparedSelectedAttention(
            scratch.query,
            cache.key_cache,
            cache.value_cache,
            metadata.page_table,
            metadata.request_ids,
            metadata.positions,
            decl_selected,
            scratch.attn_out,
            key_scales=cache.key_scales,
            value_scales=cache.value_scales,
            session=session,
            workspace=workspace,
            name=f"{name}.selected_gqa",
        )

        attn_flat = scratch.attn_out.view(self.tokens, self.q_size)
        if isinstance(weights.wo, torch.Tensor):
            self.proj_out = UnquantizedProjection(
                attn_flat,
                weights.wo,
                scratch.output,
                session=session,
                name=f"{name}.wo",
            )
        else:
            self.proj_out = QuantizedProjection(
                attn_flat,
                weights.wo,
                scratch.output,
                session=session,
                name=f"{name}.wo",
                workspace=workspace,
                activation_mode=activation_mode,
            )

        self.all_reduce = (
            PreparedAllReduce(
                scratch.output,
                scratch.reduced_output,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.all_reduce",
            )
            if runtime is not None and getattr(runtime, "world_size", 1) > 1
            else None
        )
        self._functional_mode = False
        self._kv_task: side_streams.Task | None = None
        if (
            mode == "prefill"
            and self.indexer is not None
            and self.tokens >= 256
            and self.device.type == "cuda"
        ):
            def _run_kv_and_query(inputs, outputs) -> None:
                qkv_in, slots_in = inputs
                _, query_out = outputs
                self._write_kv(qkv_in, slots_in)
                query_out.copy_(qkv_in[:, : self.q_size].view(self.tokens, self.local_q_heads, self.head_dim))

            self._kv_task = side_streams.register(_run_kv_and_query, MQA_KV_STREAM_PURPOSE, self.device)

    def close(self) -> None:
        """Deregister Sparse MQA prefill KV-write side-stream task."""
        if self._kv_task is not None:
            self._kv_task.close()
            self._kv_task = None

    def functional(self, *, session: PreparationSession) -> PreparedSparseMQA:
        if not self._functional_mode:
            self.close()
            self._functional_mode = True
            self.proj_qkv.functional(session=session)
            if self.indexer is not None:
                self.indexer.functional(session=session)
            self.attention.functional(session=session)
            self.proj_out.functional(session=session)
            if self.all_reduce is not None:
                self.all_reduce.functional(session=session)
            self.scratch = None
        return self

    def _write_kv(self, qkv: torch.Tensor, slots: torch.Tensor) -> None:
        k_view = qkv[:, self.q_size : self.q_size + self.kv_size].view(
            self.tokens, self.n_kv_heads, self.head_dim
        )
        v_view = qkv[:, self.q_size + self.kv_size :].view(
            self.tokens, self.n_kv_heads, self.head_dim
        )
        if self.cache.fp8_kv_cache:
            assert self.cache.key_scales is not None and self.cache.value_scales is not None
            write_fp8_block128_kv(
                k_view,
                v_view,
                self.cache.key_cache,
                self.cache.value_cache,
                self.cache.key_scales,
                self.cache.value_scales,
                slots,
            )
        else:
            total_slots = int(self.cache.key_cache.shape[0] * PAGE_TOKENS)
            launch_triton(
                _write_bf16_kv_kernel,
                self._bf16_kv_compiled,
                (k_view, v_view, self.cache.key_cache, self.cache.value_cache, slots, total_slots),
                self._bf16_kv_grid,
                **self._bf16_kv_options,
            )

    def __call__(
        self,
        source: torch.Tensor,
        *,
        encoded_bases=None,
        metadata: SparseMQAMetadata | None = None,
        selected_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        meta = self.metadata if metadata is None else metadata
        qkv_kwargs = {} if encoded_bases is None else {"encoded_bases": encoded_bases, "prequantized": True}
        qkv = self.proj_qkv(source, **qkv_kwargs)

        if self._functional_mode:
            self._write_kv(qkv, meta.slots)
            selected = (
                selected_positions
                if selected_positions is not None
                else self.indexer(source, metadata=meta)
            )
            self.last_selected_positions = selected
            query = qkv[:, : self.q_size].contiguous().view(self.tokens, self.local_q_heads, self.head_dim)
            attn_out = self.attention(query, meta.page_table, meta.request_ids, meta.positions, selected)
            local = self.proj_out(attn_out.view(self.tokens, self.q_size))
            return local if self.all_reduce is None else self.all_reduce(local)

        assert self.scratch is not None
        if selected_positions is None:
            if self.indexer is None:
                raise ValueError("Sparse MQA layer without indexer requires selected_positions")
            if self._kv_task is not None:
                kv_inputs = (qkv, meta.slots)
                kv_outputs = (self.cache.key_cache, self.scratch.query)
                self._kv_task.launch(qkv, kv_inputs, kv_outputs)
                selected = self.indexer(source, metadata=meta)
                self._kv_task.join(selected, kv_inputs, kv_outputs)
            else:
                self._write_kv(qkv, meta.slots)
                selected = self.indexer(source, metadata=meta)
                self.scratch.query.copy_(qkv[:, : self.q_size].view(self.tokens, self.local_q_heads, self.head_dim))
        else:
            self._write_kv(qkv, meta.slots)
            selected = selected_positions
            if selected is not self._decl_selected:
                self._decl_selected.copy_(selected)
            self.scratch.query.copy_(qkv[:, : self.q_size].view(self.tokens, self.local_q_heads, self.head_dim))
        self.last_selected_positions = selected
        self.attention()
        local = self.proj_out(self.scratch.attn_out.view(self.tokens, self.q_size))
        return local if self.all_reduce is None else self.all_reduce(local)


__all__ = [
    "DSAIndexerScratch",
    "MQA_KV_STREAM_PURPOSE",
    "PreparedDSAIndexer",
    "PreparedSparseMQA",
    "SparseMQAMetadata",
    "SparseMQAScratch",
]
