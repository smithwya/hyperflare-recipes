# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared 40-block Mistral 5 backbone decoder with Shortcut MoE side-stream overlap."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from b12x.preparation import PreparationSession

from hyperflare_recipes.components import side_streams, sm103_projection
from hyperflare_recipes.components.collectives import PreparedAllReduce, _collective_reserve_sms
from hyperflare_recipes.components.dense_epilogues import (
    SWIGLU_QUANT_MIN_AUTO_ROWS,
    uses_quantized_dense_activation,
)
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.triton import launch_triton, prepare_triton

from .attention import PreparedSparseMQA, SparseMQAMetadata, SparseMQAScratch
from .config import FusedBlockSpec, Mistral5Config
from .gdp import (
    GDPMetadata,
    GDPMultiLayerRecords,
    GDPScratch,
    MixedGDPMetadata,
    PreparedGDP,
    run_gdp_multi_layer_commit,
)
from .mlp import PreparedUngatedMLP, UngatedMLPScratch, UngatedMLPWeights, w2_weight_supports_fused_mxfp8
from .moe import LatentMoEScratch, PreparedLatentMoE
from .pool import PAGE_TOKENS, Mistral5StatePool
from .weights import BlockWeights, LatentMoEWeights, Mistral5Weights
from .wide_residual import (
    MXFP8Activation,
    PreparedWideWriteDualRead,
    _expand_embedding_kernel,
    _num_warps_for_block,
    allocate_mxfp8_activation,
    should_emit_fused_mxfp8 as _should_emit_fused_mxfp8,
)


@triton.jit
def _gather_rows_bf16_kernel(
    src_ptr,
    indices_ptr,
    dst_ptr,
    src_row_stride: tl.constexpr,
    dst_row_stride: tl.constexpr,
    SRC_ROWS: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    idx = tl.load(indices_ptr + row).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    valid = (idx >= 0) & (idx < SRC_ROWS)
    val = tl.load(src_ptr + idx * src_row_stride + cols, mask=mask & valid, other=0.0)
    tl.store(dst_ptr + row * dst_row_stride + cols, val, mask=mask)


@dataclass(frozen=True)
class DecoderWorkspaces:
    """Main-stream and optional side-stream scratch arenas for ``PreparedMistral5Decoder``."""

    main: ScratchArena
    moe: ScratchArena

    @classmethod
    def create(
        cls,
        device: torch.device | str,
        *,
        stream_overlap: bool = True,
        runtime=None,
        min_reserve_sms: int = 0,
    ) -> DecoderWorkspaces:
        if stream_overlap and runtime is not None and getattr(runtime, "world_size", 1) > 1:
            min_reserve_sms = max(min_reserve_sms, _collective_reserve_sms(runtime))
        main = ScratchArena(device)
        moe = ScratchArena(device, min_reserve_sms=min_reserve_sms) if stream_overlap else main
        return cls(main=main, moe=moe)

    def finalize(self) -> None:
        self.main.finalize()
        if self.moe is not self.main:
            self.moe.finalize()

    def freeze(self) -> None:
        self.main.freeze()
        if self.moe is not self.main:
            self.moe.freeze()

    def release_preparation(self) -> None:
        self.main.release_preparation()
        if self.moe is not self.main:
            self.moe.release_preparation()

    @property
    def total_bytes(self) -> int:
        total = int(self.main.tensor.nbytes)
        if self.moe is not self.main:
            total += int(self.moe.tensor.nbytes)
        return total


@dataclass(frozen=True)
class Mistral5Metadata:
    """Fixed-address device metadata for one Mistral 5 decoder pass."""

    token_ids: torch.Tensor
    gdp: GDPMetadata | MixedGDPMetadata
    sparse_mqa: SparseMQAMetadata
    logit_row_indices: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        max_seqs: int,
        max_pages_per_seq: int,
        device: torch.device | str,
        *,
        shared_page_table: bool = False,
        checkpoint_export: bool = False,
        use_active_width: bool = False,
        logit_rows: int | None = None,
    ) -> Mistral5Metadata:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("tokens must be a positive integer")
        if logit_rows is not None and (type(logit_rows) is not int or not 0 < logit_rows <= tokens):
            raise ValueError(f"logit_rows must be an integer in (0, {tokens}], got {logit_rows!r}")
        return cls(
            token_ids=torch.zeros((tokens,), dtype=torch.int32, device=device),
            gdp=GDPMetadata.allocate(max_seqs, device, checkpoint_export=checkpoint_export),
            sparse_mqa=SparseMQAMetadata.allocate(
                tokens,
                max_seqs,
                max_pages_per_seq,
                device,
                shared_page_table=shared_page_table,
                use_active_width=use_active_width,
            ),
            logit_row_indices=(
                torch.zeros((logit_rows,), dtype=torch.int64, device=device) if logit_rows is not None else None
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
        checkpoint_export: bool = False,
        use_active_width: bool = False,
        logit_rows: int | None = None,
    ) -> Mistral5Metadata:
        """Allocate fixed-address mixed metadata with disjoint decode/verify and prompt slices."""
        gdp = MixedGDPMetadata.allocate(
            decode_seqs=decode_seqs,
            decode_tokens=decode_tokens,
            prompt_offset=prompt_offset,
            prompt_tokens=prompt_tokens,
            device=device,
            checkpoint_export=checkpoint_export,
        )
        total_tokens = gdp.total_tokens
        if logit_rows is not None and (type(logit_rows) is not int or not 0 < logit_rows <= total_tokens):
            raise ValueError(f"logit_rows must be an integer in (0, {total_tokens}], got {logit_rows!r}")
        return cls(
            token_ids=torch.zeros((total_tokens,), dtype=torch.int32, device=device),
            gdp=gdp,
            sparse_mqa=SparseMQAMetadata.allocate_mixed(
                decode_seqs=decode_seqs,
                decode_tokens=decode_tokens,
                prompt_offset=prompt_offset,
                prompt_tokens=prompt_tokens,
                max_pages_per_seq=max_pages_per_seq,
                device=device,
                use_active_width=use_active_width,
            ),
            logit_row_indices=(
                torch.zeros((logit_rows,), dtype=torch.int64, device=device) if logit_rows is not None else None
            ),
        )

    @property
    def live_tokens(self) -> torch.Tensor:
        if isinstance(self.gdp, MixedGDPMetadata):
            return self.gdp.live_tokens
        return self.gdp.num_tokens

    def clear(self) -> None:
        """Reset metadata buffers to zero live tokens and sequences."""
        self.token_ids.zero_()
        self.gdp.clear()
        self.sparse_mqa.clear()
        if self.logit_row_indices is not None:
            self.logit_row_indices.zero_()

    def populate_single_sequence(
        self,
        token_ids: Sequence[int] | torch.Tensor,
        *,
        start_pos: int = 0,
        state_slot: int = 1,
        page_ids: Sequence[int] | torch.Tensor | None = None,
        fresh: bool | None = None,
        accepted_tokens: int = 1,
        initial_state_slot: int | None = None,
        checkpoint_slot: int | None = None,
        checkpoint_offset: int | None = None,
    ) -> int:
        """Populate metadata buffers for one live sequence at ``start_pos``."""
        if isinstance(self.gdp, MixedGDPMetadata):
            raise TypeError("populate_single_sequence does not apply to mixed Mistral5Metadata")
        if isinstance(token_ids, torch.Tensor):
            ids = token_ids.detach().to(device=self.token_ids.device, dtype=torch.int32).reshape(-1)
        else:
            ids = torch.tensor(list(token_ids), dtype=torch.int32, device=self.token_ids.device)
        count = int(ids.numel())
        cap = int(self.token_ids.numel())
        if count <= 0 or count > cap:
            raise ValueError(f"Sequence token count {count} must lie in [1, {cap}]")
        if start_pos < 0:
            raise ValueError(f"start_pos must be nonnegative, got {start_pos}")
        if state_slot <= 0:
            raise ValueError(f"state_slot must be positive, got {state_slot}")

        self.clear()
        self.token_ids[:count].copy_(ids)

        is_fresh = (start_pos == 0) if fresh is None else bool(fresh)
        init_slot = (0 if is_fresh else state_slot) if initial_state_slot is None else int(initial_state_slot)

        self.gdp.query_start_loc[0] = 0
        self.gdp.query_start_loc[1:] = count
        self.gdp.state_slot_ids[0] = state_slot
        self.gdp.state_is_fresh[0] = is_fresh
        self.gdp.num_accepted_tokens[0] = int(accepted_tokens)
        self.gdp.initial_state_indices[0] = init_slot
        self.gdp.final_state_indices[0] = state_slot
        self.gdp.num_seqs[0] = 1
        self.gdp.num_tokens[0] = count
        if self.gdp.checkpoint_state_indices is not None and checkpoint_slot is not None:
            self.gdp.checkpoint_state_indices[0] = int(checkpoint_slot)
        if self.gdp.checkpoint_offsets is not None and checkpoint_offset is not None:
            self.gdp.checkpoint_offsets[0] = int(checkpoint_offset)

        total_len = start_pos + count
        needed_pages = (total_len + PAGE_TOKENS - 1) // PAGE_TOKENS
        table_width = int(self.sparse_mqa.page_table.shape[1])
        if needed_pages > table_width:
            raise ValueError(f"Sequence length {total_len} needs {needed_pages} pages, exceeding table width {table_width}")
        if page_ids is None:
            pages_t = torch.arange(needed_pages, dtype=torch.int32, device=self.token_ids.device)
        elif isinstance(page_ids, torch.Tensor):
            pages_t = page_ids.detach().to(device=self.token_ids.device, dtype=torch.int32).reshape(-1)
        else:
            pages_t = torch.tensor(list(page_ids), dtype=torch.int32, device=self.token_ids.device)
        if int(pages_t.numel()) < needed_pages:
            raise ValueError(f"Provided {pages_t.numel()} page IDs, but {needed_pages} are needed")

        self.sparse_mqa.page_table[0, :needed_pages].copy_(pages_t[:needed_pages])
        if not self.sparse_mqa.shared_page_table:
            self.sparse_mqa.token_page_table[:count, :needed_pages].copy_(
                pages_t[:needed_pages].unsqueeze(0).expand(count, -1)
            )
        positions = torch.arange(start_pos, total_len, dtype=torch.int64, device=self.token_ids.device)
        logical_pages = positions // PAGE_TOKENS
        page_offsets = positions % PAGE_TOKENS
        phys_pages = pages_t[logical_pages].to(torch.int64)
        self.sparse_mqa.request_ids[:count].zero_()
        self.sparse_mqa.positions[:count].copy_(positions)
        self.sparse_mqa.slots[:count].copy_(phys_pages * PAGE_TOKENS + page_offsets)
        self.sparse_mqa.cache_lengths[:count].copy_((positions + 1).to(torch.int32))
        if self.sparse_mqa.active_width is not None:
            self.sparse_mqa.active_width[0] = total_len
        if self.logit_row_indices is not None:
            self.logit_row_indices.fill_(count - 1)
        return count


@dataclass(frozen=True)
class DecoderScratch:
    """Shared fixed-address activation scratch across all 40 Mistral 5 decoder blocks."""

    embed_out: torch.Tensor
    streams: torch.Tensor
    mixer_in: torch.Tensor
    mixer_mx: MXFP8Activation
    shortcut_in: torch.Tensor
    ffn_in: torch.Tensor
    ffn_mx: MXFP8Activation
    final_hidden: torch.Tensor
    selected_hidden: torch.Tensor
    local_logits: torch.Tensor | None
    logits: torch.Tensor | None
    gdp: GDPScratch
    sparse_mqa: SparseMQAScratch
    dense_ffn: UngatedMLPScratch
    reduced_dense_ffn: torch.Tensor
    moe: LatentMoEScratch

    @classmethod
    def allocate(
        cls,
        tokens: int,
        config: Mistral5Config,
        device: torch.device | str,
        *,
        world_size: int = 1,
        logit_rows: int | None = None,
        compute_logits: bool = True,
        allocate_w2_mx: bool = False,
        allocate_intermediate: bool | None = None,
        gather_logits: bool = True,
        include_mxfp8_gdp_gated: bool = False,
        include_bf16_gdp_gated: bool = True,
    ) -> DecoderScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("DecoderScratch token capacity must be a positive integer")
        dim = config.dim
        num_streams = config.wide_residual.num_residuals
        final_hidden = torch.zeros((tokens, dim), dtype=torch.bfloat16, device=device)
        if logit_rows is None:
            eff_logit_rows = tokens
            selected_hidden = final_hidden
        else:
            eff_logit_rows = int(logit_rows)
            selected_hidden = torch.zeros((eff_logit_rows, dim), dtype=torch.bfloat16, device=device)

        local_logits: torch.Tensor | None = None
        logits: torch.Tensor | None = None
        if compute_logits:
            logits_dtype = torch.float32 if config.unemb_logits_in_fp32 else torch.bfloat16
            local_vocab = config.vocab_size // world_size
            local_logits = torch.zeros((eff_logit_rows, local_vocab), dtype=logits_dtype, device=device)
            logits = (
                local_logits
                if world_size == 1 or not gather_logits
                else torch.zeros((eff_logit_rows, config.vocab_size), dtype=logits_dtype, device=device)
            )

        dense_ffn = UngatedMLPScratch.allocate(
            tokens,
            dim,
            config.hidden_dim // world_size,
            device,
            allocate_w2_mx=allocate_w2_mx,
            allocate_intermediate=allocate_intermediate,
        )
        reduced_dense_ffn = (
            dense_ffn.output
            if world_size == 1
            else torch.zeros((tokens, dim), dtype=torch.bfloat16, device=device)
        )
        return cls(
            embed_out=torch.zeros((tokens, dim), dtype=torch.bfloat16, device=device),
            streams=torch.zeros((tokens, num_streams, dim), dtype=torch.bfloat16, device=device),
            mixer_in=torch.zeros((tokens, dim), dtype=torch.bfloat16, device=device),
            mixer_mx=allocate_mxfp8_activation(tokens, dim, device),
            shortcut_in=torch.zeros((tokens, dim), dtype=torch.bfloat16, device=device),
            ffn_in=torch.zeros((tokens, dim), dtype=torch.bfloat16, device=device),
            ffn_mx=allocate_mxfp8_activation(tokens, dim, device),
            final_hidden=final_hidden,
            selected_hidden=selected_hidden,
            local_logits=local_logits,
            logits=logits,
            gdp=GDPScratch.allocate(
                tokens,
                dim,
                config.gdp,
                device,
                world_size=world_size,
                include_mxfp8_gated=include_mxfp8_gdp_gated,
                include_bf16_gated=include_bf16_gdp_gated,
            ),
            sparse_mqa=SparseMQAScratch.allocate(tokens, config, device, world_size=world_size, has_indexer=True),
            dense_ffn=dense_ffn,
            reduced_dense_ffn=reduced_dense_ffn,
            moe=LatentMoEScratch.allocate(
                tokens,
                dim,
                config.moe,
                device,
                world_size=world_size,
                allocate_w2_mx=allocate_w2_mx,
                allocate_intermediate=allocate_intermediate,
            ),
        )

    def rows(self, tokens: int, *, logit_rows: int | None = None) -> DecoderScratch:
        """Return an offset-zero prefix view of this scratch for a smaller token capacity."""
        if type(tokens) is not int or not 0 < tokens <= self.embed_out.shape[0]:
            raise ValueError("DecoderScratch rows exceed allocated capacity")
        same_sel = self.selected_hidden is self.final_hidden
        final_h = self.final_hidden[:tokens]
        if logit_rows is None:
            if same_sel:
                sel_h = final_h
                eff_logit_rows: int | None = tokens
            else:
                sel_h = self.selected_hidden
                eff_logit_rows = None
        else:
            if type(logit_rows) is not int or not 0 < logit_rows <= self.selected_hidden.shape[0]:
                raise ValueError("DecoderScratch logit_rows exceed allocated capacity")
            sel_h = final_h[:logit_rows] if same_sel else self.selected_hidden[:logit_rows]
            eff_logit_rows = logit_rows

        if eff_logit_rows is None:
            local_logits = self.local_logits
            logits = self.logits
        else:
            local_logits = None if self.local_logits is None else self.local_logits[:eff_logit_rows]
            if self.logits is None:
                logits = None
            elif self.logits is self.local_logits:
                logits = local_logits
            else:
                logits = self.logits[:eff_logit_rows]

        return DecoderScratch(
            embed_out=self.embed_out[:tokens],
            streams=self.streams[:tokens],
            mixer_in=self.mixer_in[:tokens],
            mixer_mx=self.mixer_mx.rows(tokens),
            shortcut_in=self.shortcut_in[:tokens],
            ffn_in=self.ffn_in[:tokens],
            ffn_mx=self.ffn_mx.rows(tokens),
            final_hidden=final_h,
            selected_hidden=sel_h,
            local_logits=local_logits,
            logits=logits,
            gdp=self.gdp.rows(tokens),
            sparse_mqa=self.sparse_mqa.rows(tokens),
            dense_ffn=self.dense_ffn.rows(tokens),
            reduced_dense_ffn=self.reduced_dense_ffn[:tokens],
            moe=self.moe.rows(tokens),
        )


def decoder_weights_support_fused_w2_mxfp8(
    weights: Mistral5Weights,
    device: torch.device | str,
) -> bool:
    """Return True when every dense FFN and shared-expert w2 in ``weights`` supports fused MXFP8."""
    if torch.device(device).type != "cuda":
        return False
    world_size = int(weights.shard.world_size)
    dense_width = int(weights.config.hidden_dim) // world_size
    shared_width = int(weights.config.moe.shared_intermediate_dim) // world_size
    for block in weights.blocks:
        ffn = block.ffn
        if isinstance(ffn, UngatedMLPWeights):
            if not w2_weight_supports_fused_mxfp8(ffn.w2, device, dense_width):
                return False
        elif isinstance(ffn, LatentMoEWeights):
            if not w2_weight_supports_fused_mxfp8(ffn.shared_experts.w2, device, shared_width):
                return False
    return True


def decoder_gdp_gated_scratch_flags(
    weights: Mistral5Weights,
    min_tokens: int,
    max_tokens: int,
    *,
    activation_mode: str,
    session: PreparationSession | None,
    device: torch.device | str | None,
) -> tuple[bool, bool]:
    """Return ``(include_mxfp8_gdp_gated, include_bf16_gdp_gated)`` for a shared decoder scratch."""
    gdp_blocks = [b for b in weights.blocks if b.spec.is_gdp]
    if not gdp_blocks:
        return False, True
    any_mxfp8 = any(_is_mxfp8_weight(b.mixer.wo) for b in gdp_blocks)
    all_mxfp8 = all(_is_mxfp8_weight(b.mixer.wo) for b in gdp_blocks)
    include_mxfp8 = any_mxfp8 and _should_emit_fused_mxfp8(
        max_tokens,
        activation_mode=activation_mode,
        session=session,
        device=device,
    )
    all_fused = all_mxfp8 and _should_emit_fused_mxfp8(
        min_tokens,
        activation_mode=activation_mode,
        session=session,
        device=device,
    )
    return include_mxfp8, not all_fused


def _decoder_moe_reserve_sms(
    *,
    stream_overlap: bool,
    mode: str,
    device: torch.device,
    collective_sms: int,
) -> int:
    """Return SMs reserved from overlapped routed MoE for collectives and concurrent mixers."""
    if stream_overlap and mode not in ("prefill", "mixed", "mixed_verify") and device.type == "cuda":
        sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
        return max(collective_sms, max(4, sm_count // 4))
    return collective_sms


@dataclass
class _PreparedBlock:
    spec: FusedBlockSpec
    mixer: PreparedGDP | PreparedSparseMQA
    gdp_layer_idx: int | None
    mixer_emit_mxfp8: bool
    mixer_write_ffn_read: PreparedWideWriteDualRead | None
    dense_ffn: PreparedUngatedMLP | None
    dense_ffn_all_reduce: PreparedAllReduce | None
    moe: PreparedLatentMoE | None
    ffn_emit_mxfp8: bool
    routed_task: side_streams.Task | None
    end_write_next_read: PreparedWideWriteDualRead
    next_emit_mixer_mxfp8: bool
    next_has_shortcut: bool


def _is_mxfp8_weight(weight) -> bool:
    return not isinstance(weight, torch.Tensor)


class PreparedMistral5Decoder:
    """Prepared 40-block Mistral 5 backbone decoder with Shortcut MoE side-stream overlap.

    Executes:
      ``tok_embeddings`` -> ``expand_embedding`` -> 40 fused wide-residual blocks
      (32 GDP + 8 Sparse MQA/DSA; 4 dense FFNs, 8 mixer-only, 28 Shortcut Latent MoEs)
      -> ``readout_norm`` -> FP32 ``lm_head``.

    When ``stream_overlap=True``, Shortcut MoE blocks launch their routed MoE
    branch on a dedicated non-blocking CUDA side stream (``mistral5-shortcut-moe``)
    backed by an isolated ``moe_workspace`` while the main stream concurrently runs
    the mixer, mixer-to-FFN wide-residual transition, and post-mixer shared expert.
    In TP > 1, the side stream executes the collective-free rank-local routed path
    and joins before the 768-wide routed all-reduce on the main stream.
    """

    def __init__(
        self,
        weights: Mistral5Weights,
        pool: Mistral5StatePool,
        metadata: Mistral5Metadata,
        *,
        mode: str,
        session: PreparationSession,
        workspace: ScratchArena,
        moe_workspace: ScratchArena | None = None,
        scratch: DecoderScratch | None = None,
        name: str = "mistral5",
        stream_overlap: bool = True,
        max_width: int = 1,
        checkpoint_export: bool = False,
        gdp_records: GDPMultiLayerRecords | None = None,
        compute_logits: bool = True,
        gather_logits: bool = True,
        activation_mode: str = "auto",
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
    ) -> None:
        if mode not in ("prefill", "decode", "verify", "mixed", "mixed_verify"):
            raise ValueError(
                "PreparedMistral5Decoder mode must be 'prefill', 'decode', 'verify', 'mixed', or 'mixed_verify', "
                f"got {mode!r}"
            )
        if not isinstance(workspace, ScratchArena):
            raise TypeError("PreparedMistral5Decoder requires workspace to be a ScratchArena")
        if stream_overlap:
            if moe_workspace is None or moe_workspace is workspace:
                raise ValueError(
                    "stream_overlap=True requires a dedicated moe_workspace ScratchArena distinct from workspace"
                )
        else:
            moe_workspace = workspace if moe_workspace is None else moe_workspace

        config = weights.config
        self.config = config
        self.weights = weights
        self.pool = pool
        self.metadata = metadata
        self.mode = mode
        self.device = metadata.token_ids.device
        self.tokens = int(metadata.token_ids.numel())
        self.stream_overlap = bool(stream_overlap)
        self.compute_logits = bool(compute_logits)
        self.gather_logits = bool(gather_logits)
        self.gdp_records = gdp_records
        self.world_size = 1 if runtime is None else int(getattr(runtime, "world_size", 1))
        if self.world_size != weights.shard.world_size:
            raise ValueError(
                f"Decoder runtime world_size={self.world_size} disagrees with weights shard TP={weights.shard.world_size}"
            )
        collective_sms = _collective_reserve_sms(runtime) if (self.stream_overlap and self.world_size > 1) else 0
        if collective_sms > 0 and isinstance(moe_workspace, ScratchArena):
            moe_workspace.require_reserve_sms(collective_sms)
        # During decode/verify, persistent routed MoE is memory-bandwidth-bound while
        # concurrent mixer kernels need SM headroom to avoid CTA starvation & L2 thrashing.
        moe_reserve_sms = _decoder_moe_reserve_sms(
            stream_overlap=self.stream_overlap,
            mode=self.mode,
            device=self.device,
            collective_sms=collective_sms,
        )

        allocate_w2_mx = (
            workspace is not None
            and decoder_weights_support_fused_w2_mxfp8(weights, self.device)
            and uses_quantized_dense_activation(
                self.tokens,
                activation_mode=activation_mode,
                session=session,
                device=self.device,
            )
        )
        logit_rows = None if metadata.logit_row_indices is None else int(metadata.logit_row_indices.numel())
        use_fused_mxfp8 = _should_emit_fused_mxfp8(
            self.tokens,
            activation_mode=activation_mode,
            session=session,
            device=self.device,
        )
        gdp_blocks = [b for b in weights.blocks if b.spec.is_gdp]
        use_mxfp8_gdp_wo = (
            use_fused_mxfp8
            and workspace is not None
            and any(_is_mxfp8_weight(b.mixer.wo) for b in gdp_blocks)
        )
        all_gdp_wo_mxfp8 = (
            use_mxfp8_gdp_wo
            and bool(gdp_blocks)
            and all(_is_mxfp8_weight(b.mixer.wo) for b in gdp_blocks)
        )
        self.scratch = (
            DecoderScratch.allocate(
                self.tokens,
                config,
                self.device,
                world_size=self.world_size,
                logit_rows=logit_rows,
                compute_logits=compute_logits,
                allocate_w2_mx=allocate_w2_mx,
                gather_logits=self.gather_logits,
                include_mxfp8_gdp_gated=use_mxfp8_gdp_wo,
                include_bf16_gdp_gated=not all_gdp_wo_mxfp8,
            )
            if scratch is None
            else scratch
        )

        # Embedding lookup and pre-warmed 3-stream expansion.
        self.embedding = PreparedEmbedding(
            weights.embedding,
            metadata.token_ids,
            self.scratch.embed_out,
            session=session,
            name=f"{name}.embedding",
            num_rows=metadata.live_tokens,
        )
        expand_block = triton.next_power_of_2(config.dim)
        self._expand_grid = (self.tokens, 1, 1)
        self._expand_options = dict(
            HIDDEN_SIZE=config.dim,
            NUM_STREAMS=config.wide_residual.num_residuals,
            BLOCK_SIZE=expand_block,
            num_warps=_num_warps_for_block(expand_block, self.tokens),
        )
        self._expand_compiled = prepare_triton(
            _expand_embedding_kernel,
            (
                self.scratch.embed_out,
                self.scratch.streams,
                int(self.scratch.embed_out.stride(0)),
                int(self.scratch.streams.stride(0)),
                int(self.scratch.streams.stride(1)),
            ),
            self._expand_grid,
            **self._expand_options,
        ).compiled

        self._gather_compiled = None
        if metadata.logit_row_indices is not None:
            gather_block = triton.next_power_of_2(config.dim)
            self._gather_grid = (int(metadata.logit_row_indices.numel()), 1, 1)
            self._gather_options = dict(
                src_row_stride=int(self.scratch.final_hidden.stride(0)),
                dst_row_stride=int(self.scratch.selected_hidden.stride(0)),
                SRC_ROWS=self.tokens,
                HIDDEN=config.dim,
                BLOCK=gather_block,
                num_warps=_num_warps_for_block(gather_block),
            )
            self._gather_compiled = prepare_triton(
                _gather_rows_bf16_kernel,
                (
                    self.scratch.final_hidden,
                    metadata.logit_row_indices,
                    self.scratch.selected_hidden,
                ),
                self._gather_grid,
                **self._gather_options,
            ).compiled

        def _block_mixer_emit_mxfp8(block_w: BlockWeights) -> bool:
            if not use_fused_mxfp8:
                return False
            if block_w.spec.is_sparse_mqa:
                return _is_mxfp8_weight(block_w.mixer.qkv_proj)
            return _is_mxfp8_weight(block_w.mixer.wqkv_gate)

        def _block_shortcut_read(block_w: BlockWeights) -> tuple[torch.Tensor | None, torch.Tensor | None]:
            if block_w.spec.is_moe and block_w.spec.has_shortcut_moe:
                assert isinstance(block_w.ffn, LatentMoEWeights)
                return block_w.ffn.shortcut_read_logit, block_w.ffn.shortcut_norm
            return None, None

        max_forget = config.wide_residual.max_forget
        eps = config.norm_eps
        num_blocks = len(weights.blocks)
        if num_blocks == 0:
            raise ValueError("Mistral5Weights must contain at least one decoder block")

        first_block = weights.blocks[0]
        first_sc_logit, first_sc_norm = _block_shortcut_read(first_block)
        self._first_emit_mixer_mxfp8 = _block_mixer_emit_mxfp8(first_block)
        self._first_has_shortcut = first_sc_logit is not None
        self.entry_read = PreparedWideWriteDualRead(
            self.scratch.streams,
            first_block.attention_connection.read_logit,
            first_block.attention_norm,
            max_forget=max_forget,
            eps_1=eps,
            store_normed_1=True,
            emit_mxfp8_1=self._first_emit_mixer_mxfp8,
            read_logit_2=first_sc_logit,
            norm_weight_2=first_sc_norm,
            eps_2=eps,
            store_normed_2=True,
            emit_mxfp8_2=False,
        )

        mqa_mode = "prefill" if mode in ("prefill", "mixed", "mixed_verify") else "decode"
        mixer_mx_rows = self.scratch.mixer_mx.as_mxfp8_rows() if use_fused_mxfp8 else None
        ffn_mx_rows = self.scratch.ffn_mx.as_mxfp8_rows() if use_fused_mxfp8 else None

        prepared_blocks: list[_PreparedBlock] = []
        gdp_block_indices: list[int] = []
        gdp_verify_plan = None
        gdp_counter = 0

        for idx, block_w in enumerate(weights.blocks):
            spec = block_w.spec
            block_prefix = f"{name}.block{idx}"
            mixer_emit_mxfp8 = _block_mixer_emit_mxfp8(block_w)

            if spec.is_gdp:
                gdp_layer_idx = gdp_counter
                gdp_counter += 1
                gdp_block_indices.append(spec.block_idx)
                layer_rec = None if gdp_records is None else gdp_records.layer(gdp_layer_idx)
                mixer: PreparedGDP | PreparedSparseMQA = PreparedGDP(
                    block_w.mixer,
                    config.gdp,
                    self.scratch.mixer_in,
                    self.scratch.gdp,
                    pool.gdp(spec.block_idx),
                    metadata.gdp,
                    mode=mode,
                    session=session,
                    name=f"{block_prefix}.gdp",
                    norm_eps=eps,
                    max_width=max_width,
                    checkpoint_export=checkpoint_export,
                    records=layer_rec,
                    workspace=workspace,
                    encoded=mixer_mx_rows if mixer_emit_mxfp8 else None,
                    activation_mode=activation_mode,
                    runtime=runtime,
                    coordinator=coordinator,
                )
                if mode in ("verify", "mixed_verify") and gdp_verify_plan is None:
                    gdp_verify_plan = mixer.recurrent_plan
            else:
                gdp_layer_idx = None
                mixer = PreparedSparseMQA(
                    block_w.mixer,
                    config,
                    self.scratch.mixer_in,
                    self.scratch.sparse_mqa,
                    pool.sparse_mqa(spec.block_idx),
                    metadata.sparse_mqa,
                    mode=mqa_mode,
                    session=session,
                    name=f"{block_prefix}.sparse_mqa",
                    workspace=workspace,
                    dsa=config.dsa,
                    encoded=mixer_mx_rows if mixer_emit_mxfp8 else None,
                    activation_mode=activation_mode,
                    runtime=runtime,
                    coordinator=coordinator,
                )

            mixer_write_ffn_read: PreparedWideWriteDualRead | None = None
            dense_ffn: PreparedUngatedMLP | None = None
            dense_ffn_all_reduce: PreparedAllReduce | None = None
            moe_layer: PreparedLatentMoE | None = None
            ffn_emit_mxfp8 = False
            routed_task: side_streams.Task | None = None

            if spec.has_ffn:
                assert block_w.ffn_norm is not None and block_w.ffn_connection is not None
                if spec.is_dense_ffn:
                    assert block_w.ffn is not None
                    ffn_emit_mxfp8 = use_fused_mxfp8 and _is_mxfp8_weight(block_w.ffn.w1)
                    mixer_write_ffn_read = PreparedWideWriteDualRead(
                        self.scratch.streams,
                        block_w.ffn_connection.read_logit,
                        block_w.ffn_norm,
                        update=self.scratch.gdp.reduced_output if spec.is_gdp else self.scratch.sparse_mqa.reduced_output,
                        write_logit=block_w.attention_connection.write_logit,
                        retention_logit=block_w.attention_connection.retention_logit,
                        max_forget=max_forget,
                        eps_1=eps,
                        store_normed_1=not ffn_emit_mxfp8,
                        emit_mxfp8_1=ffn_emit_mxfp8,
                    )
                    dense_ffn = PreparedUngatedMLP(
                        self.scratch.ffn_in,
                        block_w.ffn.w1,
                        block_w.ffn.w2,
                        self.scratch.dense_ffn.projected,
                        self.scratch.dense_ffn.intermediate,
                        self.scratch.dense_ffn.output,
                        session=session,
                        name=f"{block_prefix}.dense_ffn",
                        workspace=workspace,
                        clamp_scale=config.squared_relu_tanh_clamp_scale,
                        activation_mode=activation_mode,
                        encoded=ffn_mx_rows if ffn_emit_mxfp8 else None,
                        w2_mx=self.scratch.dense_ffn.w2_mx,
                    )
                    if self.world_size > 1:
                        dense_ffn_all_reduce = PreparedAllReduce(
                            self.scratch.dense_ffn.output,
                            self.scratch.reduced_dense_ffn,
                            runtime=runtime,
                            coordinator=coordinator,
                            session=session,
                            name=f"{block_prefix}.dense_ffn.all_reduce",
                        )
                else:
                    assert isinstance(block_w.ffn, LatentMoEWeights)
                    ffn_emit_mxfp8 = use_fused_mxfp8 and _is_mxfp8_weight(block_w.ffn.shared_experts.w1)
                    mixer_write_ffn_read = PreparedWideWriteDualRead(
                        self.scratch.streams,
                        block_w.ffn_connection.read_logit,
                        block_w.ffn_norm,
                        update=self.scratch.gdp.reduced_output if spec.is_gdp else self.scratch.sparse_mqa.reduced_output,
                        write_logit=block_w.attention_connection.write_logit,
                        retention_logit=block_w.attention_connection.retention_logit,
                        max_forget=max_forget,
                        eps_1=eps,
                        store_normed_1=not ffn_emit_mxfp8,
                        emit_mxfp8_1=ffn_emit_mxfp8,
                    )
                    moe_layer = PreparedLatentMoE(
                        block_w.ffn,
                        config.moe,
                        self.scratch.shortcut_in,
                        self.scratch.ffn_in,
                        self.scratch.moe,
                        session=session,
                        name=f"{block_prefix}.moe",
                        routed_workspace=moe_workspace,
                        shared_workspace=workspace,
                        clamp_scale=config.squared_relu_tanh_clamp_scale,
                        norm_eps=eps,
                        num_valid_tokens=metadata.live_tokens,
                        shared_encoded=ffn_mx_rows if ffn_emit_mxfp8 else None,
                        activation_mode=activation_mode,
                        reserve_sms=moe_reserve_sms,
                        runtime=runtime,
                        coordinator=coordinator,
                    )
                    if self.stream_overlap:
                        if isinstance(moe_workspace, ScratchArena):
                            for ar in (mixer.all_reduce, moe_layer.shared_all_reduce):
                                if ar is not None and not ar.single:
                                    moe_workspace.register_parallel(
                                        ar.plan,
                                        moe_layer.experts.plan,
                                        reserve_sms=_collective_reserve_sms(ar.runtime),
                                    )
                        layer_ref = moe_layer
                        if layer_ref.has_routed_collective:
                            def _run_side(inputs, outputs, _layer=layer_ref):
                                _layer.run_routed_local(inputs[0], output=outputs[0])
                        else:
                            def _run_side(inputs, outputs, _layer=layer_ref):
                                _layer.run_routed(inputs[0], output=outputs[0])
                        routed_task = side_streams.register(_run_side, "mistral5-shortcut-moe", self.device)

            # End-of-block wide-residual write fused with next block's read (or final readout_norm).
            if idx + 1 < num_blocks:
                next_w = weights.blocks[idx + 1]
                next_read_logit_1 = next_w.attention_connection.read_logit
                next_norm_1 = next_w.attention_norm
                next_emit_mxfp8 = _block_mixer_emit_mxfp8(next_w)
                next_sc_logit, next_sc_norm = _block_shortcut_read(next_w)
            else:
                next_read_logit_1 = weights.readout_logit
                next_norm_1 = weights.norm
                next_emit_mxfp8 = False
                next_sc_logit, next_sc_norm = None, None

            if spec.is_moe:
                assert block_w.ffn_connection is not None
                end_conn = block_w.ffn_connection
                end_update = self.scratch.moe.routed_output
                end_extra = self.scratch.moe.reduced_shared_output
            elif spec.is_dense_ffn:
                assert block_w.ffn_connection is not None
                end_conn = block_w.ffn_connection
                end_update = self.scratch.reduced_dense_ffn
                end_extra = None
            else:
                end_conn = block_w.attention_connection
                end_update = self.scratch.gdp.reduced_output if spec.is_gdp else self.scratch.sparse_mqa.reduced_output
                end_extra = None

            end_write_next_read = PreparedWideWriteDualRead(
                self.scratch.streams,
                next_read_logit_1,
                next_norm_1,
                update=end_update,
                extra_update=end_extra,
                write_logit=end_conn.write_logit,
                retention_logit=end_conn.retention_logit,
                max_forget=max_forget,
                eps_1=eps,
                store_normed_1=True,
                emit_mxfp8_1=next_emit_mxfp8,
                read_logit_2=next_sc_logit,
                norm_weight_2=next_sc_norm,
                eps_2=eps,
                store_normed_2=True,
                emit_mxfp8_2=False,
            )
            prepared_blocks.append(
                _PreparedBlock(
                    spec=spec,
                    mixer=mixer,
                    gdp_layer_idx=gdp_layer_idx,
                    mixer_emit_mxfp8=mixer_emit_mxfp8,
                    mixer_write_ffn_read=mixer_write_ffn_read,
                    dense_ffn=dense_ffn,
                    dense_ffn_all_reduce=dense_ffn_all_reduce,
                    moe=moe_layer,
                    ffn_emit_mxfp8=ffn_emit_mxfp8,
                    routed_task=routed_task,
                    end_write_next_read=end_write_next_read,
                    next_emit_mixer_mxfp8=next_emit_mxfp8,
                    next_has_shortcut=next_sc_logit is not None,
                )
            )

        self.blocks: tuple[_PreparedBlock, ...] = tuple(prepared_blocks)
        self.gdp_block_indices = tuple(gdp_block_indices)
        self.gdp_verify_plan = gdp_verify_plan
        if gdp_block_indices:
            self.gdp_state_base_addrs, self.gdp_state_slot_strides = pool.gdp_recurrent_address_tables(
                block_indices=gdp_block_indices,
                device=self.device,
            )
        else:
            self.gdp_state_base_addrs = torch.empty((0,), dtype=torch.int64, device=self.device)
            self.gdp_state_slot_strides = torch.empty((0,), dtype=torch.int64, device=self.device)
        self._gdp_commit_scratch = torch.empty((1,), dtype=torch.uint8, device=self.device)

        self.lm_head: PreparedVocabularyProjection | None = None
        if compute_logits:
            assert self.scratch.local_logits is not None and self.scratch.logits is not None
            gather = self.world_size > 1 and self.gather_logits
            vocab_rt = runtime if vocabulary_runtime is None else vocabulary_runtime
            if gather and (
                vocab_rt is None or not (hasattr(vocab_rt, "max_batch_size") or hasattr(vocab_rt, "max_gather_bytes"))
            ):
                raise ValueError(
                    "PreparedMistral5Decoder(compute_logits=True, gather_logits=True) with world_size > 1 requires "
                    "an all-gather vocabulary_runtime (with max_batch_size or max_gather_bytes)"
                )
            self.lm_head = PreparedVocabularyProjection(
                self.scratch.selected_hidden,
                weights.lm_head,
                self.scratch.local_logits,
                self.scratch.logits,
                runtime=vocab_rt if gather else None,
                session=session,
                coordinator=coordinator,
                name=f"{name}.lm_head",
                gather=gather,
            )

    def commit_gdp_speculation(
        self,
        *,
        source_state_indices: torch.Tensor,
        accepted_lens: torch.Tensor,
        num_seqs: torch.Tensor,
        records: GDPMultiLayerRecords | None = None,
        final_state_indices: torch.Tensor | None = None,
        boundary_state_indices: torch.Tensor | None = None,
        boundary_lens: torch.Tensor | None = None,
    ) -> None:
        """Commit accepted speculative verification steps across all GDP layers in one launch."""
        if self.mode not in ("verify", "mixed_verify") or self.gdp_verify_plan is None:
            raise RuntimeError(
                "commit_gdp_speculation requires a decoder prepared in mode='verify' or mode='mixed_verify'"
            )
        rec = self.gdp_records if records is None else records
        if rec is None:
            raise ValueError("commit_gdp_speculation requires GDPMultiLayerRecords")
        run_gdp_multi_layer_commit(
            self.gdp_verify_plan,
            pool=self.pool,
            records=rec,
            source_state_indices=source_state_indices,
            accepted_lens=accepted_lens,
            num_seqs=num_seqs,
            state_base_addrs=self.gdp_state_base_addrs,
            state_slot_strides=self.gdp_state_slot_strides,
            final_state_indices=final_state_indices,
            boundary_state_indices=boundary_state_indices,
            boundary_lens=boundary_lens,
            scratch=self._gdp_commit_scratch,
        )

    def forward_embeddings(
        self,
        embeddings: torch.Tensor,
        *,
        metadata: Mistral5Metadata | None = None,
        gdp_records: GDPMultiLayerRecords | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Run the 40-block backbone starting from continuous ``[tokens, dim]`` BF16 embeddings."""
        if metadata is not None and metadata is not self.metadata:
            raise ValueError("Bound PreparedMistral5Decoder uses the Mistral5Metadata bound at preparation")
        meta = self.metadata
        if gdp_records is not None and gdp_records is not self.gdp_records:
            raise ValueError("Bound PreparedMistral5Decoder uses the GDPMultiLayerRecords bound at preparation")
        scratch = self.scratch
        launch_triton(
            _expand_embedding_kernel,
            self._expand_compiled,
            (
                embeddings,
                scratch.streams,
                int(embeddings.stride(0)),
                int(scratch.streams.stride(0)),
                int(scratch.streams.stride(1)),
            ),
            self._expand_grid,
            **self._expand_options,
        )

        streams = scratch.streams
        _, (mixer_in, mixer_mx), second = self.entry_read(
            streams,
            out_1=scratch.mixer_in,
            mxfp8_out_1=scratch.mixer_mx if self._first_emit_mixer_mxfp8 else None,
            out_2=scratch.shortcut_in if self._first_has_shortcut else None,
        )
        assert mixer_in is not None
        shortcut_in = None if second is None else second[0]
        last_idx = len(self.blocks) - 1

        for idx, block in enumerate(self.blocks):
            spec = block.spec
            side_outputs: list[torch.Tensor] | None = None
            side_inputs: list[torch.Tensor] | None = None

            if spec.is_moe:
                assert block.moe is not None and shortcut_in is not None
                if block.routed_task is not None:
                    side_inputs = [shortcut_in, meta.live_tokens]
                    side_outputs = [
                        scratch.moe.expert_out if block.moe.has_routed_collective else scratch.moe.routed_output
                    ]
                    block.routed_task.launch(streams, side_inputs, side_outputs)
                else:
                    routed_out = block.moe.run_routed(shortcut_in)

            if spec.is_gdp:
                assert isinstance(block.mixer, PreparedGDP)
                mixer_out = block.mixer(
                    mixer_in,
                    encoded_bases=None if mixer_mx is None else mixer_mx.bases,
                )
            else:
                assert isinstance(block.mixer, PreparedSparseMQA)
                mixer_out = block.mixer(
                    mixer_in,
                    encoded_bases=None if mixer_mx is None else mixer_mx.bases,
                )

            if spec.has_ffn:
                assert block.mixer_write_ffn_read is not None
                streams, (ffn_in, ffn_mx), _ = block.mixer_write_ffn_read(
                    streams,
                    mixer_out,
                    out_streams=streams,
                    out_1=None if block.ffn_emit_mxfp8 else scratch.ffn_in,
                    mxfp8_out_1=scratch.ffn_mx if block.ffn_emit_mxfp8 else None,
                )
                if block.ffn_emit_mxfp8:
                    assert ffn_mx is not None
                    ffn_source = scratch.ffn_in
                else:
                    assert ffn_in is not None
                    ffn_source = ffn_in
                if spec.is_dense_ffn:
                    assert block.dense_ffn is not None
                    local_ffn = block.dense_ffn(
                        ffn_source,
                        encoded_bases=None if ffn_mx is None else ffn_mx.bases,
                    )
                    end_update = (
                        local_ffn if block.dense_ffn_all_reduce is None else block.dense_ffn_all_reduce(local_ffn)
                    )
                    end_extra = None
                else:
                    assert block.moe is not None
                    shared_out = block.moe.run_shared(
                        ffn_source,
                        encoded_bases=None if ffn_mx is None else ffn_mx.bases,
                    )
                    if block.routed_task is not None:
                        assert side_inputs is not None and side_outputs is not None
                        block.routed_task.join(shared_out, side_inputs, side_outputs)
                        if block.moe.has_routed_collective:
                            routed_out = block.moe.finish_routed(side_outputs[0])
                        else:
                            routed_out = side_outputs[0]
                    end_update = routed_out
                    end_extra = shared_out
            else:
                end_update = mixer_out
                end_extra = None

            out_1_dst = scratch.final_hidden if idx == last_idx else scratch.mixer_in
            streams, (next_in, next_mx), next_second = block.end_write_next_read(
                streams,
                end_update,
                extra_update=end_extra,
                out_streams=streams,
                out_1=out_1_dst,
                mxfp8_out_1=scratch.mixer_mx if block.next_emit_mixer_mxfp8 else None,
                out_2=scratch.shortcut_in if block.next_has_shortcut else None,
            )
            assert next_in is not None
            mixer_in = next_in
            mixer_mx = next_mx
            shortcut_in = None if next_second is None else next_second[0]

        final_hidden = mixer_in
        if self.lm_head is None:
            return None, final_hidden
        if meta.logit_row_indices is not None:
            assert self._gather_compiled is not None
            launch_triton(
                _gather_rows_bf16_kernel,
                self._gather_compiled,
                (final_hidden, meta.logit_row_indices, scratch.selected_hidden),
                self._gather_grid,
                **self._gather_options,
            )
            logits = self.lm_head(scratch.selected_hidden)
        else:
            logits = self.lm_head(final_hidden)
        return logits, final_hidden

    def close(self) -> None:
        """Deregister side-stream closures so deleted decoders release pinned MoE and MQA tasks."""
        for block in self.blocks:
            if block.routed_task is not None:
                block.routed_task.close()
            if hasattr(block.mixer, "close"):
                block.mixer.close()

    def __call__(
        self,
        token_ids: torch.Tensor | None = None,
        *,
        metadata: Mistral5Metadata | None = None,
        gdp_records: GDPMultiLayerRecords | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Run embedding lookup followed by the 40-block backbone and optional FP32 ``lm_head``."""
        if metadata is not None and metadata is not self.metadata:
            raise ValueError("Bound PreparedMistral5Decoder uses the Mistral5Metadata bound at preparation")
        meta = self.metadata
        if token_ids is not None and token_ids is not meta.token_ids:
            meta.token_ids.copy_(token_ids)
        embed_out = self.embedding()
        return self.forward_embeddings(embed_out, metadata=meta, gdp_records=gdp_records)


__all__ = [
    "DecoderScratch",
    "DecoderWorkspaces",
    "Mistral5Metadata",
    "PreparedMistral5Decoder",
]
