# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qualified checkpoint, parameters, serving range, and memory costs of the Mistral 5 recipe."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import ClassVar

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.parameters import (
    MixedPrefillParameters,
    ParameterContext,
    ParameterGroup,
    ParameterScope,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    NativeDenseActivationsParameters,
    StreamOverlapParameters,
    mxfp8_packed_bytes,
)

# Replicated Pixtral vision front-end, norms, patch merger, and adapter bytes per rank.
_VISION_REPLICATED_BYTES = 67_674_112
# Tensor-parallel-sharded 30-layer Pixtral vision tower bytes across all ranks.
_VISION_SHARDED_BYTES = 3_271_557_120
# Per-request vision feature arena slot: 16,384 merged features * 3,072 hidden * BF16.
_VISION_SLOT_BYTES = 16_384 * 3_072 * 2
# Rough fixed overhead beyond resident weights, continuation rows, and KV pages (scratch, graphs, CUDA context).
_GRAPH_BYTES = 4 << 30
# Logical 64-token page bytes: 8 Sparse MQA FP8 KV + scale + DSA index planes (+ MTP BF16 KV + index when speculating).
_PLAIN_PAGE_BYTES = 337_920
_SPECULATIVE_PAGE_BYTES = 411_904
_VOCAB_SIZE = 262_144
_HIDDEN_SIZE = 3_072

_CHECKPOINT_REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
_CHECKPOINT_REVISION = "9cd610c3f4de49ebdaed5ca745acee74757713d6"
_STORED_BYTES = 63_283_851_710
# Sharded text backbone + MTP bytes; per-rank Pixtral vision weights (replicated front-end/adapter plus TP-sharded 30-layer tower) are tracked via RankCosts.vision_bytes.
_DEVICE_BYTES = 59_944_620_478
_DRAFT_BYTES = 1_878_470_656


def _nvfp4_draft_head_bytes(world_size: int) -> int:
    """Per-rank persistent NVFP4 draft head bytes (4-bit values, 128-padded swizzled E4M3 scales, FP32 gain)."""
    local_rows = _VOCAB_SIZE // world_size
    scale_rows = -(-local_rows // 128) * 128
    scale_cols = -(-(_HIDDEN_SIZE // 16) // 4) * 4
    return local_rows * (_HIDDEN_SIZE // 2) + scale_rows * scale_cols + 4


def _mxfp8_draft_head_bytes(world_size: int) -> int:
    """Per-rank persistent MXFP8 draft head bytes (E4M3 values plus row-major and MMA-swizzled UE8M0 scales)."""
    local_rows = _VOCAB_SIZE // world_size
    return mxfp8_packed_bytes(local_rows, _HIDDEN_SIZE)


def _draft_head_bytes(fmt: str, world_size: int) -> int:
    if fmt == "nvfp4":
        return _nvfp4_draft_head_bytes(world_size)
    if fmt == "mxfp8":
        return _mxfp8_draft_head_bytes(world_size)
    raise ValueError(f"unsupported Mistral 5 draft head quantization format: {fmt!r}")


def _vision_bytes(world_size: int) -> int:
    """Per-rank persistent Pixtral vision weights: replicated front-end/adapter plus TP-sharded 30-layer tower."""
    return _VISION_REPLICATED_BYTES + _VISION_SHARDED_BYTES // world_size


def _rank_costs(world_size: int, state_row_bytes: int, page_bytes: int) -> RankCosts:
    return RankCosts(
        state_row_bytes=state_row_bytes,
        page_bytes=page_bytes,
        graph_bytes=_GRAPH_BYTES,
        vision_bytes=_vision_bytes(world_size),
        vision_slot_bytes=_VISION_SLOT_BYTES,
    )


def _checkpoint(alias: str) -> Checkpoint:
    return Checkpoint(
        alias=alias,
        repository=_CHECKPOINT_REPO,
        revision=_CHECKPOINT_REVISION,
        architecture="Mistral5ForConditionalGeneration",
        stored_bytes=_STORED_BYTES,
        device_bytes=_DEVICE_BYTES,
        draft_bytes=_DRAFT_BYTES,
    )


_GDP_LAYERS = 32
_GDP_QKV_GATE_ROWS = 18_432
_GDP_OUT_COLS = 1_536


def _mxfp8_gdp_weight_savings(world_size: int) -> int:
    """Per-rank device bytes saved when quantizing all 32 GDP wqkv_gate and wo projections to MXFP8."""
    qkv_rows = _GDP_QKV_GATE_ROWS // world_size
    o_cols = _GDP_OUT_COLS // world_size
    qkv_bf16 = qkv_rows * _HIDDEN_SIZE * 2
    qkv_mx = mxfp8_packed_bytes(qkv_rows, _HIDDEN_SIZE)
    wo_bf16 = _HIDDEN_SIZE * o_cols * 2
    wo_mx = mxfp8_packed_bytes(_HIDDEN_SIZE, o_cols)
    return _GDP_LAYERS * ((qkv_bf16 - qkv_mx) + (wo_bf16 - wo_mx))


@dataclass(frozen=True)
class GDPQuantizationParameters(ParameterGroup):
    """Optional MXFP8 quantization for Mistral 5 Gated DeltaProduct linear projections."""

    default_group: ClassVar[str | None] = "advanced options"

    gdp_quantization: str | None = param(
        None,
        flag="--gdp-quantization",
        choices=("mxfp8",),
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="checkpoint precision",
        help="quantize GDP wqkv_gate and wo projections to MXFP8 while keeping w_decay_beta in BF16;"
        " saves ~1.71 GiB / world_size and accelerates decode and prefill",
        status_label=lambda v: f"GDP {v}" if v else None,
    )


@dataclass(frozen=True)
class Mistral5Parameters(RecipeParameters):
    """Preparation parameters for Mistral 5 (NemoChonk Nano)."""

    mixed_prefill: MixedPrefillParameters = MixedPrefillParameters()
    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("nvfp4", "mxfp8"),
        draft_head_help_extra=(
            "adds ~432 MiB / world_size (NVFP4) or ~816 MiB / world_size (MXFP8) per rank "
            "(~216 MiB or ~408 MiB/rank at TP2)"
        ),
    )
    gdp_quantization: GDPQuantizationParameters = GDPQuantizationParameters()

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        fmt = self.draft_quantization.draft_head_quantization
        if (
            fmt is not None
            and self.speculation is not None
            and self.speculation.draft_tokens > 0
            and context.world_size is not None
        ):
            weights_bytes += _draft_head_bytes(fmt, context.world_size)
        if self.gdp_quantization.gdp_quantization == "mxfp8" and context.world_size is not None:
            weights_bytes -= _mxfp8_gdp_weight_savings(context.world_size)
        return weights_bytes


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    from .bootstrap import PreparationConfig, prepare as prepare_model, prepare_rank

    if plan.world_size not in (1, 2, 4):
        raise ValueError("Mistral 5 preparation requires one, two, or four GPUs")
    if plan.world_size == 1 and ranks is not None:
        raise ValueError("single-rank Mistral 5 preparation does not use a multi-host rendezvous")
    config = PreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
    )
    if plan.world_size == 1:
        return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)
    from ignition.preparation.rank_group import prepare_group

    return prepare_group(
        snapshot,
        config,
        prepare_rank,
        progress=progress,
        core_storage=core_storage,
        ranks=ranks,
        checkpoint=plan.checkpoint,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="mistral5",
    served_model_name="NemoChonk-Nano-95B-A7B-Preview",
    prepare=prepare,
    usage=usage,
    # Sampling defaults verified against the model card:
    # https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview
    # (temperature=1.0, top_p=1.0, min_p=0.005; no author-published parameter ranges).
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        min_p=0.005,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
    ),
    checkpoints=(
        _checkpoint("nemochonk-nano"),
        _checkpoint("mistral5"),
    ),
    context=1_048_576,
    page_tokens=64,
    max_images=4,
    image_bytes=_VISION_SLOT_BYTES,
    verification_rows=0,
    # Reserve continuation memory for the supported eight-token verification capacity (max_draft_tokens=7).
    ranks=MappingProxyType(
        {
            1: _rank_costs(1, 36_471_552, _SPECULATIVE_PAGE_BYTES),
            2: _rank_costs(2, 18_481_920, _SPECULATIVE_PAGE_BYTES),
            4: _rank_costs(4, 9_487_104, _SPECULATIVE_PAGE_BYTES),
        }
    ),
    plain_ranks=MappingProxyType(
        {
            1: _rank_costs(1, 28_754_176, _PLAIN_PAGE_BYTES),
            2: _rank_costs(2, 14_549_248, _PLAIN_PAGE_BYTES),
            4: _rank_costs(4, 7_446_784, _PLAIN_PAGE_BYTES),
        }
    ),
    parameters=Mistral5Parameters(
        max_concurrency=8,
        max_concurrency_limit=16,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=3,
            max_draft_tokens=7,
            token_capacity=64,
        ),
        vision=VisionParameters(),
    ),
)

__all__ = [
    "Mistral5Parameters",
    "RECIPE",
    "prepare",
    "usage",
]
