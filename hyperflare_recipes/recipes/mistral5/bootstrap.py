# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare a Mistral 5 tensor-parallel rank before native Helios serving takes ownership."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch

from hyperflare_recipes.components import side_streams
from hyperflare_recipes.components.collectives import (
    DMA_PREFILL_TOKENS,
    PreparedAllGather,
    PreparedAllReduce,
    create_all_gather_runtime,
    create_all_reduce_runtime,
    create_prefill_dma_all_reduce_runtime,
    one_shot_all_reduce_tokens,
    prepare_sampling_broadcast,
)
from hyperflare_recipes.components.dense_epilogues import uses_quantized_dense_activation
from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
from hyperflare_recipes.components.grammar_delivery import (
    attach_recipe_grammar_delivery,
    resolve_grammar_delivery,
)
from hyperflare_recipes.components.maintenance import PreparedMaintenance as StateMaintenance
from hyperflare_recipes.components.mixed_batch import (
    PreparedMixedBatch,
    mixed_catalog_shapes,
    mixed_graph_name,
    mixed_sample_rows,
    mixed_token_capacity,
)
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.parallel_draft import prepare_sampling_broadcasts
from hyperflare_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeRngState,
)
from hyperflare_recipes.components.token_state import PreparedTokenState
from hyperflare_recipes.components.vocabulary_logprobs import PreparedVocabularyParallelLogprobs
from hyperflare_recipes.components.vocabulary_sampling import (
    NORM_STATS_WORDS,
    PreparedVocabularyBlockVerification,
    PreparedVocabularySoftmax,
    sampling_policy_uses_filters,
    verification_summary_words,
)
from hyperflare_recipes.components.weights import DirectWeightLoader, transient_storage_context
from ignition.components.capacity import (
    batch_capacities,
    image_capacity,
    prefill_capacities,
    request_capacity,
    serving_modes,
    speculative_shapes,
    speculative_token_capacity,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.grammar_delivery import (
    publish_grammar_proposals,
    publish_single_token_grammar_proposals,
)
from ignition.components.sampling import ERROR, RUNNING, AdmissionBuffers, DeviceRequestState, PreparedSampling
from ignition.components.state import gather_rows, save_hidden
from ignition.components.state_transfer import PreparedStateTransfer, StateCommands
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.preparation.bootstrap import BasePreparationConfig, validate_host_topology
from ignition.preparation.capture import capture_forwards
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.rank_group import minimum_across_ranks
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .config import Mistral5Config
from .contract import prepare as prepare_contract
from .decoder import (
    DecoderScratch,
    DecoderWorkspaces,
    Mistral5Metadata,
    PreparedMistral5Decoder,
    decoder_gdp_gated_scratch_flags,
    decoder_weights_support_fused_w2_mxfp8,
)
from .frontend import CONTROL_TOKEN_IDS, VOCABULARY, prepare as prepare_frontend_settings, runtime_assets
from .gdp import GDPMultiLayerRecords, MixedGDPMetadata
from .mtp import MTPMetadata, MTPPool, PreparedMistral5MTP
from .pool import PAGE_TOKENS, Mistral5StatePool, continuation_layout, page_bytes
from .recipe import RECIPE, Mistral5Parameters
from .speculative_state import ConvSpeculativeState
from .tokenizer import convert_with_config
from .vision import (
    VISION_HIDDEN_SIZE,
    VISION_WEIGHT_PREFIXES,
    PixtralVisionSpec,
    PixtralVisionWeights,
    PreparedPixtralVisionEncoder,
    VisionMetadata,
    VisionScratch,
    build_pixtral_rotary_cache,
)
from .vision_state import FEATURES, HIDDEN, PATCH_CAPACITIES, PreparedVisionGeneration, VisionInputs
from .weights import Mistral5Weights, inspect_mistral5_checkpoint, validate_checkpoint_inventory

# Functional graph families compiled through ForwardCache; bound Mistral 5 backbone and MTP graphs
# capture directly into CUDA graphs without TorchDynamo tracing.
_COMPILED_KINDS = ("vision", "resume", "init", "restore", "snapshot")
_SIDE_STREAM_PURPOSE = "mistral5-shortcut-moe"


def _default_parameters() -> Mistral5Parameters:
    return replace(RECIPE.parameters, max_concurrency=4)


def _mixed_prompt_offset(batch: int, width: int) -> int:
    """16-row-aligned start index of the prompt slice after ``batch * width`` decode/verify rows."""
    return ((batch * width + 15) // 16) * 16


def _mixed_decoder_tokens(batch: int, width: int, prefill: int) -> int:
    """Internal Mistral 5 decoder token capacity for disjoint decode/verify and prompt slices."""
    return _mixed_prompt_offset(batch, width) + prefill


def _sample_rows(config: PreparationConfig, slots: int) -> int:
    """Return max logit/sampling row count across decode, resume, speculative, and mixed rounds."""
    mixed_max = max((mixed_sample_rows(b, w) for _, b, w, _ in getattr(config, "mixed_shapes", ())), default=0)
    if not config.mtp:
        return max(slots, mixed_max)
    return max(slots, mixed_max, max((b * w for b, w in config.speculative_shapes), default=slots))


def _max_absorb_tokens(config: PreparationConfig, slots: int) -> int:
    """Return max accepted tokens absorbed by MTP in one speculative decode round."""
    return max((b * w for b, w in config.speculative_shapes if w > 1), default=slots)


def _decode_batch_capacities(config: PreparationConfig, slots: int) -> tuple[int, ...]:
    """Return sorted distinct batch sizes that run MTP draft proposals."""
    batches = {b for b, w in config.speculative_shapes if w > 1}
    batches.update(b for enabled, b, w, _ in getattr(config, "mixed_shapes", ()) if enabled and w > 1)
    return tuple(sorted(batches)) if batches else (slots,)


def _absorb_capacities(config: PreparationConfig, slots: int) -> tuple[int, ...]:
    """Return sorted distinct token counts absorbed by MTP across prefill, speculative, and mixed graphs."""
    caps = set(config.prefill_capacities)
    caps.update(b * w for b, w in config.speculative_shapes)
    for enabled, b, w, p in getattr(config, "mixed_shapes", ()):
        if enabled:
            caps.add(b * w)
            caps.add(p)
    return tuple(sorted(caps)) if caps else (slots,)


def _uses_vocabulary_parallel_sampling(config: PreparationConfig, world_size: int) -> bool:
    """True when tensor-parallel speculative rounds sample directly from sharded FP32 logits."""
    return bool(config.mtp and world_size > 1)


def _vocabulary_gather_rows(config: PreparationConfig, slots: int, *, world_size: int) -> int:
    """Return max rows gathered over the full-vocabulary channel (prefill/decode/resume/mixed vs speculative)."""
    if _uses_vocabulary_parallel_sampling(config, world_size):
        return max(
            slots,
            max((b + 1 for _, b, w, _ in getattr(config, "mixed_shapes", ()) if w == 1), default=slots),
        )
    return _sample_rows(config, slots)


def _sampling_summary_columns(world_size: int, max_width: int) -> int:
    """Return BF16 column count for the sharded vocabulary softmax/verification summary channel."""
    return 2 * verification_summary_words(max_width) * world_size


def _logprob_summary_columns(world_size: int) -> int:
    """Return BF16 column count for the sharded vocabulary parallel logprobs summary channel."""
    return 512 * world_size


def _speculative_sampling_collectives(
    config: PreparationConfig,
    *,
    slots: int,
    world_size: int,
    group,
    device: torch.device,
    coordinator,
    collective,
    ipc,
    cleanup: _RankCleanup | None = None,
) -> tuple[object | None, object | None]:
    """Allocate compact summary gather channels for sharded speculative sampling and logprobs."""
    if group is None or not _uses_vocabulary_parallel_sampling(config, world_size):
        return None, None
    if coordinator is not None and coordinator.spans_hosts:
        return collective, collective
    sample_rows = _sample_rows(config, slots)
    max_width = max((width for _, width in config.speculative_shapes), default=1)
    sampling_collective = create_all_gather_runtime(
        group,
        device,
        max_rows=sample_rows,
        columns=_sampling_summary_columns(world_size, max_width),
        ipc=ipc,
    )
    if cleanup is not None:
        cleanup.collectives.append(sampling_collective)
    logprob_collective = create_all_gather_runtime(
        group,
        device,
        max_rows=sample_rows,
        columns=_logprob_summary_columns(world_size),
        ipc=ipc,
    )
    if cleanup is not None:
        cleanup.collectives.append(logprob_collective)
    return sampling_collective, logprob_collective


def _uses_prefill_dma(config: PreparationConfig) -> bool:
    """True when single-host prefill or mixed chunks reach the PCIe DMA all-reduce threshold."""
    return max(config.prefill_chunk_size, getattr(config, "mixed_max_decoder_tokens", 0)) >= DMA_PREFILL_TOKENS


def _one_shot_all_reduce_tokens(
    config: PreparationConfig,
    slots: int,
    *,
    uses_prefill_dma: bool,
) -> int:
    """Return the token bound for the one-shot all-reduce channel."""
    sample_rows = _sample_rows(config, slots)
    max_absorb_tokens = _max_absorb_tokens(config, slots)
    mixed_one_shot = max(
        (
            _mixed_decoder_tokens(b, w, p)
            for _, b, w, p in getattr(config, "mixed_shapes", ())
            if not uses_prefill_dma or _mixed_decoder_tokens(b, w, p) < DMA_PREFILL_TOKENS
        ),
        default=0,
    )
    if uses_prefill_dma:
        return max(
            mixed_one_shot,
            one_shot_all_reduce_tokens(
                decode_tokens=sample_rows,
                prefill_capacities=config.prefill_capacities,
                dma_threshold=DMA_PREFILL_TOKENS,
                draft_tokens=max_absorb_tokens,
                extra_tokens=slots,
            ),
        )
    return max(config.prefill_chunk_size, sample_rows, max_absorb_tokens, slots, mixed_one_shot)


def _prefill_collective_runtime(tokens: int, collective, prefill_collective):
    """Route ``>= DMA_PREFILL_TOKENS`` prefill reductions over ``prefill_collective`` when available."""
    if prefill_collective is not None and tokens >= DMA_PREFILL_TOKENS:
        return prefill_collective
    return collective


def _vision_all_reduce_tokens(
    config: PreparationConfig,
    model_cfg: Mistral5Config,
) -> int:
    """Return the hidden-width row bound covering Pixtral vision reductions, or 0 when disabled."""
    if config.language_model_only:
        return 0
    vision_cfg = getattr(model_cfg, "vision", None)
    vision_hidden = VISION_HIDDEN_SIZE if vision_cfg is None else int(vision_cfg.hidden_size)
    return -(-(max(PATCH_CAPACITIES) * vision_hidden) // model_cfg.dim)


def _collective_runtimes(
    config: PreparationConfig,
    model_cfg: Mistral5Config,
    *,
    slots: int,
    world_size: int,
    group,
    device: torch.device,
    coordinator,
    core_storage,
    cleanup: _RankCleanup | None = None,
) -> tuple[object | None, object | None, object | None, object | None]:
    """Allocate hidden, prefill, vocabulary, and vision collectives for one Mistral 5 rank."""
    if group is None:
        return None, None, None, None
    ipc = None if core_storage is None else core_storage.peer_storage
    sample_rows = _sample_rows(config, slots)
    vocab_gather_rows = _vocabulary_gather_rows(config, slots, world_size=world_size)
    max_tokens = max(config.prefill_chunk_size, sample_rows, getattr(config, "mixed_max_decoder_tokens", 0))
    vision_tokens = _vision_all_reduce_tokens(config, model_cfg)
    if coordinator is not None and coordinator.spans_hosts:
        one_shot_tokens = _one_shot_all_reduce_tokens(config, slots, uses_prefill_dma=True)
        gather_bytes = max(
            vocab_gather_rows * (VOCABULARY // world_size) * 4,
            sample_rows * 256 * 4,
        )
        runtime = create_roce_runtime(
            group,
            device,
            max_tokens=one_shot_tokens,
            pipe_tokens=max(max_tokens, vision_tokens),
            hidden_size=model_cfg.dim,
            gather_bytes=gather_bytes,
            ring=config.roce_ring,
            ring_open=config.roce_chain,
            core_storage=core_storage,
        )
        if cleanup is not None:
            cleanup.collectives.append(runtime)
        vision_collective = None if config.language_model_only else runtime
        return runtime, runtime, runtime, vision_collective
    uses_prefill_dma = _uses_prefill_dma(config)
    dma_tokens = max(max_tokens if uses_prefill_dma else 0, vision_tokens)
    dma_collective = (
        create_prefill_dma_all_reduce_runtime(
            group,
            device,
            max_tokens=dma_tokens,
            hidden_size=model_cfg.dim,
            ipc=ipc,
        )
        if dma_tokens > 0
        else None
    )
    if cleanup is not None and dma_collective is not None:
        cleanup.collectives.append(dma_collective)
    prefill_collective = dma_collective if uses_prefill_dma else None
    vision_collective = dma_collective if vision_tokens > 0 else None
    one_shot_tokens = _one_shot_all_reduce_tokens(
        config,
        slots,
        uses_prefill_dma=prefill_collective is not None,
    )
    collective = create_all_reduce_runtime(
        group,
        device,
        max_tokens=one_shot_tokens,
        hidden_size=model_cfg.dim,
        ipc=ipc,
    )
    if cleanup is not None:
        cleanup.collectives.append(collective)
    # PreparedAllGather transports FP32 logits as two BF16 lanes per float32.
    vocabulary_collective = create_all_gather_runtime(
        group,
        device,
        max_rows=vocab_gather_rows,
        columns=(2 if model_cfg.unemb_logits_in_fp32 else 1) * VOCABULARY,
        ipc=ipc,
    )
    if cleanup is not None:
        cleanup.collectives.append(vocabulary_collective)
    return collective, prefill_collective, vocabulary_collective, vision_collective


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for one Mistral 5 single-rank or tensor-parallel rank group."""

    parameters: Mistral5Parameters = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = (0,)
    hosts: tuple[str, ...] | None = None
    pages: int | None = None
    minimum_pages: int | None = None

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def stream_overlap(self) -> bool:
        return self.parameters.stream_overlap.enabled

    @property
    def draft_head_quantization(self) -> str | None:
        return self.parameters.draft_quantization.draft_head_quantization

    @property
    def gdp_quantization(self) -> str | None:
        return self.parameters.gdp_quantization.gdp_quantization

    @property
    def mixed_prefill(self) -> bool:
        return self.parameters.mixed_prefill.enabled

    @property
    def mixed_shapes(self) -> tuple[tuple[bool, int, int, int], ...]:
        spec = self.parameters.speculation if self.mtp else None
        return mixed_catalog_shapes(
            self.parameters.mixed_prefill,
            max_concurrency=self.max_active,
            prefill_chunk=self.prefill_chunk_size,
            speculation=spec,
        )

    @property
    def mixed_max_tokens(self) -> int:
        return max((mixed_token_capacity(b, w, p) for _, b, w, p in self.mixed_shapes), default=0)

    @property
    def mixed_max_decoder_tokens(self) -> int:
        return max((_mixed_decoder_tokens(b, w, p) for _, b, w, p in self.mixed_shapes), default=0)

    @property
    def mtp(self) -> bool:
        return (
            self.parameters.speculation is not None
            and max(self.speculative_widths, default=1) > 1
        )

    @property
    def max_draft_tokens(self) -> int:
        if not self.mtp:
            return 0
        return max(self.speculative_widths) - 1

    @property
    def speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        if not self.mtp:
            return ()
        return speculative_shapes(
            self.max_active,
            self.speculative_widths,
            self.speculative_token_capacity,
        )

    @property
    def prefill_capacities(self) -> tuple[int, ...]:
        return prefill_capacities(self.prefill_chunk_size)

    @property
    def batch_capacities(self) -> tuple[int, ...]:
        return tuple(reversed(batch_capacities(self.max_active)))

    @property
    def request_capacity(self) -> int:
        return request_capacity(self.max_active)

    @property
    def page_tokens(self) -> int:
        return PAGE_TOKENS

    @property
    def page_capacity(self) -> int:
        if self.pages is not None:
            return self.pages
        return self.minimum_pages or (self.context // PAGE_TOKENS + int(self.mtp)) * self.max_active

    @property
    def preparation_pages(self) -> int:
        return min(self.page_capacity, 2 * self.request_capacity)

    @property
    def completion_token_capacity(self) -> int:
        return max((width for _, width in self.speculative_shapes), default=1) if self.mtp else 1

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, Mistral5Parameters):
            raise TypeError("Mistral 5 PreparationConfig requires Mistral5Parameters")
        if type(self.compile_decoder) is not bool or type(self.stream_overlap) is not bool:
            raise TypeError("compile_decoder and stream_overlap must be booleans")
        if self.gdp_quantization not in (None, "mxfp8"):
            raise ValueError(
                f"gdp_quantization must be None or 'mxfp8', got {self.gdp_quantization!r}"
            )
        if self.mtp_only and (not self.mtp or self.speculative_fixed_width == 1):
            raise ValueError("--mtp-only requires enabled MTP speculation with positive draft depth")
        if self.draft_head_quantization not in (None, "nvfp4", "mxfp8"):
            raise ValueError(
                f"draft_head_quantization must be None, 'nvfp4', or 'mxfp8', got {self.draft_head_quantization!r}"
            )
        if self.draft_head_quantization is not None and not self.mtp:
            raise ValueError("--draft-head-quantization requires enabled MTP speculation with positive draft depth")
        if self.mtp and max(self.speculative_widths) > 8:
            raise ValueError("Mistral 5 MTP verification supports at most seven draft tokens (width <= 8)")
        if self.speculative_fixed_width is not None and (
            type(self.speculative_fixed_width) is not int
            or self.speculative_fixed_width not in self.speculative_widths
        ):
            raise ValueError("fixed speculative width must belong to the configured widths")
        validate_host_topology(self.roce_ring, self.roce_chain, self.hosts)
        placements = tuple(zip(self.hosts or ("",) * len(self.devices), self.devices))
        if (
            not isinstance(self.devices, tuple)
            or len(self.devices) not in (1, 2, 4)
            or len(set(placements)) != len(self.devices)
            or (
                self.hosts is not None
                and (not isinstance(self.hosts, tuple) or len(self.hosts) != len(self.devices))
            )
            or any(type(d) is not int or d < 0 for d in self.devices)
        ):
            raise ValueError("Mistral 5 requires one, two, or four distinct CUDA devices")
        for name in ("context", "prefill_chunk_size", "max_active", "snapshot_budget_bytes", "headroom_bytes"):
            if type(getattr(self, name)) is not int:
                raise TypeError(f"{name} must be an integer")
        if not PAGE_TOKENS <= self.context <= 1_048_576 or self.context % PAGE_TOKENS:
            raise ValueError(f"Mistral 5 context must be {PAGE_TOKENS}-aligned in [{PAGE_TOKENS}, 1048576]")
        if not PAGE_TOKENS <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % PAGE_TOKENS:
            raise ValueError(f"prefill chunk size must be {PAGE_TOKENS}-aligned in [{PAGE_TOKENS}, context]")
        request_capacity(self.max_active)
        if type(self.language_model_only) is not bool:
            raise TypeError("language_model_only must be a boolean")
        if not self.language_model_only:
            image_capacity(self.max_active, self.image_concurrency)
        if self.pages is not None and (type(self.pages) is not int or not 0 < self.pages <= 2_147_483_647):
            raise ValueError("page capacity must be a positive signed 32-bit integer")
        if self.minimum_pages is not None and (
            type(self.minimum_pages) is not int
            or self.minimum_pages <= 0
            or (self.pages is not None and self.minimum_pages > self.pages)
        ):
            raise ValueError("minimum page capacity must be positive and at most the fixed page capacity")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")


@dataclass(frozen=True)
class BatchInputs:
    """Fixed-address device upload buffers matching Helios text-forward input contracts."""

    request_state_rows: torch.Tensor
    row_slot_ids: torch.Tensor
    row_generations: torch.Tensor
    live_rows: torch.Tensor
    query_lengths: torch.Tensor
    token_ids: torch.Tensor
    page_tables: torch.Tensor
    sample_enabled: torch.Tensor
    prefill_row: torch.Tensor | None = field(default=None, kw_only=True)
    steering_scales: torch.Tensor | None = field(default=None, kw_only=True)

    @classmethod
    def allocate(
        cls,
        tokens: int,
        blocks: int,
        device: torch.device,
        *,
        capacity: int = 4,
        mixed: bool = False,
    ) -> BatchInputs:
        if any(type(v) is not int or v <= 0 for v in (tokens, blocks)):
            raise ValueError("Mistral 5 upload capacities require positive token and page counts")
        return cls(
            torch.zeros((capacity, 8), dtype=torch.int64, device=device),
            torch.full((capacity,), -1, dtype=torch.int32, device=device),
            torch.zeros(capacity, dtype=torch.int64, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.zeros(capacity, dtype=torch.int32, device=device),
            torch.zeros(tokens, dtype=torch.int64, device=device),
            torch.full((capacity, blocks), -1, dtype=torch.int32, device=device),
            torch.zeros(capacity, dtype=torch.int32, device=device),
            prefill_row=torch.full((1,), -1, dtype=torch.int32, device=device) if mixed else None,
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            name: value
            for name in self.__dataclass_fields__
            if (value := getattr(self, name)) is not None
        }


@dataclass(frozen=True)
class _ResumeWeights:
    """Adapter exposing ``shard`` and ``head`` to shared ``PreparedResume``."""

    shard: TensorParallelShard
    head: torch.Tensor


class _Mistral5Maintenance:
    """Collective init, restore, and snapshot transitions with shifted MTP trailing pages."""

    def __init__(
        self,
        mode: str,
        requests: DeviceRequestState,
        pool: Mistral5StatePool,
        commands: StateCommands,
        inputs: BatchInputs,
        records: CompletionOutputs,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        *,
        runtime,
        coordinator,
        session,
        name: str,
        capacity: int,
        admission_buffers: AdmissionBuffers,
        draft_tables: torch.Tensor | None = None,
    ) -> None:
        self.pool = pool
        self.commands = commands
        self.tables = inputs.page_tables
        self.draft_tables = draft_tables
        self.requests = requests
        self.state_rows = inputs.request_state_rows
        transfer = PreparedStateTransfer(
            pool,
            commands,
            inputs.page_tables,
            pages=pool.target_partial_pages(),
            page_tokens=PAGE_TOKENS,
            state_rows=inputs.request_state_rows,
            requests=requests,
            trailing_pages=() if draft_tables is None else pool.draft_pages(),
            trailing_tables=draft_tables,
            excluded_regions=tuple(
                region.name
                for region in pool.layout.regions
                if draft_tables is None and region.name.startswith("mtp.")
            ),
        )
        if mode == "snapshot":
            slots, epochs, count = inputs.row_slot_ids, inputs.row_generations, inputs.live_rows
        else:
            slots = admission_buffers.admission_slots
            epochs = admission_buffers.admission_generations
            count = admission_buffers.admission_count
        self.state = StateMaintenance(
            mode,
            requests,
            transfer,
            slots,
            epochs,
            count,
            records,
            frame,
            sequence,
            world_size=1 if runtime is None else runtime.world_size,
            capacity=capacity,
            admission_buffers=admission_buffers,
        )
        self.state.prepare()
        self.validation = PreparedAllReduce(
            self.state.validation_input,
            self.state.validation_sum,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.validation",
        )
        self.state.functional()
        self.validation.functional(session=session)

    def __call__(self) -> None:
        validation, admission_errors = self.state.validate()
        totals = self.validation(validation)
        self.state.apply(totals, admission_errors=admission_errors)


class _Mistral5Batch:
    """Validate packed request submissions and populate bound ``Mistral5Metadata`` on GPU."""

    def __init__(
        self,
        inputs: BatchInputs,
        requests: DeviceRequestState,
        metadata: Mistral5Metadata,
        *,
        mode: str,
        shard: TensorParallelShard,
        pages: torch.Tensor,
        validate_prefill=None,
    ) -> None:
        if mode not in ("prefill", "decode"):
            raise ValueError(f"Mistral 5 batch mode must be 'prefill' or 'decode', got {mode!r}")
        rows = int(metadata.gdp.state_slot_ids.numel())
        tokens = int(metadata.token_ids.numel())
        if mode == "prefill" and rows != 1:
            raise ValueError("Mistral 5 prefill batches require exactly one sequence row")
        if mode == "decode" and tokens != rows:
            raise ValueError("Mistral 5 decode batches require one token per sequence row")
        self.inputs = inputs
        self.requests = requests
        self.metadata = metadata
        self.mode = mode
        self.shard = shard
        self.pages = pages
        self.rows = rows
        self.tokens = tokens
        self.capacity = requests.capacity
        self.blocks = int(inputs.page_tables.shape[1])
        self.validate_prefill = validate_prefill
        device = requests.generation.device
        self.token_ids_i64 = torch.zeros((tokens,), dtype=torch.int64, device=device)
        self.token_state = PreparedTokenState(
            requests,
            self.token_ids_i64,
            metadata.gdp.query_start_loc,
            inputs.row_slot_ids[:rows],
            inputs.row_generations[:rows],
            inputs.live_rows,
        )
        self.token_state.prepare()

    def _resident_rows(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, r = self.inputs, self.requests
        device = r.generation.device
        slots = b.row_slot_ids[: self.rows].long()
        safe_slots = slots.clamp(0, self.capacity - 1)
        row_ids = torch.arange(self.rows, device=device)
        resident = (row_ids < b.live_rows) & (slots >= 0) & (slots < self.capacity)
        resident &= b.row_generations[: self.rows] == r.generation[safe_slots]
        return slots, safe_slots, resident

    def present_rows(self) -> torch.Tensor:
        """Return per-row mask of resident RUNNING requests in the current submission."""
        _, safe_slots, resident = self._resident_rows()
        return resident & (self.requests.status[safe_slots] == RUNNING)

    def validate(self, *, draft_tables: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        b, r = self.inputs, self.requests
        device = r.generation.device
        slots, safe_slots, resident = self._resident_rows()
        slot_ids = torch.arange(self.capacity, device=device)
        block_ids = torch.arange(self.blocks, device=device)
        token_offsets = torch.arange(self.tokens, device=device)

        duplicate = ((slots[:, None] == slots[None, :]) & resident[:, None] & resident[None, :]).sum(1) > 1
        lengths = b.query_lengths[: self.rows] if self.mode == "prefill" else torch.ones_like(safe_slots)
        positions = r.consumed_tokens[safe_slots]
        ends = positions + lengths
        valid = ~duplicate & (b.live_rows <= self.rows) & (lengths > 0) & (lengths <= self.tokens)
        valid &= (positions >= 0) & (ends <= self.blocks * PAGE_TOKENS)
        pages = b.page_tables[safe_slots]
        valid &= (
            ((pages >= 0) & (pages < self.pages))
            | (block_ids >= (ends[:, None] + PAGE_TOKENS - 1) // PAGE_TOKENS)
        ).all(1)
        if draft_tables is not None and self.mode == "prefill":
            skip = (positions == 0).long()
            draft_length = (lengths - skip).clamp_min(0)
            draft_start = (positions - 1).clamp_min(0)
            draft_end = draft_start + draft_length
            valid &= draft_end <= draft_tables.shape[1] * PAGE_TOKENS
            draft_pages = draft_tables[safe_slots]
            valid &= (
                ((draft_pages >= 0) & (draft_pages < self.pages))
                | (block_ids >= (draft_end[:, None] + PAGE_TOKENS - 1) // PAGE_TOKENS)
            ).all(1)
        pending = r.pending_token[safe_slots]
        uploaded = b.token_ids[: self.tokens]
        if self.mode == "prefill":
            invalid_tokens = ((uploaded < 0) | (uploaded >= r.vocab_size)) & (token_offsets < lengths[0])
            valid &= (pending < 0) & ~invalid_tokens.any()
            if self.validate_prefill is not None:
                valid &= self.validate_prefill(uploaded, lengths)
        else:
            valid &= (pending >= 0) & (pending < r.vocab_size)
        present = resident & (r.status[safe_slots] == RUNNING)
        bad = present & ~valid
        bad_slots = ((slot_ids[:, None] == slots[None, :]) & bad[None, :]).any(1)
        present_slots = ((slot_ids[:, None] == slots[None, :]) & present[None, :]).any(1)
        validation_input = torch.zeros((1, max(8, 2 * self.capacity)), dtype=torch.bfloat16, device=device)
        validation_input[0, : self.capacity].copy_(bad_slots)
        validation_input[0, self.capacity : 2 * self.capacity].copy_(present_slots)
        return validation_input, present_slots

    def begin(
        self,
        validation_sum: torch.Tensor,
        present: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mark rejected slots and populate bound ``Mistral5Metadata``; returns ``(active, starts_pos, safe_slots)``."""
        participants = validation_sum[0, self.capacity : 2 * self.capacity]
        mismatch = (participants > 0) & (participants < self.shard.world_size)
        bad_slots = present & ((validation_sum[0, : self.capacity] > 0) | mismatch)
        self.requests.status.copy_(torch.where(bad_slots, ERROR, self.requests.status))
        self.requests.error_code.copy_(torch.where(bad_slots, 32, self.requests.error_code))

        self.token_state.gather()
        pending_tokens = self.token_state.pending_tokens
        positions = self.token_state.positions
        active_rows = self.token_state.active
        active = active_rows != 0
        b = self.inputs
        meta = self.metadata
        device = positions.device
        slots = b.row_slot_ids[: self.rows].long()
        safe_slots = slots.clamp(0, self.capacity - 1)
        state_rows = b.request_state_rows[safe_slots, 0]

        if self.mode == "prefill":
            length = torch.where(active, b.query_lengths[:1], 0).to(torch.int32)
            start_pos = positions[0]
            is_fresh = start_pos == 0
            meta.gdp.query_start_loc[0].zero_()
            meta.gdp.query_start_loc[1:].copy_(length)
            meta.gdp.state_slot_ids.copy_(torch.where(active, state_rows, -1))
            meta.gdp.state_is_fresh.copy_(is_fresh.view(1))
            meta.gdp.num_accepted_tokens.fill_(1)
            meta.gdp.initial_state_indices.copy_(torch.where(active & ~is_fresh.view(1), state_rows, 0))
            meta.gdp.final_state_indices.copy_(torch.where(active, state_rows, 0))
            meta.gdp.num_seqs.copy_(active.to(torch.int32))
            meta.gdp.num_tokens.copy_(length)

            meta.sparse_mqa.page_table.copy_(b.page_tables[safe_slots])
            offsets = torch.arange(self.tokens, dtype=torch.int64, device=device)
            live = offsets < length[0].long()
            pos = start_pos + offsets
            page_col = (pos // PAGE_TOKENS).clamp(0, self.blocks - 1)
            phys_page = meta.sparse_mqa.page_table[0].index_select(0, page_col).to(torch.int64)
            valid_pos = live & (phys_page >= 0)
            meta.sparse_mqa.request_ids.zero_()
            meta.sparse_mqa.positions.copy_(torch.where(valid_pos, pos, -1))
            meta.sparse_mqa.slots.copy_(
                torch.where(valid_pos, phys_page * PAGE_TOKENS + (pos % PAGE_TOKENS), -1)
            )
            meta.sparse_mqa.cache_lengths.copy_(torch.where(valid_pos, (pos + 1).to(torch.int32), 0))
            tok_i64 = torch.where(live, b.token_ids[: self.tokens], 0)
            self.token_ids_i64.copy_(tok_i64)
            meta.token_ids.copy_(tok_i64.to(torch.int32))
            if meta.logit_row_indices is not None:
                meta.logit_row_indices.copy_((length.long() - 1).clamp_min(0))
        else:
            lengths = active.to(torch.int32)
            ends = lengths.cumsum(0, dtype=torch.int32)
            starts = ends - lengths
            is_fresh = positions == 0
            meta.gdp.query_start_loc[0].zero_()
            meta.gdp.query_start_loc[1:].copy_(ends)
            meta.gdp.state_slot_ids.copy_(torch.where(active, state_rows, -1))
            meta.gdp.state_is_fresh.copy_(is_fresh)
            meta.gdp.num_accepted_tokens.fill_(1)
            meta.gdp.initial_state_indices.copy_(torch.where(active & ~is_fresh, state_rows, 0))
            meta.gdp.final_state_indices.copy_(torch.where(active, state_rows, 0))
            meta.gdp.num_seqs.copy_(b.live_rows.clamp(0, self.rows))
            meta.gdp.num_tokens.copy_(ends[-1:])

            meta.sparse_mqa.page_table.copy_(b.page_tables[safe_slots])
            offsets = torch.arange(self.tokens, dtype=torch.int32, device=device)
            row_idx = (offsets[:, None] >= ends[None, :]).sum(1).clamp_max(self.rows - 1)
            live = offsets < ends[-1]
            pos = positions[row_idx]
            page_col = (pos // PAGE_TOKENS).clamp(0, self.blocks - 1)
            phys_page = meta.sparse_mqa.page_table[row_idx, page_col].to(torch.int64)
            valid_pos = live & (phys_page >= 0)
            meta.sparse_mqa.token_page_table.copy_(meta.sparse_mqa.page_table[row_idx])
            meta.sparse_mqa.request_ids.copy_(row_idx.to(torch.int32))
            meta.sparse_mqa.positions.copy_(torch.where(valid_pos, pos, -1))
            meta.sparse_mqa.slots.copy_(
                torch.where(valid_pos, phys_page * PAGE_TOKENS + (pos % PAGE_TOKENS), -1)
            )
            meta.sparse_mqa.cache_lengths.copy_(torch.where(valid_pos, (pos + 1).to(torch.int32), 0))
            tok_i64 = torch.where(valid_pos, pending_tokens[row_idx], 0)
            self.token_ids_i64.copy_(tok_i64)
            meta.token_ids.copy_(tok_i64.to(torch.int32))
            if meta.logit_row_indices is not None:
                meta.logit_row_indices.copy_(starts.long().clamp(0, self.tokens - 1))

        return active, positions, safe_slots

    def finish(self) -> None:
        self.token_state.consume()


class _PreparedTextGeneration:
    """Execute validated Mistral 5 prefill or decode, commit token counters, and sample."""

    def __init__(
        self,
        decoder: PreparedMistral5Decoder,
        batch: _Mistral5Batch,
        pool: Mistral5StatePool,
        completion: CompletionOutputs,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        *,
        runtime,
        vocabulary_runtime,
        coordinator,
        session,
        name: str,
        vision_state: VisionState | None = None,
        grammar_delivery=None,
    ) -> None:
        self.decoder = decoder
        self.batch = batch
        self.pool = pool
        self.sequence = sequence
        self.vision_state = vision_state
        self.grammar_delivery = resolve_grammar_delivery(batch.requests, grammar_delivery)
        device = batch.requests.generation.device
        val_buf = torch.zeros((1, max(8, 2 * batch.capacity)), dtype=torch.bfloat16, device=device)
        self.validation = PreparedAllReduce(
            val_buf,
            torch.empty_like(val_buf),
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.validation",
        )
        self.validation.functional(session=session)
        assert decoder.scratch.logits is not None
        rows = batch.rows
        self.sampling = PreparedSampling(
            decoder.scratch.logits,
            batch.requests,
            batch.inputs.row_slot_ids[:rows],
            batch.inputs.row_generations[:rows],
            batch.inputs.live_rows,
            completion,
            frame,
            sequence,
            sample_enabled=batch.inputs.sample_enabled[:rows],
            grammar_delivery=False if self.grammar_delivery is None else self.grammar_delivery,
        )
        self.sampling.prepare()
        prepare_sampling_broadcast(
            self.sampling,
            runtime=vocabulary_runtime,
            session=session,
            coordinator=coordinator,
            name=f"{name}.sampling",
        )
        self.sampling.functional(session=session)

    def forward(
        self,
        *,
        draft_tables: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run forward + sampling; returns ``(final_hidden, active, start_positions, safe_slots)``."""
        validation_input, present = self.batch.validate(draft_tables=draft_tables)
        totals = self.validation(validation_input)
        active, start_positions, safe_slots = self.batch.begin(totals, present)
        embed_out = self.decoder.embedding()
        if self.vision_state is not None:
            self.vision_state.inject(self.batch.metadata, embed_out)
        logits, final_hidden = self.decoder.forward_embeddings(embed_out)
        assert logits is not None
        save_hidden(
            self.decoder.scratch.selected_hidden,
            self.pool.last_hidden,
            self.batch.metadata.gdp.final_state_indices,
            active.to(torch.int32),
        )
        self.batch.finish()
        if self.grammar_delivery is not None:
            publish_single_token_grammar_proposals(
                self.batch.requests,
                self.batch.inputs.row_slot_ids[: self.batch.rows],
                self.batch.inputs.row_generations[: self.batch.rows],
                self.batch.inputs.live_rows,
                self.sequence,
                grammar_delivery=self.grammar_delivery,
            )
        self.sampling.run(logits)
        return final_hidden, active, start_positions, safe_slots

    def __call__(self) -> None:
        self.forward()


class _PreparedMTPPrefill:
    """Run Mistral 5 text prefill and absorb shifted ``(token[t+1], hidden[t])`` pairs into MTP."""

    def __init__(
        self,
        generation: _PreparedTextGeneration,
        mtp: PreparedMistral5MTP,
        draft_tables: torch.Tensor,
    ) -> None:
        self.generation = generation
        self.mtp = mtp
        self.draft_tables = draft_tables
        self.tokens = generation.batch.tokens
        self.dim = generation.decoder.config.dim

    def __call__(self) -> None:
        g = self.generation
        b = g.batch
        device = b.requests.generation.device
        slot = b.inputs.row_slot_ids[:1].long().clamp(0, b.capacity - 1)
        previous = torch.empty((1, self.dim), dtype=torch.bfloat16, device=device)
        gather_rows(g.pool.last_hidden, b.inputs.request_state_rows[slot, 0], previous)

        final_hidden, active, start_positions, safe_slots = g.forward(draft_tables=self.draft_tables)
        before = start_positions[0]
        length = b.metadata.gdp.num_tokens[0].long()
        skip = (before == 0).long()
        draft_length = torch.where(active[0], (length - skip).clamp_min(0), 0)
        draft_start = (before - 1).clamp_min(0)

        rows_idx = torch.arange(self.tokens, dtype=torch.int64, device=device)
        src_idx = (rows_idx + skip).clamp_max(self.tokens - 1)
        shifted_tokens = b.token_ids_i64[src_idx]
        shifted_hidden = final_hidden[(src_idx - 1).clamp_min(0)]
        shifted_hidden = torch.where(((rows_idx == 0) & (before > 0))[:, None], previous, shifted_hidden)
        self.mtp.absorb_batch(
            shifted_tokens.unsqueeze(0),
            shifted_hidden.unsqueeze(0),
            start_positions=draft_start.view(1),
            counts=draft_length.view(1).to(torch.int32),
            page_tables=self.draft_tables[safe_slots],
        )


class _MTPCollectives:
    """Dispatch MTP all-reduce and vocabulary all-gather calls per prepared graph row capacity."""

    def __init__(
        self,
        *,
        dim_row_counts: tuple[int, ...],
        latent_row_counts: tuple[int, ...],
        vocab_row_counts: tuple[int, ...],
        dim: int,
        latent_dim: int,
        vocab_size: int,
        local_vocab: int,
        logits_dtype: torch.dtype,
        device: torch.device,
        runtime,
        prefill_runtime=None,
        vocabulary_runtime,
        coordinator,
        session,
        name: str,
        include_vocab_gather: bool = True,
    ) -> None:
        self._dim = dim
        self._latent_dim = latent_dim
        self._dim_ar: dict[int, PreparedAllReduce] = {}
        self._latent_ar: dict[int, PreparedAllReduce] = {}
        self._vocab_ag: dict[int, PreparedAllGather] = {}
        if runtime is not None and getattr(runtime, "world_size", 1) > 1:
            dim_rows = tuple(sorted(set(dim_row_counts)))
            if dim_rows:
                dim_src = torch.zeros((dim_rows[-1], dim), dtype=torch.bfloat16, device=device)
                dim_dst = torch.empty_like(dim_src)
                for rows in dim_rows:
                    ar_d = PreparedAllReduce(
                        dim_src[:rows],
                        dim_dst[:rows],
                        runtime=_prefill_collective_runtime(rows, runtime, prefill_runtime),
                        coordinator=coordinator,
                        session=session,
                        name=f"{name}.ar_dim_{rows}",
                    )
                    ar_d.functional(session=session)
                    self._dim_ar[rows] = ar_d

            latent_rows = tuple(sorted(set(latent_row_counts)))
            if latent_rows:
                lat_src = torch.zeros((latent_rows[-1], latent_dim), dtype=torch.bfloat16, device=device)
                lat_dst = torch.empty_like(lat_src)
                for rows in latent_rows:
                    ar_l = PreparedAllReduce(
                        lat_src[:rows],
                        lat_dst[:rows],
                        runtime=_prefill_collective_runtime(rows, runtime, prefill_runtime),
                        coordinator=coordinator,
                        session=session,
                        name=f"{name}.ar_latent_{rows}",
                    )
                    ar_l.functional(session=session)
                    self._latent_ar[rows] = ar_l

            if include_vocab_gather:
                vocab_rows = tuple(sorted(set(vocab_row_counts)))
                if vocab_rows:
                    local_logits = torch.zeros((vocab_rows[-1], local_vocab), dtype=logits_dtype, device=device)
                    full_logits = torch.zeros((vocab_rows[-1], vocab_size), dtype=logits_dtype, device=device)
                    for rows in vocab_rows:
                        ag = PreparedAllGather(
                            local_logits[:rows],
                            full_logits[:rows],
                            runtime=vocabulary_runtime,
                            coordinator=coordinator,
                            session=session,
                            name=f"{name}.vocab_ag_{rows}",
                        )
                        ag.functional(session=session)
                        self._vocab_ag[rows] = ag

    def all_reduce(self, tensor: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
        rows, cols = int(tensor.shape[0]), int(tensor.shape[1])
        table = self._dim_ar if cols == self._dim else self._latent_ar
        op = table.get(rows)
        if op is None:
            raise KeyError(f"no prepared MTP all-reduce for shape {(rows, cols)}")
        if out is not None:
            return op(tensor, out)
        reduced = op(tensor)
        tensor.copy_(reduced)
        return tensor

    def vocab_all_gather(self, local_logits: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        rows = int(local_logits.shape[0])
        op = self._vocab_ag.get(rows)
        if op is None:
            raise KeyError(f"no prepared MTP vocab all-gather for {rows} rows")
        return op(local_logits, out)


class _SpeculativeContext:
    """Shared device state and prepared MTP drafter owned across speculative rounds."""

    def __init__(
        self,
        weights: Mistral5Weights,
        pool: Mistral5StatePool,
        requests: DeviceRequestState,
        inputs: BatchInputs,
        *,
        workspaces: DecoderWorkspaces,
        completion: CompletionOutputs,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        session: RecordedPreparationSession,
        runtime,
        prefill_runtime=None,
        vocabulary_runtime,
        coordinator,
        sampling_runtime=None,
        logprob_runtime=None,
        max_prefill_tokens: int,
        decode_batch_capacities: tuple[int, ...],
        absorb_capacities: tuple[int, ...],
        max_verify_tokens: int,
        min_verify_tokens: int,
        max_draft_tokens: int,
        stream_overlap: bool,
    ) -> None:
        device = pool.backing.device
        blocks = int(inputs.page_tables.shape[1])
        self.weights = weights
        self.pool = pool
        self.requests = requests
        self.inputs = inputs
        self.workspaces = workspaces
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.session = session
        self.runtime = runtime
        self.prefill_runtime = prefill_runtime
        self.vocabulary_runtime = vocabulary_runtime
        self.sampling_runtime = sampling_runtime
        self.logprob_runtime = logprob_runtime
        self.vocabulary_parallel = sampling_runtime is not None and weights.shard.world_size > 1
        self.coordinator = coordinator
        self.max_width = int(max_draft_tokens) + 1
        self.stream_overlap = stream_overlap
        self.collectives = dict(
            runtime=runtime,
            vocabulary_runtime=vocabulary_runtime,
            coordinator=coordinator,
        )
        self.rng = SpeculativeRngState.allocate(device, capacity=requests.capacity)
        self.draft_tables = torch.full_like(inputs.page_tables, -1)
        self.draft_generation = torch.zeros_like(requests.generation)
        self.draft_offset = torch.zeros_like(requests.generation)

        mtp_view = pool.mtp()
        assert mtp_view.index_k_cache is not None
        self.mtp_pool = MTPPool.from_views(
            mtp_view.key_cache,
            mtp_view.value_cache,
            mtp_view.index_k_cache,
        )
        decode_caps = tuple(sorted(set(decode_batch_capacities)))
        absorb_caps = tuple(sorted(set(absorb_capacities)))
        max_decode_batch = decode_caps[-1]
        logits_dtype = torch.float32 if weights.config.unemb_logits_in_fp32 else torch.bfloat16
        self.mtp_collectives = (
            _MTPCollectives(
                dim_row_counts=tuple(sorted({*decode_caps, *absorb_caps, max_prefill_tokens})),
                latent_row_counts=decode_caps,
                vocab_row_counts=decode_caps,
                dim=weights.config.dim,
                latent_dim=weights.config.moe.expert_latent_dim,
                vocab_size=weights.config.vocab_size,
                local_vocab=weights.config.local_vocab_size(weights.shard),
                logits_dtype=logits_dtype,
                device=device,
                runtime=runtime,
                prefill_runtime=prefill_runtime,
                vocabulary_runtime=vocabulary_runtime,
                coordinator=coordinator,
                session=session,
                name="mistral5.mtp",
                include_vocab_gather=not self.vocabulary_parallel,
            )
            if weights.shard.world_size > 1
            else None
        )
        assert weights.mtp is not None
        draft_lm_head = weights.lm_head if weights.mtp.draft_head is None else weights.mtp.draft_head
        self.mtp = PreparedMistral5MTP(
            weights.config,
            weights.mtp,
            weights.embedding,
            draft_lm_head,
            self.mtp_pool,
            max_batch_size=max_decode_batch,
            max_prefill_tokens=max_prefill_tokens,
            decode_batch_capacities=decode_caps,
            absorb_capacities=absorb_caps,
            prefill_cache_only=True,
            max_pages_per_seq=blocks,
            default_depth=max(1, max_draft_tokens),
            shard=weights.shard,
            session=session,
            workspace=workspaces.main,
            all_reduce=None if self.mtp_collectives is None else self.mtp_collectives.all_reduce,
            vocab_all_gather=(
                None
                if self.mtp_collectives is None or self.vocabulary_parallel
                else self.mtp_collectives.vocab_all_gather
            ),
            prefill_compute_logits=False,
            name="mistral5.mtp",
        )
        self.conv_states_by_batch: dict[int, ConvSpeculativeState] = {}
        self._gdp_conv_views = tuple(state.conv_state for state in pool.gdp_states())
        weights_support_mxfp8 = decoder_weights_support_fused_w2_mxfp8(weights, device)
        verify_w2_mx = weights_support_mxfp8 and uses_quantized_dense_activation(
            max_verify_tokens,
            activation_mode="auto",
            session=session,
            device=device,
        )
        verify_all_fused = weights_support_mxfp8 and uses_quantized_dense_activation(
            min_verify_tokens,
            activation_mode="auto",
            session=session,
            device=device,
        )
        verify_gdp_mx, verify_gdp_bf16 = decoder_gdp_gated_scratch_flags(
            weights,
            min_verify_tokens,
            max_verify_tokens,
            activation_mode="auto",
            session=session,
            device=device,
        )
        self.shared_verify_scratch = DecoderScratch.allocate(
            max_verify_tokens,
            weights.config,
            device,
            world_size=weights.shard.world_size,
            logit_rows=max_verify_tokens,
            compute_logits=True,
            gather_logits=not self.vocabulary_parallel,
            allocate_w2_mx=verify_w2_mx,
            allocate_intermediate=not verify_all_fused,
            include_mxfp8_gdp_gated=verify_gdp_mx,
            include_bf16_gdp_gated=verify_gdp_bf16,
        )

    def verify_scratch_for(self, tokens: int) -> DecoderScratch:
        return self.shared_verify_scratch.rows(tokens, logit_rows=tokens)

    def run_mtp_draft_step(
        self,
        batch: int,
        tokens: torch.Tensor,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        page_tables: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one MTP decode step on the lane sized to ``batch`` without host syncs."""
        mtp = self.mtp
        d = mtp.decode_lane(batch)
        src_pages = int(page_tables.shape[1])
        meta = MTPMetadata.for_decode_batch(positions, page_tables, active_mask=active_mask)

        d.token_ids[:batch].copy_(tokens)
        d.input_hidden[:batch].copy_(hidden)
        d.metadata.positions[:batch].copy_(meta.positions)
        d.metadata.slot_mapping[:batch].copy_(meta.slot_mapping)
        d.metadata.cache_lengths[:batch].copy_(meta.cache_lengths)
        d.metadata.page_table[:batch, :src_pages].copy_(meta.page_table)
        if src_pages < d.max_pages:
            d.metadata.page_table[:batch, src_pages:].fill_(-1)
        if batch < d.rows:
            d.token_ids[batch:].zero_()
            d.input_hidden[batch:].zero_()
            d.metadata.positions[batch:].fill_(-1)
            d.metadata.slot_mapping[batch:].fill_(-1)
            d.metadata.cache_lengths[batch:].zero_()
            d.metadata.page_table[batch:].fill_(-1)

        d.run_full(compute_logits=True)
        assert d.logits is not None
        if not self.vocabulary_parallel and mtp.vocab_all_gather is not None:
            full_logits = mtp.vocab_all_gather(d.logits, mtp.full_logits_buffer(d.rows))
            return d.output_hidden[:batch].clone(), full_logits[:batch]
        return d.output_hidden[:batch].clone(), d.logits[:batch]

    def conv_state_for_batch(self, batch: int, max_width: int) -> ConvSpeculativeState:
        existing = self.conv_states_by_batch.get(batch)
        if existing is not None:
            return existing
        cfg = self.weights.config
        conv_dim = cfg.gdp.conv_dim // self.weights.shard.world_size
        state = ConvSpeculativeState(
            num_layers=cfg.num_gdp_blocks,
            max_seqs=batch,
            conv_dim=conv_dim,
            device=self.pool.backing.device,
            max_width=max(max_width, self.max_width),
            null_state_index=0,
            allocate_verify_inputs=False,
        )
        state.bind_conv_states(self._gdp_conv_views, index_dtype=torch.int64)
        self.conv_states_by_batch[batch] = state
        return state


def _register_gdp_commit_task(
    decoder: PreparedMistral5Decoder,
    gdp_meta,
    conv_state: ConvSpeculativeState,
    *,
    stream_overlap: bool,
    device: torch.device,
) -> side_streams.Task | None:
    """Register optional low-priority side-stream task for multi-layer GDP commit + conv rollback."""
    if not stream_overlap or device.type != "cuda":
        return None

    def _run_commit_and_rollback(
        inputs,
        _outputs,
        _dec=decoder,
        _gdp=gdp_meta,
        _conv=conv_state,
    ):
        emitted_in = inputs[0]
        _dec.commit_gdp_speculation(
            source_state_indices=_gdp.initial_state_indices,
            accepted_lens=emitted_in,
            num_seqs=_gdp.num_seqs,
            final_state_indices=_gdp.final_state_indices,
        )
        _conv.rollback_speculative_tail(
            _gdp.initial_state_indices,
            emitted_in,
            _gdp.num_seqs,
            final_state_indices=_gdp.final_state_indices,
        )

    return side_streams.register(_run_commit_and_rollback, "mistral5-spec-state", device, low_priority=True)


class _SpeculativeSamplingOps:
    """Shared TP-sharded or full-vocabulary MTP draft proposal, target verification, and commit."""

    def __init__(
        self,
        ctx: _SpeculativeContext,
        batch: int,
        width: int,
        name: str,
        *,
        slots: torch.Tensor,
        gens: torch.Tensor,
        live: torch.Tensor,
        limits: torch.Tensor,
        logits: torch.Tensor | None,
        local_logits: torch.Tensor | None,
        completion: CompletionOutputs,
        row_offsets: torch.Tensor | None = None,
        grammar_delivery: bool = True,
    ) -> None:
        self.ctx = ctx
        self.batch = batch
        self.width = width
        self.vocabulary_parallel = ctx.vocabulary_parallel
        device = ctx.pool.backing.device
        vocab = ctx.requests.vocab_size
        self.local_vocab = ctx.weights.config.local_vocab_size(ctx.weights.shard) if self.vocabulary_parallel else vocab

        drafts_example = torch.zeros((batch, width - 1), dtype=torch.int64, device=device)
        candidates_example = torch.zeros((batch, width), dtype=torch.int64, device=device)
        valid_example = torch.zeros((batch, width - 1), dtype=torch.bool, device=device)
        seed_example = torch.zeros((batch,), dtype=torch.int64, device=device)
        offset_example = torch.zeros((batch,), dtype=torch.int64, device=device)
        row_args = (ctx.requests, slots, gens, live)

        self.sharded_proposal: PreparedVocabularySoftmax | None = None
        self.sharded_logprobs: PreparedVocabularyParallelLogprobs | None = None
        self._has_raw_lse = False
        commit_extra = {} if grammar_delivery else {"grammar_delivery": False}
        if self.vocabulary_parallel:
            self.sampling_layouts: dict[str, dict[str, tuple[tuple[int, ...], torch.dtype]]] = {}
            assert local_logits is not None
            local_vocab = self.local_vocab
            start = ctx.weights.shard.rank * local_vocab
            logits_bw = local_logits.view(batch, width, local_vocab)
            probs_example = torch.zeros((batch, width - 1, local_vocab), dtype=torch.float32, device=device)
            draft_norm_stats_example = torch.zeros(
                (batch, width - 1, NORM_STATS_WORDS), dtype=torch.float32, device=device
            )
            target_probs_example = torch.empty((batch, width, local_vocab), dtype=torch.float32, device=device)
            target_valid_example = torch.empty((batch, width), dtype=torch.bool, device=device)
            target_norm_stats_example = torch.empty(
                (batch, width, NORM_STATS_WORDS), dtype=torch.float32, device=device
            )
            raw_lse_example = (
                torch.empty((batch, width), dtype=torch.float32, device=device)
                if completion.logprobs is not None
                else None
            )
            self._has_raw_lse = raw_lse_example is not None
            sharded_options = dict(
                start=start,
                runtime=ctx.sampling_runtime,
                session=ctx.session,
                coordinator=ctx.coordinator,
                token_limits=limits,
            )
            self.proposals: tuple[PreparedDraftDistribution, ...] = ()
            if width > 1:
                assert ctx.mtp._decode.logits is not None
                draft_logits_example = ctx.mtp._decode.logits[:batch, None, :].expand(batch, width - 1, -1)
                self.sharded_proposal = PreparedVocabularySoftmax(
                    draft_logits_example,
                    probs_example,
                    valid_example,
                    *row_args,
                    drafts_example,
                    seeds=seed_example,
                    offsets=offset_example,
                    tokens=drafts_example,
                    norm_stats=draft_norm_stats_example,
                    name=f"{name}.proposal",
                    **sharded_options,
                )
                self.sharded_proposal.prepare()
            eff_offsets = (
                row_offsets
                if grammar_delivery and getattr(ctx.requests, "grammar_delivery", None) is not None
                else None
            )
            self.target_dist = PreparedVocabularySoftmax(
                logits_bw,
                target_probs_example,
                target_valid_example,
                *row_args,
                drafts_example,
                apply_filters=sampling_policy_uses_filters(RECIPE.sampling_defaults),
                norm_stats=target_norm_stats_example,
                raw_lse=raw_lse_example,
                logprob_requested=completion.requested if raw_lse_example is not None else None,
                row_offsets=eff_offsets,
                name=f"{name}.target",
                **sharded_options,
            )
            self.target_dist.prepare()
            self.verify_op = PreparedVocabularyBlockVerification(
                probs_example,
                drafts_example,
                target_probs_example,
                *row_args,
                rng=ctx.rng,
                draft_valid=valid_example,
                target_valid=target_valid_example,
                draft_norm_stats=draft_norm_stats_example,
                target_norm_stats=target_norm_stats_example,
                name=f"{name}.verification",
                **sharded_options,
            )
            self.verify_op.prepare()
            self.sharded_logprobs = PreparedVocabularyParallelLogprobs(
                logits_bw,
                completion,
                *row_args[1:],
                ctx.frame,
                vocabulary=vocab,
                offset=start,
                runtime=ctx.logprob_runtime,
                session=ctx.session,
                coordinator=ctx.coordinator,
                name=f"{name}.logprobs",
                raw_lse=raw_lse_example,
            )
            self.commit_op = PreparedSpeculativeCommit(
                ctx.requests,
                self.verify_op.output,
                candidates_example,
                *row_args[1:],
                completion,
                ctx.frame,
                ctx.sequence,
                logprobs=self.sharded_logprobs,
                rng=ctx.rng,
                token_limits=limits,
                **commit_extra,
            )
            self.commit_op.prepare()
            if self.sharded_proposal is not None:
                self.sharded_proposal.functional(session=ctx.session)
            self.target_dist.functional(session=ctx.session)
            self.verify_op.functional(session=ctx.session)
            self.commit_op.functional(session=ctx.session)
        else:
            self.sampling_layouts = {
                "target": PreparedSpeculativeDistributions.scratch_layout(batch, width, vocab),
                "verify": PreparedStochasticVerification.scratch_layout(batch, width, vocab),
            }
            if width > 1:
                self.sampling_layouts["proposal"] = PreparedDraftDistribution.scratch_layout(batch, 1, vocab)

            draft_logits_example = torch.zeros((batch, 1, vocab), dtype=torch.float32, device=device)
            probs_example = torch.zeros((batch, width - 1, vocab), dtype=torch.float32, device=device)
            sampled_example = torch.zeros((batch,), dtype=torch.int64, device=device)
            sampling_scratch = self.allocate_scratch(device)

            assert logits is not None
            logits_bw = logits.view(batch, width, vocab)
            target_kwargs = (
                {"row_offsets": row_offsets}
                if grammar_delivery and row_offsets is not None
                else {"grammar_delivery": False}
            )
            self.target_dist = PreparedSpeculativeDistributions(
                logits_bw,
                *row_args,
                drafts_example,
                token_limits=limits,
                workspace=sampling_scratch["target"],
                **target_kwargs,
            )
            self.proposals = tuple(
                PreparedDraftDistribution(
                    draft_logits_example,
                    *row_args,
                    drafts_example,
                    prefix_offset=step,
                    seed=seed_example,
                    offset=offset_example,
                    sampled=sampled_example,
                    workspace=sampling_scratch["proposal"],
                )
                for step in range(width - 1)
            )
            self.target_dist.prepare()
            for proposal in self.proposals:
                proposal.prepare()
            self.verify_op = PreparedStochasticVerification(
                probs_example,
                drafts_example,
                self.target_dist.probabilities,
                *row_args,
                rng=ctx.rng,
                draft_valid=valid_example,
                target_valid=self.target_dist.valid,
                token_limits=limits,
                workspace=sampling_scratch["verify"],
            )
            self.verify_op.prepare()
            prepare_sampling_broadcasts(
                self.proposals,
                self.verify_op,
                collectives=ctx.collectives,
                session=ctx.session,
                name=name,
            )
            self.commit_op = PreparedSpeculativeCommit(
                ctx.requests,
                self.verify_op.output,
                candidates_example,
                slots,
                gens,
                live,
                completion,
                ctx.frame,
                ctx.sequence,
                logits=logits_bw,
                rng=ctx.rng,
                token_limits=limits,
                **commit_extra,
            )
            self.commit_op.prepare()
            self.target_dist.functional(session=ctx.session)
            for proposal in self.proposals:
                proposal.functional(session=ctx.session)
            self.verify_op.functional(session=ctx.session)
            self.commit_op.functional(session=ctx.session)

    def allocate_scratch(self, device: torch.device) -> dict[str, dict[str, torch.Tensor]]:
        return {
            role: {
                key: torch.empty(shape, dtype=dtype, device=device)
                for key, (shape, dtype) in layout.items()
            }
            for role, layout in self.sampling_layouts.items()
        }

    def propose(
        self,
        *,
        slots: torch.Tensor,
        safe: torch.Tensor,
        active: torch.Tensor,
        before: torch.Tensor,
        pending: torch.Tensor,
        limits: torch.Tensor,
        previous: torch.Tensor,
        scratch: dict[str, dict[str, torch.Tensor]],
    ):
        ctx = self.ctx
        b, w = self.batch, self.width
        vocab = ctx.requests.vocab_size
        device = slots.device
        slot_ids = torch.arange(ctx.requests.capacity, device=device)

        base_offset = torch.where(
            ctx.draft_generation[safe] == ctx.requests.generation[safe],
            ctx.draft_offset[safe],
            0,
        )
        seed = ctx.requests.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN
        drafts = torch.zeros((b, w - 1), dtype=torch.int64, device=device)
        probabilities = torch.zeros((b, w - 1, self.local_vocab), dtype=torch.float32, device=device)
        valid = torch.zeros((b, w - 1), dtype=torch.bool, device=device)
        draft_norm_stats = (
            torch.zeros((b, w - 1, NORM_STATS_WORDS), dtype=torch.float32, device=device)
            if self.vocabulary_parallel
            else None
        )
        gates = None
        if self.vocabulary_parallel and self.sharded_proposal is not None:
            gates = self.sharded_proposal.prepare_proposal_step_gates(limits, valid=valid, tokens=drafts)
        else:
            sampled = torch.zeros_like(before)

        draft_hidden = previous
        for step in range(w - 1):
            proposing = active & (step < limits - 1)
            raw_token = pending if step == 0 else drafts[:, step - 1]
            token = torch.where(proposing, raw_token, 0)
            draft_pos = before - 1 + step
            draft_hidden, draft_logits = ctx.run_mtp_draft_step(
                b,
                token,
                draft_hidden,
                draft_pos,
                ctx.draft_tables[safe],
                proposing,
            )
            if self.vocabulary_parallel:
                assert self.sharded_proposal is not None
                self.sharded_proposal.run_step(
                    step,
                    draft_logits[:, None, :].expand(b, w - 1, -1),
                    drafts,
                    seeds=seed,
                    offsets=base_offset,
                    tokens=drafts,
                    probabilities=probabilities,
                    valid=valid,
                    norm_stats=draft_norm_stats,
                    token_limits=limits,
                    step_gates=gates,
                )
            else:
                self.proposals[step].run(
                    scratch["proposal"],
                    draft_logits.view(b, 1, vocab),
                    candidates=drafts,
                    seed=seed,
                    offset=base_offset + 4 * step,
                    sampled=sampled,
                )
                probabilities[:, step].copy_(scratch["proposal"]["probabilities"][:, 0])
                drafts[:, step].copy_(sampled)
                valid[:, step].copy_(scratch["proposal"]["valid"][:, 0] & proposing)

        match = active[None, :] & (slots[None, :] == slot_ids[:, None])
        matched = match.any(1)
        base = torch.where(match, base_offset[None, :], 0).sum(1)
        ctx.draft_offset.copy_(torch.where(matched, base + 4 * (w - 1), ctx.draft_offset))
        ctx.draft_generation.copy_(torch.where(matched, ctx.requests.generation, ctx.draft_generation))
        candidates = torch.cat((pending[:, None], drafts), dim=1)
        return candidates, drafts, probabilities, valid, draft_norm_stats

    def verify_and_commit(
        self,
        verify_logits: torch.Tensor,
        *,
        candidates: torch.Tensor,
        drafts: torch.Tensor,
        probabilities: torch.Tensor,
        valid: torch.Tensor,
        draft_norm_stats: torch.Tensor | None,
        limits: torch.Tensor,
        scratch: dict[str, dict[str, torch.Tensor]],
        cu_i32: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, w = self.batch, self.width
        vocab = self.ctx.requests.vocab_size
        device = verify_logits.device
        gd = getattr(self.target_dist, "grammar_delivery", None)
        row_offset_kw = {"row_offsets": cu_i32} if (gd is not None and cu_i32 is not None) else {}
        if self.vocabulary_parallel:
            logits_bw = verify_logits.view(b, w, self.local_vocab)
            target_norm_stats = torch.empty((b, w, NORM_STATS_WORDS), dtype=torch.float32, device=device)
            raw_lse = torch.empty((b, w), dtype=torch.float32, device=device) if self._has_raw_lse else None
            target_probs, target_valid, _ = self.target_dist.run(
                logits_bw,
                drafts,
                norm_stats=target_norm_stats,
                token_limits=limits,
                raw_lse=raw_lse,
                **row_offset_kw,
            )
            acceptance = self.verify_op.run(
                probabilities,
                drafts,
                target_probs,
                valid,
                target_valid,
                token_limits=limits,
                draft_norm_stats=draft_norm_stats,
                target_norm_stats=target_norm_stats,
            )
            committed = self.commit_op(logits_bw, acceptance=acceptance, inputs=candidates, raw_lse=raw_lse)
        else:
            logits_bw = verify_logits.view(b, w, vocab)
            self.target_dist.run(scratch["target"], logits_bw, candidates=drafts, **row_offset_kw)
            acceptance = self.verify_op.run(
                scratch["verify"],
                probabilities,
                scratch["target"]["probabilities"],
                scratch["target"]["valid"],
                drafts=drafts,
                draft_valid=valid,
            )
            committed = self.commit_op(logits_bw, acceptance=acceptance, inputs=candidates)
        return committed.emitted_count.to(torch.int32)


class _PreparedSpeculativeRound:
    """Propose up to ``width - 1`` MTP drafts, verify with target backbone, and commit exact hybrid state."""

    def __init__(self, ctx: _SpeculativeContext, batch: int, width: int, name: str) -> None:
        self.ctx = ctx
        self.batch = batch
        self.width = width
        self.name = name
        self.vocabulary_parallel = ctx.vocabulary_parallel
        device = ctx.pool.backing.device
        blocks = int(ctx.inputs.page_tables.shape[1])
        cfg = ctx.weights.config

        self.gdp_records = GDPMultiLayerRecords.allocate(
            cfg.num_gdp_blocks,
            batch,
            cfg.local_gdp_v_heads(ctx.weights.shard),
            width,
            device,
            num_householder=cfg.gdp.num_householder,
            key_head_dim=cfg.gdp.qk_head_dim,
            value_head_dim=cfg.gdp.v_head_dim,
        )
        self.verify_metadata = Mistral5Metadata.allocate(
            batch * width,
            batch,
            blocks,
            device,
            logit_rows=batch * width,
        )
        verify_overlap = ctx.stream_overlap and (ctx.weights.shard.world_size > 1 or batch * width >= 16)
        self.verify_decoder = PreparedMistral5Decoder(
            ctx.weights,
            ctx.pool,
            self.verify_metadata,
            mode="verify",
            session=ctx.session,
            workspace=ctx.workspaces.main,
            moe_workspace=ctx.workspaces.moe if verify_overlap else ctx.workspaces.main,
            scratch=ctx.verify_scratch_for(batch * width),
            name=f"{name}.target",
            stream_overlap=verify_overlap,
            max_width=width,
            gdp_records=self.gdp_records,
            gather_logits=not self.vocabulary_parallel,
            runtime=ctx.runtime,
            vocabulary_runtime=ctx.vocabulary_runtime,
            coordinator=ctx.coordinator,
        )
        self.conv_state = ctx.conv_state_for_batch(batch, width)
        self.validate_meta = Mistral5Metadata.allocate(batch, batch, blocks, device)
        self.validator = _Mistral5Batch(
            ctx.inputs,
            ctx.requests,
            self.validate_meta,
            mode="decode",
            shard=ctx.weights.shard,
            pages=ctx.pool.memory_capacity[1:],
        )
        val_buf = torch.zeros((1, max(8, 2 * ctx.requests.capacity)), dtype=torch.bfloat16, device=device)
        self.validation = PreparedAllReduce(
            val_buf,
            torch.empty_like(val_buf),
            runtime=ctx.runtime,
            coordinator=ctx.coordinator,
            session=ctx.session,
            name=f"{name}.validation",
        )
        self.validation.functional(session=ctx.session)
        self.ops = _SpeculativeSamplingOps(
            ctx,
            batch,
            width,
            name,
            slots=ctx.inputs.row_slot_ids[:batch],
            gens=ctx.inputs.row_generations[:batch],
            live=ctx.inputs.live_rows,
            limits=ctx.inputs.query_lengths[:batch],
            logits=self.verify_decoder.scratch.logits,
            local_logits=self.verify_decoder.scratch.local_logits,
            completion=ctx.completion,
            row_offsets=self.verify_metadata.gdp.query_start_loc[:batch],
            grammar_delivery=True,
        )
        self.commit_task = _register_gdp_commit_task(
            self.verify_decoder,
            self.verify_metadata.gdp,
            self.conv_state,
            stream_overlap=ctx.stream_overlap,
            device=device,
        )

    def close(self) -> None:
        """Deregister post-verify side-stream task."""
        if self.commit_task is not None:
            self.commit_task.close()
            self.commit_task = None

    def _populate_verify_metadata(
        self,
        safe_slots: torch.Tensor,
        limits: torch.Tensor,
        active: torch.Tensor,
        before: torch.Tensor,
        candidates: torch.Tensor,
    ) -> None:
        ctx = self.ctx
        b, w = self.batch, self.width
        blocks = int(ctx.inputs.page_tables.shape[1])
        device = safe_slots.device
        meta = self.verify_metadata

        lengths = torch.where(active, limits, 0).to(torch.int32)
        ends = lengths.cumsum(0, dtype=torch.int32)
        starts = ends - lengths
        state_rows = ctx.inputs.request_state_rows[safe_slots, 0]
        is_fresh = before == 0

        meta.gdp.query_start_loc[0].zero_()
        meta.gdp.query_start_loc[1:].copy_(ends)
        meta.gdp.state_slot_ids.copy_(torch.where(active, state_rows, -1))
        meta.gdp.state_is_fresh.copy_(is_fresh)
        meta.gdp.num_accepted_tokens.fill_(1)
        meta.gdp.initial_state_indices.copy_(torch.where(active & ~is_fresh, state_rows, 0))
        meta.gdp.final_state_indices.copy_(torch.where(active, state_rows, 0))
        meta.gdp.num_seqs.copy_(ctx.inputs.live_rows.clamp(0, b))
        meta.gdp.num_tokens.copy_(ends[-1:])

        meta.sparse_mqa.page_table.copy_(ctx.inputs.page_tables[safe_slots])
        offsets = torch.arange(b * w, dtype=torch.int32, device=device)
        row_idx = (offsets[:, None] >= ends[None, :]).sum(1).clamp_max(b - 1)
        col_idx = (offsets - starts[row_idx]).long()
        live = offsets < ends[-1]
        pos = before[row_idx] + col_idx
        page_col = (pos // PAGE_TOKENS).clamp(0, blocks - 1)
        phys_page = meta.sparse_mqa.page_table[row_idx, page_col].to(torch.int64)
        valid_pos = live & (phys_page >= 0)

        meta.sparse_mqa.token_page_table.copy_(meta.sparse_mqa.page_table[row_idx])
        meta.sparse_mqa.request_ids.copy_(row_idx.to(torch.int32))
        meta.sparse_mqa.positions.copy_(torch.where(valid_pos, pos, -1))
        meta.sparse_mqa.slots.copy_(
            torch.where(valid_pos, phys_page * PAGE_TOKENS + (pos % PAGE_TOKENS), -1)
        )
        meta.sparse_mqa.cache_lengths.copy_(torch.where(valid_pos, (pos + 1).to(torch.int32), 0))

        flat_src = (row_idx.long() * w + col_idx).clamp(0, b * w - 1)
        tok_i64 = torch.where(valid_pos, candidates.reshape(-1)[flat_src], 0)
        meta.token_ids.copy_(tok_i64.to(torch.int32))
        assert meta.logit_row_indices is not None
        cols = torch.arange(w, dtype=torch.int64, device=device)
        meta.logit_row_indices.copy_((starts[:, None].long() + cols).clamp(0, b * w - 1).reshape(-1))

    def _validate_round(
        self,
        slots: torch.Tensor,
        safe: torch.Tensor,
        limits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Validate speculative widths, target page tables, and shifted draft tables for active rows only."""
        ctx = self.ctx
        w = self.width
        device = safe.device
        validation, present = self.validator.validate()
        present_row = self.validator.present_rows()
        before_req = ctx.requests.consumed_tokens[safe]
        end = before_req + limits
        bad = (limits < 1) | (limits > w) | (end > ctx.inputs.page_tables.shape[1] * PAGE_TOKENS)
        pages = ctx.inputs.page_tables[safe]
        block_ids = torch.arange(pages.shape[1], device=device)
        required = block_ids < (end[:, None] + PAGE_TOKENS - 1) // PAGE_TOKENS
        bad |= (required & ((pages < 0) | (pages >= self.validator.pages))).any(1)
        draft_start = (before_req - 1).clamp_min(0)
        draft_end = draft_start + limits
        bad |= draft_end > ctx.draft_tables.shape[1] * PAGE_TOKENS
        draft_pages = ctx.draft_tables[safe]
        draft_required = block_ids < (draft_end[:, None] + PAGE_TOKENS - 1) // PAGE_TOKENS
        bad |= (draft_required & ((draft_pages < 0) | (draft_pages >= self.validator.pages))).any(1)
        bad = present_row & bad
        slot_ids = torch.arange(ctx.requests.capacity, device=device)
        bad_slots = ((slot_ids[:, None] == slots[None, :]) & bad[None, :]).any(1)
        validation[0, : ctx.requests.capacity].add_(bad_slots)
        return validation, present

    def __call__(self) -> None:
        ctx = self.ctx
        b, w = self.batch, self.width
        dim = ctx.weights.config.dim
        device = ctx.inputs.token_ids.device

        scratch = self.ops.allocate_scratch(device)
        slots = ctx.inputs.row_slot_ids[:b].long()
        safe = slots.clamp(0, ctx.requests.capacity - 1)
        limits = ctx.inputs.query_lengths[:b]

        validation, present = self._validate_round(slots, safe, limits)
        totals = self.validation(validation)
        active, _, _ = self.validator.begin(totals, present)
        before = ctx.requests.consumed_tokens[safe]
        pending = ctx.requests.pending_token[safe]

        previous = torch.empty((b, dim), dtype=torch.bfloat16, device=device)
        state_rows = ctx.inputs.request_state_rows[safe, 0]
        gather_rows(ctx.pool.last_hidden, state_rows, previous)

        candidates, drafts, probabilities, valid, draft_norm_stats = self.ops.propose(
            slots=slots,
            safe=safe,
            active=active,
            before=before,
            pending=pending,
            limits=limits,
            previous=previous,
            scratch=scratch,
        )
        self._populate_verify_metadata(safe, limits, active, before, candidates)

        gd = getattr(self.ops.target_dist, "grammar_delivery", None)
        cu_i32 = self.verify_metadata.gdp.query_start_loc[:b]
        if gd is not None:
            row_counts = self.verify_metadata.gdp.query_start_loc[1 : b + 1] - cu_i32
            publish_grammar_proposals(
                ctx.inputs.row_slot_ids[:b],
                ctx.inputs.row_generations[:b],
                cu_i32,
                row_counts,
                ctx.inputs.live_rows,
                self.verify_metadata.gdp.num_tokens,
                drafts,
                ctx.requests.generation,
                ctx.requests.status,
                gd.last_commit_seq,
                gd.last_emitted_count,
                gd.last_emitted_tokens,
                gd.mailbox.device_view,
                ctx.sequence,
            )

        self.conv_state.snapshot_history(
            self.verify_metadata.gdp.initial_state_indices,
            self.verify_metadata.gdp.num_seqs,
        )
        verify_logits, _ = self.verify_decoder()
        assert verify_logits is not None
        emitted = self.ops.verify_and_commit(
            verify_logits,
            candidates=candidates,
            drafts=drafts,
            probabilities=probabilities,
            valid=valid,
            draft_norm_stats=draft_norm_stats,
            limits=limits,
            scratch=scratch,
            cu_i32=cu_i32,
        )

        commit_inputs: list[torch.Tensor] | None = None
        commit_outputs: list[torch.Tensor] | None = None
        if self.commit_task is not None:
            gdp0 = ctx.pool.gdp_states()[0]
            commit_inputs = [
                emitted,
                self.verify_metadata.gdp.initial_state_indices,
                self.verify_metadata.gdp.final_state_indices,
                self.verify_metadata.gdp.num_seqs,
            ]
            commit_outputs = [gdp0.recurrent_state]
            self.commit_task.launch(verify_logits, commit_inputs, commit_outputs)
        else:
            self.verify_decoder.commit_gdp_speculation(
                source_state_indices=self.verify_metadata.gdp.initial_state_indices,
                accepted_lens=emitted,
                num_seqs=self.verify_metadata.gdp.num_seqs,
                final_state_indices=self.verify_metadata.gdp.final_state_indices,
            )
            self.conv_state.rollback_speculative_tail(
                self.verify_metadata.gdp.initial_state_indices,
                emitted,
                self.verify_metadata.gdp.num_seqs,
                final_state_indices=self.verify_metadata.gdp.final_state_indices,
            )

        hidden_bw = self.verify_decoder.scratch.selected_hidden.view(b, w, dim)
        row_arange = torch.arange(b, device=device)
        last_hidden = hidden_bw[row_arange, (emitted - 1).clamp_min(0).long()]
        save_hidden(
            last_hidden,
            ctx.pool.last_hidden,
            torch.where(emitted > 0, state_rows, 0),
            (emitted > 0).to(torch.int32),
        )

        context_bw = torch.cat((previous[:, None, :], hidden_bw[:, :-1, :]), dim=1)
        ctx.mtp.absorb_batch(
            candidates,
            context_bw,
            start_positions=(before - 1).clamp_min(0),
            counts=emitted,
            page_tables=ctx.draft_tables[safe],
        )
        if self.commit_task is not None:
            assert commit_inputs is not None and commit_outputs is not None
            self.commit_task.join(ctx.mtp.pool.key_cache, commit_inputs, commit_outputs)


def _inject_mixed_vision(
    vision_state: VisionState | None,
    prompt_vision_indices: torch.Tensor | None,
    prompt_embed: torch.Tensor,
) -> None:
    """Inject visual features into the contiguous prompt slice of mixed embeddings."""
    if vision_state is None or prompt_vision_indices is None:
        return
    slot = vision_state.feature_slot.long().clamp(0, vision_state.arena.shape[0] - 1)
    indices = prompt_vision_indices.long().clamp(0, vision_state.arena.shape[1] - 1)
    visual = (
        (prompt_vision_indices >= 0)
        & (prompt_vision_indices < vision_state.arena.shape[1])
        & (vision_state.feature_slot >= 0)
        & (vision_state.feature_slot < vision_state.arena.shape[0])
    )
    prompt_embed.copy_(torch.where(visual[:, None], vision_state.arena[slot, indices], prompt_embed))


def _absorb_prompt_to_mtp(
    mtp: PreparedMistral5MTP,
    draft_tables: torch.Tensor,
    *,
    prompt_safe_slot: torch.Tensor,
    prompt_tokens: torch.Tensor,
    prompt_final_hidden: torch.Tensor,
    prompt_previous: torch.Tensor,
    prompt_active: torch.Tensor,
    start_pos: torch.Tensor,
    length: torch.Tensor,
) -> None:
    """Absorb shifted ``(token[t+1], hidden[t])`` prompt pairs into MTP KV/index caches."""
    prefill = int(prompt_tokens.numel())
    device = prompt_tokens.device
    skip = (start_pos == 0).long()
    draft_length = torch.where(prompt_active, (length - skip).clamp_min(0), 0)
    draft_start = (start_pos - 1).clamp_min(0)

    rows_idx = torch.arange(prefill, dtype=torch.int64, device=device)
    src_idx = (rows_idx + skip).clamp_max(prefill - 1)
    shifted_tokens = prompt_tokens[src_idx]
    shifted_hidden = prompt_final_hidden[(src_idx - 1).clamp_min(0)]
    shifted_hidden = torch.where(((rows_idx == 0) & (start_pos > 0))[:, None], prompt_previous, shifted_hidden)
    mtp.absorb_batch(
        shifted_tokens.unsqueeze(0),
        shifted_hidden.unsqueeze(0),
        start_positions=draft_start.view(1),
        counts=draft_length.view(1).to(torch.int32),
        page_tables=draft_tables[prompt_safe_slot],
    )


def _validate_mixed_draft_tables(
    validation: torch.Tensor,
    *,
    split,
    requests: DeviceRequestState,
    draft_tables: torch.Tensor,
    pages: torch.Tensor,
    batch: int,
    width: int,
) -> None:
    """Mark prompt or decode slots invalid when required shifted draft KV pages are missing."""
    device = requests.generation.device
    capacity = requests.capacity
    slot_ids = torch.arange(capacity, device=device)
    block_ids = torch.arange(draft_tables.shape[1], device=device)

    p_slots = split.prompt_inputs.row_slot_ids[:1].long()
    p_safe = p_slots.clamp(0, capacity - 1)
    p_pos = requests.consumed_tokens[p_safe]
    p_len = split.prompt_inputs.query_lengths[:1].long()
    p_skip = (p_pos == 0).long()
    p_draft_len = (p_len - p_skip).clamp_min(0)
    p_draft_start = (p_pos - 1).clamp_min(0)
    p_draft_end = p_draft_start + p_draft_len
    p_pages = draft_tables[p_safe]
    p_bad = (p_draft_end > draft_tables.shape[1] * PAGE_TOKENS) | (
        (block_ids < (p_draft_end[:, None] + PAGE_TOKENS - 1) // PAGE_TOKENS)
        & ((p_pages < 0) | (p_pages >= pages))
    ).any(1)
    p_bad_slots = split.prompt_present & ((slot_ids[:, None] == p_slots[None, :]) & p_bad[None, :]).any(1)

    d_slots = split.decode_inputs.row_slot_ids[:batch].long()
    d_safe = d_slots.clamp(0, capacity - 1)
    d_pos = requests.consumed_tokens[d_safe]
    d_lim = split.decode_inputs.query_lengths[:batch].long() if width > 1 else torch.ones_like(d_safe)
    d_draft_start = (d_pos - 1).clamp_min(0)
    d_draft_end = d_draft_start + d_lim
    d_pages = draft_tables[d_safe]
    d_bad = (d_draft_end > draft_tables.shape[1] * PAGE_TOKENS) | (
        (block_ids < (d_draft_end[:, None] + PAGE_TOKENS - 1) // PAGE_TOKENS)
        & ((d_pages < 0) | (d_pages >= pages))
    ).any(1)
    d_rows = torch.arange(batch, device=device)
    d_present = (
        (d_rows < split.decode_inputs.live_rows)
        & (d_slots >= 0)
        & (d_slots < capacity)
        & (split.decode_inputs.row_generations[:batch] == requests.generation[d_safe])
        & (requests.status[d_safe] == RUNNING)
    )
    d_bad_slots = ((slot_ids[:, None] == d_slots[None, :]) & (d_present & d_bad)[None, :]).any(1)
    validation[0, :capacity].add_(p_bad_slots | d_bad_slots)


def _populate_mixed_metadata(
    meta: Mistral5Metadata,
    *,
    prompt_meta,
    decode_active: torch.Tensor,
    decode_limits: torch.Tensor,
    decode_before: torch.Tensor,
    decode_state_rows: torch.Tensor,
    decode_pages: torch.Tensor,
    decode_candidates: torch.Tensor,
    decode_live_rows: torch.Tensor,
    width: int,
) -> None:
    """Populate bound mixed ``Mistral5Metadata`` with disjoint decode/verify and prompt slices."""
    assert isinstance(meta.gdp, MixedGDPMetadata)
    device = meta.token_ids.device
    batch = int(decode_active.numel())
    decode_cap = meta.gdp.decode_tokens
    prompt_offset = meta.gdp.prompt_offset
    prefill = meta.gdp.prompt_tokens
    total_tokens = meta.gdp.total_tokens
    blocks = int(meta.sparse_mqa.page_table.shape[1])

    d_lengths = torch.where(decode_active, decode_limits, 0).to(torch.int32)
    d_ends = d_lengths.cumsum(0, dtype=torch.int32)
    d_starts = d_ends - d_lengths
    d_is_fresh = decode_before == 0

    meta.gdp.decode.query_start_loc[0].zero_()
    meta.gdp.decode.query_start_loc[1:].copy_(d_ends)
    meta.gdp.decode.state_slot_ids.copy_(torch.where(decode_active, decode_state_rows, -1))
    meta.gdp.decode.state_is_fresh.copy_(d_is_fresh)
    meta.gdp.decode.num_accepted_tokens.fill_(1)
    meta.gdp.decode.initial_state_indices.copy_(torch.where(decode_active & ~d_is_fresh, decode_state_rows, 0))
    meta.gdp.decode.final_state_indices.copy_(torch.where(decode_active, decode_state_rows, 0))
    meta.gdp.decode.num_seqs.copy_(decode_live_rows.clamp(0, batch))
    meta.gdp.decode.num_tokens.copy_(d_ends[-1:])

    p_len = prompt_meta.lengths[:1].to(torch.int32)
    p_active = p_len > 0
    p_start = prompt_meta.starts[0]
    p_fresh = p_start == 0
    p_state = prompt_meta.state_rows[:1]

    meta.gdp.prompt.query_start_loc[0].zero_()
    meta.gdp.prompt.query_start_loc[1:].copy_(p_len)
    meta.gdp.prompt.state_slot_ids.copy_(torch.where(p_active, p_state, -1))
    meta.gdp.prompt.state_is_fresh.copy_(p_fresh.view(1))
    meta.gdp.prompt.num_accepted_tokens.fill_(1)
    meta.gdp.prompt.initial_state_indices.copy_(torch.where(p_active & ~p_fresh.view(1), p_state, 0))
    meta.gdp.prompt.final_state_indices.copy_(torch.where(p_active, p_state, 0))
    meta.gdp.prompt.num_seqs.copy_(p_active.to(torch.int32))
    meta.gdp.prompt.num_tokens.copy_(p_len)
    meta.gdp.live_tokens.copy_(torch.where(p_active, prompt_offset + p_len, d_ends[-1:]))

    meta.sparse_mqa.page_table[:batch].copy_(decode_pages)
    meta.sparse_mqa.page_table[batch : batch + 1].copy_(prompt_meta.page_table[:1])

    d_offsets = torch.arange(decode_cap, dtype=torch.int32, device=device)
    d_row = (d_offsets[:, None] >= d_ends[None, :]).sum(1).clamp_max(batch - 1)
    d_col = (d_offsets - d_starts[d_row]).long()
    d_live = d_offsets < d_ends[-1]
    d_pos = decode_before[d_row] + d_col
    d_page_col = (d_pos // PAGE_TOKENS).clamp(0, blocks - 1)
    d_phys = meta.sparse_mqa.page_table[d_row, d_page_col].to(torch.int64)
    d_valid = d_live & (d_phys >= 0)

    meta.sparse_mqa.token_page_table.copy_(meta.sparse_mqa.page_table[d_row])
    meta.sparse_mqa.request_ids[:decode_cap].copy_(d_row.to(torch.int32))
    meta.sparse_mqa.positions[:decode_cap].copy_(torch.where(d_valid, d_pos, -1))
    meta.sparse_mqa.slots[:decode_cap].copy_(
        torch.where(d_valid, d_phys * PAGE_TOKENS + (d_pos % PAGE_TOKENS), -1)
    )
    meta.sparse_mqa.cache_lengths[:decode_cap].copy_(torch.where(d_valid, (d_pos + 1).to(torch.int32), 0))
    flat_src = (d_row.long() * width + d_col).clamp(0, batch * width - 1)
    meta.token_ids[:decode_cap].copy_(
        torch.where(d_valid, decode_candidates.reshape(-1)[flat_src], 0).to(torch.int32)
    )

    if prompt_offset > decode_cap:
        meta.sparse_mqa.request_ids[decode_cap:prompt_offset].zero_()
        meta.sparse_mqa.positions[decode_cap:prompt_offset].fill_(-1)
        meta.sparse_mqa.slots[decode_cap:prompt_offset].fill_(-1)
        meta.sparse_mqa.cache_lengths[decode_cap:prompt_offset].zero_()
        meta.token_ids[decode_cap:prompt_offset].zero_()

    p_offsets = torch.arange(prefill, dtype=torch.int64, device=device)
    p_live = p_offsets < p_len[0].long()
    p_pos = p_start + p_offsets
    p_page_col = (p_pos // PAGE_TOKENS).clamp(0, blocks - 1)
    p_phys = meta.sparse_mqa.page_table[batch].index_select(0, p_page_col).to(torch.int64)
    p_valid = p_live & (p_phys >= 0)

    meta.sparse_mqa.request_ids[prompt_offset:].fill_(batch)
    meta.sparse_mqa.positions[prompt_offset:].copy_(torch.where(p_valid, p_pos, -1))
    meta.sparse_mqa.slots[prompt_offset:].copy_(
        torch.where(p_valid, p_phys * PAGE_TOKENS + (p_pos % PAGE_TOKENS), -1)
    )
    meta.sparse_mqa.cache_lengths[prompt_offset:].copy_(torch.where(p_valid, (p_pos + 1).to(torch.int32), 0))
    meta.token_ids[prompt_offset:].copy_(torch.where(p_valid, prompt_meta.token_ids[:prefill], 0).to(torch.int32))

    assert meta.logit_row_indices is not None
    cols = torch.arange(width, dtype=torch.int64, device=device)
    decode_logit_idx = (d_starts[:, None].long() + cols).clamp(0, decode_cap - 1).reshape(-1)
    prompt_logit_idx = (prompt_offset + (p_len[0].long() - 1).clamp_min(0)).clamp(0, total_tokens - 1).reshape(1)
    meta.logit_row_indices[: batch * width].copy_(decode_logit_idx)
    meta.logit_row_indices[batch * width :].copy_(prompt_logit_idx)


class _PreparedMixedTextGeneration:
    """Width-1 Mistral 5 ``MIXED`` forward combining one prompt chunk with up to ``B - 1`` decode rows."""

    def __init__(
        self,
        decoder: PreparedMistral5Decoder,
        mixed_batch: PreparedMixedBatch,
        pool: Mistral5StatePool,
        completion: CompletionOutputs,
        prompt_completion: CompletionOutputs,
        decode_completion: CompletionOutputs,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        *,
        runtime,
        vocabulary_runtime,
        coordinator,
        session,
        name: str,
        vision_state: VisionState | None = None,
    ) -> None:
        self.decoder = decoder
        self.mixed_batch = mixed_batch
        self.pool = pool
        self.completion = completion
        self.prompt_completion = prompt_completion
        self.decode_completion = decode_completion
        self.frame = frame
        self.sequence = sequence
        self.vision_state = vision_state
        self.batch = mixed_batch.batch
        self.prefill = mixed_batch.prefill
        device = mixed_batch.requests.generation.device
        b = self.batch

        self.validation = PreparedAllReduce(
            mixed_batch.validation_input,
            mixed_batch.validation_sum,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.validation",
        )
        self.validation.functional(session=session)
        self.mixed_batch.functional()

        self._d_slots = torch.full((b,), -1, dtype=torch.int32, device=device)
        self._d_gens = torch.zeros((b,), dtype=torch.int64, device=device)
        self._d_live = torch.zeros((1,), dtype=torch.int32, device=device)
        self._d_sample = torch.zeros((b,), dtype=torch.int32, device=device)

        self._p_slots = torch.full((1,), -1, dtype=torch.int32, device=device)
        self._p_gens = torch.zeros((1,), dtype=torch.int64, device=device)
        self._p_live = torch.zeros((1,), dtype=torch.int32, device=device)
        self._p_sample = torch.zeros((1,), dtype=torch.int32, device=device)

        assert decoder.scratch.logits is not None
        self.decode_sampler = PreparedSampling(
            decoder.scratch.logits[:b],
            mixed_batch.requests,
            self._d_slots,
            self._d_gens,
            self._d_live,
            decode_completion,
            frame,
            sequence,
            sample_enabled=self._d_sample,
            grammar_delivery=False,
        )
        self.prompt_sampler = PreparedSampling(
            decoder.scratch.logits[b:],
            mixed_batch.requests,
            self._p_slots,
            self._p_gens,
            self._p_live,
            prompt_completion,
            frame,
            sequence,
            sample_enabled=self._p_sample,
            grammar_delivery=False,
        )
        self.decode_sampler.prepare()
        self.prompt_sampler.prepare()
        prepare_sampling_broadcast(
            self.decode_sampler,
            runtime=vocabulary_runtime,
            session=session,
            coordinator=coordinator,
            name=f"{name}.decode.sampling",
        )
        prepare_sampling_broadcast(
            self.prompt_sampler,
            runtime=vocabulary_runtime,
            session=session,
            coordinator=coordinator,
            name=f"{name}.prompt.sampling",
        )
        self.decode_sampler.functional(session=session)
        self.prompt_sampler.functional(session=session)

    def forward(
        self,
        *,
        mtp: PreparedMistral5MTP | None = None,
        draft_tables: torch.Tensor | None = None,
    ) -> None:
        b = self.batch
        dim = self.decoder.config.dim
        requests = self.mixed_batch.requests
        device = requests.generation.device
        meta = self.decoder.metadata
        assert isinstance(meta.gdp, MixedGDPMetadata)

        split, validation = self.mixed_batch.validate()
        if draft_tables is not None:
            _validate_mixed_draft_tables(
                validation,
                split=split,
                requests=requests,
                draft_tables=draft_tables,
                pages=self.pool.memory_capacity[1:],
                batch=b,
                width=1,
            )
        totals = self.validation(validation)
        prompt_meta, decode_meta = self.mixed_batch.begin_roles(totals, split=split)

        p_in = split.prompt_inputs
        d_in = split.decode_inputs
        self._p_slots.copy_(p_in.row_slot_ids[:1])
        self._p_gens.copy_(p_in.row_generations[:1])
        self._p_live.copy_(p_in.live_rows)
        self._p_sample.copy_(p_in.sample_enabled[:1])

        self._d_slots.copy_(d_in.row_slot_ids[:b])
        self._d_gens.copy_(d_in.row_generations[:b])
        self._d_live.copy_(d_in.live_rows)
        self._d_sample.copy_(d_in.sample_enabled[:b])

        d_slots = d_in.row_slot_ids[:b].long()
        d_safe = d_slots.clamp(0, requests.capacity - 1)
        d_active = decode_meta.lengths > 0
        d_before = requests.consumed_tokens[d_safe]
        d_pending = requests.pending_token[d_safe]
        d_state_rows = d_in.request_state_rows[d_safe, 0]
        d_pages = d_in.page_tables[d_safe]

        p_safe = p_in.row_slot_ids[:1].long().clamp(0, requests.capacity - 1)
        p_active = prompt_meta.lengths[:1] > 0

        prompt_previous: torch.Tensor | None = None
        decode_previous: torch.Tensor | None = None
        if mtp is not None:
            prompt_previous = torch.empty((1, dim), dtype=torch.bfloat16, device=device)
            gather_rows(
                self.pool.last_hidden,
                torch.where(p_active, prompt_meta.state_rows[:1], 0),
                prompt_previous,
            )
            decode_previous = torch.empty((b, dim), dtype=torch.bfloat16, device=device)
            gather_rows(
                self.pool.last_hidden,
                torch.where(d_active, d_state_rows, 0),
                decode_previous,
            )

        _populate_mixed_metadata(
            meta,
            prompt_meta=prompt_meta,
            decode_active=d_active,
            decode_limits=d_active.to(torch.int32),
            decode_before=d_before,
            decode_state_rows=d_state_rows,
            decode_pages=d_pages,
            decode_candidates=d_pending[:, None],
            decode_live_rows=d_in.live_rows,
            width=1,
        )

        embed_out = self.decoder.embedding()
        p_off = meta.gdp.prompt_offset
        _inject_mixed_vision(
            self.vision_state,
            split.prompt_vision_indices,
            embed_out[p_off : p_off + self.prefill],
        )
        logits, final_hidden = self.decoder.forward_embeddings(embed_out)
        assert logits is not None

        save_hidden(
            self.decoder.scratch.selected_hidden[:b],
            self.pool.last_hidden,
            torch.where(d_active, d_state_rows, 0),
            d_active.to(torch.int32),
        )
        save_hidden(
            self.decoder.scratch.selected_hidden[b:],
            self.pool.last_hidden,
            torch.where(p_active, prompt_meta.state_rows[:1], 0),
            p_active.to(torch.int32),
        )
        self.mixed_batch.finish(prompt_meta, decode_meta, split=split)

        self.decode_sampler.run(logits[:b])
        self.prompt_sampler.run(logits[b:])
        self.completion.merge(
            self.prompt_completion,
            self.decode_completion,
            p_in.row_slot_ids[0],
            self.frame,
        )

        if mtp is not None:
            assert draft_tables is not None and prompt_previous is not None and decode_previous is not None
            _absorb_prompt_to_mtp(
                mtp,
                draft_tables,
                prompt_safe_slot=p_safe,
                prompt_tokens=prompt_meta.token_ids[: self.prefill],
                prompt_final_hidden=final_hidden[p_off : p_off + self.prefill],
                prompt_previous=prompt_previous,
                prompt_active=p_active[0],
                start_pos=prompt_meta.starts[0],
                length=prompt_meta.lengths[0].long(),
            )
            mtp.absorb_batch(
                d_pending[:, None],
                decode_previous[:, None, :],
                start_positions=(d_before - 1).clamp_min(0),
                counts=d_active.to(torch.int32),
                page_tables=draft_tables[d_safe],
            )

    def __call__(self) -> None:
        self.forward()


class _PreparedMixedMTPGeneration:
    """Wrap width-1 mixed text generation with shifted MTP KV absorption."""

    def __init__(
        self,
        generation: _PreparedMixedTextGeneration,
        mtp: PreparedMistral5MTP,
        draft_tables: torch.Tensor,
    ) -> None:
        self.generation = generation
        self.mtp = mtp
        self.draft_tables = draft_tables

    def __call__(self) -> None:
        self.generation.forward(mtp=self.mtp, draft_tables=self.draft_tables)


class _PreparedMixedSpeculativeRound:
    """Combine one prompt chunk with ``B - 1`` MTP speculative draft/verify/commit lanes."""

    def __init__(
        self,
        ctx: _SpeculativeContext,
        batch: int,
        width: int,
        prefill: int,
        name: str,
        *,
        decoder_scratch: DecoderScratch,
        prompt_completion: CompletionOutputs,
        decode_completion: CompletionOutputs,
        runtime,
        vision_state: VisionState | None = None,
    ) -> None:
        if width <= 1:
            raise ValueError("_PreparedMixedSpeculativeRound requires width > 1")
        self.ctx = ctx
        self.batch = batch
        self.width = width
        self.prefill = prefill
        self.name = name
        self.prompt_completion = prompt_completion
        self.decode_completion = decode_completion
        self.vision_state = vision_state
        self.vocabulary_parallel = ctx.vocabulary_parallel
        device = ctx.pool.backing.device
        blocks = int(ctx.inputs.page_tables.shape[1])
        vocab = ctx.requests.vocab_size
        cfg = ctx.weights.config

        self.gdp_records = GDPMultiLayerRecords.allocate(
            cfg.num_gdp_blocks,
            batch,
            cfg.local_gdp_v_heads(ctx.weights.shard),
            width,
            device,
            num_householder=cfg.gdp.num_householder,
            key_head_dim=cfg.gdp.qk_head_dim,
            value_head_dim=cfg.gdp.v_head_dim,
        )
        self.verify_metadata = Mistral5Metadata.allocate_mixed(
            decode_seqs=batch,
            decode_tokens=batch * width,
            prompt_offset=_mixed_prompt_offset(batch, width),
            prompt_tokens=prefill,
            max_pages_per_seq=blocks,
            device=device,
            logit_rows=mixed_sample_rows(batch, width),
        )
        mixed_overlap = ctx.stream_overlap and ctx.weights.shard.world_size > 1
        self.verify_decoder = PreparedMistral5Decoder(
            ctx.weights,
            ctx.pool,
            self.verify_metadata,
            mode="mixed_verify",
            session=ctx.session,
            workspace=ctx.workspaces.main,
            moe_workspace=ctx.workspaces.moe if mixed_overlap else ctx.workspaces.main,
            scratch=decoder_scratch,
            name=f"{name}.target",
            stream_overlap=mixed_overlap,
            max_width=width,
            gdp_records=self.gdp_records,
            gather_logits=not self.vocabulary_parallel,
            runtime=runtime,
            vocabulary_runtime=ctx.vocabulary_runtime,
            coordinator=ctx.coordinator,
        )
        self.conv_state = ctx.conv_state_for_batch(batch, width)
        self.mixed_batch = PreparedMixedBatch(
            ctx.inputs,
            ctx.requests,
            batch=batch,
            width=width,
            prefill=prefill,
            blocks=blocks,
            shard=ctx.weights.shard,
            pool=ctx.pool,
            vision_state=vision_state,
            build_partitions=False,
            page_tokens=PAGE_TOKENS,
        )
        self.validation = PreparedAllReduce(
            self.mixed_batch.validation_input,
            self.mixed_batch.validation_sum,
            runtime=ctx.runtime,
            coordinator=ctx.coordinator,
            session=ctx.session,
            name=f"{name}.validation",
        )
        self.validation.functional(session=ctx.session)
        self.mixed_batch.functional()

        self._d_slots = torch.full((batch,), -1, dtype=torch.int32, device=device)
        self._d_gens = torch.zeros((batch,), dtype=torch.int64, device=device)
        self._d_live = torch.zeros((1,), dtype=torch.int32, device=device)
        self._d_limits = torch.zeros((batch,), dtype=torch.int32, device=device)

        self._p_slots = torch.full((1,), -1, dtype=torch.int32, device=device)
        self._p_gens = torch.zeros((1,), dtype=torch.int64, device=device)
        self._p_live = torch.zeros((1,), dtype=torch.int32, device=device)
        self._p_sample = torch.zeros((1,), dtype=torch.int32, device=device)

        self.prompt_gather: PreparedAllGather | None = None
        if self.vocabulary_parallel:
            assert self.verify_decoder.scratch.local_logits is not None
            decode_logits_ex = None
            decode_local_ex = self.verify_decoder.scratch.local_logits[: batch * width]
            local_prompt = self.verify_decoder.scratch.local_logits[batch * width :]
            prompt_logits_ex = torch.zeros((1, vocab), dtype=local_prompt.dtype, device=device)
            self.prompt_gather = PreparedAllGather(
                local_prompt,
                prompt_logits_ex,
                runtime=ctx.vocabulary_runtime,
                coordinator=ctx.coordinator,
                session=ctx.session,
                name=f"{name}.prompt.vocab_ag",
            )
            self.prompt_gather.functional(session=ctx.session)
        else:
            assert self.verify_decoder.scratch.logits is not None
            decode_logits_ex = self.verify_decoder.scratch.logits[: batch * width]
            decode_local_ex = None
            prompt_logits_ex = self.verify_decoder.scratch.logits[batch * width :]

        self.ops = _SpeculativeSamplingOps(
            ctx,
            batch,
            width,
            name,
            slots=self._d_slots,
            gens=self._d_gens,
            live=self._d_live,
            limits=self._d_limits,
            logits=decode_logits_ex,
            local_logits=decode_local_ex,
            completion=decode_completion,
            grammar_delivery=False,
        )
        self.prompt_sampler = PreparedSampling(
            prompt_logits_ex,
            ctx.requests,
            self._p_slots,
            self._p_gens,
            self._p_live,
            prompt_completion,
            ctx.frame,
            ctx.sequence,
            sample_enabled=self._p_sample,
            grammar_delivery=False,
        )
        self.prompt_sampler.prepare()
        prepare_sampling_broadcast(
            self.prompt_sampler,
            runtime=ctx.vocabulary_runtime,
            session=ctx.session,
            coordinator=ctx.coordinator,
            name=f"{name}.prompt.sampling",
        )
        self.prompt_sampler.functional(session=ctx.session)
        assert isinstance(self.verify_metadata.gdp, MixedGDPMetadata)
        self.commit_task = _register_gdp_commit_task(
            self.verify_decoder,
            self.verify_metadata.gdp.decode,
            self.conv_state,
            stream_overlap=ctx.stream_overlap,
            device=device,
        )

    def close(self) -> None:
        if self.commit_task is not None:
            self.commit_task.close()
            self.commit_task = None

    def __call__(self) -> None:
        ctx = self.ctx
        b, w = self.batch, self.width
        dim = ctx.weights.config.dim
        device = ctx.inputs.token_ids.device
        meta = self.verify_metadata
        assert isinstance(meta.gdp, MixedGDPMetadata)

        scratch = self.ops.allocate_scratch(device)
        split, validation = self.mixed_batch.validate()
        _validate_mixed_draft_tables(
            validation,
            split=split,
            requests=ctx.requests,
            draft_tables=ctx.draft_tables,
            pages=ctx.pool.memory_capacity[1:],
            batch=b,
            width=w,
        )
        totals = self.validation(validation)
        prompt_meta, decode_validated = self.mixed_batch.begin_roles(totals, split=split)

        p_in = split.prompt_inputs
        d_in = split.decode_inputs
        self._p_slots.copy_(p_in.row_slot_ids[:1])
        self._p_gens.copy_(p_in.row_generations[:1])
        self._p_live.copy_(p_in.live_rows)
        self._p_sample.copy_(p_in.sample_enabled[:1])

        self._d_slots.copy_(d_in.row_slot_ids[:b])
        self._d_gens.copy_(d_in.row_generations[:b])
        self._d_live.copy_(d_in.live_rows)
        self._d_limits.copy_(d_in.query_lengths[:b])

        slots = d_in.row_slot_ids[:b].long()
        safe = slots.clamp(0, ctx.requests.capacity - 1)
        active = decode_validated.lengths > 0
        before = ctx.requests.consumed_tokens[safe]
        pending = ctx.requests.pending_token[safe]
        limits = torch.where(active, d_in.query_lengths[:b], 0)
        state_rows = d_in.request_state_rows[safe, 0]

        p_safe = p_in.row_slot_ids[:1].long().clamp(0, ctx.requests.capacity - 1)
        p_active = prompt_meta.lengths[:1] > 0

        prompt_previous = torch.empty((1, dim), dtype=torch.bfloat16, device=device)
        gather_rows(ctx.pool.last_hidden, torch.where(p_active, prompt_meta.state_rows[:1], 0), prompt_previous)
        previous = torch.empty((b, dim), dtype=torch.bfloat16, device=device)
        gather_rows(ctx.pool.last_hidden, torch.where(active, state_rows, 0), previous)

        candidates, drafts, probabilities, valid, draft_norm_stats = self.ops.propose(
            slots=slots,
            safe=safe,
            active=active,
            before=before,
            pending=pending,
            limits=limits,
            previous=previous,
            scratch=scratch,
        )
        _populate_mixed_metadata(
            meta,
            prompt_meta=prompt_meta,
            decode_active=active,
            decode_limits=limits,
            decode_before=before,
            decode_state_rows=state_rows,
            decode_pages=d_in.page_tables[safe],
            decode_candidates=candidates,
            decode_live_rows=d_in.live_rows,
            width=w,
        )

        self.conv_state.snapshot_history(
            meta.gdp.decode.initial_state_indices,
            meta.gdp.decode.num_seqs,
        )
        embed_out = self.verify_decoder.embedding()
        p_off = meta.gdp.prompt_offset
        _inject_mixed_vision(
            self.vision_state,
            split.prompt_vision_indices,
            embed_out[p_off : p_off + self.prefill],
        )
        verify_logits, final_hidden = self.verify_decoder.forward_embeddings(embed_out)
        assert verify_logits is not None

        save_hidden(
            self.verify_decoder.scratch.selected_hidden[b * w :],
            ctx.pool.last_hidden,
            torch.where(p_active, prompt_meta.state_rows[:1], 0),
            p_active.to(torch.int32),
        )
        self.mixed_batch.prompt_batch.finish(prompt_meta, inputs=p_in)
        prompt_logits = (
            self.prompt_gather(verify_logits[b * w :])
            if self.prompt_gather is not None
            else verify_logits[b * w :]
        )
        self.prompt_sampler.run(prompt_logits)

        emitted = self.ops.verify_and_commit(
            verify_logits[: b * w],
            candidates=candidates,
            drafts=drafts,
            probabilities=probabilities,
            valid=valid,
            draft_norm_stats=draft_norm_stats,
            limits=limits,
            scratch=scratch,
        )

        commit_inputs: list[torch.Tensor] | None = None
        commit_outputs: list[torch.Tensor] | None = None
        if self.commit_task is not None:
            gdp0 = ctx.pool.gdp_states()[0]
            commit_inputs = [
                emitted,
                meta.gdp.decode.initial_state_indices,
                meta.gdp.decode.final_state_indices,
                meta.gdp.decode.num_seqs,
            ]
            commit_outputs = [gdp0.recurrent_state]
            self.commit_task.launch(verify_logits, commit_inputs, commit_outputs)
        else:
            self.verify_decoder.commit_gdp_speculation(
                source_state_indices=meta.gdp.decode.initial_state_indices,
                accepted_lens=emitted,
                num_seqs=meta.gdp.decode.num_seqs,
                final_state_indices=meta.gdp.decode.final_state_indices,
            )
            self.conv_state.rollback_speculative_tail(
                meta.gdp.decode.initial_state_indices,
                emitted,
                meta.gdp.decode.num_seqs,
                final_state_indices=meta.gdp.decode.final_state_indices,
            )

        hidden_bw = self.verify_decoder.scratch.selected_hidden[: b * w].view(b, w, dim)
        row_arange = torch.arange(b, device=device)
        last_hidden = hidden_bw[row_arange, (emitted - 1).clamp_min(0).long()]
        save_hidden(
            last_hidden,
            ctx.pool.last_hidden,
            torch.where(emitted > 0, state_rows, 0),
            (emitted > 0).to(torch.int32),
        )

        context_bw = torch.cat((previous[:, None, :], hidden_bw[:, :-1, :]), dim=1)
        ctx.mtp.absorb_batch(
            candidates,
            context_bw,
            start_positions=(before - 1).clamp_min(0),
            counts=emitted,
            page_tables=ctx.draft_tables[safe],
        )
        _absorb_prompt_to_mtp(
            ctx.mtp,
            ctx.draft_tables,
            prompt_safe_slot=p_safe,
            prompt_tokens=prompt_meta.token_ids[: self.prefill],
            prompt_final_hidden=final_hidden[p_off : p_off + self.prefill],
            prompt_previous=prompt_previous,
            prompt_active=p_active[0],
            start_pos=prompt_meta.starts[0],
            length=prompt_meta.lengths[0].long(),
        )
        if self.commit_task is not None:
            assert commit_inputs is not None and commit_outputs is not None
            self.commit_task.join(ctx.mtp.pool.key_cache, commit_inputs, commit_outputs)
        ctx.completion.merge(
            self.prompt_completion,
            self.decode_completion,
            p_in.row_slot_ids[0],
            ctx.frame,
        )


def _collect_close_resources(
    decoders,
    speculative_rounds,
    *collectives,
) -> tuple[object, ...]:
    """Return deduplicated non-None resources owned by ``PreparedModel`` teardown."""
    return tuple(c for c in dict.fromkeys((*decoders, *speculative_rounds, *collectives)) if c is not None)


def _moe_workspace_required_bytes(decoders) -> int:
    """Return max routed-expert scratch bytes required across overlapped decoders bound to ``workspaces.moe``."""
    required = 0
    for decoder in decoders:
        if not getattr(decoder, "stream_overlap", False):
            continue
        for block in getattr(decoder, "blocks", ()):
            moe = getattr(block, "moe", None)
            experts = None if moe is None else getattr(moe, "experts", None)
            plan = None if experts is None else getattr(experts, "plan", None)
            if plan is not None:
                required = max(required, int(plan.memory_requirements().scratch_nbytes))
    return required


def _decoder_scratch_tensors(scratch: DecoderScratch) -> list[torch.Tensor]:
    """Collect distinct CUDA tensors owned by one ``DecoderScratch`` for zero-range export exclusion."""
    tensors: list[torch.Tensor] = []
    seen: set[int] = set()
    pending: list[object] = [scratch]
    while pending:
        item = pending.pop()
        if item is None or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, torch.Tensor):
            if item.is_cuda:
                tensors.append(item)
        elif isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
        elif hasattr(item, "__dataclass_fields__"):
            pending.extend(vars(item).values())
    return tensors


def _preparation_identities(
    params: dict[str, object],
    headers: list[str],
    config: PreparationConfig,
    world_size: int,
) -> tuple[str, dict[str, object], str]:
    """Build tuning identity, compiled-forward namespace, and server config identity."""
    tuning_payload: dict[str, object] = {
        "params": params,
        "headers": headers,
        "world_size": world_size,
        "contract": "mistral5.graph-inputs.v1",
        "vision": not config.language_model_only,
        "mtp": config.mtp,
    }
    forward_namespace: dict[str, object] = {}
    if config.draft_head_quantization is not None:
        forward_namespace["draft_head_quantization"] = config.draft_head_quantization
    if config.gdp_quantization is not None:
        tuning_payload["gdp_quantization"] = config.gdp_quantization
        forward_namespace["gdp_quantization"] = config.gdp_quantization
    if config.mixed_prefill:
        tuning_payload["mixed_prefill"] = True
        forward_namespace["mixed_prefill"] = True
    tuning_identity = hashlib.sha256(json.dumps(tuning_payload, sort_keys=True).encode()).hexdigest()
    identity = hashlib.sha256(
        json.dumps({**tuning_payload, **forward_namespace}, sort_keys=True).encode()
    ).hexdigest()
    return tuning_identity, forward_namespace, identity


@torch.no_grad()
@with_autotune_effort
def prepare_rank(
    snapshot: Path,
    config: PreparationConfig,
    *,
    rank: int,
    group,
    progress=None,
    core_storage=None,
) -> PreparedModel:
    """Load, tune, and capture Mistral 5 vision and text graphs on one TP rank."""
    snapshot = Path(snapshot).resolve()
    shard = TensorParallelShard(rank, len(config.devices))
    if (shard.world_size > 1) != (group is not None):
        raise ValueError("a Mistral 5 rank group exists exactly when more than one rank prepares")
    device_ordinal = config.devices[rank]
    device = torch.device("cuda", device_ordinal)
    torch.cuda.set_device(device)

    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_mistral5_checkpoint(snapshot)
        model_cfg: Mistral5Config = manifest.config
        if config.context > model_cfg.max_position_embeddings:
            raise ValueError(
                f"Mistral 5 context {config.context} exceeds max_position_embeddings "
                f"{model_cfg.max_position_embeddings}"
            )
        validate_checkpoint_inventory(
            manifest,
            include_mtp=config.mtp,
            include_vision=not config.language_model_only,
        )

    with phase(progress, "Load model weights"), transient_storage_context(core_storage):
        weights = Mistral5Weights.load(
            manifest,
            device,
            shard=shard,
            include_mtp=config.mtp,
            prepare_b12x_moe=True,
            draft_head_quantization=config.draft_head_quantization,
            gdp_quantization=config.gdp_quantization,
            progress=progress,
        )
        if config.language_model_only:
            vision_weights = None
        else:
            vision_spec = PixtralVisionSpec.from_config(snapshot / "params.json")
            with DirectWeightLoader(
                manifest,
                device,
                prefixes=VISION_WEIGHT_PREFIXES,
                progress=progress,
            ) as vision_loader:
                vision_weights = PixtralVisionWeights.load(vision_loader, spec=vision_spec, shard=shard)
    torch.cuda.empty_cache()

    cleanup = _RankCleanup(device)
    try:
        return _prepare_rank_body(
            snapshot,
            config,
            rank=rank,
            group=group,
            progress=progress,
            core_storage=core_storage,
            shard=shard,
            device_ordinal=device_ordinal,
            device=device,
            manifest=manifest,
            model_cfg=model_cfg,
            weights=weights,
            vision_weights=vision_weights,
            cleanup=cleanup,
        )
    except BaseException:
        cleanup.close()
        raise


class _RankCleanup:
    """Track preparation-owned resources so partial ``prepare_rank`` failures release them cleanly."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.graphs: dict[str, object] = {}
        self.decoders: list[object] = []
        self.session: RecordedPreparationSession | None = None
        self.grammar_delivery: object | None = None
        self.collectives: list[object] = []

    def close(self) -> None:
        if torch.cuda.is_available() and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        for graph in self.graphs.values():
            graph.reset()
        for decoder in dict.fromkeys(self.decoders):
            try:
                decoder.close()
            except Exception:
                pass
        if self.session is not None:
            self.session.close()
        if self.grammar_delivery is not None:
            self.grammar_delivery.close()
        for resource in dict.fromkeys(self.collectives):
            if resource is not None:
                resource.close()


def _prepare_rank_body(
    snapshot: Path,
    config: PreparationConfig,
    *,
    rank: int,
    group,
    progress,
    core_storage,
    shard: TensorParallelShard,
    device_ordinal: int,
    device: torch.device,
    manifest,
    model_cfg: Mistral5Config,
    weights: Mistral5Weights,
    vision_weights,
    cleanup: _RankCleanup,
) -> PreparedModel:
    with phase(progress, "Allocate model state and collectives"):
        layout = continuation_layout(
            model_cfg,
            shard,
            speculative_tokens=config.max_draft_tokens,
            include_mtp=config.mtp,
            mtp_trailing_pages=config.mtp,
        )
        bytes_per_page = page_bytes(model_cfg, shard, include_mtp=config.mtp)
        snapshots = 1 if core_storage is not None else max(1, layout.snapshot_capacity(config.snapshot_budget_bytes))
        slots = config.request_capacity
        state_rows = snapshots + slots
        pages = config.preparation_pages if core_storage is not None else config.page_capacity
        blocks = config.context // PAGE_TOKENS
        total_device_bytes = torch.cuda.mem_get_info(device)[1]
        max_cache_pages = minimum_across_ranks(total_device_bytes // bytes_per_page, group)
        max_state_rows = minimum_across_ranks(max(state_rows + 1, total_device_bytes // layout.row_bytes), group)
        backed_slots = state_rows + 1 if core_storage is not None else None

        pool = Mistral5StatePool.for_model(
            model_cfg,
            state_rows + 1,
            pages,
            device,
            shard=shard,
            speculative_tokens=config.max_draft_tokens,
            include_mtp=config.mtp,
            mtp_trailing_pages=config.mtp,
            storage=core_storage,
            maximum_pages=max_cache_pages,
            maximum_rows=max_state_rows,
            backed_slots=backed_slots,
        )
        requests = DeviceRequestState.allocate(device, vocab_size=VOCABULARY, capacity=slots)
        max_input_tokens = max(config.prefill_chunk_size, config.mixed_max_tokens)
        inputs = BatchInputs.allocate(
            max_input_tokens,
            blocks,
            device,
            capacity=slots,
            mixed=config.mixed_prefill,
        )
        admission = AdmissionBuffers.allocate(device, vocab_size=VOCABULARY, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion = CompletionOutputs.allocate(
            (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity),
            device=device,
        )
        mixed_completions = (completion.private(), completion.private()) if config.mixed_shapes else None
        grammar_delivery = attach_recipe_grammar_delivery(requests, config, completion, frame=frame, shard=shard)
        cleanup.grammar_delivery = grammar_delivery

        coordinator = CollectivePreparation(group) if group is not None else None
        ipc = None if core_storage is None else core_storage.peer_storage
        sample_rows = _sample_rows(config, slots)
        collective, prefill_collective, vocabulary_collective, vision_collective = _collective_runtimes(
            config,
            model_cfg,
            slots=slots,
            world_size=shard.world_size,
            group=group,
            device=device,
            coordinator=coordinator,
            core_storage=core_storage,
            cleanup=cleanup,
        )
        sampling_collective, logprob_collective = _speculative_sampling_collectives(
            config,
            slots=slots,
            world_size=shard.world_size,
            group=group,
            device=device,
            coordinator=coordinator,
            collective=collective,
            ipc=ipc,
            cleanup=cleanup,
        )

        tuning_identity, forward_namespace, identity = _preparation_identities(
            json.loads((snapshot / "params.json").read_text(encoding="utf-8")),
            [s.header_sha256 for s in manifest.shards],
            config,
            shard.world_size,
        )
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers,
            autotune_effort=config.autotune_effort,
            tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations,
            lock_gpu_clocks=config.lock_gpu_clocks,
            device=device,
            checkpoint=tuning_identity,
            forward_namespace=forward_namespace,
            workload_schema="mistral5-hybrid-tp-v1",
            numerical_policy="default",
            coordinator=coordinator,
            headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage,
        )
        session.__enter__()
        cleanup.session = session
        workspaces = DecoderWorkspaces.create(device, stream_overlap=config.stream_overlap, runtime=collective)
        session.register_scratch(workspaces.main)
        if config.stream_overlap:
            session.add_auxiliary_streams([side_streams.side_stream(device, _SIDE_STREAM_PURPOSE)])

        buffers: dict[str, torch.Tensor] = dict(
            inputs.buffers(),
            **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing,
            memory_capacity=pool.memory_capacity,
            sampling_grammar_mask=requests.grammar_mask,
            request_pending_token=requests.pending_token,
            frame_index=frame,
            submission_sequence=sequence,
            **completion.buffers(),
        )

        vision_state = vision_inputs = vision_prefill = vision_storage = vision_rotary = None
        vision_owners: list[object] = []
        if vision_weights is not None:
            vision_inputs = VisionInputs.allocate(device)
            vision_prefill = PrefillVisionInputs.allocate(max_input_tokens, device)
            vision_state = VisionState(
                inputs,
                vision_prefill,
                requests,
                image_token=CONTROL_TOKEN_IDS["[IMG]"],
                features=FEATURES,
                hidden=HIDDEN,
                image_slots=config.image_concurrency,
            )
            vision_storage = VisionScratch.allocate(max(PATCH_CAPACITIES), device, spec=vision_weights.spec, shard=shard)
            vision_rotary = build_pixtral_rotary_cache(vision_weights.spec, device)
            buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())

        spec_ctx: _SpeculativeContext | None = None
        if config.mtp:
            spec_ctx = _SpeculativeContext(
                weights,
                pool,
                requests,
                inputs,
                workspaces=workspaces,
                completion=completion,
                frame=frame,
                sequence=sequence,
                session=session,
                runtime=collective,
                prefill_runtime=prefill_collective,
                vocabulary_runtime=vocabulary_collective,
                coordinator=coordinator,
                sampling_runtime=sampling_collective,
                logprob_runtime=logprob_collective,
                max_prefill_tokens=max(config.prefill_chunk_size, sample_rows),
                decode_batch_capacities=_decode_batch_capacities(config, slots),
                absorb_capacities=_absorb_capacities(config, slots),
                max_verify_tokens=max((b * w for b, w in config.speculative_shapes), default=config.max_active),
                min_verify_tokens=min((b * w for b, w in config.speculative_shapes), default=1),
                max_draft_tokens=config.max_draft_tokens,
                stream_overlap=config.stream_overlap,
            )
            buffers["draft_page_tables"] = spec_ctx.draft_tables

    forwards: dict[str, object] = {}
    signatures: dict[str, GraphSignature] = {}
    prefill_decoders: dict[int, tuple[PreparedMistral5Decoder, _Mistral5Batch, _PreparedTextGeneration]] = {}
    decode_decoders: dict[int, PreparedMistral5Decoder] = {}
    mixed_w1_decoders: dict[tuple[int, int], tuple[PreparedMistral5Decoder, _PreparedMixedTextGeneration]] = {}
    speculative_rounds: list[_PreparedSpeculativeRound] = []
    mixed_speculative_rounds: list[_PreparedMixedSpeculativeRound] = []
    zero_scratch_tensors: list[torch.Tensor] = []

    graph_modes = serving_modes(config.mtp, config.mtp_only)
    base_prefill_fields = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "token_ids",
        "page_tables",
        "sample_enabled",
        "sampling_grammar_mask",
    )
    base_decode_fields = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "page_tables",
        "sample_enabled",
        "sampling_grammar_mask",
    )
    base_mixed_fields = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "token_ids",
        "page_tables",
        "sample_enabled",
        "prefill_row",
        "sampling_grammar_mask",
    )
    spec_fields = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "page_tables",
        "sample_enabled",
        "sampling_grammar_mask",
        "draft_page_tables",
    )
    row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")

    graph_count = (
        len(graph_modes) * (len(config.prefill_capacities) + 4 * len(config.batch_capacities))
        + (len(config.batch_capacities) if False in graph_modes else 0)
        + (len(config.speculative_shapes) if config.mtp else 0)
        + len(config.mixed_shapes)
        + (len(PATCH_CAPACITIES) if vision_state is not None else 0)
    )

    with phase(progress, "Construct graph catalog", total=graph_count) as stage:
        def add(
            name: str,
            fn: object,
            kind: str,
            rows: int,
            tokens: int,
            fields,
            *,
            enabled=None,
            prefill: int = 0,
        ) -> None:
            forwards[name] = fn
            signatures[name] = GraphSignature(
                kind,
                rows,
                tokens,
                tuple(fields),
                speculation_enabled=enabled,
                prefill_capacity=prefill,
            )
            stage.update(advance=1)

        if vision_state is not None and vision_weights is not None and vision_storage is not None:
            assert vision_inputs is not None
            for cap in reversed(PATCH_CAPACITIES):
                name = f"vision{cap}"
                v_meta = VisionMetadata.allocate(cap, 1, device)
                encoder = PreparedPixtralVisionEncoder(
                    vision_weights,
                    vision_storage.rows(cap),
                    v_meta,
                    session=session,
                    name=name,
                    attention_workspace=workspaces.main,
                    rotary_cache=vision_rotary,
                    runtime=vision_collective,
                    coordinator=coordinator,
                ).functional(session=session)
                v_fwd = PreparedVisionGeneration(encoder, vision_inputs, vision_state, completion, frame, sequence)
                add(name, v_fwd, "vision", 1, cap, (*vision_inputs.buffers(), "vision_feature_slot"))
                vision_owners.extend((v_meta, encoder, v_fwd))

        # Construct one shared backbone decoder per prefill capacity, reused by both MTP and non-MTP modes.
        # On TP1 prefill there are no collectives to hide and both MoE and the mixer saturate SMs;
        # running serially avoids L2/CTA contention and skips a dedicated prefill moe_workspace.
        prefill_stream_overlap = config.stream_overlap and shard.world_size > 1
        max_prefill_cap = max(config.prefill_capacities)
        min_prefill_cap = min(config.prefill_capacities)
        weights_support_mxfp8 = decoder_weights_support_fused_w2_mxfp8(weights, device)
        prefill_w2_mx = weights_support_mxfp8 and uses_quantized_dense_activation(
            max_prefill_cap,
            activation_mode="auto",
            session=session,
            device=device,
        )
        prefill_all_fused = weights_support_mxfp8 and uses_quantized_dense_activation(
            min_prefill_cap,
            activation_mode="auto",
            session=session,
            device=device,
        )
        prefill_gdp_mx, prefill_gdp_bf16 = decoder_gdp_gated_scratch_flags(
            weights,
            min_prefill_cap,
            max_prefill_cap,
            activation_mode="auto",
            session=session,
            device=device,
        )
        shared_prefill_scratch = DecoderScratch.allocate(
            max_prefill_cap,
            model_cfg,
            device,
            world_size=shard.world_size,
            logit_rows=1,
            compute_logits=True,
            allocate_w2_mx=prefill_w2_mx,
            allocate_intermediate=not prefill_all_fused,
            include_mxfp8_gdp_gated=prefill_gdp_mx,
            include_bf16_gdp_gated=prefill_gdp_bf16,
        )
        zero_scratch_tensors.extend(_decoder_scratch_tensors(shared_prefill_scratch))
        for cap in reversed(config.prefill_capacities):
            prefill_runtime = _prefill_collective_runtime(cap, collective, prefill_collective)
            meta = Mistral5Metadata.allocate(
                cap,
                1,
                blocks,
                device,
                shared_page_table=True,
                logit_rows=1,
            )
            decoder = PreparedMistral5Decoder(
                weights,
                pool,
                meta,
                mode="prefill",
                session=session,
                workspace=workspaces.main,
                moe_workspace=workspaces.moe if prefill_stream_overlap else workspaces.main,
                scratch=shared_prefill_scratch.rows(cap),
                name=f"prefill{cap}",
                stream_overlap=prefill_stream_overlap,
                runtime=prefill_runtime,
                vocabulary_runtime=vocabulary_collective,
                coordinator=coordinator,
            )
            cleanup.decoders.append(decoder)
            batch = _Mistral5Batch(
                inputs,
                requests,
                meta,
                mode="prefill",
                shard=shard,
                pages=pool.memory_capacity[1:],
                validate_prefill=None if vision_state is None else vision_state.validate_prefill,
            )
            generation = _PreparedTextGeneration(
                decoder,
                batch,
                pool,
                completion,
                frame,
                sequence,
                runtime=collective,
                vocabulary_runtime=vocabulary_collective,
                coordinator=coordinator,
                session=session,
                name=f"prefill{cap}.gen",
                vision_state=vision_state,
                grammar_delivery=grammar_delivery,
            )
            prefill_decoders[cap] = (decoder, batch, generation)

        for enabled in graph_modes:
            suffix = "-no-mtp" if config.mtp and not enabled else ""
            for cap in reversed(config.prefill_capacities):
                _, _, generation = prefill_decoders[cap]
                name = f"prefill{cap}" + suffix
                fwd: object = generation
                fields = list(base_prefill_fields)
                if enabled:
                    assert spec_ctx is not None
                    fwd = _PreparedMTPPrefill(generation, spec_ctx.mtp, spec_ctx.draft_tables)
                    fields.append("draft_page_tables")
                if vision_state is not None:
                    fields.extend(("vision_token_indices", "vision_feature_slot"))
                add(name, fwd, "prefill", 1, cap, fields, enabled=enabled)

            if not enabled:
                for b_cap in config.batch_capacities:
                    name = f"decode{b_cap}"
                    meta = Mistral5Metadata.allocate(b_cap, b_cap, blocks, device, logit_rows=b_cap)
                    decoder = PreparedMistral5Decoder(
                        weights,
                        pool,
                        meta,
                        mode="decode",
                        session=session,
                        workspace=workspaces.main,
                        moe_workspace=workspaces.moe,
                        name=name,
                        stream_overlap=config.stream_overlap,
                        runtime=collective,
                        vocabulary_runtime=vocabulary_collective,
                        coordinator=coordinator,
                    )
                    decode_decoders[b_cap] = decoder
                    cleanup.decoders.append(decoder)
                    zero_scratch_tensors.extend(_decoder_scratch_tensors(decoder.scratch))
                    batch = _Mistral5Batch(
                        inputs,
                        requests,
                        meta,
                        mode="decode",
                        shard=shard,
                        pages=pool.memory_capacity[1:],
                    )
                    generation = _PreparedTextGeneration(
                        decoder,
                        batch,
                        pool,
                        completion,
                        frame,
                        sequence,
                        runtime=collective,
                        vocabulary_runtime=vocabulary_collective,
                        coordinator=coordinator,
                        session=session,
                        name=f"{name}.gen",
                        grammar_delivery=grammar_delivery,
                    )
                    add(name, generation, "decode", b_cap, 1, base_decode_fields, enabled=False)

        if spec_ctx is not None:
            zero_scratch_tensors.extend(_decoder_scratch_tensors(spec_ctx.shared_verify_scratch))
            for b_cap, width in sorted(config.speculative_shapes, key=lambda shape: shape[0] * shape[1], reverse=True):
                name = f"speculative{b_cap}x{width}"
                round_op = _PreparedSpeculativeRound(spec_ctx, b_cap, width, name)
                speculative_rounds.append(round_op)
                cleanup.decoders.append(round_op)
                cleanup.decoders.append(round_op.verify_decoder)
                zero_scratch_tensors.extend(
                    (
                        round_op.gdp_records.delta_cache,
                        round_op.gdp_records.k_cache,
                        round_op.gdp_records.decay_cache,
                    )
                )
                add(name, round_op, "speculative", b_cap, width, spec_fields, enabled=True)

        if config.mixed_shapes:
            assert mixed_completions is not None
            prompt_completion, decode_completion = mixed_completions
            w1_shapes = sorted(
                {(b, p) for _, b, w, p in config.mixed_shapes if w == 1},
                key=lambda shape: (_mixed_decoder_tokens(shape[0], 1, shape[1]), shape[0]),
                reverse=True,
            )
            if w1_shapes:
                w1_tok_caps = [_mixed_decoder_tokens(b, 1, p) for b, p in w1_shapes]
                max_w1_toks, min_w1_toks = max(w1_tok_caps), min(w1_tok_caps)
                max_w1_samples = max(mixed_sample_rows(b, 1) for b, _ in w1_shapes)
                w1_w2_mx = weights_support_mxfp8 and uses_quantized_dense_activation(
                    max_w1_toks, activation_mode="auto", session=session, device=device
                )
                w1_all_fused = weights_support_mxfp8 and uses_quantized_dense_activation(
                    min_w1_toks, activation_mode="auto", session=session, device=device
                )
                w1_gdp_mx, w1_gdp_bf16 = decoder_gdp_gated_scratch_flags(
                    weights,
                    min_w1_toks,
                    max_w1_toks,
                    activation_mode="auto",
                    session=session,
                    device=device,
                )
                shared_mixed_w1_scratch = DecoderScratch.allocate(
                    max_w1_toks,
                    model_cfg,
                    device,
                    world_size=shard.world_size,
                    logit_rows=max_w1_samples,
                    compute_logits=True,
                    gather_logits=True,
                    allocate_w2_mx=w1_w2_mx,
                    allocate_intermediate=not w1_all_fused,
                    include_mxfp8_gdp_gated=w1_gdp_mx,
                    include_bf16_gdp_gated=w1_gdp_bf16,
                )
                zero_scratch_tensors.extend(_decoder_scratch_tensors(shared_mixed_w1_scratch))
                for b_cap, p_cap in w1_shapes:
                    dec_toks = _mixed_decoder_tokens(b_cap, 1, p_cap)
                    m_runtime = _prefill_collective_runtime(dec_toks, collective, prefill_collective)
                    m_meta = Mistral5Metadata.allocate_mixed(
                        decode_seqs=b_cap,
                        decode_tokens=b_cap,
                        prompt_offset=_mixed_prompt_offset(b_cap, 1),
                        prompt_tokens=p_cap,
                        max_pages_per_seq=blocks,
                        device=device,
                        logit_rows=mixed_sample_rows(b_cap, 1),
                    )
                    m_dec = PreparedMistral5Decoder(
                        weights,
                        pool,
                        m_meta,
                        mode="mixed",
                        session=session,
                        workspace=workspaces.main,
                        moe_workspace=workspaces.moe if prefill_stream_overlap else workspaces.main,
                        scratch=shared_mixed_w1_scratch.rows(dec_toks, logit_rows=mixed_sample_rows(b_cap, 1)),
                        name=f"mixed{b_cap}x1p{p_cap}",
                        stream_overlap=prefill_stream_overlap,
                        runtime=m_runtime,
                        vocabulary_runtime=vocabulary_collective,
                        coordinator=coordinator,
                    )
                    cleanup.decoders.append(m_dec)
                    m_batch = PreparedMixedBatch(
                        inputs,
                        requests,
                        batch=b_cap,
                        width=1,
                        prefill=p_cap,
                        blocks=blocks,
                        shard=shard,
                        pool=pool,
                        vision_state=vision_state,
                        build_partitions=False,
                        page_tokens=PAGE_TOKENS,
                    )
                    m_gen = _PreparedMixedTextGeneration(
                        m_dec,
                        m_batch,
                        pool,
                        completion,
                        prompt_completion,
                        decode_completion,
                        frame,
                        sequence,
                        runtime=collective,
                        vocabulary_runtime=vocabulary_collective,
                        coordinator=coordinator,
                        session=session,
                        name=f"mixed{b_cap}x1p{p_cap}.gen",
                        vision_state=vision_state,
                    )
                    mixed_w1_decoders[(b_cap, p_cap)] = (m_dec, m_gen)

            spec_mixed_shapes = [
                (b, w, p) for enabled, b, w, p in config.mixed_shapes if enabled and w > 1
            ]
            shared_mixed_verify_scratch: DecoderScratch | None = None
            if spec_mixed_shapes:
                assert spec_ctx is not None
                mv_tok_caps = [_mixed_decoder_tokens(b, w, p) for b, w, p in spec_mixed_shapes]
                max_mv_toks, min_mv_toks = max(mv_tok_caps), min(mv_tok_caps)
                max_mv_samples = max(mixed_sample_rows(b, w) for b, w, _ in spec_mixed_shapes)
                mv_w2_mx = weights_support_mxfp8 and uses_quantized_dense_activation(
                    max_mv_toks, activation_mode="auto", session=session, device=device
                )
                mv_all_fused = weights_support_mxfp8 and uses_quantized_dense_activation(
                    min_mv_toks, activation_mode="auto", session=session, device=device
                )
                mv_gdp_mx, mv_gdp_bf16 = decoder_gdp_gated_scratch_flags(
                    weights,
                    min_mv_toks,
                    max_mv_toks,
                    activation_mode="auto",
                    session=session,
                    device=device,
                )
                shared_mixed_verify_scratch = DecoderScratch.allocate(
                    max_mv_toks,
                    model_cfg,
                    device,
                    world_size=shard.world_size,
                    logit_rows=max_mv_samples,
                    compute_logits=True,
                    gather_logits=not spec_ctx.vocabulary_parallel,
                    allocate_w2_mx=mv_w2_mx,
                    allocate_intermediate=not mv_all_fused,
                    include_mxfp8_gdp_gated=mv_gdp_mx,
                    include_bf16_gdp_gated=mv_gdp_bf16,
                )
                zero_scratch_tensors.extend(_decoder_scratch_tensors(shared_mixed_verify_scratch))

            for enabled, b_cap, width, p_cap in sorted(
                config.mixed_shapes,
                key=lambda shape: (mixed_token_capacity(shape[1], shape[2], shape[3]), shape[1], shape[2]),
                reverse=True,
            ):
                suffix = "-no-mtp" if config.mtp and not enabled else ""
                name = mixed_graph_name(b_cap, width, p_cap, suffix=suffix)
                fields = list(base_mixed_fields)
                if enabled:
                    fields.append("draft_page_tables")
                if vision_state is not None:
                    fields.extend(("vision_token_indices", "vision_feature_slot"))
                if width == 1:
                    _, m_gen = mixed_w1_decoders[(b_cap, p_cap)]
                    if enabled:
                        assert spec_ctx is not None
                        fwd: object = _PreparedMixedMTPGeneration(m_gen, spec_ctx.mtp, spec_ctx.draft_tables)
                    else:
                        fwd = m_gen
                else:
                    assert spec_ctx is not None and shared_mixed_verify_scratch is not None
                    dec_toks = _mixed_decoder_tokens(b_cap, width, p_cap)
                    m_runtime = _prefill_collective_runtime(dec_toks, collective, prefill_collective)
                    m_round = _PreparedMixedSpeculativeRound(
                        spec_ctx,
                        b_cap,
                        width,
                        p_cap,
                        name,
                        decoder_scratch=shared_mixed_verify_scratch.rows(
                            dec_toks, logit_rows=mixed_sample_rows(b_cap, width)
                        ),
                        prompt_completion=prompt_completion,
                        decode_completion=decode_completion,
                        runtime=m_runtime,
                        vision_state=vision_state,
                    )
                    mixed_speculative_rounds.append(m_round)
                    cleanup.decoders.append(m_round)
                    cleanup.decoders.append(m_round.verify_decoder)
                    zero_scratch_tensors.extend(
                        (
                            m_round.gdp_records.delta_cache,
                            m_round.gdp_records.k_cache,
                            m_round.gdp_records.decay_cache,
                        )
                    )
                    fwd = m_round
                add(name, fwd, "mixed", b_cap, width, fields, enabled=enabled, prefill=p_cap)

        resume_weights = _ResumeWeights(shard=weights.shard, head=weights.lm_head)
        for enabled in graph_modes:
            suffix = "-no-mtp" if config.mtp and not enabled else ""
            for b_cap in config.batch_capacities:
                name = f"resume{b_cap}" + suffix
                resume_op = PreparedResume(
                    resume_weights,
                    requests,
                    pool,
                    inputs,
                    completion,
                    frame,
                    sequence,
                    rows=b_cap,
                    runtime=collective,
                    vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator,
                    session=session,
                    name=name,
                    logits_dtype=torch.float32 if model_cfg.unemb_logits_in_fp32 else torch.bfloat16,
                    workspace=workspaces.main,
                    grammar_delivery=grammar_delivery,
                )
                add(name, resume_op, "resume", b_cap, 1, (*row_inputs, "sampling_grammar_mask"), enabled=enabled)
                for mode in ("init", "restore", "snapshot"):
                    m_name = f"{mode}{b_cap}" + suffix
                    maint_op = _Mistral5Maintenance(
                        mode,
                        requests,
                        pool,
                        commands,
                        inputs,
                        completion,
                        frame,
                        sequence,
                        runtime=collective,
                        coordinator=coordinator,
                        session=session,
                        name=m_name,
                        capacity=b_cap,
                        admission_buffers=admission,
                        draft_tables=spec_ctx.draft_tables if (enabled and spec_ctx is not None) else None,
                    )
                    m_fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(
                        m_name,
                        maint_op,
                        mode,
                        b_cap,
                        1,
                        (*m_fields, "page_tables", *(("draft_page_tables",) if enabled else ()), *commands.buffers()),
                        enabled=enabled,
                    )

        # Finalize the dedicated side-stream MoE scratch arena inside session.tune()'s retained storage scope.
        if workspaces.moe is not workspaces.main:
            overlapped_decoders = tuple(
                dict.fromkeys(
                    (
                        *(dec for dec, _, _ in prefill_decoders.values()),
                        *decode_decoders.values(),
                        *(dec for dec, _ in mixed_w1_decoders.values()),
                        *(round_op.verify_decoder for round_op in speculative_rounds),
                        *(round_op.verify_decoder for round_op in mixed_speculative_rounds),
                    )
                )
            )

            def _finalize_moe_workspace() -> None:
                moe_required = _moe_workspace_required_bytes(overlapped_decoders)
                workspaces.moe.tensor = torch.empty(0, dtype=torch.uint8, device=device)
                if moe_required > 0:
                    workspaces.moe.reserve(moe_required)
                workspaces.moe.finalize(group=None if coordinator is None else coordinator.group)
                workspaces.moe.freeze()

            session.register_finalizer(_finalize_moe_workspace)

    vision_storage = None
    torch.cuda.empty_cache()

    with phase(progress, "Prepare and tune kernels") as stage, transient_storage_context(core_storage):
        tuning = session.tune(show_progress=progress is not None and rank == 0, console=stage.console)

    stream = torch.cuda.Stream(device=device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
    workspaces.release_preparation()

    def materialize() -> None:
        if vision_inputs is not None:
            vision_inputs.vision_slot.fill_(-1)
        pool.clear_for_preparation()

    graphs, compiled = capture_forwards(
        forwards,
        signatures,
        session=session,
        device=device,
        stream=stream,
        pool=graph_pool,
        collective=collective,
        coordinator=coordinator,
        compile_decoder=config.compile_decoder,
        progress=progress,
        cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs,
        materialize=materialize,
        warmup_storage=core_storage,
        compile_kinds=_COMPILED_KINDS,
    )
    cleanup.graphs = graphs

    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()
    if group is not None:
        torch.distributed.barrier(group=group)

    converted = convert_with_config(snapshot)
    frontend_settings = prepare_frontend_settings(
        snapshot,
        language_model_only=config.language_model_only,
        converted=converted,
    )
    assets = runtime_assets(snapshot, tokenizer=converted[0])
    model_contract = prepare_contract(
        signatures,
        buffers,
        pool,
        image_slots=config.image_concurrency,
        vocabulary=VOCABULARY,
        draft_lag=1 if config.mtp else None,
        include_vision=not config.language_model_only,
        page_tokens=PAGE_TOKENS,
    )
    server_config: dict[str, object] = {
        "identity": identity,
        "model_id": snapshot.name,
        "max_sequence_tokens": config.context,
        "prefill_chunk_size": config.prefill_chunk_size,
        "pages": pages,
        "state_rows": state_rows,
        "snapshots": snapshots,
        "page_tokens": PAGE_TOKENS,
        "frontend": frontend_settings,
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
        "assets": assets,
        "model_contract": model_contract,
    }
    if config.mtp:
        server_config.update(
            speculative_widths=tuple(sorted({width for _, width in config.speculative_shapes})),
            speculative_token_capacity=speculative_token_capacity(
                config.max_active,
                max(config.speculative_widths),
                config.speculative_token_capacity,
            ),
            speculative_fixed_width=config.speculative_fixed_width,
        )

    free, total = torch.cuda.mem_get_info(device)
    weights_bytes = weights.allocated_bytes + (0 if vision_weights is None else vision_weights.allocated_bytes)
    memory = {
        "rank": rank,
        "world_size": shard.world_size,
        "device": device_ordinal,
        "weights_bytes": weights_bytes,
        "continuation_bytes": pool.backing.nbytes,
        "state_rows": state_rows,
        "state_row_bytes": layout.row_bytes,
        "pages": pages,
        "page_bytes": bytes_per_page,
        "page_tokens": PAGE_TOKENS,
        "kv_bytes": pages * bytes_per_page,
        "completion_output_bytes": completion.nbytes,
        "operator_scratch_bytes": workspaces.total_bytes,
        "graphs": len(graphs),
        "prefill_capacities": config.prefill_capacities,
        "free_device_bytes": free,
        "total_device_bytes": total,
        "headroom_bytes": config.headroom_bytes,
        "tuning": tuning,
        "compiled_decoder": config.compile_decoder,
    }

    weight_roots: dict[str, object] = {"weights": weights}
    weight_components: dict[str, str] = {
        "weights.embedding": "embedding",
        "weights.readout_logit": "readout",
        "weights.norm": "norm",
        "weights.lm_head": "lm_head",
    }
    if weights.mtp is not None:
        weight_components["weights.mtp"] = "mtp"
    if vision_weights is not None:
        weight_roots["vision"] = vision_weights
        weight_components["vision"] = "vision"
    rebuild_weights = declare_weights(
        weight_roots,
        components=weight_components,
        layers=("blocks",),
    )

    zero_tensors: list[torch.Tensor] = [
        workspaces.main.tensor,
        *([workspaces.moe.tensor] if workspaces.moe is not workspaces.main else ()),
        *([vision_state.arena] if vision_state is not None else ()),
        *zero_scratch_tensors,
    ]
    if spec_ctx is not None:
        for conv_st in spec_ctx.conv_states_by_batch.values():
            zero_tensors.append(conv_st.snapshot)
        zero_tensors.extend(spec_ctx.mtp.disposable_tensors())

    decoders = tuple(
        dict.fromkeys(
            (
                *(dec for dec, _, _ in prefill_decoders.values()),
                *decode_decoders.values(),
                *(dec for dec, _ in mixed_w1_decoders.values()),
                *(round_op.verify_decoder for round_op in speculative_rounds),
                *(round_op.verify_decoder for round_op in mixed_speculative_rounds),
            )
        )
    )
    close_resources = _collect_close_resources(
        decoders,
        (*speculative_rounds, *mixed_speculative_rounds),
        prefill_collective,
        vision_collective,
        sampling_collective,
        logprob_collective,
        vocabulary_collective,
        collective,
    )
    mixed_zero_ranges = (
        ()
        if mixed_completions is None
        else (*mixed_completions[0].zero_ranges(), *mixed_completions[1].zero_ranges())
    )
    return PreparedModel(
        rebuild_weights=rebuild_weights,
        device=device_ordinal,
        graphs=graphs,
        buffers=buffers,
        signatures=signatures,
        max_active=config.max_active,
        grammar_delivery=grammar_delivery,
        session=session,
        server_config=server_config,
        memory_report=memory,
        close_resources=close_resources,
        export_zero_ranges=(*storage_ranges(zero_tensors), *completion.zero_ranges(), *mixed_zero_ranges),
        resources=(
            weights,
            vision_weights,
            pool,
            requests,
            inputs,
            admission,
            commands,
            workspaces,
            forwards,
            compiled,
            stream,
            graph_pool,
            session,
            coordinator,
            collective,
            prefill_collective,
            vision_collective,
            vocabulary_collective,
            sampling_collective,
            logprob_collective,
            spec_ctx,
            vision_state,
            vision_inputs,
            vision_prefill,
            vision_rotary,
            vision_owners,
            prefill_decoders,
            decode_decoders,
            mixed_w1_decoders,
            speculative_rounds,
            mixed_speculative_rounds,
            mixed_completions,
        ),
    )


def prepare(
    snapshot: Path,
    config: PreparationConfig = PreparationConfig(),
    *,
    progress=None,
    core_storage=None,
) -> PreparedModel:
    """Prepare a single-GPU Mistral 5 instance."""
    if len(config.devices) != 1:
        raise ValueError("single-rank Mistral 5 preparation requires one device")
    return prepare_rank(
        snapshot,
        config,
        rank=0,
        group=None,
        progress=progress,
        core_storage=core_storage,
    )


__all__ = [
    "BatchInputs",
    "PreparationConfig",
    "prepare",
    "prepare_rank",
]
