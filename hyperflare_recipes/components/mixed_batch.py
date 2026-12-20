# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared `MIXED` graph packing, validation, contract builders, and width-1 execution."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from ignition.components.sampling import PreparedSampling, RUNNING
from ignition.components.state import save_hidden
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from hyperflare_recipes.components.collectives import PreparedAllReduce, prepare_sampling_broadcast
from hyperflare_recipes.components.paged_batch import (
    BatchInputs,
    Metadata,
    RotaryBatchInputs,
    prepare_batch,
)
from hyperflare_recipes.components.recurrent import DeltaMetadata


def mixed_token_capacity(batch: int, width: int, prefill: int) -> int:
    """Packed token capacity for Helios `MIXED(batch, width, prefill)`."""
    if batch < 2 or width < 1 or prefill < 1:
        raise ValueError("mixed token capacity requires batch >= 2, width >= 1, and prefill >= 1")
    return prefill + (batch - 1) * width


def mixed_sample_rows(batch: int, width: int) -> int:
    """Sampled logit rows for a mixed graph: `batch * width` decode/verify rows plus one prompt row."""
    if batch < 2 or width < 1:
        raise ValueError("mixed sample rows require batch >= 2 and width >= 1")
    return batch * width + 1


def mixed_graph_name(batch: int, width: int, prefill: int, *, suffix: str = "") -> str:
    """Canonical graph name for a `MIXED` shape."""
    return f"mixed{batch}x{width}p{prefill}{suffix}"


def mixed_catalog_shapes(
    mixed_prefill,
    *,
    max_concurrency: int,
    prefill_chunk: int,
    speculation,
) -> tuple[tuple[bool, int, int, int], ...]:
    """Return `(speculation_enabled, batch, width, prefill)` shapes when `--mixed-prefill` is active."""
    if mixed_prefill is None or not mixed_prefill.enabled:
        return ()
    return mixed_prefill.shapes(max_concurrency, prefill_chunk, speculation)


def non_mixed_forward_inputs(inputs, *, exclude: tuple[str, ...] = (), extra: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Graph input names for non-mixed graphs, excluding `prefill_row`."""
    skip = {"prefill_row", *exclude}
    return (
        *(name for name in inputs.buffers() if name not in skip),
        "sampling_grammar_mask",
        *extra,
    )


def mixed_forward_inputs(inputs, *, extra: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Graph input names for `MIXED` graphs, including `prefill_row`."""
    return (*inputs.buffers(), "sampling_grammar_mask", *extra)


def mixed_contract_inputs(
    inputs: dict[str, dict],
    *,
    world_size: int = 1,
    keep_decode_tokens: bool = False,
) -> dict[str, dict]:
    """Normalize `decode` and `mixed` text input bindings for `contract.graph_contracts`."""
    if world_size == 1 and not keep_decode_tokens and "decode" in inputs:
        inputs["decode"].pop("token_ids", None)
    if "mixed" in inputs:
        inputs["mixed"]["token_ids"] = c.binding("token_ids", p.PROMPT_TOKEN, p.PACKED_TOKEN)
        inputs["mixed"]["prefill_row"] = c.binding("prefill_row", p.PREFILL_ROW, p.SCALAR)
    return inputs


@dataclass(frozen=True)
class FunctionalMixedPartition:
    """Gather one role's packed token slice from combined mixed activations."""

    mode: str
    metadata: object
    indices: torch.Tensor
    valid: torch.Tensor

    def gather(self, source: torch.Tensor) -> torch.Tensor:
        return torch.where(self.valid.view((-1,) + (1,) * (source.ndim - 1)), source[self.indices], 0)


@dataclass(frozen=True)
class FunctionalMixedPartitions:
    """Combine prompt and decode role results back into mixed token order."""

    parts: tuple[FunctionalMixedPartition, FunctionalMixedPartition]
    is_prompt: torch.Tensor
    prompt_source: torch.Tensor
    decode_source: torch.Tensor

    def combine(self, values: list[torch.Tensor] | tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        prompt, decode = values
        shape = (self.is_prompt.numel(),) + (1,) * (prompt.ndim - 1)
        return torch.where(self.is_prompt.view(shape), prompt[self.prompt_source], decode[self.decode_source])


@dataclass(frozen=True)
class _InitPartition:
    mode: str
    metadata: object
    scratch: object


@dataclass(frozen=True)
class MixedInitPartitions:
    """Preparation-time role metadata and scratch passed to `PreparedGDN(..., partitions=...)`."""

    parts: tuple[_InitPartition, _InitPartition]

    @classmethod
    def for_gdn(cls, *, prompt_tokens: int, decode_rows: int, decode_tokens: int,
                prompt_scratch, decode_scratch, device: torch.device) -> "MixedInitPartitions":
        prompt_delta = DeltaMetadata.allocate(1, device)
        decode_delta = DeltaMetadata.allocate(decode_rows, device)
        return cls((
            _InitPartition("prefill", prompt_delta, prompt_scratch.rows(prompt_tokens)),
            _InitPartition("decode", decode_delta, decode_scratch.rows(decode_tokens)),
        ))


@dataclass(frozen=True)
class MixedSplit:
    """Functional per-step role inputs and framing validation masks."""

    prompt_inputs: BatchInputs
    decode_inputs: BatchInputs
    prompt_row: torch.Tensor
    prompt_present: torch.Tensor
    decode_present: torch.Tensor
    prompt_vision_indices: torch.Tensor | None


def _role_example_inputs(inputs: BatchInputs, tokens: int) -> BatchInputs:
    base = dict(
        request_state_rows=inputs.request_state_rows,
        row_slot_ids=torch.full_like(inputs.row_slot_ids, -1),
        row_generations=torch.zeros_like(inputs.row_generations),
        live_rows=torch.zeros_like(inputs.live_rows),
        query_lengths=torch.zeros_like(inputs.query_lengths),
        token_ids=torch.zeros_like(inputs.token_ids[:tokens]),
        page_tables=inputs.page_tables,
        sample_enabled=torch.zeros_like(inputs.sample_enabled),
        prefill_row=None,
        steering_scales=(
            None if inputs.steering_scales is None else torch.zeros_like(inputs.steering_scales)
        ),
    )
    if isinstance(inputs, RotaryBatchInputs):
        return RotaryBatchInputs(
            **base,
            prefill_positions=torch.zeros_like(inputs.prefill_positions[:tokens]),
        )
    return BatchInputs(**base)


def _delta_metadata(metadata: Metadata) -> DeltaMetadata:
    sequences = metadata.starts.numel()
    active = metadata.lengths > 0
    device = metadata.starts.device
    state_indices = torch.zeros((sequences, 1), dtype=torch.int64, device=device)
    state_indices[:, 0].copy_(metadata.state_rows)
    return DeltaMetadata(
        metadata.query_start_loc,
        torch.where(active, metadata.state_rows, -1),
        metadata.starts == 0,
        torch.ones((sequences,), dtype=torch.int32, device=device),
        state_indices,
        torch.where(metadata.starts > 0, metadata.state_rows, 0),
        metadata.state_rows,
        torch.zeros((sequences,), dtype=torch.int64, device=device),
        torch.zeros((sequences,), dtype=torch.int32, device=device),
        metadata.live_counts[1:],
        metadata.live_counts[:1],
    )


def _validate_mixed_vision(vision_state, prompt_inputs, prompt_vision_indices, tokens, lengths):
    slot = prompt_inputs.row_slot_ids[:1].long().clamp(0, vision_state.requests.capacity - 1)
    live = torch.arange(tokens.numel(), device=tokens.device) < lengths[0]
    visual = prompt_vision_indices >= 0
    valid = (prompt_vision_indices == -1) | (
        visual
        & (prompt_vision_indices < vision_state.count[slot])
        & (prompt_vision_indices < vision_state.arena.shape[1])
    )
    if vision_state.image_token is not None:
        valid &= ~visual | (tokens == vision_state.image_token)
    valid &= ~visual | (vision_state.generation[slot] == prompt_inputs.row_generations[0])
    valid &= ~visual | (
        (vision_state.feature_slot >= 0) & (vision_state.feature_slot < vision_state.arena.shape[0])
    )
    return (~live | valid).all()


def combine_mixed_metadata(
    prompt_meta: Metadata,
    decode_meta: Metadata,
    *,
    prompt_row: torch.Tensor,
    tokens: int,
    width: int,
    live_rows: torch.Tensor,
    build_partitions: bool = False,
) -> tuple[Metadata, FunctionalMixedPartitions | None]:
    """Merge validated single-row prompt metadata and B-row decode/verify metadata into one `Metadata`."""
    device = prompt_meta.starts.device
    batch = decode_meta.starts.numel()
    prefill = prompt_meta.token_ids.numel()
    decode_cap = decode_meta.token_ids.numel()
    row_ids = torch.arange(batch, device=device)
    has_prompt = prompt_meta.lengths[0] > 0
    is_prompt_row = has_prompt & (row_ids == prompt_row)

    starts = torch.where(is_prompt_row, prompt_meta.starts[0], decode_meta.starts)
    lengths = torch.where(is_prompt_row, prompt_meta.lengths[0], decode_meta.lengths)
    state_rows = torch.where(is_prompt_row, prompt_meta.state_rows[0], decode_meta.state_rows)
    page_table = torch.where(is_prompt_row[:, None], prompt_meta.page_table[0:1], decode_meta.page_table)

    ends = lengths.cumsum(0, dtype=torch.int32)
    begins = ends - lengths
    cu = torch.cat((torch.zeros(1, dtype=torch.int32, device=device), ends))

    offsets = torch.arange(tokens, device=device)
    request = (offsets[:, None] >= ends[None, :]).sum(1).clamp(max=batch - 1)
    live = offsets < ends[-1]
    within = offsets - begins[request]
    is_prompt = live & (request == prompt_row) & has_prompt

    prompt_source = within.clamp(0, prefill - 1)
    decode_source = (decode_meta.query_start_loc[request] + within).clamp(0, decode_cap - 1)
    token_ids = torch.where(
        live,
        torch.where(is_prompt, prompt_meta.token_ids[prompt_source], decode_meta.token_ids[decode_source]),
        0,
    )
    positions = torch.where(live, starts[request] + within, -1)

    rotary = None
    if prompt_meta.rotary_positions is not None or decode_meta.rotary_positions is not None:
        if prompt_meta.rotary_positions is None or decode_meta.rotary_positions is None:
            raise ValueError("mixed rotary metadata requires rotary positions on both roles")
        p_rope = prompt_meta.rotary_positions
        axes = p_rope.shape[1]
        d_rope = decode_meta.rotary_positions
        if d_rope.shape[1] == 1 and axes > 1:
            d_rope = d_rope.expand(-1, axes)
        rotary = torch.where(
            live[:, None],
            torch.where(is_prompt[:, None], p_rope[prompt_source], d_rope[decode_source]),
            -1,
        )

    steering_scale = None
    if prompt_meta.steering_scale is not None or decode_meta.steering_scale is not None:
        if prompt_meta.steering_scale is None or decode_meta.steering_scale is None:
            raise ValueError("mixed steering metadata requires steering scales on both roles")
        steering_scale = torch.where(
            live[:, None],
            torch.where(
                is_prompt[:, None],
                prompt_meta.steering_scale[prompt_source],
                decode_meta.steering_scale[decode_source],
            ),
            0.0,
        )

    cols = torch.arange(width, device=device)
    decode_samples = (begins[:, None] + cols).clamp(0, tokens - 1).reshape(-1).to(torch.int64)
    prompt_sample = (ends[prompt_row] - 1).clamp(0, tokens - 1).reshape(1).to(torch.int64)
    sample_indices = torch.cat((decode_samples, prompt_sample), dim=0)

    combined = Metadata(
        token_ids=token_ids,
        sample_indices=sample_indices,
        query_start_loc=cu,
        state_rows=state_rows,
        starts=starts,
        lengths=lengths,
        requests=request,
        positions=positions,
        page_table=page_table,
        token_page_table=page_table[request],
        live_counts=torch.cat((ends[-1:], live_rows.clamp(0, batch).reshape(1).to(torch.int32))),
        max_query_tokens=max(prefill, width),
        rotary_positions=rotary,
        steering_scale=steering_scale,
    )

    partitions = None
    if build_partitions:
        p_offsets = torch.arange(prefill, device=device)
        prompt_indices = (begins[prompt_row] + p_offsets).clamp(0, tokens - 1).to(torch.int64)
        prompt_valid = p_offsets < prompt_meta.lengths[0]
        d_offsets = torch.arange(decode_cap, device=device)
        d_req = decode_meta.requests
        d_within = d_offsets - decode_meta.query_start_loc[d_req]
        decode_indices = (begins[d_req] + d_within).clamp(0, tokens - 1).to(torch.int64)
        decode_valid = decode_meta.positions >= 0
        partitions = FunctionalMixedPartitions(
            parts=(
                FunctionalMixedPartition("prefill", _delta_metadata(prompt_meta), prompt_indices, prompt_valid),
                FunctionalMixedPartition("decode", _delta_metadata(decode_meta), decode_indices, decode_valid),
            ),
            is_prompt=is_prompt,
            prompt_source=prompt_source,
            decode_source=decode_source,
        )
    return combined, partitions


class PreparedMixedBatch:
    """Role-splitting validation, metadata packing, and token/rotary commits for `MIXED` graphs."""

    def __init__(
        self,
        inputs: BatchInputs,
        requests,
        *,
        batch: int,
        width: int,
        prefill: int,
        blocks: int,
        shard,
        pool,
        vision_state=None,
        build_partitions: bool = False,
        steering: bool = False,
        page_tokens: int | None = None,
    ):
        if inputs.prefill_row is None:
            raise ValueError("PreparedMixedBatch requires BatchInputs allocated with mixed=True")
        self.inputs = inputs
        self.requests = requests
        self.batch = batch
        self.width = width
        self.prefill = prefill
        self.tokens = mixed_token_capacity(batch, width, prefill)
        self.shard = shard
        self.pool = pool
        self.vision_state = vision_state
        self.build_partitions = bool(build_partitions)
        device = inputs.token_ids.device

        prompt_example = _role_example_inputs(inputs, prefill)
        decode_example = _role_example_inputs(inputs, batch * width)
        prompt_meta = Metadata.allocate(prefill, 1, blocks, device, samples=1, steering=steering)
        decode_meta = Metadata.allocate(
            batch * width,
            batch,
            blocks,
            device,
            samples=batch,
            max_query_tokens=width,
            steering=steering,
        )
        batch_kwargs = {} if page_tokens is None else {"page_tokens": page_tokens}
        self.prompt_batch = prepare_batch(
            prompt_example,
            requests,
            prompt_meta,
            mode="prefill",
            shard=shard,
            pool=pool,
            **batch_kwargs,
        )
        self.decode_batch = prepare_batch(
            decode_example,
            requests,
            decode_meta,
            mode="decode",
            shard=shard,
            pool=pool,
            verification_width=width,
            **batch_kwargs,
        )
        capacity = requests.capacity
        self.validation_input = torch.zeros((1, max(8, 2 * capacity)), dtype=torch.bfloat16, device=device)
        self.validation_sum = torch.zeros_like(self.validation_input)

    def functional(self):
        self.prompt_batch.functional(dynamic_inputs=True)
        self.decode_batch.functional(dynamic_inputs=True)
        self.validation_input = self.validation_sum = None
        return self

    def validate(self) -> tuple[MixedSplit, torch.Tensor]:
        i, r = self.inputs, self.requests
        device = r.generation.device
        capacity = r.capacity
        rows = torch.arange(self.batch, device=device)
        slot_ids = torch.arange(capacity, device=device)

        live_rows_1d = i.live_rows.reshape(1)
        prefill_row_1d = i.prefill_row.reshape(1)
        live_rows_ok = (live_rows_1d >= 0) & (live_rows_1d <= self.batch)
        prefill_row_ok = (prefill_row_1d == -1) | (
            (prefill_row_1d >= 0) & (prefill_row_1d < live_rows_1d) & (prefill_row_1d < self.batch)
        )
        submitted = live_rows_ok & (rows < live_rows_1d)
        raw_lengths = i.query_lengths[: self.batch]
        raw_lengths_i64 = raw_lengths.long()
        nonneg_lengths = torch.where(submitted, raw_lengths_i64.clamp_min(0), 0)
        ends = nonneg_lengths.cumsum(0)
        cu = torch.cat((torch.zeros(1, dtype=torch.int64, device=device), ends))
        framing_ok = (
            live_rows_ok
            & prefill_row_ok
            & ~(submitted & (raw_lengths_i64 < 0)).any()
            & (ends[-1:] <= self.tokens)
        )

        raw_slots = i.row_slot_ids[: self.batch].long()
        safe_raw = raw_slots.clamp(0, capacity - 1)
        raw_submitted = rows < live_rows_1d
        raw_resident = (
            raw_submitted
            & (raw_slots >= 0)
            & (raw_slots < capacity)
            & (i.row_generations[: self.batch] == r.generation[safe_raw])
        )
        raw_dup = ((raw_slots[:, None] == raw_slots[None, :]) & raw_resident[:, None] & raw_resident[None, :]).sum(1) > 1
        raw_present = raw_resident & (r.status[safe_raw] == RUNNING)
        present = framing_ok & (prefill_row_1d >= 0)
        row = prefill_row_1d.long().clamp(0, self.batch - 1)
        is_prompt_row = present & (rows == row)
        decode_len_bad = (
            raw_present & ~is_prompt_row & (raw_lengths_i64 != 1)
            if self.width == 1
            else torch.zeros_like(raw_present)
        )
        raw_bad = raw_present & (~framing_ok | raw_dup | decode_len_bad)
        global_bad_slots = ((slot_ids[:, None] == raw_slots[None, :]) & raw_bad[None, :]).any(1)
        global_present_slots = ((slot_ids[:, None] == raw_slots[None, :]) & raw_present[None, :]).any(1)

        p_offsets = torch.arange(self.prefill, device=device)
        prompt_length = torch.where(present, nonneg_lengths[row], 0)
        prompt_indices = (cu[row] + p_offsets).clamp(0, self.tokens - 1)
        prompt_valid = present & (p_offsets < prompt_length)
        prompt_tokens = torch.where(prompt_valid, i.token_ids[prompt_indices], 0)
        prompt_base = dict(
            request_state_rows=i.request_state_rows,
            row_slot_ids=torch.where(present, i.row_slot_ids[row], -1).reshape(1).to(torch.int32),
            row_generations=i.row_generations[row].reshape(1),
            live_rows=present.to(torch.int32).reshape(1),
            query_lengths=prompt_length.to(torch.int32).reshape(1),
            token_ids=prompt_tokens,
            page_tables=i.page_tables,
            sample_enabled=i.sample_enabled[row].reshape(1),
            prefill_row=None,
            steering_scales=(
                None if i.steering_scales is None else i.steering_scales[row].reshape(1)
            ),
        )
        if isinstance(i, RotaryBatchInputs):
            prompt_inputs = RotaryBatchInputs(
                **prompt_base,
                prefill_positions=i.prefill_positions[prompt_indices],
            )
        else:
            prompt_inputs = BatchInputs(**prompt_base)

        decode_lengths = torch.where(is_prompt_row, 0, torch.where(raw_submitted, raw_lengths.clamp_min(0), 0))
        decode_base = dict(
            request_state_rows=i.request_state_rows,
            row_slot_ids=torch.where(is_prompt_row, -1, i.row_slot_ids[: self.batch]).to(torch.int32),
            row_generations=i.row_generations[: self.batch],
            # Retain clamped live_rows even on framing failure so error completions still publish.
            live_rows=i.live_rows.clamp(0, self.batch).to(torch.int32),
            query_lengths=decode_lengths.to(torch.int32),
            token_ids=torch.zeros((self.batch * self.width,), dtype=torch.int64, device=device),
            page_tables=i.page_tables,
            sample_enabled=i.sample_enabled[: self.batch],
            prefill_row=None,
            steering_scales=(
                None if i.steering_scales is None else i.steering_scales[: self.batch]
            ),
        )
        if isinstance(i, RotaryBatchInputs):
            decode_inputs = RotaryBatchInputs(
                **decode_base,
                prefill_positions=torch.zeros((self.batch * self.width, 3), dtype=torch.int64, device=device),
            )
        else:
            decode_inputs = BatchInputs(**decode_base)

        prompt_validation, prompt_present = self.prompt_batch.validate(prompt_inputs)
        decode_validation, decode_present = self.decode_batch.validate(decode_inputs)

        prompt_vision_indices = None
        vision_bad_slots = torch.zeros(capacity, dtype=torch.bool, device=device)
        if self.vision_state is not None:
            prompt_vision_indices = torch.where(
                prompt_valid,
                self.vision_state.prefill.vision_token_indices[prompt_indices],
                -1,
            )
            vision_ok = _validate_mixed_vision(
                self.vision_state,
                prompt_inputs,
                prompt_vision_indices,
                prompt_tokens,
                prompt_inputs.query_lengths,
            )
            vision_bad_slots = prompt_present & ~vision_ok

        bad_slots = (
            global_bad_slots
            | vision_bad_slots
            | (prompt_validation[0, :capacity] > 0)
            | (decode_validation[0, :capacity] > 0)
        )
        present_slots = global_present_slots | prompt_present | decode_present
        validation = torch.zeros((1, max(8, 2 * capacity)), dtype=torch.bfloat16, device=device)
        validation[0, :capacity].copy_(bad_slots)
        validation[0, capacity : 2 * capacity].copy_(present_slots)

        split = MixedSplit(
            prompt_inputs=prompt_inputs,
            decode_inputs=decode_inputs,
            prompt_row=row,
            prompt_present=prompt_present,
            decode_present=decode_present | global_present_slots,
            prompt_vision_indices=prompt_vision_indices,
        )
        return split, validation

    def begin_roles(
        self,
        totals: torch.Tensor,
        *,
        split: MixedSplit,
    ) -> tuple[Metadata, Metadata]:
        prompt_meta = self.prompt_batch.begin(totals, present=split.prompt_present, inputs=split.prompt_inputs)
        decode_meta = self.decode_batch.begin(totals, present=split.decode_present, inputs=split.decode_inputs)
        return prompt_meta, decode_meta

    def begin(
        self,
        totals: torch.Tensor,
        *,
        split: MixedSplit,
    ) -> tuple[Metadata, Metadata, Metadata, FunctionalMixedPartitions | None]:
        prompt_meta, decode_meta = self.begin_roles(totals, split=split)
        combined, partitions = combine_mixed_metadata(
            prompt_meta,
            decode_meta,
            prompt_row=split.prompt_row,
            tokens=self.tokens,
            width=self.width,
            live_rows=self.inputs.live_rows,
            build_partitions=self.build_partitions,
        )
        return combined, prompt_meta, decode_meta, partitions

    def finish(self, prompt_meta: Metadata, decode_meta: Metadata, *, split: MixedSplit) -> None:
        self.prompt_batch.finish(prompt_meta, inputs=split.prompt_inputs)
        self.decode_batch.finish(decode_meta, inputs=split.decode_inputs)


class PreparedMixedGeneration:
    """Width-1 `MIXED` execution combining one prompt lane with up to `B - 1` decode lanes."""

    def __init__(
        self,
        decoder,
        mixed_batch: PreparedMixedBatch,
        completion,
        prompt_completion,
        decode_completion,
        frame,
        sequence,
        *,
        runtime,
        vocabulary_runtime=None,
        coordinator=None,
        session,
        name: str,
        save_last_hidden: bool = True,
        pass_partitions: bool = False,
    ):
        self.decoder = decoder
        self.mixed_batch = mixed_batch
        self.completion = completion
        self.prompt_completion = prompt_completion
        self.decode_completion = decode_completion
        self.frame = frame
        self.sequence = sequence
        self.save_last_hidden = bool(save_last_hidden)
        self.pass_partitions = bool(pass_partitions)
        self.batch = mixed_batch.batch

        self.validation = PreparedAllReduce(
            mixed_batch.validation_input,
            mixed_batch.validation_sum,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".validation",
        )
        requests = mixed_batch.requests
        b = mixed_batch.batch
        logits = decoder.scratch.logits
        if logits.shape[0] != b + 1:
            raise ValueError(f"PreparedMixedGeneration requires {b + 1} logit rows, got {logits.shape[0]}")

        dummy_slots = torch.full((b,), -1, dtype=torch.int32, device=logits.device)
        dummy_gens = torch.zeros((b,), dtype=torch.int64, device=logits.device)
        dummy_live = torch.zeros((1,), dtype=torch.int32, device=logits.device)
        dummy_sample = torch.zeros((b,), dtype=torch.int32, device=logits.device)

        self.decode_sampler = PreparedSampling(
            logits[:b],
            requests,
            dummy_slots,
            dummy_gens,
            dummy_live,
            decode_completion,
            frame,
            sequence,
            sample_enabled=dummy_sample,
            grammar_delivery=False,
        )
        self.prompt_sampler = PreparedSampling(
            logits[b:],
            requests,
            dummy_slots[:1],
            dummy_gens[:1],
            dummy_live,
            prompt_completion,
            frame,
            sequence,
            sample_enabled=dummy_sample[:1],
            grammar_delivery=False,
        )
        self.decode_sampler.prepare()
        self.prompt_sampler.prepare()
        result_runtime = (
            decoder.head.gather.runtime
            if vocabulary_runtime is None and getattr(decoder, "head", None) is not None
            else vocabulary_runtime
        )
        prepare_sampling_broadcast(
            self.decode_sampler,
            runtime=result_runtime,
            session=session,
            coordinator=coordinator,
            name=name + ".decode.sampling",
        )
        prepare_sampling_broadcast(
            self.prompt_sampler,
            runtime=result_runtime,
            session=session,
            coordinator=coordinator,
            name=name + ".prompt.sampling",
        )
        self.decode_sampler.functional(session=session, dynamic_inputs=True)
        self.prompt_sampler.functional(session=session, dynamic_inputs=True)
        decoder.release_outputs()
        self.validation.functional(session=session)
        self.mixed_batch.functional()

    def __call__(self):
        self._run()

    def observe(self):
        """Return forward-local outputs and combined metadata for diagnostic consumers."""
        return self._run(observe=True)

    def _run(self, *, observe: bool = False):
        split, validation = self.mixed_batch.validate()
        combined, prompt_meta, decode_meta, partitions = self.mixed_batch.begin(
            self.validation(validation),
            split=split,
        )
        if self.pass_partitions:
            hidden, logits, _, _ = self.decoder(combined, partitions=partitions)
        else:
            hidden, logits, _, _ = self.decoder(combined)
        b = self.batch
        if self.save_last_hidden:
            save_hidden(hidden[:b], self.decoder.pool.last_hidden, decode_meta.state_rows, decode_meta.lengths > 0)
            save_hidden(hidden[b:], self.decoder.pool.last_hidden, prompt_meta.state_rows, prompt_meta.lengths > 0)
        self.mixed_batch.finish(prompt_meta, decode_meta, split=split)
        self.decode_sampler.run(
            logits[:b],
            slots=split.decode_inputs.row_slot_ids[:b],
            generations=split.decode_inputs.row_generations[:b],
            live_rows=split.decode_inputs.live_rows,
            sample_enabled=split.decode_inputs.sample_enabled[:b],
        )
        self.prompt_sampler.run(
            logits[b:],
            slots=split.prompt_inputs.row_slot_ids[:1],
            generations=split.prompt_inputs.row_generations[:1],
            live_rows=split.prompt_inputs.live_rows,
            sample_enabled=split.prompt_inputs.sample_enabled[:1],
        )
        self.completion.merge(
            self.prompt_completion,
            self.decode_completion,
            split.prompt_inputs.row_slot_ids[0],
            self.frame,
        )
        if observe:
            return {
                "target.live_counts": combined.live_counts,
                "target.starts": combined.starts,
                "target.lengths": combined.lengths,
                "target.query_start_loc": combined.query_start_loc,
                "target.token_ids": combined.token_ids,
                "target.positions": combined.positions,
                "target.hidden": hidden,
                "target.logits": logits,
            }
