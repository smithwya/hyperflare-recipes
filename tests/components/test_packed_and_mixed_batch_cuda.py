# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA and CUDA-graph tests for `PreparedMixedBatch`, `PreparedMixedGeneration`, and rotary/vision mixed state."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import DeviceRequestState, ERROR, RUNNING, RequestAdmission
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.preparation.compilation import compile_forward

from hyperflare_recipes.components.mixed_batch import (
    PreparedMixedBatch,
    PreparedMixedGeneration,
    mixed_sample_rows,
    mixed_token_capacity,
)
from hyperflare_recipes.components.paged_batch import (
    BatchInputs,
    ROTARY_OFFSET,
    RotaryBatchInputs,
)
from hyperflare_recipes.components.parallel import TensorParallelShard

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


class _DummyDecoder:
    """Deterministic functional decoder returning hidden states and sharp logits for mixed-graph testing."""

    def __init__(self, pool, *, vocab_size: int, hidden_size: int, samples: int, device: torch.device):
        self.pool = pool
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.head = SimpleNamespace(gather=SimpleNamespace(runtime=None))
        self.scratch = SimpleNamespace(logits=torch.zeros((samples, vocab_size), dtype=torch.bfloat16, device=device))

    def release_outputs(self):
        self.scratch = None

    def __call__(self, metadata, *, partitions=None):
        # Encode each token's (token_id + position + 1) into hidden[:, 0] and select
        # deterministic argmax token `(token_id + 3) % vocab_size` on sampled rows.
        tokens = metadata.token_ids
        pos = metadata.positions.clamp_min(0)
        per_tok_hidden = torch.zeros((tokens.numel(), self.hidden_size), dtype=torch.bfloat16, device=tokens.device)
        per_tok_hidden[:, 0] = (tokens + pos + 1).to(torch.bfloat16)
        sampled_hidden = per_tok_hidden[metadata.sample_indices]
        sampled_tokens = tokens[metadata.sample_indices]
        target_next = (sampled_tokens + 3) % self.vocab_size
        vocab_ids = torch.arange(self.vocab_size, device=tokens.device)
        logits = torch.where(
            vocab_ids[None, :] == target_next[:, None],
            torch.tensor(10.0, dtype=torch.bfloat16, device=tokens.device),
            torch.tensor(-10.0, dtype=torch.bfloat16, device=tokens.device),
        )
        return sampled_hidden, logits, None, None


class _DummyRotaryPool:
    def __init__(self, device: torch.device, rows: int = 8, pages: int = 32, hidden: int = 8):
        self.memory_capacity = torch.tensor([rows, pages], dtype=torch.int64, device=device)
        self.last_hidden = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device)
        self._rotary = torch.zeros((rows, 1), dtype=torch.int64, device=device)
        self.layout = SimpleNamespace(rotary_region=ROTARY_OFFSET)

    def reserved_region(self, name: str):
        if name == ROTARY_OFFSET:
            return self._rotary
        raise KeyError(name)

    region = reserved_region


def _reset_mixed(requests, inputs, device, *, lanes, prefill_row: int):
    """Admit lanes = [(slot, gen, consumed, pending, length, state_row), ...] and clear unused slots."""
    for slot in range(requests.capacity):
        requests.status[slot] = 0
        requests.consumed_tokens[slot] = 0
        requests.generated_tokens[slot] = 0
        requests.pending_token[slot] = -1
        requests.error_code[slot] = 0
    inputs.row_slot_ids.fill_(-1)
    inputs.row_generations.zero_()
    inputs.query_lengths.zero_()
    inputs.token_ids.zero_()
    inputs.request_state_rows.zero_()
    inputs.sample_enabled.zero_()
    inputs.prefill_row.fill_(prefill_row)
    if isinstance(inputs, RotaryBatchInputs):
        inputs.prefill_positions.zero_()
    for row, (slot, gen, consumed, pending, length, state_row) in enumerate(lanes):
        admit_len = max(consumed + max(length, 0), 1)
        requests.admit(
            slot,
            RequestAdmission(generation=gen, seed=0, temperature=1.0, top_k=1, max_new_tokens=64),
            [1] * admit_len,
            consumed_tokens=consumed,
        )
        requests.pending_token[slot] = pending
        inputs.request_state_rows[slot, 0] = state_row
        inputs.row_slot_ids[row] = slot
        inputs.row_generations[row] = gen
        inputs.query_lengths[row] = length
        inputs.sample_enabled[row] = 1
        inputs.page_tables[slot].copy_(
            torch.tensor([slot * 4 + j for j in range(4)], dtype=torch.int32, device=device)
        )
    inputs.live_rows.fill_(len(lanes))


@torch.no_grad()
def test_prepared_mixed_generation_cuda_graph_roles_and_error_handling():
    device = torch.device("cuda", 0)
    batch, width, prefill = 4, 1, 16
    tokens = mixed_token_capacity(batch, width, prefill)
    samples = mixed_sample_rows(batch, width)
    vocab, hidden = 64, 8

    requests = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=4)
    inputs = BatchInputs.allocate(tokens, 4, device, capacity=4, mixed=True)
    pool = SimpleNamespace(
        memory_capacity=torch.tensor([8, 32], dtype=torch.int64, device=device),
        last_hidden=torch.zeros((8, hidden), dtype=torch.bfloat16, device=device),
    )
    completion = CompletionOutputs.allocate((2, 4, VECTOR_TOKENS_FIELD + 1), device=device)
    prompt_completion, decode_completion = completion.private(), completion.private()
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.ones(1, dtype=torch.int64, device=device)

    decoder = _DummyDecoder(pool, vocab_size=vocab, hidden_size=hidden, samples=samples, device=device)
    mixed_batch = PreparedMixedBatch(
        inputs,
        requests,
        batch=batch,
        width=width,
        prefill=prefill,
        blocks=4,
        shard=TensorParallelShard(0, 1),
        pool=pool,
        build_partitions=True,
    )
    gen = PreparedMixedGeneration(
        decoder,
        mixed_batch,
        completion,
        prompt_completion,
        decode_completion,
        frame,
        sequence,
        runtime=None,
        coordinator=None,
        session=None,
        name="test_mixed",
        save_last_hidden=True,
        pass_partitions=True,
    )

    compiled = compile_forward(gen)
    compiled()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()

    try:
        # 1. Mixed round: decode at row 0 (slot 0), prompt at row 1 (slot 1, len=5), decode at row 2 (slot 2).
        #    Helios places PromptToken at cu[prefill_row] = 1..6!
        _reset_mixed(
            requests,
            inputs,
            device,
            lanes=[
                (0, 1, 10, 7, 1, 1),   # decode row 0: pending token 7 -> next (7+3)=10
                (1, 2, 0, -1, 5, 2),   # prompt row 1: 5 tokens [11,12,13,14,15] -> next (15+3)=18
                (2, 3, 20, 9, 1, 3),   # decode row 2: pending token 9 -> next (9+3)=12
            ],
            prefill_row=1,
        )
        # Put sentinel tokens at index 0 (decode lane 0) and index 6 (decode lane 2) to prove prompt reads cu[1]=1..6.
        inputs.token_ids[0] = 55
        inputs.token_ids[1:6].copy_(torch.tensor([11, 12, 13, 14, 15], dtype=torch.int64, device=device))
        inputs.token_ids[6] = 56
        pool.last_hidden.zero_()
        sequence.fill_(10)

        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before

        assert requests.status[:3].tolist() == [RUNNING, RUNNING, RUNNING]
        assert requests.consumed_tokens[:3].tolist() == [11, 5, 21]
        assert requests.pending_token[:3].tolist() == [10, 18, 12]
        assert pool.last_hidden[1, 0].item() == float(7 + 10 + 1)
        assert pool.last_hidden[2, 0].item() == float(15 + 4 + 1)
        assert pool.last_hidden[3, 0].item() == float(9 + 20 + 1)
        # Completion records frame 0: [gen, seq, consumed, generated, token, status, error_code, ...].
        recs = completion.records[0]
        assert recs[0, 1].item() == 10 and recs[0, 5].item() == RUNNING and recs[0, 4].item() == 10
        assert recs[1, 1].item() == 10 and recs[1, 5].item() == RUNNING and recs[1, 4].item() == 18
        assert recs[2, 1].item() == 10 and recs[2, 5].item() == RUNNING and recs[2, 4].item() == 12

        # 2. Decode-only round through MIXED graph (prefill_row = -1).
        _reset_mixed(
            requests,
            inputs,
            device,
            lanes=[
                (0, 4, 3, 20, 1, 1),
                (1, 5, 4, 21, 1, 2),
            ],
            prefill_row=-1,
        )
        sequence.fill_(11)
        graph.replay()
        torch.cuda.synchronize()
        assert requests.consumed_tokens[:2].tolist() == [4, 5]
        assert requests.pending_token[:2].tolist() == [23, 24]

        # 3. Cross-role duplicate slot (slot 0 in both prompt row 0 and decode row 1) must fail closed with error 32.
        _reset_mixed(
            requests,
            inputs,
            device,
            lanes=[
                (0, 6, 0, -1, 4, 1),
                (0, 6, 0, -1, 1, 1),
            ],
            prefill_row=0,
        )
        inputs.token_ids[:4].copy_(torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=device))
        sequence.fill_(12)
        graph.replay()
        torch.cuda.synchronize()
        assert requests.status[0].item() == ERROR
        assert requests.error_code[0].item() == 32
        assert requests.consumed_tokens[0].item() == 0
        assert completion.records[0, 0, 1].item() == 12
        assert completion.records[0, 0, 5].item() == ERROR
        assert completion.records[0, 0, 6].item() == 32

        # 4. Out-of-range prefill_row=99 must mark submitted slots ERROR/32 with zero state mutation.
        _reset_mixed(
            requests,
            inputs,
            device,
            lanes=[(2, 7, 8, 5, 1, 3)],
            prefill_row=99,
        )
        sequence.fill_(13)
        graph.replay()
        torch.cuda.synchronize()
        assert requests.status[2].item() == ERROR
        assert requests.error_code[2].item() == 32
        assert requests.consumed_tokens[2].item() == 8
        assert requests.pending_token[2].item() == 5
        assert completion.records[0, 2, 1].item() == 13
        assert completion.records[0, 2, 5].item() == ERROR
        assert completion.records[0, 2, 6].item() == 32
    finally:
        del graph
        torch.cuda.synchronize()


@torch.no_grad()
def test_prepared_mixed_batch_rotary_vision_and_partitions_cuda():
    device = torch.device("cuda", 0)
    batch, width, prefill = 4, 1, 16
    tokens = mixed_token_capacity(batch, width, prefill)
    requests = DeviceRequestState.allocate(device, vocab_size=64, capacity=4)
    inputs = RotaryBatchInputs.allocate(tokens, 4, device, capacity=4, mixed=True)
    pool = _DummyRotaryPool(device)
    vision_prefill = PrefillVisionInputs.allocate(tokens, device)
    vision_state = VisionState(inputs, vision_prefill, requests, image_token=50, features=16, hidden=8, image_slots=2)

    mixed_batch = PreparedMixedBatch(
        inputs,
        requests,
        batch=batch,
        width=width,
        prefill=prefill,
        blocks=4,
        shard=TensorParallelShard(0, 1),
        pool=pool,
        vision_state=vision_state,
        build_partitions=True,
    )
    mixed_batch.functional()

    # Decode at row 0 (slot 0, state_row 1, rotary_offset=7), prompt at row 1 (slot 1, state_row 2, len=3).
    _reset_mixed(
        requests,
        inputs,
        device,
        lanes=[
            (0, 1, 10, 5, 1, 1),
            (1, 2, 0, -1, 3, 2),
        ],
        prefill_row=1,
    )
    pool._rotary[1, 0] = 7
    pool._rotary[2, 0] = 0
    inputs.token_ids[1:4].copy_(torch.tensor([10, 50, 12], dtype=torch.int64, device=device))
    # 3-axis positions for prompt at cu[1]=1..4: max axis is 20 -> committed rotary_offset = 21 - 3 = 18.
    inputs.prefill_positions[1:4].copy_(
        torch.tensor([[0, 0, 0], [1, 20, 2], [2, 2, 2]], dtype=torch.int64, device=device)
    )
    vision_state.generation[1] = 2
    vision_state.count[1] = 4
    vision_prefill.vision_feature_slot.fill_(0)
    vision_prefill.vision_token_indices.fill_(-1)
    vision_prefill.vision_token_indices[2] = 1  # matches token_ids[2] == 50 (image_token)

    split, validation = mixed_batch.validate()
    combined, prompt_meta, decode_meta, partitions = mixed_batch.begin(validation, split=split)
    mixed_batch.finish(prompt_meta, decode_meta, split=split)

    assert requests.status[:2].tolist() == [RUNNING, RUNNING]
    # Decode token at combined offset 0 rotated by pos(10) + offset(7) = 17 on all 3 axes.
    assert combined.rotary_positions[0].tolist() == [17, 17, 17]
    # Prompt tokens at combined offsets 1..4 carry exact 3-axis positions.
    assert combined.rotary_positions[1:4].tolist() == [[0, 0, 0], [1, 20, 2], [2, 2, 2]]
    # Decode row's rotary offset stays 7; prompt row's rotary offset commits to 21 - 3 = 18.
    assert pool._rotary[1, 0].item() == 7
    assert pool._rotary[2, 0].item() == 18

    # Verify FunctionalMixedPartitions gather/combine exact round-trip for live tokens.
    src = torch.arange(tokens * 4, dtype=torch.bfloat16, device=device).view(tokens, 4)
    p_part, d_part = partitions.parts
    p_vals = p_part.gather(src)
    d_vals = d_part.gather(src)
    assert torch.equal(p_vals[:3], src[1:4])
    assert torch.equal(p_vals[3:], torch.zeros_like(p_vals[3:]))
    assert torch.equal(d_vals[:1], src[0:1])
    assert torch.equal(d_vals[1:], torch.zeros_like(d_vals[1:]))
    rebuilt = partitions.combine((p_vals, d_vals))
    assert torch.equal(rebuilt[:4], src[:4])

    # Invalid vision feature index on prompt row must reject ONLY prompt slot 1 while decode slot 0 still advances!
    _reset_mixed(
        requests,
        inputs,
        device,
        lanes=[
            (0, 3, 12, 6, 1, 1),
            (1, 4, 0, -1, 2, 2),
        ],
        prefill_row=1,
    )
    inputs.token_ids[1:3].copy_(torch.tensor([10, 50], dtype=torch.int64, device=device))
    vision_state.generation[1] = 4
    vision_state.count[1] = 1
    vision_prefill.vision_feature_slot.fill_(0)
    vision_prefill.vision_token_indices.fill_(-1)
    vision_prefill.vision_token_indices[2] = 9  # out of range >= count(1)

    split2, val2 = mixed_batch.validate()
    combined2, p_meta2, d_meta2, _ = mixed_batch.begin(val2, split=split2)
    mixed_batch.finish(p_meta2, d_meta2, split=split2)
    assert requests.status[0].item() == RUNNING
    assert requests.consumed_tokens[0].item() == 13
    assert requests.status[1].item() == ERROR
    assert requests.error_code[1].item() == 32
    assert requests.consumed_tokens[1].item() == 0
    assert combined2.lengths[:2].tolist() == [1, 0]


@torch.no_grad()
def test_prepared_mixed_batch_multi_row_speculative_width_and_page_tokens_cuda():
    device = torch.device("cuda", 0)
    batch, width, prefill = 2, 4, 8
    tokens = mixed_token_capacity(batch, width, prefill)
    requests = DeviceRequestState.allocate(device, vocab_size=64, capacity=4)
    inputs = BatchInputs.allocate(tokens, 4, device, capacity=4, mixed=True)
    pool = SimpleNamespace(
        memory_capacity=torch.tensor([8, 32], dtype=torch.int64, device=device),
        last_hidden=torch.zeros((8, 8), dtype=torch.bfloat16, device=device),
    )

    mixed_batch = PreparedMixedBatch(
        inputs,
        requests,
        batch=batch,
        width=width,
        prefill=prefill,
        blocks=4,
        shard=TensorParallelShard(0, 1),
        pool=pool,
        page_tokens=64,
    )
    mixed_batch.functional()

    # Row 0 decodes at position 63 with verification limit 4 (crosses into page 1 under 64-token pages);
    # row 1 prefills 4 prompt tokens starting at position 0.
    _reset_mixed(
        requests,
        inputs,
        device,
        lanes=[
            (0, 1, 63, 7, 4, 1),
            (1, 2, 0, -1, 4, 2),
        ],
        prefill_row=1,
    )
    inputs.page_tables[0, 1] = 3  # second 64-token page required for positions 63..66
    inputs.token_ids[4:8].copy_(torch.tensor([21, 22, 23, 24], dtype=torch.int64, device=device))

    split, validation = mixed_batch.validate()
    prompt_meta, decode_meta = mixed_batch.begin_roles(validation, split=split)
    assert requests.status[:2].tolist() == [RUNNING, RUNNING]
    assert prompt_meta.lengths[0].item() == 4
    assert prompt_meta.token_ids[:4].tolist() == [21, 22, 23, 24]
    assert decode_meta.lengths[:2].tolist() == [1, 0]

    # Missing page 1 on row 0 must fail page-table validation under 64-token pages.
    _reset_mixed(
        requests,
        inputs,
        device,
        lanes=[
            (0, 3, 63, 7, 4, 1),
            (1, 4, 0, -1, 4, 2),
        ],
        prefill_row=1,
    )
    inputs.page_tables[0, 1] = -1
    split_bad, val_bad = mixed_batch.validate()
    prompt_meta_bad, decode_meta_bad = mixed_batch.begin_roles(val_bad, split=split_bad)
    assert requests.status[0].item() == ERROR
    assert requests.status[1].item() == RUNNING
    assert decode_meta_bad.lengths[:2].tolist() == [0, 0]
    assert prompt_meta_bad.lengths[0].item() == 4
