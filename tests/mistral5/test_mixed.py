# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity tests for Mistral 5 mixed prefill and decode/verify execution."""

from __future__ import annotations

import os
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.mixed_batch import (
    PreparedMixedBatch,
    mixed_graph_name,
    mixed_sample_rows,
    mixed_token_capacity,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.mistral5 import contract, frontend
from hyperflare_recipes.recipes.mistral5.bootstrap import (
    BatchInputs,
    PreparationConfig,
    _PreparedMixedMTPGeneration,
    _PreparedMixedSpeculativeRound,
    _PreparedMixedTextGeneration,
    _SpeculativeContext,
    _absorb_capacities,
    _decode_batch_capacities,
    _mixed_decoder_tokens,
    _mixed_prompt_offset,
    _one_shot_all_reduce_tokens,
    _sample_rows,
    _vocabulary_gather_rows,
)
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.decoder import (
    DecoderScratch,
    DecoderWorkspaces,
    Mistral5Metadata,
    PreparedMistral5Decoder,
)
from hyperflare_recipes.recipes.mistral5.gdp import GDPMultiLayerRecords, MixedGDPMetadata
from hyperflare_recipes.recipes.mistral5.mlp import UngatedMLPWeights
from hyperflare_recipes.recipes.mistral5.pool import (
    PAGE_TOKENS,
    Mistral5StatePool,
    continuation_layout,
    page_specs,
)
from hyperflare_recipes.recipes.mistral5.recipe import RECIPE
from hyperflare_recipes.recipes.mistral5.speculative_state import ConvSpeculativeState
from hyperflare_recipes.recipes.mistral5.weights import (
    BlockWeights,
    DSAIndexerWeights,
    GDPWeights,
    LatentMoEWeights,
    Mistral5Weights,
    MTPWeights,
    RoutedMXFP4Weights,
    SparseMQAWeights,
    WideResidualWeights,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import DeviceRequestState, ERROR, RUNNING, RequestAdmission
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.parameters import MixedPrefillParameters
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature
from ignition.preparation.tuning import RecordedPreparationSession

_CUDA_ONLY = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)",
)


def _synthetic_mixed_config() -> Mistral5Config:
    """2-block (1 GDP + 1 Sparse MQA/DSA) Mistral 5 config using real b12x kernel head dimensions."""
    return Mistral5Config.from_dict(
        {
            "dim": 512,
            "n_layers": 4,
            "head_dim": 256,
            "hidden_dim": 1024,
            "n_heads": 4,
            "n_kv_heads": 1,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "vocab_size": 2048,
            "tied_embeddings": False,
            "max_position_embeddings": 4096,
            "nope": "nope",
            "hybrid_layer_pattern": "M-*-",
            "layer_naming_convention": "megatron",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": True,
            "gdp": {
                "n_qk_heads": 4,
                "n_v_heads": 4,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None},
                "num_householder": 3,
            },
            "dsa": {
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "topk": 2048,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": "off,off,full,off",
                "fp8_kv_cache": True,
                "fp8_indexer": True,
            },
            "moe": {
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1,
                "routed_scale": 1.0,
                "expert_hidden_dim": 128,
                "num_shared_experts": 1,
                "expert_latent_dim": 64,
                "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": False,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True,
                "router_bias_space": "score",
                "route_every_n": 1,
                "first_k_dense_replace": 2,
            },
            "residual": {
                "wide_residual": {
                    "num_residuals": 3,
                    "wide_embedding": False,
                    "write_init_scale": 0.01,
                    "retention": {"init": 0.999, "max_forget": 0.1},
                }
            },
        }
    )


def _synthetic_mixed_weights(cfg: Mistral5Config, device: torch.device, *, seed: int = 17) -> Mistral5Weights:
    gen = torch.Generator(device=device).manual_seed(seed)

    def rand_bf16(shape: tuple[int, ...], std: float = 0.05) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, device=device, dtype=torch.float32) * std).to(torch.bfloat16)

    def rand_f32(shape: tuple[int, ...], std: float = 0.1) -> torch.Tensor:
        return torch.randn(shape, generator=gen, device=device, dtype=torch.float32) * std

    def wide_conn() -> WideResidualWeights:
        n = cfg.wide_residual.num_residuals
        return WideResidualWeights(
            read_logit=rand_f32((n,), 0.2),
            write_logit=rand_f32((n,), 0.2),
            retention_logit=torch.full((n,), 2.0, dtype=torch.float32, device=device),
        )

    blocks: list[BlockWeights] = []
    for spec in cfg.blocks:
        if spec.is_gdp:
            g = cfg.gdp
            q_dim = g.n_qk_heads * g.qk_head_dim
            k_dim = g.n_qk_heads * g.num_householder * g.qk_head_dim
            v_dim = g.n_v_heads * g.num_householder * g.v_head_dim
            out_dim = g.n_v_heads * g.v_head_dim
            conv_dim = q_dim + k_dim + v_dim
            mixer: GDPWeights | SparseMQAWeights = GDPWeights(
                wqkv_gate=rand_bf16((conv_dim + out_dim, cfg.dim)),
                w_decay_beta=rand_bf16((g.n_v_heads * (1 + g.num_householder), cfg.dim)),
                wo=rand_bf16((cfg.dim, out_dim)),
                conv1d=rand_bf16((conv_dim, g.conv_kernel_size), 0.2),
                A_log=rand_f32((g.n_v_heads,), 0.2) - 1.0,
                dt_bias=rand_f32((g.n_v_heads,), 0.1),
                o_norm=torch.ones((out_dim,), dtype=torch.bfloat16, device=device),
                q_dim=q_dim,
                k_dim=k_dim,
                v_dim=v_dim,
                output_dim=out_dim,
                local_heads=g.n_v_heads,
            )
        else:
            q_size = cfg.n_heads * cfg.head_dim
            kv_size = cfg.n_kv_heads * cfg.head_dim
            dsa = cfg.dsa
            idx_w = DSAIndexerWeights(
                q_input_norm_weight=torch.ones((cfg.dim,), dtype=torch.bfloat16, device=device),
                q_input_norm_bias=torch.zeros((cfg.dim,), dtype=torch.bfloat16, device=device),
                wq_b=rand_bf16((dsa.n_heads * dsa.head_dim, cfg.dim)),
                wk_weights_proj=rand_bf16((dsa.head_dim + dsa.n_heads, cfg.dim)),
                k_norm_weight=torch.ones((dsa.head_dim,), dtype=torch.bfloat16, device=device),
                k_norm_bias=torch.zeros((dsa.head_dim,), dtype=torch.bfloat16, device=device),
                head_dim=dsa.head_dim,
                n_heads=dsa.n_heads,
            )
            mixer = SparseMQAWeights(
                qkv_proj=rand_bf16((q_size + 2 * kv_size, cfg.dim)),
                wo=rand_bf16((cfg.dim, q_size)),
                indexer=idx_w,
                q_size=q_size,
                kv_size=kv_size,
                local_q_heads=cfg.n_heads,
            )
        ffn = (
            UngatedMLPWeights(
                w1=rand_bf16((cfg.hidden_dim, cfg.dim)),
                w2=rand_bf16((cfg.dim, cfg.hidden_dim)),
            )
            if spec.has_ffn
            else None
        )
        blocks.append(
            BlockWeights(
                spec=spec,
                attention_norm=torch.ones((cfg.dim,), dtype=torch.bfloat16, device=device),
                attention_connection=wide_conn(),
                mixer=mixer,
                ffn_norm=torch.ones((cfg.dim,), dtype=torch.bfloat16, device=device) if spec.has_ffn else None,
                ffn_connection=wide_conn() if spec.has_ffn else None,
                ffn=ffn,
            )
        )

    return Mistral5Weights(
        config=cfg,
        shard=TensorParallelShard(0, 1),
        embedding=rand_bf16((cfg.vocab_size, cfg.dim), 0.1),
        readout_logit=rand_f32((cfg.wide_residual.num_residuals,), 0.2),
        norm=torch.ones((cfg.dim,), dtype=torch.bfloat16, device=device),
        lm_head=rand_bf16((cfg.vocab_size, cfg.dim), 0.05),
        blocks=tuple(blocks),
        mtp=None,
        allocated_bytes=0,
    )


def _populate_mixed_direct(
    meta: Mistral5Metadata,
    *,
    decode_lanes: list[tuple[int, int, list[int], list[int]] | None],
    prompt_lane: tuple[int, int, list[int], list[int]] | None,
    width: int,
) -> None:
    """Directly populate mixed Mistral5Metadata for decoder-level parity tests.

    Each decode lane is ``(state_slot, start_pos, page_ids, token_ids)`` or ``None`` for an inactive row.
    ``prompt_lane`` is ``(state_slot, start_pos, page_ids, token_ids)`` or ``None`` for decode-only.
    """
    assert isinstance(meta.gdp, MixedGDPMetadata)
    device = meta.token_ids.device
    meta.clear()
    decode_seqs = len(decode_lanes)
    decode_cap = meta.gdp.decode_tokens
    prompt_offset = meta.gdp.prompt_offset
    prompt_cap = meta.gdp.prompt_tokens
    total_tokens = meta.gdp.total_tokens

    cursor = 0
    meta.gdp.decode.query_start_loc[0] = 0
    d_starts: list[int] = []
    for row, lane in enumerate(decode_lanes):
        d_starts.append(cursor)
        if lane is None:
            meta.gdp.decode.query_start_loc[row + 1] = cursor
            meta.gdp.decode.state_slot_ids[row] = -1
            meta.gdp.decode.initial_state_indices[row] = 0
            meta.gdp.decode.final_state_indices[row] = 0
            continue
        state_slot, start_pos, pages, toks = lane
        meta.gdp.decode.state_slot_ids[row] = state_slot
        meta.gdp.decode.state_is_fresh[row] = start_pos == 0
        meta.gdp.decode.initial_state_indices[row] = 0 if start_pos == 0 else state_slot
        meta.gdp.decode.final_state_indices[row] = state_slot
        meta.sparse_mqa.page_table[row, : len(pages)] = torch.tensor(pages, dtype=torch.int32, device=device)
        for col, tok in enumerate(toks):
            idx = cursor + col
            pos = start_pos + col
            phys = pages[pos // PAGE_TOKENS]
            meta.token_ids[idx] = tok
            meta.sparse_mqa.token_page_table[idx, : len(pages)] = meta.sparse_mqa.page_table[row, : len(pages)]
            meta.sparse_mqa.request_ids[idx] = row
            meta.sparse_mqa.positions[idx] = pos
            meta.sparse_mqa.slots[idx] = phys * PAGE_TOKENS + (pos % PAGE_TOKENS)
            meta.sparse_mqa.cache_lengths[idx] = pos + 1
        cursor += len(toks)
        meta.gdp.decode.query_start_loc[row + 1] = cursor

    meta.gdp.decode.num_seqs[0] = decode_seqs
    meta.gdp.decode.num_tokens[0] = cursor

    prompt_len = 0
    if prompt_lane is not None:
        p_slot, p_start, p_pages, p_toks = prompt_lane
        prompt_len = len(p_toks)
        assert prompt_len <= prompt_cap
        meta.gdp.prompt.query_start_loc[0] = 0
        meta.gdp.prompt.query_start_loc[1] = prompt_len
        meta.gdp.prompt.state_slot_ids[0] = p_slot
        meta.gdp.prompt.state_is_fresh[0] = p_start == 0
        meta.gdp.prompt.initial_state_indices[0] = 0 if p_start == 0 else p_slot
        meta.gdp.prompt.final_state_indices[0] = p_slot
        meta.gdp.prompt.num_seqs[0] = 1
        meta.gdp.prompt.num_tokens[0] = prompt_len
        meta.sparse_mqa.page_table[decode_seqs, : len(p_pages)] = torch.tensor(
            p_pages, dtype=torch.int32, device=device
        )
        for off, tok in enumerate(p_toks):
            idx = prompt_offset + off
            pos = p_start + off
            phys = p_pages[pos // PAGE_TOKENS]
            meta.token_ids[idx] = tok
            meta.sparse_mqa.request_ids[idx] = decode_seqs
            meta.sparse_mqa.positions[idx] = pos
            meta.sparse_mqa.slots[idx] = phys * PAGE_TOKENS + (pos % PAGE_TOKENS)
            meta.sparse_mqa.cache_lengths[idx] = pos + 1

    meta.gdp.live_tokens[0] = (prompt_offset + prompt_len) if prompt_len > 0 else cursor
    assert meta.logit_row_indices is not None
    logit_indices: list[int] = []
    for row in range(decode_seqs):
        for col in range(width):
            logit_indices.append(min(d_starts[row] + col, decode_cap - 1))
    logit_indices.append(min(prompt_offset + max(prompt_len - 1, 0), total_tokens - 1))
    meta.logit_row_indices.copy_(torch.tensor(logit_indices, dtype=torch.int64, device=device))


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


@_CUDA_ONLY
@torch.no_grad()
def test_mixed_decoder_width1_parity_cuda() -> None:
    device = torch.device("cuda", 0)
    cfg = _synthetic_mixed_config()
    weights = _synthetic_mixed_weights(cfg, device)
    blocks = 16

    pool_ref = Mistral5StatePool.for_model(cfg, slots=6, pages=16, device=device, speculative_tokens=3)
    pool_mix = Mistral5StatePool.for_model(cfg, slots=6, pages=16, device=device, speculative_tokens=3)

    prefill_meta_ref = Mistral5Metadata.allocate(128, 1, blocks, device, shared_page_table=True, logit_rows=1)
    decode_meta_ref = Mistral5Metadata.allocate(4, 4, blocks, device, logit_rows=4)
    mixed_meta = Mistral5Metadata.allocate_mixed(
        decode_seqs=4,
        decode_tokens=4,
        prompt_offset=16,
        prompt_tokens=128,
        max_pages_per_seq=blocks,
        device=device,
        logit_rows=5,
    )

    ws = DecoderWorkspaces.create(device, stream_overlap=False)
    with RecordedPreparationSession(
        device=device,
        autotune_effort="off",
        compile_workers=1,
        checkpoint="mistral5-mixed-test",
        workload_schema="mistral5-mixed-test",
        numerical_policy="default",
    ) as session:
        session.register_scratch(ws.main)
        prefill_ref = PreparedMistral5Decoder(
            weights,
            pool_ref,
            prefill_meta_ref,
            mode="prefill",
            session=session,
            workspace=ws.main,
            name="ref.prefill",
            stream_overlap=False,
        )
        decode_ref = PreparedMistral5Decoder(
            weights,
            pool_ref,
            decode_meta_ref,
            mode="decode",
            session=session,
            workspace=ws.main,
            name="ref.decode",
            stream_overlap=False,
        )
        mixed_dec = PreparedMistral5Decoder(
            weights,
            pool_mix,
            mixed_meta,
            mode="mixed",
            session=session,
            workspace=ws.main,
            name="mix.w1",
            stream_overlap=False,
        )
        session.tune(show_progress=False)
        session.freeze()

        # Prime two decode requests in pool_ref, then clone exact state into pool_mix.
        prefill_meta_ref.populate_single_sequence(list(range(10, 80)), start_pos=0, state_slot=1, page_ids=[0, 1])
        prefill_ref()
        prefill_meta_ref.populate_single_sequence(list(range(200, 215)), start_pos=0, state_slot=2, page_ids=[2])
        prefill_ref()
        pool_mix.backing.copy_(pool_ref.backing)
        for name, tensor in pool_ref.pages.items():
            pool_mix.pages[name].copy_(tensor)

        # Run reference: standalone prefill on slot 3 (80 tokens across pages [4, 5]) + standalone decode on slots 1 & 2.
        prompt_toks = list(range(500, 580))
        prefill_meta_ref.populate_single_sequence(prompt_toks, start_pos=0, state_slot=3, page_ids=[4, 5])
        ref_prompt_logits, _ = prefill_ref()
        assert ref_prompt_logits is not None
        ref_prompt_logits = ref_prompt_logits.clone()

        decode_meta_ref.clear()
        decode_meta_ref.token_ids[:2].copy_(torch.tensor([99, 301], dtype=torch.int32, device=device))
        decode_meta_ref.gdp.query_start_loc.copy_(torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32, device=device))
        decode_meta_ref.gdp.state_slot_ids[:2].copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
        decode_meta_ref.gdp.initial_state_indices[:2].copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
        decode_meta_ref.gdp.final_state_indices[:2].copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
        decode_meta_ref.gdp.num_seqs[0] = 2
        decode_meta_ref.gdp.num_tokens[0] = 2
        decode_meta_ref.sparse_mqa.page_table[0, :2] = torch.tensor([0, 1], dtype=torch.int32, device=device)
        decode_meta_ref.sparse_mqa.page_table[1, :1] = torch.tensor([2], dtype=torch.int32, device=device)
        decode_meta_ref.sparse_mqa.token_page_table[:2].copy_(decode_meta_ref.sparse_mqa.page_table[:2])
        decode_meta_ref.sparse_mqa.request_ids[:2] = torch.tensor([0, 1], dtype=torch.int32, device=device)
        decode_meta_ref.sparse_mqa.positions[:2] = torch.tensor([70, 15], dtype=torch.int64, device=device)
        decode_meta_ref.sparse_mqa.slots[:2] = torch.tensor(
            [1 * PAGE_TOKENS + 6, 2 * PAGE_TOKENS + 15], dtype=torch.int64, device=device
        )
        decode_meta_ref.sparse_mqa.cache_lengths[:2] = torch.tensor([71, 16], dtype=torch.int32, device=device)
        assert decode_meta_ref.logit_row_indices is not None
        decode_meta_ref.logit_row_indices.copy_(torch.tensor([0, 1, 1, 1], dtype=torch.int64, device=device))
        ref_decode_logits, _ = decode_ref()
        assert ref_decode_logits is not None
        ref_decode_logits = ref_decode_logits[:2].clone()

        # Run mixed decoder with inactive prompt slot at row 1 (testing gap row between active decode rows 0 and 2).
        _populate_mixed_direct(
            mixed_meta,
            decode_lanes=[
                (1, 70, [0, 1], [99]),
                None,
                (2, 15, [2], [301]),
                None,
            ],
            prompt_lane=(3, 0, [4, 5], prompt_toks),
            width=1,
        )
        mix_logits, _ = mixed_dec()
        assert mix_logits is not None

        assert _cosine(mix_logits[0], ref_decode_logits[0]) > 0.9999
        assert _cosine(mix_logits[2], ref_decode_logits[1]) > 0.9999
        assert _cosine(mix_logits[4], ref_prompt_logits[0]) > 0.9999
        assert (mix_logits[0] - ref_decode_logits[0]).abs().max().item() < 2e-2
        assert (mix_logits[2] - ref_decode_logits[1]).abs().max().item() < 2e-2
        assert (mix_logits[4] - ref_prompt_logits[0]).abs().max().item() < 2e-2

        # Persistent GDP conv and recurrent states for all three slots must match standalone execution.
        for slot in (1, 2, 3):
            torch.testing.assert_close(
                pool_mix.gdp(0).conv_state[slot, :, :3],
                pool_ref.gdp(0).conv_state[slot, :, :3],
                atol=1e-2,
                rtol=1e-2,
            )
            torch.testing.assert_close(
                pool_mix.gdp(0).recurrent_state[slot],
                pool_ref.gdp(0).recurrent_state[slot],
                atol=2e-2,
                rtol=2e-2,
            )

        # Decode-only invocation (prompt_lane=None, prompt num_seqs=0) must advance decode without corrupting slot 3.
        slot3_rec_before = pool_mix.gdp(0).recurrent_state[3].clone()
        _populate_mixed_direct(
            mixed_meta,
            decode_lanes=[
                (1, 71, [0, 1], [100]),
                (2, 16, [2], [302]),
                None,
                None,
            ],
            prompt_lane=None,
            width=1,
        )
        mix_decode_only, _ = mixed_dec()
        assert mix_decode_only is not None
        torch.testing.assert_close(pool_mix.gdp(0).recurrent_state[3], slot3_rec_before, atol=0.0, rtol=0.0)

        # Compare that decode-only step against standalone decode_ref.
        decode_meta_ref.token_ids[:2].copy_(torch.tensor([100, 302], dtype=torch.int32, device=device))
        decode_meta_ref.sparse_mqa.positions[:2] = torch.tensor([71, 16], dtype=torch.int64, device=device)
        decode_meta_ref.sparse_mqa.slots[:2] = torch.tensor(
            [1 * PAGE_TOKENS + 7, 2 * PAGE_TOKENS + 16], dtype=torch.int64, device=device
        )
        decode_meta_ref.sparse_mqa.cache_lengths[:2] = torch.tensor([72, 17], dtype=torch.int32, device=device)
        ref_decode2, _ = decode_ref()
        assert ref_decode2 is not None
        assert _cosine(mix_decode_only[0], ref_decode2[0]) > 0.9999
        assert _cosine(mix_decode_only[1], ref_decode2[1]) > 0.9999
        prefill_ref.close()
        decode_ref.close()
        mixed_dec.close()


@_CUDA_ONLY
@torch.no_grad()
def test_mixed_verify_decoder_and_commit_parity_cuda() -> None:
    device = torch.device("cuda", 0)
    cfg = _synthetic_mixed_config()
    weights = _synthetic_mixed_weights(cfg, device, seed=29)
    blocks = 16
    batch, width = 3, 4

    pool_ref = Mistral5StatePool.for_model(cfg, slots=6, pages=16, device=device, speculative_tokens=3)
    pool_mix = Mistral5StatePool.for_model(cfg, slots=6, pages=16, device=device, speculative_tokens=3)

    prefill_meta_ref = Mistral5Metadata.allocate(128, 1, blocks, device, shared_page_table=True, logit_rows=1)
    verify_meta_ref = Mistral5Metadata.allocate(batch * width, batch, blocks, device, logit_rows=batch * width)
    mixed_meta = Mistral5Metadata.allocate_mixed(
        decode_seqs=batch,
        decode_tokens=batch * width,
        prompt_offset=16,
        prompt_tokens=128,
        max_pages_per_seq=blocks,
        device=device,
        logit_rows=batch * width + 1,
    )
    ref_records = GDPMultiLayerRecords.allocate(cfg.num_gdp_blocks, batch, cfg.gdp.n_v_heads, width, device)
    mix_records = GDPMultiLayerRecords.allocate(cfg.num_gdp_blocks, batch, cfg.gdp.n_v_heads, width, device)

    ws = DecoderWorkspaces.create(device, stream_overlap=False)
    with RecordedPreparationSession(
        device=device,
        autotune_effort="off",
        compile_workers=1,
        checkpoint="mistral5-mixed-test",
        workload_schema="mistral5-mixed-test",
        numerical_policy="default",
    ) as session:
        session.register_scratch(ws.main)
        prefill_ref = PreparedMistral5Decoder(
            weights,
            pool_ref,
            prefill_meta_ref,
            mode="prefill",
            session=session,
            workspace=ws.main,
            name="ref.prefill",
            stream_overlap=False,
        )
        verify_ref = PreparedMistral5Decoder(
            weights,
            pool_ref,
            verify_meta_ref,
            mode="verify",
            session=session,
            workspace=ws.main,
            name="ref.verify",
            stream_overlap=False,
            max_width=width,
            gdp_records=ref_records,
        )
        mixed_verify = PreparedMistral5Decoder(
            weights,
            pool_mix,
            mixed_meta,
            mode="mixed_verify",
            session=session,
            workspace=ws.main,
            name="mix.verify",
            stream_overlap=False,
            max_width=width,
            gdp_records=mix_records,
        )
        session.tune(show_progress=False)
        session.freeze()

        conv_ref = ConvSpeculativeState(
            num_layers=cfg.num_gdp_blocks,
            max_seqs=batch,
            conv_dim=cfg.gdp.conv_dim,
            device=device,
            max_width=width,
            null_state_index=0,
            allocate_verify_inputs=False,
        )
        conv_ref.bind_conv_states([s.conv_state for s in pool_ref.gdp_states()], index_dtype=torch.int64)
        conv_mix = ConvSpeculativeState(
            num_layers=cfg.num_gdp_blocks,
            max_seqs=batch,
            conv_dim=cfg.gdp.conv_dim,
            device=device,
            max_width=width,
            null_state_index=0,
            allocate_verify_inputs=False,
        )
        conv_mix.bind_conv_states([s.conv_state for s in pool_mix.gdp_states()], index_dtype=torch.int64)

        # Prime decode slots 1 and 2 identically in both pools.
        prefill_meta_ref.populate_single_sequence(list(range(30, 95)), start_pos=0, state_slot=1, page_ids=[0, 1])
        prefill_ref()
        prefill_meta_ref.populate_single_sequence(list(range(120, 132)), start_pos=0, state_slot=2, page_ids=[2])
        prefill_ref()
        pool_mix.backing.copy_(pool_ref.backing)
        for name, tensor in pool_ref.pages.items():
            pool_mix.pages[name].copy_(tensor)

        cand1 = [401, 402, 403, 404]
        cand2 = [501, 502, 503, 504]
        prompt_toks = list(range(600, 670))

        # Reference: standalone prefill (slot 3) + standalone verify (slots 1, 2) + partial commit (accepted=[2, 4]).
        prefill_meta_ref.populate_single_sequence(prompt_toks, start_pos=0, state_slot=3, page_ids=[4, 5])
        ref_prompt_logits, _ = prefill_ref()
        assert ref_prompt_logits is not None
        ref_prompt_logits = ref_prompt_logits.clone()

        verify_meta_ref.clear()
        verify_meta_ref.token_ids[:8].copy_(torch.tensor(cand1 + cand2, dtype=torch.int32, device=device))
        verify_meta_ref.gdp.query_start_loc.copy_(torch.tensor([0, 4, 8, 8], dtype=torch.int32, device=device))
        verify_meta_ref.gdp.state_slot_ids[:2].copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
        verify_meta_ref.gdp.initial_state_indices[:2].copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
        verify_meta_ref.gdp.final_state_indices[:2].copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
        verify_meta_ref.gdp.num_seqs[0] = 2
        verify_meta_ref.gdp.num_tokens[0] = 8
        verify_meta_ref.sparse_mqa.page_table[0, :2] = torch.tensor([0, 1], dtype=torch.int32, device=device)
        verify_meta_ref.sparse_mqa.page_table[1, :1] = torch.tensor([2], dtype=torch.int32, device=device)
        for idx, (row, pos, pages) in enumerate(
            [(0, 65 + c, [0, 1]) for c in range(4)] + [(1, 12 + c, [2]) for c in range(4)]
        ):
            phys = pages[pos // PAGE_TOKENS]
            verify_meta_ref.sparse_mqa.token_page_table[idx, : len(pages)] = verify_meta_ref.sparse_mqa.page_table[
                row, : len(pages)
            ]
            verify_meta_ref.sparse_mqa.request_ids[idx] = row
            verify_meta_ref.sparse_mqa.positions[idx] = pos
            verify_meta_ref.sparse_mqa.slots[idx] = phys * PAGE_TOKENS + (pos % PAGE_TOKENS)
            verify_meta_ref.sparse_mqa.cache_lengths[idx] = pos + 1
        assert verify_meta_ref.logit_row_indices is not None
        verify_meta_ref.logit_row_indices.copy_(
            torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 7, 7, 7, 7], dtype=torch.int64, device=device)
        )

        conv_ref.snapshot_history(verify_meta_ref.gdp.initial_state_indices, verify_meta_ref.gdp.num_seqs)
        ref_verify_logits, _ = verify_ref()
        assert ref_verify_logits is not None
        ref_verify_logits = ref_verify_logits[:8].clone()
        ref_accepted = torch.tensor([2, 4, 0], dtype=torch.int32, device=device)
        verify_ref.commit_gdp_speculation(
            source_state_indices=verify_meta_ref.gdp.initial_state_indices,
            accepted_lens=ref_accepted,
            num_seqs=verify_meta_ref.gdp.num_seqs,
            final_state_indices=verify_meta_ref.gdp.final_state_indices,
        )
        conv_ref.rollback_speculative_tail(
            verify_meta_ref.gdp.initial_state_indices,
            ref_accepted,
            verify_meta_ref.gdp.num_seqs,
            final_state_indices=verify_meta_ref.gdp.final_state_indices,
        )

        # Mixed verify: row 0 = slot 1, row 1 = inactive (prompt slot), row 2 = slot 2; prompt = slot 3.
        _populate_mixed_direct(
            mixed_meta,
            decode_lanes=[
                (1, 65, [0, 1], cand1),
                None,
                (2, 12, [2], cand2),
            ],
            prompt_lane=(3, 0, [4, 5], prompt_toks),
            width=width,
        )
        assert isinstance(mixed_meta.gdp, MixedGDPMetadata)
        conv_mix.snapshot_history(mixed_meta.gdp.decode.initial_state_indices, mixed_meta.gdp.decode.num_seqs)
        mix_logits, _ = mixed_verify()
        assert mix_logits is not None
        mix_accepted = torch.tensor([2, 0, 4], dtype=torch.int32, device=device)
        mixed_verify.commit_gdp_speculation(
            source_state_indices=mixed_meta.gdp.decode.initial_state_indices,
            accepted_lens=mix_accepted,
            num_seqs=mixed_meta.gdp.decode.num_seqs,
            final_state_indices=mixed_meta.gdp.decode.final_state_indices,
        )
        conv_mix.rollback_speculative_tail(
            mixed_meta.gdp.decode.initial_state_indices,
            mix_accepted,
            mixed_meta.gdp.decode.num_seqs,
            final_state_indices=mixed_meta.gdp.decode.final_state_indices,
        )

        assert _cosine(mix_logits[0:4], ref_verify_logits[0:4]) > 0.9999
        assert _cosine(mix_logits[8:12], ref_verify_logits[4:8]) > 0.9999
        assert _cosine(mix_logits[12], ref_prompt_logits[0]) > 0.9999
        assert (mix_logits[0:4] - ref_verify_logits[0:4]).abs().max().item() < 5e-2
        assert (mix_logits[8:12] - ref_verify_logits[4:8]).abs().max().item() < 5e-2
        assert (mix_logits[12] - ref_prompt_logits[0]).abs().max().item() < 5e-2

        for slot in (1, 2, 3):
            torch.testing.assert_close(
                pool_mix.gdp(0).conv_state[slot, :, :3],
                pool_ref.gdp(0).conv_state[slot, :, :3],
                atol=1e-2,
                rtol=1e-2,
            )
            torch.testing.assert_close(
                pool_mix.gdp(0).recurrent_state[slot],
                pool_ref.gdp(0).recurrent_state[slot],
                atol=2e-2,
                rtol=2e-2,
            )
        prefill_ref.close()
        verify_ref.close()
        mixed_verify.close()


def _synthetic_mixed_mtp_config() -> Mistral5Config:
    """2-block Mistral 5 config with 8-expert MXFP4 MTP drafter for end-to-end mixed CUDA tests."""
    return Mistral5Config.from_dict(
        {
            "dim": 512,
            "n_layers": 4,
            "head_dim": 256,
            "hidden_dim": 1024,
            "n_heads": 4,
            "n_kv_heads": 1,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "vocab_size": 2048,
            "tied_embeddings": False,
            "max_position_embeddings": 4096,
            "nope": "nope",
            "hybrid_layer_pattern": "M-*-",
            "layer_naming_convention": "megatron",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": True,
            "gdp": {
                "n_qk_heads": 4,
                "n_v_heads": 4,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None},
                "num_householder": 3,
            },
            "dsa": {
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "topk": 2048,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": "off,off,full,off",
                "fp8_kv_cache": True,
                "fp8_indexer": True,
            },
            "moe": {
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1,
                "routed_scale": 1.0,
                "expert_hidden_dim": 256,
                "num_shared_experts": 1,
                "expert_latent_dim": 256,
                "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True,
                "router_bias_space": "score",
                "route_every_n": 1,
                "first_k_dense_replace": 2,
            },
            "residual": {
                "wide_residual": {
                    "num_residuals": 3,
                    "wide_embedding": False,
                    "write_init_scale": 0.01,
                    "retention": {"init": 0.999, "max_forget": 0.1},
                }
            },
            "mtp": {
                "n_layers": 1,
                "depth": 3,
                "target_activation_layers": "-1",
                "norm_strategy": "megatron",
                "is_moe": True,
                "nope": "nope",
                "shortcut_moe": True,
                "dsa": {
                    "n_heads": 4,
                    "head_dim": 128,
                    "rope_head_dim": 0,
                    "topk": 2048,
                    "match_nope": True,
                    "ssmax_scaling": False,
                    "norm_eps": 1e-6,
                    "sharing": "full",
                    "fp8_kv_cache": False,
                    "fp8_indexer": True,
                },
            },
        }
    )


def _synthetic_mixed_weights_with_mtp(
    cfg: Mistral5Config, device: torch.device, *, seed: int = 41
) -> Mistral5Weights:
    base = _synthetic_mixed_weights(cfg, device, seed=seed)
    gen = torch.Generator(device=device).manual_seed(seed + 100)

    def rand_bf16(shape: tuple[int, ...], std: float = 0.05) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, device=device, dtype=torch.float32) * std).to(torch.bfloat16)

    assert cfg.mtp is not None and cfg.mtp.dsa is not None
    dsa = cfg.mtp.dsa
    q_size = cfg.n_heads * cfg.head_dim
    kv_size = cfg.n_kv_heads * cfg.head_dim
    mtp_idx = DSAIndexerWeights(
        q_input_norm_weight=torch.ones((cfg.dim,), dtype=torch.bfloat16, device=device),
        q_input_norm_bias=torch.zeros((cfg.dim,), dtype=torch.bfloat16, device=device),
        wq_b=rand_bf16((dsa.n_heads * dsa.head_dim, cfg.dim)),
        wk_weights_proj=rand_bf16((dsa.head_dim + dsa.n_heads, cfg.dim)),
        k_norm_weight=torch.ones((dsa.head_dim,), dtype=torch.bfloat16, device=device),
        k_norm_bias=torch.zeros((dsa.head_dim,), dtype=torch.bfloat16, device=device),
        head_dim=dsa.head_dim,
        n_heads=dsa.n_heads,
    )
    mtp_attn = SparseMQAWeights(
        qkv_proj=rand_bf16((q_size + 2 * kv_size, cfg.dim)),
        wo=rand_bf16((cfg.dim, q_size)),
        indexer=mtp_idx,
        q_size=q_size,
        kv_size=kv_size,
        local_q_heads=cfg.n_heads,
    )
    moe = cfg.moe
    routed = RoutedMXFP4Weights(
        w1_weight=torch.zeros((moe.num_experts, moe.expert_hidden_dim, moe.expert_latent_dim // 2), dtype=torch.uint8, device=device),
        w1_scale=torch.full((moe.num_experts, moe.expert_hidden_dim, moe.expert_latent_dim // 32), 127, dtype=torch.uint8, device=device),
        w2_weight=torch.zeros((moe.num_experts, moe.expert_latent_dim, moe.expert_hidden_dim // 2), dtype=torch.uint8, device=device),
        w2_scale=torch.full((moe.num_experts, moe.expert_latent_dim, moe.expert_hidden_dim // 32), 127, dtype=torch.uint8, device=device),
    )
    mtp_ffn = LatentMoEWeights(
        shortcut_read_logit=None,
        shortcut_norm=torch.ones((cfg.dim,), dtype=torch.bfloat16, device=device),
        gate=rand_bf16((moe.num_experts, cfg.dim)),
        router_biases=torch.zeros((moe.num_experts,), dtype=torch.float32, device=device),
        routed_expert_down_proj=rand_bf16((moe.expert_latent_dim, cfg.dim)),
        routed_expert_norm=torch.ones((moe.expert_latent_dim,), dtype=torch.bfloat16, device=device),
        routed_expert_up_proj=rand_bf16((cfg.dim, moe.expert_latent_dim)),
        experts=routed,
        shared_experts=UngatedMLPWeights(
            w1=rand_bf16((moe.shared_intermediate_dim, cfg.dim)),
            w2=rand_bf16((cfg.dim, moe.shared_intermediate_dim)),
        ),
    )
    mtp_weights = MTPWeights(
        norm_e=torch.ones((cfg.dim,), dtype=torch.bfloat16, device=device),
        norm_h=torch.ones((cfg.dim,), dtype=torch.bfloat16, device=device),
        linear=rand_bf16((cfg.dim, 2 * cfg.dim)),
        norm=torch.ones((cfg.dim,), dtype=torch.bfloat16, device=device),
        attention_norm=torch.ones((cfg.dim,), dtype=torch.bfloat16, device=device),
        attention=mtp_attn,
        ffn_norm=torch.ones((cfg.dim,), dtype=torch.bfloat16, device=device),
        ffn=mtp_ffn,
    )
    return replace(base, mtp=mtp_weights)


def _reset_mixed_inputs(
    requests: DeviceRequestState,
    inputs: BatchInputs,
    device: torch.device,
    *,
    lanes: list[tuple[int, int, int, int, int, int]],
    prefill_row: int,
    draft_tables: torch.Tensor | None = None,
) -> None:
    """Admit ``lanes = [(slot, gen, consumed, pending, length, state_row), ...]`` into mixed inputs."""
    blocks = int(inputs.page_tables.shape[1])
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
    inputs.page_tables.fill_(-1)
    assert inputs.prefill_row is not None
    inputs.prefill_row.fill_(prefill_row)
    if draft_tables is not None:
        draft_tables.fill_(-1)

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
        page_span = min(4, blocks)
        inputs.page_tables[slot, :page_span].copy_(
            torch.tensor([slot * 4 + j for j in range(page_span)], dtype=torch.int32, device=device)
        )
        if draft_tables is not None:
            draft_tables[slot, :page_span].copy_(
                torch.tensor([slot * 4 + j for j in range(page_span)], dtype=torch.int32, device=device)
            )
    inputs.live_rows.fill_(len(lanes))


@pytest.mark.parametrize("world_size", [1, 2])
def test_mistral5_mixed_prefill_planning_and_contract_cpu(world_size: int) -> None:
    params = replace(
        RECIPE.parameters,
        max_concurrency=8,
        prefill_chunk=4096,
        mixed_prefill=MixedPrefillParameters(enabled=True),
    )
    cfg = PreparationConfig(parameters=params, devices=tuple(range(world_size)))
    assert cfg.mixed_prefill is True
    assert len(cfg.mixed_shapes) > 0
    assert (True, 8, 4, 1024) in cfg.mixed_shapes
    assert (True, 8, 1, 4096) in cfg.mixed_shapes
    assert all(enabled for enabled, *_ in cfg.mixed_shapes)
    params_dual = replace(
        params,
        speculation=replace(params.speculation, mtp_only=False),
    )
    cfg_dual = PreparationConfig(parameters=params_dual, devices=tuple(range(world_size)))
    assert (False, 8, 1, 4096) in cfg_dual.mixed_shapes
    assert cfg.mixed_max_tokens == mixed_token_capacity(8, 1, 4096)
    assert cfg.mixed_max_decoder_tokens == _mixed_decoder_tokens(8, 1, 4096)

    slots = cfg.request_capacity
    assert _sample_rows(cfg, slots) >= mixed_sample_rows(8, 4)
    if world_size == 1:
        assert _vocabulary_gather_rows(cfg, slots, world_size=world_size) == _sample_rows(cfg, slots)
    else:
        assert _vocabulary_gather_rows(cfg, slots, world_size=world_size) == 9
    assert 8 in _decode_batch_capacities(cfg, slots)
    assert 8 in _absorb_capacities(cfg, slots)
    assert _one_shot_all_reduce_tokens(cfg, slots, uses_prefill_dma=True) >= _mixed_decoder_tokens(8, 1, 512)

    # Verify Helios version-3 ModelContract binds MIXED graphs with prefill_row, token_ids, draft_page_tables, vision.
    model_cfg = _synthetic_mixed_mtp_config()
    shard = TensorParallelShard(0, world_size)
    layout = continuation_layout(model_cfg, shard, speculative_tokens=3, include_mtp=True, mtp_trailing_pages=True)
    pages = 16
    blocks = cfg.context // PAGE_TOKENS
    pool = SimpleNamespace(
        config=model_cfg,
        layout=layout,
        backing=torch.zeros((slots + 2, layout.row_bytes), dtype=torch.uint8),
        memory_capacity=torch.tensor([slots + 2, pages], dtype=torch.int64),
        pages={name: torch.zeros((pages, *shape), dtype=torch.uint8) for name, shape in page_specs(model_cfg, shard, include_mtp=True)},
    )
    max_input_tokens = max(cfg.prefill_chunk_size, cfg.mixed_max_tokens)
    inputs = BatchInputs.allocate(max_input_tokens, blocks, torch.device("cpu"), capacity=slots, mixed=True)
    buffers: dict[str, torch.Tensor] = {
        **inputs.buffers(),
        "state_pool": pool.backing,
        "memory_capacity": pool.memory_capacity,
        "sampling_grammar_mask": torch.zeros((slots, (frontend.VOCABULARY + 31) // 32), dtype=torch.int32),
        "request_pending_token": torch.full((slots,), -1, dtype=torch.int64),
        "draft_page_tables": torch.full((slots, blocks), -1, dtype=torch.int32),
        "vision_token_indices": torch.full((max_input_tokens,), -1, dtype=torch.int32),
        "vision_feature_slot": torch.full((1,), -1, dtype=torch.int32),
    }
    mixed_fields = (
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
        "draft_page_tables",
        "vision_token_indices",
        "vision_feature_slot",
    )
    sigs = {
        mixed_graph_name(8, 4, 1024): GraphSignature("mixed", 8, 4, mixed_fields, speculation_enabled=True, prefill_capacity=1024),
        mixed_graph_name(8, 1, 4096, suffix="-no-mtp"): GraphSignature(
            "mixed",
            8,
            1,
            tuple(f for f in mixed_fields if f != "draft_page_tables"),
            speculation_enabled=False,
            prefill_capacity=4096,
        ),
    }
    mc = contract.prepare(sigs, buffers, pool, draft_lag=1, include_vision=True, page_tokens=PAGE_TOKENS)
    graphs = {g["graph"]: g for g in mc["graphs"]}
    assert set(graphs) == {mixed_graph_name(8, 4, 1024), mixed_graph_name(8, 1, 4096, suffix="-no-mtp")}
    g_spec = graphs[mixed_graph_name(8, 4, 1024)]
    assert g_spec["kind"] == p.MIXED
    assert g_spec["draft_cursor"] is not None
    assert g_spec["draft_cursor"]["lag_tokens"] == 1
    assert graphs[mixed_graph_name(8, 1, 4096, suffix="-no-mtp")]["draft_cursor"] is None
    bound = {inp["buffer"]: (inp["source"], inp["indexing"]) for inp in g_spec["inputs"]}
    assert bound["prefill_row"] == (p.PREFILL_ROW, p.SCALAR)
    assert bound["token_ids"] == (p.PROMPT_TOKEN, p.PACKED_TOKEN)
    assert bound["draft_page_tables"] == (p.PAGE_TABLE, p.REQUEST_ROW)
    assert bound["vision_token_indices"] == (p.IMAGE_FEATURE_INDEX, p.PACKED_TOKEN)


@_CUDA_ONLY
@torch.no_grad()
def test_mixed_text_generation_and_cuda_graph_cuda() -> None:
    device = torch.device("cuda", 0)
    cfg = _synthetic_mixed_config()
    weights = _synthetic_mixed_weights(cfg, device, seed=53)
    batch, prefill, blocks, slots = 3, 128, 8, 4
    prompt_offset = _mixed_prompt_offset(batch, 1)
    dec_toks = _mixed_decoder_tokens(batch, 1, prefill)
    max_in = mixed_token_capacity(batch, 1, prefill)

    pool = Mistral5StatePool.for_model(cfg, slots=6, pages=24, device=device, speculative_tokens=3)
    requests = DeviceRequestState.allocate(device, vocab_size=cfg.vocab_size, capacity=slots)
    inputs = BatchInputs.allocate(max_in, blocks, device, capacity=slots, mixed=True)
    vision_prefill = PrefillVisionInputs.allocate(max_in, device)
    vision_state = VisionState(
        inputs,
        vision_prefill,
        requests,
        image_token=999,
        features=16,
        hidden=cfg.dim,
        image_slots=2,
    )
    completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + 1), device=device)
    prompt_completion, decode_completion = completion.private(), completion.private()
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.ones(1, dtype=torch.int64, device=device)

    meta = Mistral5Metadata.allocate_mixed(
        decode_seqs=batch,
        decode_tokens=batch,
        prompt_offset=prompt_offset,
        prompt_tokens=prefill,
        max_pages_per_seq=blocks,
        device=device,
        logit_rows=mixed_sample_rows(batch, 1),
    )
    ws = DecoderWorkspaces.create(device, stream_overlap=False)
    with RecordedPreparationSession(
        device=device,
        autotune_effort="off",
        compile_workers=1,
        checkpoint="mistral5-mixed-w1-test",
        workload_schema="mistral5-mixed-w1-test",
        numerical_policy="default",
    ) as session:
        session.register_scratch(ws.main)
        decoder = PreparedMistral5Decoder(
            weights,
            pool,
            meta,
            mode="mixed",
            session=session,
            workspace=ws.main,
            name="mix.w1.gen",
            stream_overlap=False,
        )
        mixed_batch = PreparedMixedBatch(
            inputs,
            requests,
            batch=batch,
            width=1,
            prefill=prefill,
            blocks=blocks,
            shard=weights.shard,
            pool=pool,
            vision_state=vision_state,
            build_partitions=False,
            page_tokens=PAGE_TOKENS,
        )
        gen = _PreparedMixedTextGeneration(
            decoder,
            mixed_batch,
            pool,
            completion,
            prompt_completion,
            decode_completion,
            frame,
            sequence,
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=session,
            name="mix.w1.gen",
            vision_state=vision_state,
        )
        session.tune(show_progress=False)
        session.freeze()

        # Warmup and capture into a CUDA graph.
        pool.clear_for_preparation()
        inputs.live_rows.zero_()
        assert inputs.prefill_row is not None
        inputs.prefill_row.fill_(-1)
        gen()
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, stream=stream):
                gen()
        torch.cuda.synchronize(device)

        # Replay 1: row 0 decodes slot 0, row 1 prefills slot 1 (with 1 vision feature), row 2 decodes slot 2.
        _reset_mixed_inputs(
            requests,
            inputs,
            device,
            lanes=[
                (0, 1, 10, 42, 1, 1),
                (1, 2, 0, -1, 70, 2),
                (2, 3, 20, 77, 1, 3),
            ],
            prefill_row=1,
        )
        prompt_tokens = torch.arange(100, 170, dtype=torch.int64, device=device)
        prompt_tokens[5] = 999
        inputs.token_ids[1:71].copy_(prompt_tokens)
        vision_state.generation[1] = 2
        vision_state.count[1] = 4
        vision_state.arena[0, 2].fill_(0.25)
        vision_prefill.vision_feature_slot.fill_(0)
        vision_prefill.vision_token_indices.fill_(-1)
        vision_prefill.vision_token_indices[1 + 5] = 2
        sequence.fill_(11)
        graph.replay()
        torch.cuda.synchronize(device)

        assert requests.status[:3].tolist() == [RUNNING, RUNNING, RUNNING]
        assert requests.consumed_tokens[:3].tolist() == [11, 70, 21]
        assert requests.pending_token[:3].min().item() >= 0
        # Completion records published for all 3 slots in frame 0 (col 0 = generation, col 1 = sequence).
        records = completion.records[0, :3]
        assert records[:, 0].tolist() == [1, 2, 3]
        assert records[:, 1].tolist() == [11, 11, 11]
        assert pool.last_hidden[1].abs().sum().item() > 0
        assert pool.last_hidden[2].abs().sum().item() > 0
        assert pool.last_hidden[3].abs().sum().item() > 0

        # Replay 2: invalid vision feature index rejects ONLY prompt slot 1 while decode slots 0 & 2 advance.
        _reset_mixed_inputs(
            requests,
            inputs,
            device,
            lanes=[
                (0, 4, 11, 55, 1, 1),
                (1, 5, 0, -1, 8, 2),
                (2, 6, 21, 88, 1, 3),
            ],
            prefill_row=1,
        )
        inputs.token_ids[1:9].copy_(torch.tensor([10, 999, 12, 13, 14, 15, 16, 17], dtype=torch.int64, device=device))
        vision_state.generation[1] = 5
        vision_state.count[1] = 1
        vision_prefill.vision_feature_slot.fill_(0)
        vision_prefill.vision_token_indices.fill_(-1)
        vision_prefill.vision_token_indices[2] = 9  # out of range >= count(1)
        sequence.fill_(12)
        graph.replay()
        torch.cuda.synchronize(device)

        assert requests.status[:3].tolist() == [RUNNING, ERROR, RUNNING]
        assert requests.error_code[1].item() == 32
        assert requests.consumed_tokens[:3].tolist() == [12, 0, 22]
        decoder.close()


@_CUDA_ONLY
@torch.no_grad()
def test_mixed_speculative_round_and_cuda_graph_cuda() -> None:
    device = torch.device("cuda", 0)
    cfg = _synthetic_mixed_mtp_config()
    weights = _synthetic_mixed_weights_with_mtp(cfg, device, seed=67)
    batch, width, prefill, blocks, slots = 4, 4, 128, 8, 4
    dec_toks = _mixed_decoder_tokens(batch, width, prefill)
    max_in = mixed_token_capacity(batch, width, prefill)

    pool = Mistral5StatePool.for_model(
        cfg,
        slots=6,
        pages=24,
        device=device,
        speculative_tokens=width - 1,
        include_mtp=True,
        mtp_trailing_pages=True,
    )
    requests = DeviceRequestState.allocate(device, vocab_size=cfg.vocab_size, capacity=slots)
    inputs = BatchInputs.allocate(max_in, blocks, device, capacity=slots, mixed=True)
    completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + width), device=device)
    prompt_completion, decode_completion = completion.private(), completion.private()
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.ones(1, dtype=torch.int64, device=device)

    ws = DecoderWorkspaces.create(device, stream_overlap=False)
    with RecordedPreparationSession(
        device=device,
        autotune_effort="off",
        compile_workers=1,
        checkpoint="mistral5-mixed-spec-test",
        workload_schema="mistral5-mixed-spec-test",
        numerical_policy="default",
    ) as session:
        session.register_scratch(ws.main)
        spec_ctx = _SpeculativeContext(
            weights,
            pool,
            requests,
            inputs,
            workspaces=ws,
            completion=completion,
            frame=frame,
            sequence=sequence,
            session=session,
            runtime=None,
            prefill_runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            max_prefill_tokens=prefill,
            decode_batch_capacities=(batch,),
            absorb_capacities=(batch, batch * width, prefill),
            max_verify_tokens=batch * width,
            min_verify_tokens=1,
            max_draft_tokens=width - 1,
            stream_overlap=False,
        )
        mixed_scratch = DecoderScratch.allocate(
            dec_toks,
            cfg,
            device,
            world_size=1,
            logit_rows=mixed_sample_rows(batch, width),
            compute_logits=True,
        )
        m_round = _PreparedMixedSpeculativeRound(
            spec_ctx,
            batch,
            width,
            prefill,
            "mixed4x4p128",
            decoder_scratch=mixed_scratch,
            prompt_completion=prompt_completion,
            decode_completion=decode_completion,
            runtime=None,
        )
        session.tune(show_progress=False)
        session.freeze()

        # Warmup and capture into a CUDA graph.
        pool.clear_for_preparation()
        inputs.live_rows.zero_()
        assert inputs.prefill_row is not None
        inputs.prefill_row.fill_(-1)
        m_round()
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, stream=stream):
                m_round()
        torch.cuda.synchronize(device)

        # Replay 1: row 0 decodes slot 0 (pos=10, limit=4), row 1 prefills slot 1 (70 tokens), row 2 decodes slot 2.
        pool.last_hidden[1].fill_(0.1)
        pool.last_hidden[3].fill_(-0.1)
        _reset_mixed_inputs(
            requests,
            inputs,
            device,
            lanes=[
                (0, 1, 10, 42, 4, 1),
                (1, 2, 0, -1, 70, 2),
                (2, 3, 20, 77, 4, 3),
            ],
            prefill_row=1,
            draft_tables=spec_ctx.draft_tables,
        )
        inputs.token_ids[4:74].copy_(torch.arange(200, 270, dtype=torch.int64, device=device))
        sequence.fill_(21)
        graph.replay()
        torch.cuda.synchronize(device)

        assert requests.status[:3].tolist() == [RUNNING, RUNNING, RUNNING]
        assert 11 <= requests.consumed_tokens[0].item() <= 14
        assert requests.consumed_tokens[1].item() == 70
        assert 21 <= requests.consumed_tokens[2].item() <= 24
        assert completion.records[0, :3, 0].tolist() == [1, 2, 3]
        assert completion.records[0, :3, 1].tolist() == [21, 21, 21]
        assert pool.last_hidden[2].abs().sum().item() > 0
        # Shifted prompt pairs absorbed into slot 1's MTP draft cache page (page 4 = slot 1 * 4).
        assert spec_ctx.mtp.pool.key_cache[4].abs().sum().item() > 0

        # Replay 2: decode-only (prefill_row=-1) on the same captured CUDA graph leaves slot 1 untouched.
        slot1_rec_before = pool.gdp(0).recurrent_state[2].clone()
        pos0_before = int(requests.consumed_tokens[0].item())
        pos2_before = int(requests.consumed_tokens[2].item())
        inputs.live_rows.fill_(2)
        inputs.prefill_row.fill_(-1)
        inputs.row_slot_ids[0] = 0
        inputs.row_slot_ids[1] = 2
        inputs.row_slot_ids[2] = -1
        inputs.row_generations[0] = 1
        inputs.row_generations[1] = 3
        inputs.query_lengths[0] = 4
        inputs.query_lengths[1] = 4
        sequence.fill_(22)
        graph.replay()
        torch.cuda.synchronize(device)

        assert requests.status[:3].tolist() == [RUNNING, RUNNING, RUNNING]
        assert pos0_before + 1 <= requests.consumed_tokens[0].item() <= pos0_before + 4
        assert pos2_before + 1 <= requests.consumed_tokens[2].item() <= pos2_before + 4
        torch.testing.assert_close(pool.gdp(0).recurrent_state[2], slot1_rec_before, atol=0.0, rtol=0.0)

        # Replay 3: missing draft_page_tables on prompt slot marks ONLY prompt slot ERROR while decode commits.
        _reset_mixed_inputs(
            requests,
            inputs,
            device,
            lanes=[
                (0, 7, 10, 42, 4, 1),
                (1, 8, 0, -1, 70, 2),
                (2, 9, 20, 77, 4, 3),
            ],
            prefill_row=1,
            draft_tables=spec_ctx.draft_tables,
        )
        inputs.token_ids[4:74].copy_(torch.arange(200, 270, dtype=torch.int64, device=device))
        spec_ctx.draft_tables[1, 1] = -1  # 70 tokens need 69 draft entries -> 2 pages under PAGE_TOKENS=64
        sequence.fill_(23)
        graph.replay()
        torch.cuda.synchronize(device)

        assert requests.status[:3].tolist() == [RUNNING, ERROR, RUNNING]
        assert requests.error_code[1].item() == 32
        assert requests.consumed_tokens[1].item() == 0
        assert 11 <= requests.consumed_tokens[0].item() <= 14
        assert 21 <= requests.consumed_tokens[2].item() <= 24
        m_round.close()
        m_round.verify_decoder.close()
