# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity tests for Mistral 5 mixed prefill and decode/verify execution."""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F
from ignition.preparation.tuning import RecordedPreparationSession

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.decoder import (
    DecoderWorkspaces,
    Mistral5Metadata,
    PreparedMistral5Decoder,
)
from hyperflare_recipes.recipes.mistral5.gdp import GDPMultiLayerRecords, MixedGDPMetadata
from hyperflare_recipes.recipes.mistral5.mlp import UngatedMLPWeights
from hyperflare_recipes.recipes.mistral5.pool import PAGE_TOKENS, Mistral5StatePool
from hyperflare_recipes.recipes.mistral5.speculative_state import ConvSpeculativeState
from hyperflare_recipes.recipes.mistral5.weights import (
    BlockWeights,
    DSAIndexerWeights,
    GDPWeights,
    Mistral5Weights,
    SparseMQAWeights,
    WideResidualWeights,
)

pytestmark = pytest.mark.skipif(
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
