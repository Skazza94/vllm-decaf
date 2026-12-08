# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration of real NIXL KV transfers under simulated compute."""

import copy
import itertools
import json
import math
import os
import re
import time
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cpu(), reason="Real KV transfers start with CPU buffers."
)

# The 27B fixtures read AISimulate's published model config; when the SDK is
# absent the rest of this file must still collect and run.
REAL = find_spec("aisim_core") is not None

SIMULATED_WORKER = "vllm.v1.worker.simulated.worker.SimulatedWorker"


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    """A tiny dense Llama configuration: no weights or tokenizer are needed."""
    directory = tmp_path_factory.mktemp("tiny-llama")
    (directory / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "vocab_size": 128,
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "max_position_embeddings": 256,
                "torch_dtype": "float32",
            }
        )
    )
    return str(directory)


@pytest.fixture(scope="module")
def dense_mla_model_dir(tmp_path_factory):
    """The tiny DeepSeek-V3 with every layer dense: MLA without experts."""
    config = {
        **DEEPSEEK_V3,
        "n_routed_experts": 0,
        "n_shared_experts": 0,
        "first_k_dense_replace": 2,
    }
    directory = tmp_path_factory.mktemp("tiny-dense-mla")
    (directory / "config.json").write_text(json.dumps(config))
    return str(directory)


@pytest.fixture(scope="module")
def sliding_model_dir(tmp_path_factory):
    """A tiny dense Mistral configuration: every layer a 32-token window."""
    directory = tmp_path_factory.mktemp("tiny-mistral")
    (directory / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["MistralForCausalLM"],
                "model_type": "mistral",
                "vocab_size": 128,
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "sliding_window": 32,
                "max_position_embeddings": 256,
                "torch_dtype": "float32",
            }
        )
    )
    return str(directory)


@pytest.fixture(scope="module")
def moe_model_dir(tmp_path_factory):
    """A tiny Qwen3-MoE configuration: dense attention, 8 experts, top-2."""
    directory = tmp_path_factory.mktemp("tiny-qwen3-moe")
    (directory / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3MoeForCausalLM"],
                "model_type": "qwen3_moe",
                "vocab_size": 128,
                "hidden_size": 256,
                "intermediate_size": 512,
                "moe_intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "decoder_sparse_step": 1,
                "norm_topk_prob": True,
                "max_position_embeddings": 256,
                "torch_dtype": "float32",
            }
        )
    )
    return str(directory)


# A tiny DeepSeek-V3 (MLA and MoE) with DeepSeek's latent: kv_lora_rank 512
# plus a 64-wide rope key, 576 elements per token and layer.
DEEPSEEK_V3 = {
    "architectures": ["DeepseekV3ForCausalLM"],
    "model_type": "deepseek_v3",
    "vocab_size": 128,
    "hidden_size": 256,
    "intermediate_size": 512,
    "moe_intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "kv_lora_rank": 512,
    "q_lora_rank": None,
    "qk_nope_head_dim": 32,
    "qk_rope_head_dim": 64,
    "v_head_dim": 32,
    "n_routed_experts": 4,
    "n_shared_experts": 1,
    "num_experts_per_tok": 2,
    "first_k_dense_replace": 1,
    "n_group": 1,
    "topk_group": 1,
    "topk_method": "noaux_tc",
    "scoring_func": "sigmoid",
    "num_nextn_predict_layers": 0,
    "max_position_embeddings": 256,
    "torch_dtype": "float32",
}
LATENT = 512 + 64


# DeepSeek-V4-Flash's published config: sparse MLA with sliding windows,
# compressed latents and compressor states (KV cache groups packed in one
# allocation), its cache the packed FP8 one.
DEEPSEEK_V4_FLASH = {
    "architectures": ["DeepseekV4ForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 0,
    "eos_token_id": 1,
    "expert_dtype": "fp4",
    "hc_eps": 1e-06,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "head_dim": 512,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "index_head_dim": 128,
    "index_n_heads": 64,
    "index_topk": 512,
    "initializer_range": 0.02,
    "max_position_embeddings": 1048576,
    "model_type": "deepseek_v4",
    "moe_intermediate_size": 2048,
    "n_routed_experts": 256,
    "n_shared_experts": 1,
    "norm_topk_prob": True,
    "num_attention_heads": 64,
    "num_experts_per_tok": 6,
    "num_hidden_layers": 43,
    "num_hash_layers": 3,
    "num_key_value_heads": 1,
    "num_nextn_predict_layers": 1,
    "o_groups": 8,
    "o_lora_rank": 1024,
    "q_lora_rank": 1024,
    "qk_rope_head_dim": 64,
    "quantization_config": {
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "quant_method": "fp8",
        "scale_fmt": "ue8m0",
        "weight_block_size": [128, 128],
    },
    "rms_norm_eps": 1e-06,
    "rope_scaling": {
        "beta_fast": 32,
        "beta_slow": 1,
        "factor": 16,
        "original_max_position_embeddings": 65536,
        "type": "yarn",
    },
    "rope_theta": 10000,
    "routed_scaling_factor": 1.5,
    "scoring_func": "sqrtsoftplus",
    "sliding_window": 128,
    "swiglu_limit": 10.0,
    "tie_word_embeddings": False,
    "topk_method": "noaux_tc",
    "torch_dtype": "bfloat16",
    "transformers_version": "4.57.1",
    "use_cache": True,
    "vocab_size": 129280,
    "compress_rope_theta": 160000,
    "compress_ratios": [
        0,
        0,
        4,
        128,
        4,
        128,
        4,
        128,
        4,
        128,
        4,
        128,
        4,
        128,
        4,
        128,
        4,
        128,
        4,
        128,
        4,
        128,
        4,
        128,
        4,
        128,
        4,
        128,
        4,
        128,
        4,
        128,
        4,
        128,
        4,
        128,
        4,
        128,
        4,
        128,
        4,
        128,
        4,
        0,
    ],
}


@pytest.fixture(scope="module")
def v4_model_dir(tmp_path_factory):
    directory = tmp_path_factory.mktemp("deepseek-v4-flash")
    (directory / "config.json").write_text(json.dumps(DEEPSEEK_V4_FLASH))
    return str(directory)


@pytest.fixture(scope="module")
def mla_model_dir(tmp_path_factory):
    directory = tmp_path_factory.mktemp("tiny-deepseek-v3")
    (directory / "config.json").write_text(json.dumps(DEEPSEEK_V3))
    return str(directory)


# A tiny gpt-oss: sliding-window (32 tokens) and full attention alternating,
# two KV cache groups sharing memory.
GPT_OSS = {
    "architectures": ["GptOssForCausalLM"],
    "model_type": "gpt_oss",
    "vocab_size": 128,
    "hidden_size": 64,
    "intermediate_size": 32,
    "head_dim": 16,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_local_experts": 4,
    "num_experts_per_tok": 2,
    "experts_per_token": 2,
    "sliding_window": 32,
    "layer_types": ["sliding_attention", "full_attention"] * 2,
    "attention_bias": True,
    "hidden_act": "silu",
    "swiglu_limit": 7.0,
    "rope_theta": 150000,
    "rope_scaling": {
        "rope_type": "yarn",
        "factor": 32.0,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "truncate": False,
        "original_max_position_embeddings": 4096,
    },
    "tie_word_embeddings": False,
    "max_position_embeddings": 256,
}


@pytest.fixture(scope="module")
def gpt_oss_model_dir(tmp_path_factory):
    directory = tmp_path_factory.mktemp("tiny-gpt-oss")
    (directory / "config.json").write_text(json.dumps(GPT_OSS))
    return str(directory)


# A tiny Kimi-K3 language model (Kimi-Linear with its full-rank-gate KDA,
# KimiK3DeltaAttention): three KDA layers, then MLA; SiTU latent experts
# beside a shared one, attention residual blocks.
KIMI_K3 = {
    "architectures": ["KimiLinearForCausalLM"],
    "model_type": "kimi_linear",
    "vocab_size": 256,
    "hidden_size": 128,
    "intermediate_size": 256,
    "moe_intermediate_size": 64,
    "routed_expert_hidden_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "q_lora_rank": 64,
    "kv_lora_rank": 64,
    "qk_nope_head_dim": 32,
    "qk_rope_head_dim": 16,
    "v_head_dim": 32,
    "mla_use_nope": True,
    "mla_use_output_gate": True,
    "linear_attn_config": {
        "kda_layers": [1, 2, 3],
        "full_attn_layers": [4],
        "num_heads": 4,
        "head_dim": 32,
        "short_conv_kernel_size": 4,
        "gate_lower_bound": -5.0,
        "use_full_rank_gate": True,
    },
    "num_experts": 4,
    "num_experts_per_token": 2,
    "num_shared_experts": 1,
    "first_k_dense_replace": 1,
    "moe_layer_freq": 1,
    "moe_renormalize": True,
    "moe_router_activation_func": "sigmoid",
    "num_expert_group": 1,
    "topk_group": 1,
    "topk_method": "noaux_tc",
    "use_grouped_topk": True,
    "routed_scaling_factor": 1.0,
    "latent_moe_use_norm": True,
    "hidden_act": "situ",
    "activation_situ_beta": 4.0,
    "activation_situ_linear_beta": 25.0,
    "attn_res_block_size": 2,
    "num_nextn_predict_layers": 0,
    "rms_norm_eps": 1e-05,
    "max_position_embeddings": 512,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
}


# A tiny Qwen3.5-MoE, a vision-language wrapper served as its language model
# (language_model_only): three gated delta-net layers, then full attention.
QWEN3_5_MOE = {
    "architectures": ["Qwen3_5MoeForConditionalGeneration"],
    "model_type": "qwen3_5_moe",
    "image_token_id": 250,
    "video_token_id": 251,
    "vision_end_token_id": 252,
    "vision_start_token_id": 253,
    "tie_word_embeddings": False,
    "text_config": {
        "model_type": "qwen3_5_moe_text",
        "vocab_size": 256,
        "hidden_size": 64,
        "num_hidden_layers": 4,
        "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        "full_attention_interval": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "attn_output_gate": True,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "mlp_only_layers": [],
        "mtp_num_hidden_layers": 0,
        "max_position_embeddings": 256,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
        },
        "dtype": "float32",
    },
    "vision_config": {
        "model_type": "qwen3_5_moe",
        "depth": 1,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_heads": 2,
        "out_hidden_size": 64,
        "num_position_embeddings": 64,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "in_channels": 3,
        "hidden_act": "gelu_pytorch_tanh",
        "deepstack_visual_indexes": [],
    },
}


@pytest.fixture(scope="module")
def qwen3_5_model_dir(tmp_path_factory):
    directory = tmp_path_factory.mktemp("tiny-qwen3-5-moe")
    (directory / "config.json").write_text(json.dumps(QWEN3_5_MOE))
    return str(directory)


_QWEN3_5_27B_CONFIG = None


def qwen3_5_27b_config():
    """The published Qwen3.5-27B configuration, the one AISimulate's bundled
    configs carry (and its timing provider compares against)."""
    global _QWEN3_5_27B_CONFIG
    if _QWEN3_5_27B_CONFIG is None:
        import aisim_core

        path = os.path.join(
            os.path.dirname(aisim_core.__file__),
            "model_configs",
            "Qwen--Qwen3.5-27B_config.json",
        )
        with open(path) as f:
            _QWEN3_5_27B_CONFIG = json.load(f)
    return _QWEN3_5_27B_CONFIG


QWEN3_5_27B_AISIMULATE = {
    "timing": "aisimulate",
    "timing_args": {"gpu": "h100", "target_model": "Qwen/Qwen3.5-27B"},
}


@pytest.fixture(scope="module")
def qwen3_5_27b_model_dir(tmp_path_factory):
    """The published Qwen3.5-27B configuration, the one AISimulate's timing
    provider compares against (16 key heads and 48 value heads of 128; 4
    attention KV heads of head_dim 256, a page 4,096 B a token at TP 1 and
    1,024 at TP 4; 48 gated delta-net layers beside 16 full attention
    ones). Its attention blocks are 832 tokens (448 at TP 8; a page must
    cover a state's page), 400 when asked at TP 8."""
    directory = tmp_path_factory.mktemp("qwen3-5-27b")
    if not REAL:
        pytest.skip("the published Qwen3.5-27B config comes from AISimulate")
    (directory / "config.json").write_text(json.dumps(qwen3_5_27b_config()))
    return str(directory)


# A tiny Nemotron-H: Mamba2, MLP-only, attention, Mamba2 layers.
NEMOTRON_H = {
    "architectures": ["NemotronHForCausalLM"],
    "model_type": "nemotron_h",
    "vocab_size": 128,
    "hidden_size": 64,
    "intermediate_size": 64,
    "num_hidden_layers": 4,
    "hybrid_override_pattern": "M-*M",
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "mamba_num_heads": 8,
    "mamba_head_dim": 8,
    "n_groups": 2,
    "ssm_state_size": 16,
    "conv_kernel": 4,
    "chunk_size": 16,
    "mamba_hidden_act": "silu",
    "use_conv_bias": True,
    "mamba_proj_bias": False,
    "mlp_hidden_act": "relu2",
    "tie_word_embeddings": False,
    "max_position_embeddings": 256,
}
# A tiny Nemotron-3: Mamba2, MoE (non-gated relu^2 experts and a shared
# one), attention layers.
NEMOTRON_3 = {
    **NEMOTRON_H,
    "num_hidden_layers": 5,
    "hybrid_override_pattern": "MEM*E",
    "n_routed_experts": 4,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 32,
    "n_shared_experts": 1,
    "moe_shared_expert_intermediate_size": 32,
    "n_group": 1,
    "topk_group": 1,
    "norm_topk_prob": True,
    "routed_scaling_factor": 1.0,
}
# A tiny Falcon-H1: each layer runs a Mamba2 mixer beside attention.
FALCON_H1 = {
    "architectures": ["FalconH1ForCausalLM"],
    "model_type": "falcon_h1",
    "vocab_size": 128,
    "hidden_size": 64,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "mamba_d_ssm": 64,
    "mamba_n_heads": 8,
    "mamba_d_head": 8,
    "mamba_n_groups": 1,
    "mamba_d_state": 16,
    "mamba_d_conv": 4,
    "mamba_expand": 1,
    "mamba_chunk_size": 16,
    "tie_word_embeddings": False,
    "max_position_embeddings": 256,
}
# A tiny Zamba2: Mamba2 layers, two of them hybrid (a shared transformer
# block, attention, beside the mixer).
ZAMBA2 = {
    "architectures": ["Zamba2ForCausalLM"],
    "model_type": "zamba2",
    "vocab_size": 128,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 4,
    "layers_block_type": ["mamba", "hybrid", "mamba", "hybrid"],
    "hybrid_layer_ids": [1, 3],
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "attention_head_dim": 32,
    "num_mem_blocks": 1,
    "use_shared_attention_adapter": False,
    "use_mem_rope": False,
    "mamba_d_state": 16,
    "mamba_d_conv": 4,
    "mamba_expand": 2,
    "mamba_ngroups": 1,
    "n_mamba_heads": 8,
    "mamba_headdim": 16,
    "chunk_size": 16,
    "tie_word_embeddings": False,
    "max_position_embeddings": 256,
}


def write_model_dir(tmp_path_factory, name, config):
    directory = tmp_path_factory.mktemp(name)
    (directory / "config.json").write_text(json.dumps(config))
    return str(directory)


@pytest.fixture(scope="module")
def nemotron_h_model_dir(tmp_path_factory):
    return write_model_dir(tmp_path_factory, "tiny-nemotron-h", NEMOTRON_H)


@pytest.fixture(scope="module")
def nemotron_3_model_dir(tmp_path_factory):
    return write_model_dir(tmp_path_factory, "tiny-nemotron-3", NEMOTRON_3)


@pytest.fixture(params=["model_dir", "moe_model_dir", "mla_model_dir"])
def any_model_dir(request):
    """The dense model, the MoE one, then the MLA one: blocks of each layer's
    KV, K and V heads or one latent."""
    return request.getfixturevalue(request.param)


def engine_config(model_dir, simulation=None, kv_transfer=None, **kwargs):
    from vllm.engine.arg_utils import EngineArgs

    options = {
        "model": model_dir,
        "skip_tokenizer_init": True,
        "dtype": "float32",
        "max_model_len": 256,
        "block_size": 32,
        "kv_cache_memory_bytes": 8 * 1024**2,
        "enable_prefix_caching": False,
        "enforce_eager": True,
        "simulation_config": {"simulate_forward": True, **(simulation or {})},
        "kv_transfer_config": {
            "kv_connector": "NixlConnector",
            "kv_role": "kv_consumer",
            "kv_buffer_device": "cpu",
            **(kv_transfer or {}),
        },
    }
    options.update(kwargs)
    return EngineArgs(**options).create_engine_config()


def test_real_mode_keeps_the_native_connector(model_dir):
    from vllm.config.simulation import moves_real_kv

    config = engine_config(model_dir)
    assert moves_real_kv(config)
    assert config.kv_transfer_config.kv_connector == "NixlConnector"
    # No module path: the connector factory resolves the native NIXL connector.
    assert config.kv_transfer_config.kv_connector_module_path is None
    assert config.parallel_config.worker_cls == SIMULATED_WORKER


@pytest.mark.parametrize(
    "simulate_forward, connector, moves",
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_only_a_simulated_instance_with_a_connector_moves_real_kv(
    model_dir, simulate_forward, connector, moves
):
    from vllm.config.simulation import moves_real_kv

    kwargs = {} if connector else {"kv_transfer_config": None}
    config = engine_config(
        model_dir, simulation={"simulate_forward": simulate_forward}, **kwargs
    )
    assert moves_real_kv(config) is moves


@pytest.mark.parametrize(
    "simulation, kv_transfer, kwargs, error",
    [
        ({}, {"kv_connector": "NixlPushConnector"}, {}, "one of NixlConnector"),
        # NixlConnector's transfer_mode push builds the push connector
        (
            {},
            {"kv_connector_extra_config": {"transfer_mode": "push"}},
            {},
            "NIXL's pull transfers, not transfer_mode 'push'",
        ),
        (
            {},
            {"kv_connector_module_path": "my_plugin.connector"},
            {},
            "without kv_connector_module_path",
        ),
        ({}, {"kv_buffer_device": "cuda"}, {}, "CPU KV buffers"),
        ({}, {}, {"kv_cache_memory_bytes": None}, "explicit kv_cache_memory_bytes"),
        ({"clock": "virtual"}, {}, {}, "the real clock"),
    ],
)
def test_real_mode_rejections(model_dir, simulation, kv_transfer, kwargs, error):
    with pytest.raises(ValueError, match=error):
        engine_config(model_dir, simulation, kv_transfer, **kwargs)


@pytest.mark.parametrize(
    "simulation, kv_transfer, error",
    [
        (
            {"simulate_forward": False, "kv_pattern_fill": True},
            {},
            "need simulate_forward and a kv_transfer_config",
        ),
        (
            {"kv_pattern_fill": True},
            {"kv_role": "kv_consumer"},
            "kv_producer for kv_pattern_fill",
        ),
        (
            {"kv_pattern_check": True, "log_path": "/tmp/steps"},
            {"kv_role": "kv_producer"},
            "kv_consumer for kv_pattern_check",
        ),
        ({"kv_pattern_check": True}, {}, "log_path for kv_pattern_check"),
    ],
)
def test_pattern_options_need_real_transfers_and_their_role(
    model_dir, simulation, kv_transfer, error
):
    with pytest.raises(ValueError, match=error):
        engine_config(model_dir, simulation, kv_transfer)


def test_real_mode_allows_prefix_caching(model_dir, mla_model_dir):
    config = engine_config(model_dir, enable_prefix_caching=True)
    assert config.cache_config.enable_prefix_caching
    # With the pattern checks too: a block's pattern is then its content's.
    check = {"kv_pattern_check": True, "log_path": "/tmp/steps"}
    for model in (model_dir, mla_model_dir):
        for connector in ("NixlConnector", "MooncakeConnector"):
            config = engine_config(
                model, check, {"kv_connector": connector}, enable_prefix_caching=True
            )
            assert config.simulation_config.kv_pattern_check


def test_pattern_checks_with_prefix_caching_take_dsa_mtp_and_hybrid_mtp_over_nixl(
    tmp_path_factory, ds_conv_layout
):
    """A DSA layer's latent and indexer keys are its block's content like any
    page; so are MTP's pages, written once accepted. A hybrid's MTP takes its
    states keyed by their endpoint, over NIXL only: refused with checks over
    another connector, not without them."""
    check = {"kv_pattern_check": True, "log_path": "/tmp/steps"}
    v32 = write_model_dir(tmp_path_factory, "tiny-deepseek-v3.2-pc", DEEPSEEK_V32)
    for prefix_caching in (True, False):
        config = engine_config(
            v32,
            check,
            dtype="bfloat16",
            block_size=64,
            enable_prefix_caching=prefix_caching,
        )
        assert config.cache_config.enable_prefix_caching is prefix_caching
    v3 = write_model_dir(tmp_path_factory, "tiny-deepseek-v3-pc", deepseek_v3(1))
    mtp = {"method": "mtp", "num_speculative_tokens": 1}
    for k in (1, 2):
        engine_config(
            v3,
            check,
            speculative_config={**mtp, "num_speculative_tokens": k},
            enable_prefix_caching=True,
        )
    engine_config(v3, check, speculative_config=mtp)
    v32_mtp = write_model_dir(
        tmp_path_factory,
        "tiny-deepseek-v3.2-mtp-pc",
        {**DEEPSEEK_V32, "num_nextn_predict_layers": 1},
    )
    engine_config(
        v32_mtp,
        check,
        speculative_config=mtp,
        dtype="bfloat16",
        block_size=64,
        enable_prefix_caching=True,
    )
    text = QWEN3_5_MOE["text_config"]
    qwen = write_model_dir(
        tmp_path_factory,
        "tiny-qwen3.5-mtp-pc",
        {**QWEN3_5_MOE, "text_config": {**text, "mtp_num_hidden_layers": 1}},
    )
    config = engine_config(
        qwen,
        check,
        speculative_config=mtp,
        enable_prefix_caching=True,
        language_model_only=True,
    )
    assert config.cache_config.enable_prefix_caching
    with pytest.raises(ValueError, match="on a hybrid model over NIXL only"):
        engine_config(
            qwen,
            check,
            {"kv_connector": "MooncakeConnector"},
            speculative_config=mtp,
            enable_prefix_caching=True,
            language_model_only=True,
        )
    # Without byte checks a hybrid's MTP with prefix caching is unchanged.
    engine_config(
        qwen,
        speculative_config=mtp,
        enable_prefix_caching=True,
        language_model_only=True,
    )


def test_simulated_blocks_need_a_multiple_of_16(model_dir):
    assert engine_config(model_dir, block_size=16).cache_config.block_size == 16
    with pytest.raises(ValueError, match="multiple of 16"):
        engine_config(model_dir, block_size=8)


def test_real_mode_accepts_moe_and_dense_mla_models(
    moe_model_dir, mla_model_dir, tmp_path
):
    config = engine_config(moe_model_dir)
    assert config.model_config.is_moe
    config = engine_config(mla_model_dir)
    assert config.model_config.use_mla
    # DeepSeek-V3.2: an indexer makes its MLA sparse.
    (tmp_path / "config.json").write_text(
        json.dumps(
            {**DEEPSEEK_V3, "index_topk": 64, "index_n_heads": 2, "index_head_dim": 64}
        )
    )
    with pytest.raises(ValueError, match="no sparse MLA"):
        engine_config(str(tmp_path))


def test_real_mode_takes_sliding_window_models_over_either_connector(
    gpt_oss_model_dir,
):
    for connector in ("MooncakeConnector", "NixlConnector", "NixlPullConnector"):
        config = engine_config(
            gpt_oss_model_dir, kv_transfer={"kv_connector": connector}
        )
        assert config.model_config.get_sliding_window() == 32


def hybrid_over_nixl_needs_ds(model_dir, ds_conv_layout, **kwargs):
    """Over NIXL, a hybrid model's state moves as its DS conv sub-projections
    and SSM state: refused in the SD layout (the default), taken in DS."""
    for layout in (None, "SD"):
        ds_conv_layout(layout)
        with pytest.raises(ValueError, match="DS conv-state layout"):
            engine_config(model_dir, **kwargs)
    ds_conv_layout("DS")
    for connector in ("NixlConnector", "NixlPullConnector"):
        config = engine_config(
            model_dir, kv_transfer={"kv_connector": connector}, **kwargs
        )
        assert config.cache_config.mamba_cache_mode == "none"
        cached = engine_config(
            model_dir,
            kv_transfer={"kv_connector": connector},
            enable_prefix_caching=True,
            **kwargs,
        )
        assert cached.cache_config.mamba_cache_mode == "align"


def test_real_mode_takes_gdn_hybrids_over_mooncake_or_nixl(
    qwen3_5_model_dir, ds_conv_layout
):
    model_dir, kwargs = qwen3_5_model_dir, {"language_model_only": True}
    mooncake = {"kv_connector": "MooncakeConnector"}
    config = engine_config(model_dir, kv_transfer=mooncake, **kwargs)
    assert config.model_config.is_hybrid
    assert config.cache_config.mamba_cache_mode == "none"
    # Prefix caching keeps a state a block (align mode), as vLLM sets it.
    cached = engine_config(
        model_dir, kv_transfer=mooncake, enable_prefix_caching=True, **kwargs
    )
    assert cached.cache_config.mamba_cache_mode == "align"
    hybrid_over_nixl_needs_ds(model_dir, ds_conv_layout, **kwargs)


def test_real_mode_takes_qwen3_5_native_mtp_over_nixl_only(
    tmp_path_factory, ds_conv_layout
):
    """Qwen3.5's one MTP layer (`mtp_num_hidden_layers`) moves with the
    target's KV over NIXL in the DS layout, its states' speculative slots
    left where they are: not over Mooncake (which would move them), with
    byte checks or without, nor two MTP layers."""
    text = QWEN3_5_MOE["text_config"]
    one = write_model_dir(
        tmp_path_factory,
        "tiny-qwen3.5-mtp",
        {**QWEN3_5_MOE, "text_config": {**text, "mtp_num_hidden_layers": 1}},
    )
    two = write_model_dir(
        tmp_path_factory,
        "tiny-qwen3.5-mtp-two",
        {**QWEN3_5_MOE, "text_config": {**text, "mtp_num_hidden_layers": 2}},
    )

    def mtp(k=1):
        return {"method": "mtp", "num_speculative_tokens": k}

    for connector in ("NixlConnector", "NixlPullConnector"):
        for k in (1, 5):
            config = engine_config(
                one,
                kv_transfer={"kv_connector": connector},
                speculative_config=mtp(k),
                language_model_only=True,
            )
            assert config.speculative_config.draft_model_config.architectures == [
                "Qwen3_5MoeMTP"
            ]
    for model, kwargs, problem in (
        (
            one,
            {"kv_transfer": {"kv_connector": "MooncakeConnector"}},
            "MooncakeConnector for qwen3_5_moe",
        ),
        (
            one,
            {
                "kv_transfer": {
                    "kv_connector": "MooncakeConnector",
                    "kv_role": "kv_producer",
                },
                "simulation": {"kv_pattern_fill": True},
            },
            "MooncakeConnector for qwen3_5_moe",
        ),
        (one, {"speculative_config": mtp(6)}, "6 speculative tokens"),
        (two, {}, "2 MTP layers"),
    ):
        kwargs.setdefault("speculative_config", mtp())
        with pytest.raises(ValueError, match=problem):
            engine_config(model, language_model_only=True, **kwargs)
    ds_conv_layout("SD")
    with pytest.raises(ValueError, match="DS conv-state layout"):
        engine_config(one, speculative_config=mtp(), language_model_only=True)


@pytest.mark.parametrize("model", ["nemotron_h_model_dir", "nemotron_3_model_dir"])
def test_real_mode_takes_mamba2_hybrids_over_mooncake_or_nixl(
    model, request, ds_conv_layout
):
    model_dir = request.getfixturevalue(model)
    mooncake = {"kv_connector": "MooncakeConnector"}
    config = engine_config(model_dir, kv_transfer=mooncake)
    assert config.model_config.is_hybrid
    assert config.cache_config.mamba_cache_mode == "none"
    cached = engine_config(model_dir, kv_transfer=mooncake, enable_prefix_caching=True)
    assert cached.cache_config.mamba_cache_mode == "align"
    hybrid_over_nixl_needs_ds(model_dir, ds_conv_layout)


def test_non_gated_cpu_experts_build_only_in_a_simulation(
    nemotron_3_model_dir, monkeypatch
):
    """The CPU kernels do not run non-gated (relu^2) experts: a CPU engine
    refuses Nemotron-3, a simulation builds them and never runs them."""
    from vllm import LLM

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    with pytest.raises(NotImplementedError, match="is_act_and_mul=False"):
        LLM(
            model=nemotron_3_model_dir,
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=256,
            kv_cache_memory_bytes=8 * 1024**2,
            enable_prefix_caching=False,
            enforce_eager=True,
            load_format="dummy",
        )


def simulated_build(directory, **kwargs):
    """A simulated engine of the model in `directory`: what its layers were
    built as, and its KV cache specs, after generating two tokens."""
    from vllm import LLM, SamplingParams

    def describe(model):
        return sorted(
            {
                (
                    type(module.quant_method).__name__,
                    type(getattr(module.quant_method, "kernel", None)).__name__,
                    getattr(
                        getattr(module.quant_method, "nvfp4_backend", None),
                        "value",
                        None,
                    ),
                    *sorted(
                        {
                            (name, str(tensor.dtype), tensor.device.type)
                            for name, tensor in module.named_parameters(recurse=False)
                            if name in ("weight", "w13_weight")
                        }
                    ),
                )
                for module in model.modules()
                if getattr(module, "quant_method", None) is not None
            }
        )

    llm = LLM(
        model=str(directory),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=256,
        kv_cache_memory_bytes=8 * 1024**2,
        max_num_batched_tokens=64,
        enable_prefix_caching=False,
        enforce_eager=True,
        simulation_config={
            "simulate_forward": True,
            "timing": "linear",
            "timing_args": {"fixed_us": 100},
        },
        **kwargs,
    )
    try:
        (out,) = llm.generate(
            [{"prompt_token_ids": [5] * 100}],
            SamplingParams(max_tokens=2, ignore_eos=True, detokenize=False),
            use_tqdm=False,
        )
        assert len(out.outputs[0].token_ids) == 2
        engine = llm.llm_engine.engine_core.engine_core
        runner = engine.model_executor.driver_worker.worker.model_runner
        specs = sorted(
            (name, str(spec.dtype), spec.page_size_bytes)
            for name, spec in runner.get_kv_cache_spec().items()
        )
        (built,) = llm.apply_model(describe)
        return built, specs, str(llm.llm_engine.vllm_config.model_config.dtype)
    finally:
        del llm


def test_nvfp4_checkpoints_build_on_cpu_in_a_simulation_only(
    model_dir, moe_model_dir, tmp_path, monkeypatch
):
    """NVFP4 has no CPU kernel. A simulation builds a ModelOpt NVFP4
    checkpoint as deployed and never runs it: its linear layers hold packed
    FP4 weights (the device-independent emulation kernel standing in), its
    experts those of the backend a GPU deployment tries first. Its KV cache
    is the unquantized model's: weight quantization does not change what a
    transfer moves. Outside a simulation the CPU platform refuses it."""
    from vllm import LLM

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    # The MoE model first: an in-process engine keeps the first one's
    # parallel groups, and a dense model's have no expert-parallel group.
    for name, source in (("moe", moe_model_dir), ("dense", model_dir)):
        config = json.loads(Path(source, "config.json").read_text())
        quantized = tmp_path / f"{name}-nvfp4"
        quantized.mkdir()
        (quantized / "config.json").write_text(
            json.dumps(
                {
                    **config,
                    "quantization_config": {
                        "quant_method": "modelopt",
                        "quant_algo": "NVFP4",
                    },
                }
            )
        )
        built, specs, dtype = simulated_build(quantized)
        _, plain_specs, plain_dtype = simulated_build(source)
        assert (specs, dtype) == (plain_specs, plain_dtype)
        linear = [b for b in built if b[0] == "ModelOptLinearMethod"]
        assert linear and {b[1] for b in linear} == {"EmulationNvFp4LinearKernel"}
        assert {b[3] for b in linear} == {("weight", "torch.uint8", "meta")}
        experts = [b for b in built if b[0] == "ModelOptNvFp4FusedMoE"]
        if name == "moe":
            assert [(b[2], b[3]) for b in experts] == [
                ("FLASHINFER_TRTLLM", ("w13_weight", "torch.uint8", "meta"))
            ]
        else:
            assert not experts
        with pytest.raises(
            (ValueError, NotImplementedError),
            match="NVFP4 linear layer|NvFp4 MoE backend",
        ):
            LLM(
                model=str(quantized),
                skip_tokenizer_init=True,
                dtype="bfloat16",
                max_model_len=256,
                kv_cache_memory_bytes=8 * 1024**2,
                enable_prefix_caching=False,
                enforce_eager=True,
                load_format="dummy",
            )


def test_the_completion_endpoint_is_the_workers_count_not_the_cpu_mirror(
    model_dir, monkeypatch
):
    """The pages accepted drafts complete are bounded by the worker's own
    computed count, which `postprocess_sampled` corrects by the step's
    rejected drafts, not by the CPU mirror the scheduler sets optimistically
    (240): a real runner's state and input batch, the two deliberately
    apart (7 against 8)."""
    from vllm import LLM
    from vllm.v1.worker.gpu.input_batch import InputBatch

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    llm = LLM(
        model=model_dir,
        skip_tokenizer_init=True,
        dtype="float32",
        max_model_len=256,
        kv_cache_memory_bytes=8 * 1024**2,
        enable_prefix_caching=False,
        enforce_eager=True,
        simulation_config={
            "simulate_forward": True,
            "timing": "linear",
            "timing_args": {"fixed_us": 100},
        },
    )
    try:
        engine = llm.llm_engine.engine_core.engine_core
        runner = engine.model_executor.driver_worker.worker.model_runner
        batch = InputBatch.make_dummy(1, 3, runner.input_buffers)
        state = int(batch.idx_mapping[0])
        runner.req_states.num_computed_tokens.gpu[state] = 7
        runner.req_states.num_computed_tokens_np[state] = 8
        batch.num_computed_tokens_np[:] = 8
        assert runner._kv_completion_endpoints(batch) == {batch.req_ids[0]: 7}
    finally:
        del llm


def test_cpu_mxfp4_experts_take_kimi_k3s_in_a_simulation_only(monkeypatch):
    """Kimi-K3's published checkpoint has MXFP4 experts with SiTU and grouped
    sigmoid routing, which the CPU MXFP4 kernel does not run: a simulation
    builds them and never runs them; outside one they stay refused."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
    from vllm.model_executor.layers.fused_moe.experts import cpu_moe
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp4Static

    experts = cpu_moe.CPUExpertsMxfp4
    for simulated in (False, True):
        monkeypatch.setattr(cpu_moe, "cpu_simulated_forward", lambda: simulated)
        assert experts._supports_activation(MoEActivation.SITU) is simulated
        assert (
            experts._supports_routing_method(
                RoutingMethodType.DeepSeekV3, kMxfp4Static, None
            )
            is simulated
        )
        assert experts._supports_activation(MoEActivation.SILU)
        assert experts._supports_routing_method(
            RoutingMethodType.DeepseekV4, kMxfp4Static, None
        )
        assert not experts._supports_activation(MoEActivation.RELU2_NO_MUL)
        assert not experts._supports_routing_method(
            RoutingMethodType.Llama4, kMxfp4Static, None
        )


@pytest.mark.parametrize("quantization", ["fp8", "fp8_per_tensor", "fp8_per_block"])
def test_online_quantization_builds_on_cpu_in_a_simulation(
    model_dir, moe_model_dir, monkeypatch, quantization
):
    """`--quantization fp8` quantizes the weights as they load. In a
    simulation they load on the meta device: the layers end as the deployment
    has them (FP8 weights), the CPU kernel's weight packing giving shapes
    without data, and the KV cache is the unquantized model's."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    # The MoE model first (see the NVFP4 test).
    for source, methods in (
        (moe_model_dir, {"OnlineLinearMethod", "OnlineMoEMethod"}),
        (model_dir, {"OnlineLinearMethod"}),
    ):
        built, specs, dtype = simulated_build(source, quantization=quantization)
        _, plain_specs, plain_dtype = simulated_build(source)
        assert (specs, dtype) == (plain_specs, plain_dtype)
        online = [b for b in built if b[0].endswith(tuple(methods))]
        assert {m for m in methods if any(b[0].endswith(m) for b in online)} == methods
        weights = {weight for b in online for weight in b[3:]}
        kinds = {(kind, device) for _, kind, device in weights}
        assert ("torch.float8_e4m3fn", "meta") in kinds, built
        # The MoE model's router has 8 rows, fewer than a tile: the CPU
        # kernel keeps such a weight transposed in fp32.
        assert kinds <= {
            ("torch.float8_e4m3fn", "meta"),
            ("torch.float32", "meta"),
        }, built
        assert ("torch.float32", "meta") not in kinds or source == moe_model_dir


@pytest.mark.parametrize(
    "shape, dtype",
    [
        ((64, 128), torch.bfloat16),
        ((64, 128), torch.float16),
        ((32, 128), torch.float8_e4m3fn),
        ((32, 64), torch.int8),
        ((32, 64), torch.uint8),
        ((4, 32, 64), torch.bfloat16),
        ((4, 32, 64), torch.float8_e4m3fn),
        # Fewer rows than a tile: transposed to fp32, not packed.
        ((8, 64), torch.bfloat16),
        ((8, 64), torch.float8_e4m3fn),
    ],
)
def test_weight_packing_on_meta_gives_the_cpu_kernels_shape(shape, dtype):
    """Online quantization packs weights for the CPU kernel as they load; on
    the meta device the op answers with the shape and dtype the kernel would
    give, without data."""
    import vllm._custom_ops  # noqa: F401  (loads the op and its meta answer)

    if not hasattr(torch.ops._C, "convert_weight_packed"):
        pytest.skip("needs the CPU weight-packing kernel")
    real = torch.ops._C.convert_weight_packed(torch.zeros(shape, dtype=dtype))
    meta = torch.ops._C.convert_weight_packed(
        torch.empty(shape, dtype=dtype, device="meta")
    )
    assert meta.is_meta
    assert (meta.shape, meta.dtype) == (real.shape, real.dtype)


def test_real_mode_takes_deepseek_v4_over_nixl(v4_model_dir):
    """V4's groups move over NIXL, which keeps each group's own blocks;
    Mooncake cannot pair its block sizes. Tensor parallelism, alone or inside
    data-parallel attention with expert parallelism, with prefix caching or
    without, the packed FP8 cache."""
    v4 = {
        "dtype": "bfloat16",
        "max_model_len": 4096,
        "block_size": None,
        "kv_cache_memory_bytes": 4 << 30,
    }
    dp_ep = {"data_parallel_size": 2, "enable_expert_parallel": True}
    for connector in ("NixlConnector", "NixlPullConnector"):
        for kwargs in (
            {},
            {"tensor_parallel_size": 2},
            {"tensor_parallel_size": 4},
            dp_ep,
            {**dp_ep, "tensor_parallel_size": 2},
            {"enable_prefix_caching": True},
        ):
            config = engine_config(
                v4_model_dir,
                kv_transfer={"kv_connector": connector},
                **{**v4, **kwargs},
            )
            assert config.model_config.hf_config.model_type == "deepseek_v4"
    for kwargs, message in (
        (
            {"kv_transfer": {"kv_connector": "MooncakeConnector"}},
            "NixlConnector for DeepSeek-V4",
        ),
        ({"data_parallel_size": 2}, "MoE model's data-parallel attention"),
        (
            {"pipeline_parallel_size": 2},
            "tensor parallelism and data-parallel attention at most",
        ),
        ({"kv_cache_dtype": "bfloat16"}, "packed FP8 cache"),
    ):
        with pytest.raises(ValueError, match=message):
            engine_config(v4_model_dir, **{**v4, **kwargs})


# The tiny DeepSeek-V3 with its native MTP layer(s).
def deepseek_v3(mtp_layers):
    return {**DEEPSEEK_V3, "num_nextn_predict_layers": mtp_layers}


def test_real_mode_takes_native_single_module_mtp_over_nixl_or_mooncake(
    tmp_path_factory, v4_model_dir, model_dir
):
    """DeepSeek-V3's and DeepSeek-V4's one MTP layer moves with the target's
    KV over NIXL, whose handshake checks the speculative configuration;
    DeepSeek-V3's over Mooncake too, which does not (V4's caches are NIXL's),
    with byte checks or without; no other speculative decoding or draft."""
    v3 = write_model_dir(tmp_path_factory, "tiny-deepseek-v3", deepseek_v3(1))
    v3_two = write_model_dir(tmp_path_factory, "tiny-deepseek-v3-two", deepseek_v3(2))
    v4 = {
        "dtype": "bfloat16",
        "max_model_len": 4096,
        "block_size": None,
        "kv_cache_memory_bytes": 4 << 30,
    }

    def mtp(k=1, **fields):
        return {"method": "mtp", "num_speculative_tokens": k, **fields}

    for connector in ("NixlConnector", "NixlPullConnector"):
        nixl = {"kv_connector": connector}
        for k in (1, 5):
            config = engine_config(v3, kv_transfer=nixl, speculative_config=mtp(k))
            assert config.speculative_config.draft_model_config.architectures == [
                "DeepSeekMTPModel"
            ]
        config = engine_config(
            v4_model_dir, kv_transfer=nixl, speculative_config=mtp(), **v4
        )
        assert config.speculative_config.draft_model_config.architectures == [
            "DeepSeekV4MTPModel"
        ]
    mooncake = {"kv_connector": "MooncakeConnector"}
    for simulation, role in (
        ({}, "kv_consumer"),
        ({"kv_pattern_fill": True}, "kv_producer"),
    ):
        for k in (1, 5):
            config = engine_config(
                v3,
                simulation=simulation,
                kv_transfer={**mooncake, "kv_role": role},
                speculative_config=mtp(k),
            )
            assert config.speculative_config.draft_model_config.architectures == [
                "DeepSeekMTPModel"
            ]
        with pytest.raises(ValueError, match="MooncakeConnector for deepseek_v4"):
            engine_config(
                v4_model_dir,
                simulation=simulation,
                kv_transfer={**mooncake, "kv_role": role},
                speculative_config=mtp(),
                **v4,
            )
    for model, kwargs, problem in (
        (v3, {"speculative_config": mtp(6)}, "6 speculative tokens"),
        (v3_two, {"kv_transfer": mooncake}, "2 MTP layers"),
        # A checkpoint of two MTP layers, even at depth 1.
        (v3_two, {"speculative_config": mtp()}, "2 MTP layers"),
        (
            v3,
            {"speculative_config": mtp(kv_cache_dtype="fp8")},
            "draft KV cache dtype fp8",
        ),
        (
            model_dir,
            {
                "speculative_config": {
                    "method": "ngram",
                    "num_speculative_tokens": 2,
                    "prompt_lookup_max": 2,
                }
            },
            "method ngram",
        ),
        (
            model_dir,
            {
                "kv_transfer": mooncake,
                "speculative_config": {
                    "method": "ngram",
                    "num_speculative_tokens": 2,
                    "prompt_lookup_max": 2,
                },
            },
            "method ngram",
        ),
    ):
        kwargs.setdefault("speculative_config", mtp())
        with pytest.raises(ValueError, match=problem):
            engine_config(model, **kwargs)


def test_mooncake_aligns_an_mtp_draft_layer_one_way_only():
    """Why Mooncake MTP needs both instances' configs to match: its
    producer (local) refuses a draft layer the consumer lacks, but a
    consumer-only draft is left out of the transfer without an error."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
        TransferRegion,
        _align_transfer_regions,
    )

    def regions(*names):
        return [
            TransferRegion(name, i, 4096 * i, 1024, 1024)
            for i, name in enumerate(names)
        ]

    target = ("model.layers.0.self_attn.attn", "model.layers.1.self_attn.attn")
    with_draft = (*target, "model.layers.2.self_attn.attn")
    local, remote, error = _align_transfer_regions(
        regions(*with_draft), regions(*target)
    )
    assert (local, remote) == (
        [],
        [],
    ) and "has no matching consumer occurrence" in error
    local, remote, error = _align_transfer_regions(
        regions(*target), regions(*with_draft)
    )
    assert error is None and [r.layer_name for r in local] == list(target)


def test_packed_layers_resolve_their_own_specs_and_places():
    """A group of several kinds names each layer's spec; a packed block (each
    block all of a group's layers) places each layer's page at its offset,
    checked over its real bytes only, none overlapping."""
    from vllm.v1.kv_cache_interface import (
        KVCacheGroupSpec,
        MLAAttentionSpec,
        UniformTypeKVCacheSpecs,
    )
    from vllm.v1.worker.simulated.kv_transfer import (
        layer_specs,
        packed_members,
        packed_pages,
    )

    def mla(real, padded):
        return MLAAttentionSpec(
            block_size=1,
            num_kv_heads=1,
            head_size=real,
            dtype=torch.uint8,
            page_size_padded=padded,
        )

    specs = {"a": mla(6, 8), "b": mla(10, 12)}
    group = KVCacheGroupSpec(
        ["a", "b"], UniformTypeKVCacheSpecs(block_size=1, kv_cache_specs=specs)
    )
    resolved = layer_specs([group])
    assert resolved == specs
    storage = torch.zeros(4 * 24, dtype=torch.uint8)

    def placed(offset, page):
        return torch.empty(0, dtype=torch.uint8).set_(
            storage.untyped_storage(), offset, (4, page), (24, 1)
        )

    caches = {"a": placed(0, 8), "b": placed(8, 12)}
    assert packed_pages(caches, resolved) == {"a": 6, "b": 10}
    members = packed_members(caches, resolved, ["a", "b"])
    assert [
        (m["layers"], m["offsets"], m["page_bytes"], m["real_page_bytes"])
        for m in members
    ] == [
        (1, [0], 8, 6),
        (1, [8], 12, 10),
    ]
    # Overlapping pages, or a page beyond the block, are refused.
    with pytest.raises(ValueError, match="overlap"):
        packed_members({"a": placed(0, 8), "b": placed(4, 12)}, resolved, ["a", "b"])
    with pytest.raises(ValueError, match="overlap"):
        packed_members({"a": placed(0, 8), "b": placed(16, 12)}, resolved, ["a", "b"])
    # A layout whose block stride is its page is not packed.
    plain = {"a": storage[: 4 * 8].view(4, 8)}
    assert packed_pages(plain, {"a": specs["a"]}) == {"a": 8}
    assert packed_members(plain, {"a": specs["a"]}, ["a"]) == []


def test_the_filler_token_is_never_an_end_of_sequence_token(
    tmp_path_factory, model_dir
):
    """Requests without a trace emit the filler token: by default the lowest
    ID that is not one of the model's end-of-sequence tokens, and one chosen
    among them is refused (requests would stop after one token)."""
    from pathlib import Path

    assert engine_config(model_dir).simulation_config.fallback_token_id == 0
    llama = json.loads((Path(model_dir) / "config.json").read_text())
    zero = write_model_dir(
        tmp_path_factory, "tiny-eos-zero", {**llama, "eos_token_id": [0, 1]}
    )
    assert engine_config(zero).simulation_config.fallback_token_id == 2
    chosen = engine_config(zero, simulation={"fallback_token_id": 5})
    assert chosen.simulation_config.fallback_token_id == 5
    with pytest.raises(ValueError, match="end-of-sequence token"):
        engine_config(zero, simulation={"fallback_token_id": 1})


def test_simulated_mla_keeps_the_gpu_deployments_settings(mla_model_dir):
    """The CPU platform forces MLA to 16-token blocks, without chunked prefill
    or prefix caching, for its own kernels; a simulation never runs them."""
    config = engine_config(
        mla_model_dir,
        block_size=64,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        max_num_batched_tokens=128,
    )
    assert config.cache_config.block_size == 64
    assert config.cache_config.enable_prefix_caching
    assert config.scheduler_config.enable_chunked_prefill
    assert config.scheduler_config.max_num_batched_tokens == 128
    with pytest.raises(ValueError, match="multiple of 16"):
        engine_config(mla_model_dir, block_size=8)


def test_decode_context_parallelism_on_cpu_builds_alone_and_over_nixl(
    mla_model_dir,
):
    """A dense MLA model's DCP on CPU builds alone and with the NIXL
    connector, which moves its KV for real."""
    from vllm.engine.arg_utils import EngineArgs

    def config(**kwargs):
        return EngineArgs(
            model=mla_model_dir,
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=256,
            block_size=64,
            enforce_eager=True,
            tensor_parallel_size=2,
            simulation_config={"simulate_forward": True},
            **kwargs,
        ).create_engine_config()

    parallel = config(decode_context_parallel_size=2).parallel_config
    assert parallel.decode_context_parallel_size == 2
    nixl = {
        "kv_connector": "NixlConnector",
        "kv_role": "kv_producer",
        "kv_buffer_device": "cpu",
    }
    parallel = config(
        decode_context_parallel_size=2,
        kv_transfer_config=nixl,
        kv_cache_memory_bytes=8 * 1024**2,
        enable_prefix_caching=False,
    ).parallel_config
    assert parallel.decode_context_parallel_size == 2


def test_prefill_context_parallelism_on_cpu_runs_mla_and_refuses_cpu_attention(
    tmp_path_factory, model_dir, mla_model_dir, v4_model_dir
):
    """On CPU, dense and sparse MLA's backends support prefill context
    parallelism, CPU attention and DeepSeek-V4's sparse sliding-window
    backend do not. Dense MLA, DeepSeek-V3.2, GLM-5 and a DeepSeek-V3 that
    selects sparse attention by its index_topk serve a compute-only
    simulation with PCP ranks; a model on CPU attention and DeepSeek-V4 are
    refused when configured, before any worker starts, instead of failing
    on the attention check while the KV cache is set up. The sparse
    DeepSeek-V3 still moves no real KV (a model type real transfers do not
    qualify)."""
    from vllm import LLM, SamplingParams
    from vllm.engine.arg_utils import EngineArgs

    options = dict(
        skip_tokenizer_init=True,
        enforce_eager=True,
        dtype="bfloat16",
        max_model_len=256,
        block_size=64,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=8 * 1024**2,
        max_num_seqs=4,
        max_num_batched_tokens=256,
        distributed_executor_backend="mp",
        prefill_context_parallel_size=2,
        simulation_config={"simulate_forward": True, "timing": "zero"},
    )
    with pytest.raises(ValueError, match="CPU_ATTN, does not"):
        EngineArgs(model=model_dir, **options).create_engine_config()
    v4 = {"max_model_len": 4096, "block_size": None, "kv_cache_memory_bytes": 4 << 30}
    with pytest.raises(ValueError, match="DEEPSEEK_SPARSE_SWA, does not"):
        EngineArgs(model=v4_model_dir, **{**options, **v4}).create_engine_config()
    sparse_v3 = write_model_dir(
        tmp_path_factory,
        "tiny-sparse-v3-pcp",
        {
            **DEEPSEEK_V32,
            "architectures": ["DeepseekV3ForCausalLM"],
            "model_type": "deepseek_v3",
        },
    )
    with pytest.raises(ValueError, match="no sparse MLA"):
        engine_config(sparse_v3, dtype="bfloat16", block_size=64)
    prompts = [{"prompt_token_ids": [2 + i % 112 for i in range(n)]}
               for n in (71, 127)]  # fmt: skip
    sampling = SamplingParams(temperature=0, max_tokens=3, ignore_eos=True,
                              detokenize=False,
                              trace_decode_token_ids=[70, 71, 72])  # fmt: skip
    for model in (
        mla_model_dir,
        write_model_dir(tmp_path_factory, "tiny-deepseek-v3.2-pcp", DEEPSEEK_V32),
        write_model_dir(tmp_path_factory, "tiny-glm-5-pcp", GLM_5),
        sparse_v3,
    ):
        llm = LLM(model=model, **options)
        try:
            outputs = llm.generate(prompts, sampling, use_tqdm=False)
            tokens = [list(o.outputs[0].token_ids) for o in outputs]
            assert tokens == [[70, 71, 72]] * 2, model
        finally:
            llm.llm_engine.engine_core.shutdown()


def test_real_mode_allows_tensor_parallelism_and_dp_attention(model_dir, moe_model_dir):
    mooncake = {"kv_connector": "MooncakeConnector"}
    config = engine_config(model_dir, kv_transfer=mooncake, tensor_parallel_size=2)
    assert config.parallel_config.tensor_parallel_size == 2
    with pytest.raises(ValueError, match="data-parallel attention at most"):
        engine_config(model_dir, kv_transfer=mooncake, pipeline_parallel_size=2)
    # NIXL too: its handshake refuses a peer of another TP size.
    for connector in ("NixlConnector", "NixlPullConnector"):
        config = engine_config(
            model_dir, kv_transfer={"kv_connector": connector}, tensor_parallel_size=2
        )
        assert config.parallel_config.tensor_parallel_size == 2
    # An MoE model's DP ranks with EP: each holds its own requests' KV.
    config = engine_config(
        moe_model_dir,
        kv_transfer=mooncake,
        data_parallel_size=2,
        enable_expert_parallel=True,
    )
    assert config.parallel_config.data_parallel_size == 2
    # Experts not split: the MoE model's DP ranks are not independent.
    with pytest.raises(ValueError, match="only as an MoE model's data-parallel"):
        engine_config(moe_model_dir, kv_transfer=mooncake, data_parallel_size=2)
    # Over NIXL too: each DP engine has its own side channel and engine id.
    for connector in ("NixlConnector", "NixlPullConnector"):
        nixl = {"kv_connector": connector}
        config = engine_config(
            moe_model_dir,
            kv_transfer=nixl,
            data_parallel_size=2,
            enable_expert_parallel=True,
        )
        assert config.parallel_config.data_parallel_size == 2
        with pytest.raises(ValueError, match="only as an MoE model's data-parallel"):
            engine_config(moe_model_dir, kv_transfer=nixl, data_parallel_size=2)
        with pytest.raises(ValueError, match="data-parallel attention at most"):
            engine_config(model_dir, kv_transfer=nixl, pipeline_parallel_size=2)
    with pytest.raises(ValueError, match="one of NixlConnector"):
        engine_config(
            moe_model_dir,
            kv_transfer={"kv_connector": "NixlPushConnector"},
            data_parallel_size=2,
            enable_expert_parallel=True,
        )


@pytest.mark.parametrize(
    "connector", ["NixlConnector", "NixlPullConnector", "MooncakeConnector"]
)
@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("dp", [2, 4])
def test_a_dense_models_dp_ranks_are_admitted_as_their_tensor_parallel_engines(
    model_dir, connector, tp, dp
):
    """A non-MoE model's ranks are independent engines (DP 1 once launched):
    DP n is admitted where the same layout at DP 1 is, and the front end
    keeps its configuration, which launches the n engines."""
    transfer = {"kv_connector": connector}
    config = engine_config(
        model_dir, kv_transfer=transfer, tensor_parallel_size=tp, data_parallel_size=dp
    )
    parallel = config.parallel_config
    assert (parallel.tensor_parallel_size, parallel.data_parallel_size) == (tp, dp)
    assert parallel.data_parallel_size_local == dp


@pytest.mark.parametrize("connector", ["NixlConnector", "MooncakeConnector"])
@pytest.mark.parametrize("dp", [1, 2, 4])
def test_dense_dp_ranks_of_sliding_window_and_mla_models_are_admitted_as_at_dp_1(
    sliding_model_dir, dense_mla_model_dir, connector, dp
):
    """The rule reads the engine, not a model: the dense sliding-window and
    plain MLA models are admitted at DP n where they are at DP 1, and DCP on
    the MLA one follows NIXL's pull connector alone, as at DP 1."""
    transfer = {"kv_connector": connector}
    sliding = engine_config(
        sliding_model_dir, kv_transfer=transfer, data_parallel_size=dp
    )
    assert sliding.model_config.get_sliding_window() == 32
    assert sliding.parallel_config.data_parallel_size == dp
    mla = engine_config(
        dense_mla_model_dir, kv_transfer=transfer, data_parallel_size=dp
    )
    assert not mla.model_config.is_moe
    assert mla.parallel_config.data_parallel_size == dp
    dcp = {"tensor_parallel_size": 2, "decode_context_parallel_size": 2}
    if connector == "NixlConnector":
        config = engine_config(
            dense_mla_model_dir, kv_transfer=transfer, data_parallel_size=dp, **dcp
        )
        assert config.parallel_config.decode_context_parallel_size == 2
    else:
        with pytest.raises(ValueError, match="decode context parallelism"):
            engine_config(
                dense_mla_model_dir,
                kv_transfer=transfer,
                data_parallel_size=dp,
                **dcp,
            )


@pytest.mark.parametrize("connector", ["NixlConnector", "MooncakeConnector"])
def test_dense_dp_ranks_spanning_nodes_are_refused(model_dir, connector):
    """Ranks of one host and one node only: a replica whose TP workers span
    nodes (two nodes of two local ranks) is no replica this check validated."""
    transfer = {"kv_connector": connector}
    engine_config(
        model_dir,
        kv_transfer=transfer,
        tensor_parallel_size=2,
        data_parallel_size=2,
        data_parallel_size_local=2,
    )
    for local in (None, 1, 2):
        extra = {} if local is None else {"data_parallel_size_local": local}
        with pytest.raises(ValueError, match="launched together on this host"):
            engine_config(
                model_dir,
                kv_transfer=transfer,
                tensor_parallel_size=2,
                data_parallel_size=2,
                nnodes=2,
                **extra,
            )


def test_a_dense_dp_instance_is_checked_as_the_engine_it_runs_as(model_dir):
    from vllm.config.simulation import engine_view

    config = engine_config(model_dir, tensor_parallel_size=2, data_parallel_size=2)
    parallel = config.parallel_config
    view = engine_view(config)
    assert view is not config and view.parallel_config is not parallel
    assert view.model_config is config.model_config
    expected = copy.copy(parallel)
    expected.reconfigure_for_independent_dp_rank()
    for name in (
        "data_parallel_size",
        "data_parallel_size_local",
        "data_parallel_rank",
    ):
        assert getattr(view.parallel_config, name) == getattr(expected, name)
    assert view.parallel_config.data_parallel_size == 1
    assert view.parallel_config.tensor_parallel_size == 2
    assert view.parallel_config.data_parallel_index == parallel.data_parallel_index
    # The front end's configuration still describes both engines.
    assert (parallel.data_parallel_size, parallel.data_parallel_size_local) == (2, 2)
    single = engine_config(model_dir)
    assert engine_view(single) is single


def test_an_moe_models_configuration_is_its_own_engine_view(moe_model_dir):
    from vllm.config.simulation import engine_view

    config = engine_config(
        moe_model_dir, data_parallel_size=2, enable_expert_parallel=True
    )
    assert engine_view(config) is config


def test_dense_dp_ranks_launched_apart_are_refused(model_dir):
    """Only ranks all on this host under one server are checked (the rest of
    a dense DP deployment is not validated). vLLM refuses a dense model's
    external load balancing itself; the check covers the other layouts."""
    with pytest.raises(ValueError, match="do not support external data parallel"):
        engine_config(
            model_dir,
            data_parallel_size=2,
            data_parallel_external_lb=True,
            data_parallel_rank=0,
        )
    config = engine_config(model_dir, data_parallel_size=2)
    for change in (
        {"data_parallel_size_local": 1},
        {"data_parallel_hybrid_lb": True},
    ):
        parallel = copy.copy(config.parallel_config)
        for name, value in change.items():
            setattr(parallel, name, value)
        apart = copy.copy(config)
        apart.parallel_config = parallel
        with pytest.raises(ValueError, match="launched together on this host"):
            apart.simulation_config._verify_real_kv_transfer(apart)
    config.simulation_config._verify_real_kv_transfer(config)


def test_dense_dp_ranks_keep_the_other_real_transfer_checks(model_dir):
    # The engine's view is checked in full: DP does not hide a bad layout.
    with pytest.raises(ValueError, match="data-parallel attention at most"):
        engine_config(model_dir, data_parallel_size=2, pipeline_parallel_size=2)
    with pytest.raises(ValueError, match="the real clock"):
        engine_config(
            model_dir, simulation={"clock": "virtual"}, data_parallel_size=2
        )


@pytest.mark.parametrize(
    "local_tp, remote_tp", [(2, 1), (1, 2), (2, 2), (1, 4), (2, 3)]
)
def test_real_transfers_pair_tp_sizes_one_dividing_the_other(
    model_dir, local_tp, remote_tp
):
    """What NIXL's handshake (and Mooncake's) checks first: real transfers of
    plain attention (the tiny Llama: 2 KV heads) pair TP sizes one dividing
    the other, heads re-sharded; NIXL's decode refuses a larger producer
    whose heads are replicated (TP 4 on 2 heads), as NIXL does. Ordinary
    execution keeps heterogeneous TP."""
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import (
        simulated_tp_mismatch,
    )

    simulated = engine_config(model_dir, tensor_parallel_size=local_tp)
    mismatch = simulated_tp_mismatch(simulated, local_tp, remote_tp)
    nixl = simulated_tp_mismatch(simulated, local_tp, remote_tp, nixl_consumer=True)
    if (local_tp, remote_tp) == (2, 3):
        assert (
            f"one dividing the other, not local TP {local_tp} and remote TP {remote_tp}"
            in mismatch
        )
    else:
        assert mismatch is None
        if (local_tp, remote_tp) == (1, 4):
            assert "replicated" in nixl
        else:
            assert nixl is None
    assert simulated_tp_mismatch(VllmConfig(), local_tp, remote_tp) is None


# The tiny models' 2 attention heads bound the local TP size at 2.
@pytest.mark.parametrize("local_tp, remote_tp", [(2, 1), (1, 2), (1, 4), (2, 4)])
def test_real_transfers_pair_plain_mla_at_unequal_tp(
    mla_model_dir, tmp_path_factory, local_tp, remote_tp
):
    """Plain MLA (the tiny DeepSeek-V3): one latent, the same on every rank,
    pairs unequal sizes either way over either connector (NIXL exempts MLA
    from its replicated-producer refusal). So does sparse MLA (the tiny
    DeepSeek-V3.2): its latent and its indexer's keys are each whole on
    every rank too."""
    from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import (
        plain_mla,
        simulated_tp_mismatch,
        sparse_mla,
    )

    mla = engine_config(mla_model_dir, tensor_parallel_size=local_tp)
    assert plain_mla(mla.model_config)
    assert simulated_tp_mismatch(mla, local_tp, remote_tp) is None
    assert simulated_tp_mismatch(mla, local_tp, remote_tp, nixl_consumer=True) is None
    v32 = write_model_dir(tmp_path_factory, "tiny-deepseek-v3.2-tp", DEEPSEEK_V32)
    sparse = engine_config(
        v32, dtype="bfloat16", block_size=64, tensor_parallel_size=local_tp
    )
    assert sparse.model_config.use_mla and not plain_mla(sparse.model_config)
    assert sparse_mla(sparse.model_config) and not sparse_mla(mla.model_config)
    assert simulated_tp_mismatch(sparse, local_tp, remote_tp) is None
    assert (
        simulated_tp_mismatch(sparse, local_tp, remote_tp, nixl_consumer=True) is None
    )


# The tiny gpt-oss's 2 KV heads bound the local TP size at 2.
@pytest.mark.parametrize("local_tp, remote_tp", [(2, 1), (1, 2), (1, 4), (2, 4)])
def test_real_transfers_pair_sliding_window_models_at_unequal_tp(
    gpt_oss_model_dir, local_tp, remote_tp
):
    """The tiny gpt-oss (sliding-window and full groups, 2 KV heads each)
    pairs unequal sizes either way over either connector; each layer's own
    total heads (the model's) give its heads, so both groups are head-v1."""
    from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import (
        simulated_tp_mismatch,
    )

    config = engine_config(gpt_oss_model_dir, tensor_parallel_size=local_tp)
    assert config.model_config.get_sliding_window() == 32
    assert simulated_tp_mismatch(config, local_tp, remote_tp) is None
    # NIXL's decode refuses a larger producer whose 2 heads are replicated.
    refused = remote_tp > local_tp and remote_tp > 2
    assert (
        simulated_tp_mismatch(config, local_tp, remote_tp, nixl_consumer=True)
        is not None
    ) == refused


PLAIN_OR_MLA_ONLY = "plain or sparse MLA only"
# A Jamba (Mamba1 mixers beside attention) and a Bailing linear hybrid (MLA
# beside linear attention): hybrids of no state layout the pairing knows.
JAMBA = {
    "architectures": ["JambaForCausalLM"],
    "model_type": "jamba",
    "vocab_size": 128,
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "attn_layer_period": 2,
    "attn_layer_offset": 1,
    "expert_layer_period": 2,
    "expert_layer_offset": 1,
    "num_experts": 1,
    "mamba_d_state": 16,
    "mamba_d_conv": 4,
    "mamba_expand": 2,
    "mamba_dt_rank": 8,
    "torch_dtype": "float32",
}
BAILING_HYBRID = {
    "architectures": ["BailingMoeV2_5ForCausalLM"],
    "model_type": "bailing_hybrid",
    "vocab_size": 128,
    "hidden_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "kv_lora_rank": 64,
}


# The tiny hybrids with states that split over TP 8: a Nemotron-H of 8
# groups (16 SSM heads, 2 KV heads) and a Qwen3.5 of 8 GDN key heads (16
# value heads, 4 KV heads).
NEMOTRON_H_8_GROUPS = {**NEMOTRON_H, "mamba_num_heads": 16, "n_groups": 8}
QWEN3_5_8_KEY_HEADS = {
    **QWEN3_5_MOE,
    "text_config": {
        **QWEN3_5_MOE["text_config"],
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "linear_num_key_heads": 8,
        "linear_num_value_heads": 16,
    },
}


@pytest.mark.parametrize("prefix", [False, True], ids=["no-prefix", "prefix"])
@pytest.mark.parametrize(
    "config, kwargs",
    [(NEMOTRON_H_8_GROUPS, {}), (QWEN3_5_8_KEY_HEADS, {"language_model_only": True})],
    ids=["mamba2", "gdn"],
)
def test_real_transfers_pair_mamba2_and_gdn_hybrids_at_unequal_tp_over_nixl_only(
    tmp_path_factory, ds_conv_layout, config, kwargs, prefix
):
    """A Mamba2 (Nemotron-H, 2 KV heads) and a GDN (Qwen3.5, 4 KV heads)
    hybrid pair unequal sizes over NIXL (its decode side) where the state
    splits on both sides and attention splits or replicates evenly, a larger
    producer whose attention replicates included (a hybrid's mapping
    separates attention sources from state sources); with prefix caching
    too, a cached state being a rank's shard like the running one. Mooncake
    keeps refusing."""
    from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import (
        simulated_tp_mismatch,
    )

    model = write_model_dir(tmp_path_factory, "tiny-hybrid-8-way", config)
    nixl = engine_config(
        model, tensor_parallel_size=2, enable_prefix_caching=prefix, **kwargs
    )
    mooncake = engine_config(
        model,
        kv_transfer={"kv_connector": "MooncakeConnector"},
        tensor_parallel_size=2,
        enable_prefix_caching=prefix,
        **kwargs,
    )
    assert nixl.model_config.is_hybrid
    for local, remote in ((1, 2), (2, 1), (2, 4), (4, 2), (1, 4), (8, 2), (2, 8)):
        assert simulated_tp_mismatch(nixl, local, remote, nixl_consumer=True) is None, (
            local,
            remote,
        )
        assert PLAIN_OR_MLA_ONLY in simulated_tp_mismatch(mooncake, local, remote)
    assert simulated_tp_mismatch(nixl, 2, 2, nixl_consumer=True) is None
    assert simulated_tp_mismatch(mooncake, 2, 2) is None
    assert "one dividing the other" in simulated_tp_mismatch(
        nixl, 2, 3, nixl_consumer=True
    )


def test_real_transfers_refuse_hybrids_at_unequal_tp_whose_state_or_heads_do_not_pair(
    tmp_path_factory, ds_conv_layout
):
    """Over NIXL a hybrid's unequal pair is refused, equal sizes still pairing,
    for a state that does not split over a size (8 groups over a TP16 peer),
    attention heads that neither split nor replicate evenly (6 KV heads on
    TP4), a recurrent state of no known layout (Jamba's Mamba1), or an MLA
    hybrid other than Kimi-K3 (a Bailing linear hybrid)."""
    from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import (
        simulated_tp_mismatch,
    )

    nemotron = write_model_dir(
        tmp_path_factory, "tiny-nemotron-h-8-groups", NEMOTRON_H_8_GROUPS
    )
    for config, local, remote, why in (
        (
            engine_config(nemotron, tensor_parallel_size=2),
            2,
            16,
            "does not split over TP 16",
        ),
        (
            engine_config(
                nemotron,
                tensor_parallel_size=2,
                hf_overrides={"num_key_value_heads": 6, "num_attention_heads": 12},
            ),
            2,
            4,
            "attention KV heads (6) that neither split nor replicate evenly over TP 4",
        ),
        (
            engine_config(write_model_dir(tmp_path_factory, "tiny-jamba", JAMBA)),
            1,
            2,
            "neither Mamba2 nor GDN",
        ),
        (
            engine_config(
                write_model_dir(tmp_path_factory, "tiny-bailing", BAILING_HYBRID)
            ),
            1,
            2,
            "an MLA hybrid other than Kimi-K3",
        ),
    ):
        assert config.model_config.is_hybrid
        reason = simulated_tp_mismatch(config, local, remote, nixl_consumer=True)
        assert reason is not None and why in reason, (why, reason)
        assert simulated_tp_mismatch(config, local, local, nixl_consumer=True) is None


def test_a_mamba2_hybrids_native_mtp_pairs_unequal_tp_over_nixl_only(
    tmp_path_factory, ds_conv_layout
):
    """Nemotron-H's native MTP pairs at unequal sizes over NIXL as its states
    without a draft do (the tiny model's 2 groups split over TP2, not TP4);
    over Mooncake the configuration refuses the draft."""
    from tests.v1.worker.simulated.test_hybrid_mtp_states import (
        nemotron_mtp_config,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import (
        simulated_tp_mismatch,
    )

    model = write_model_dir(
        tmp_path_factory, "tiny-nemotron-mtp", nemotron_mtp_config()
    )
    draft = {"method": "mtp", "num_speculative_tokens": 1}
    config = engine_config(model, speculative_config=draft)
    for local, remote in ((1, 2), (2, 1)):
        assert simulated_tp_mismatch(config, local, remote, nixl_consumer=True) is None
        assert PLAIN_OR_MLA_ONLY in simulated_tp_mismatch(config, local, remote)
    assert "does not split over TP 4" in simulated_tp_mismatch(
        config, 2, 4, nixl_consumer=True
    )
    with pytest.raises(ValueError, match="not MooncakeConnector for nemotron_h"):
        engine_config(
            model,
            kv_transfer={"kv_connector": "MooncakeConnector"},
            speculative_config=draft,
        )


def test_real_transfers_pair_plain_attention_at_unequal_tp_and_refuse_beyond_it(
    model_dir, tmp_path_factory
):
    """Plain attention of 4 KV heads (the tiny Llama's) pairs unequal sizes,
    one dividing the other, either way over either connector, but NIXL's
    decode refuses a larger producer whose heads are replicated (TP8), as
    NIXL does. DeepSeek-V3.2 without an `index_topk` value is not served as
    sparse MLA: refused either way, equal sizes pairing. A draft other than
    a native MTP, or a sparse MLA nested under another model type, is
    refused at configuration."""
    from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import (
        simulated_tp_mismatch,
    )

    plain = engine_config(
        model_dir,
        tensor_parallel_size=2,
        hf_overrides={"num_attention_heads": 4, "num_key_value_heads": 4},
    )
    assert plain.model_config.get_total_num_kv_heads() == 4
    for local, remote in ((2, 4), (4, 2), (8, 2)):
        assert simulated_tp_mismatch(plain, local, remote) is None
        assert simulated_tp_mismatch(plain, local, remote, nixl_consumer=True) is None
    assert simulated_tp_mismatch(plain, 2, 8) is None
    assert "replicated" in simulated_tp_mismatch(plain, 2, 8, nixl_consumer=True)
    assert "one dividing the other" in simulated_tp_mismatch(plain, 2, 3)

    topk = engine_config(
        write_model_dir(tmp_path_factory, "tiny-deepseek-v3.2-no-topk", DEEPSEEK_V32),
        dtype="bfloat16",
        tensor_parallel_size=2,
        block_size=64,
        hf_overrides={"index_topk": None},
    )
    for nixl_consumer in (False, True):
        assert PLAIN_OR_MLA_ONLY in simulated_tp_mismatch(
            topk, 2, 4, nixl_consumer=nixl_consumer
        )
        assert simulated_tp_mismatch(topk, 2, 2, nixl_consumer=nixl_consumer) is None

    ngram = {"method": "ngram", "num_speculative_tokens": 2, "prompt_lookup_max": 3}
    with pytest.raises(ValueError, match="not method ngram"):
        engine_config(model_dir, speculative_config=ngram)
    nested = write_model_dir(
        tmp_path_factory,
        "tiny-kimi-k25-glm-dsa",
        {
            "architectures": ["KimiK25ForConditionalGeneration"],
            "model_type": "kimi_k25",
            "text_config": {
                **DEEPSEEK_V32,
                "model_type": "glm_moe_dsa",
                "architectures": ["GlmMoeDsaForCausalLM"],
            },
        },
    )
    with pytest.raises(ValueError, match="no sparse MLA"):
        engine_config(nested, dtype="bfloat16", block_size=64)


# The tiny Kimi-K3 with 8 KDA heads, so that TP 8 splits them.
KIMI_K3_8_HEADS = {
    **KIMI_K3,
    "num_attention_heads": 8,
    "linear_attn_config": {**KIMI_K3["linear_attn_config"], "num_heads": 8},
}


@pytest.mark.parametrize(
    "local_tp, remote_tp",
    [(4, 8), (8, 4), (2, 4), (4, 2), (8, 16), (2, 8), (1, 8), (4, 16)],
)
def test_real_transfers_pair_kimi_k3_from_prefill_tp8_to_decode_tp4_over_nixl_only(
    tmp_path_factory, ds_conv_layout, local_tp, remote_tp
):
    """The gate, byte checks off, whatever the peer's block sizes: NIXL's
    decode TP4 pairs Kimi-K3's prefill TP8 without prefix caching; the
    reverse and every other pair (TP16 -> TP8 included, whose states and
    block sizes would split as evenly) are refused; Mooncake refuses any
    unequal pair."""
    from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import (
        simulated_tp_mismatch,
    )

    k3 = write_model_dir(tmp_path_factory, "tiny-kimi-k3-8-heads", KIMI_K3_8_HEADS)
    config = engine_config(k3, tensor_parallel_size=local_tp)
    assert config.model_config.use_mla and config.model_config.is_hybrid
    assert not (
        config.simulation_config.kv_pattern_fill
        or config.simulation_config.kv_pattern_check
    )
    nixl = simulated_tp_mismatch(config, local_tp, remote_tp, nixl_consumer=True)
    assert "recurrent state" in simulated_tp_mismatch(config, local_tp, remote_tp)
    if (local_tp, remote_tp) != (4, 8):
        assert nixl.endswith(
            "Kimi-K3 at TP sizes other than prefill TP8 to decode TP4."
        ), nixl
        return
    assert nixl is None
    prefix = engine_config(k3, tensor_parallel_size=4, enable_prefix_caching=True)
    assert simulated_tp_mismatch(prefix, 4, 8, nixl_consumer=True).endswith(
        "Kimi-K3 at unequal TP sizes with prefix caching."
    )


# The attention block each TP size gives a published hybrid at real
# initialization (the model builds, AISimulate prices its steps, then the
# platform aligns the hybrid's block size): argv is model, TP, asked block
# ("auto" or a size), output, AISimulate's target model and extra LLM kwargs.
ENGINE_BLOCK_SIZES = r"""
import json, sys

def main():
    model, tp, block_size, out, target, extra = sys.argv[1:7]
    tp = int(tp)
    from vllm import LLM
    kwargs = {
        "model": model,
        "skip_tokenizer_init": True,
        "dtype": "bfloat16",
        "tensor_parallel_size": tp,
        "max_model_len": 4096,
        "kv_cache_memory_bytes": 1 << 30,
        "max_num_batched_tokens": 2048,
        "enable_prefix_caching": False,
        "enforce_eager": True,
        "simulation_config": {
            "simulate_forward": True,
            "timing": "aisimulate",
            "timing_args": {"gpu": "h100", "target_model": target},
        },
    }
    kwargs.update(json.loads(extra))
    if block_size != "auto":
        kwargs["block_size"] = int(block_size)
    llm = LLM(**kwargs)
    config = llm.llm_engine.engine_core.engine_core.scheduler.kv_cache_config
    (attn,) = [
        g.kv_cache_spec.block_size for g in config.kv_cache_groups
        if type(g.kv_cache_spec).__name__ == "FullAttentionSpec"
    ]
    with open(out, "w") as f:
        json.dump(attn, f)

if __name__ == "__main__":
    main()
"""


@pytest.fixture(scope="module")
def qwen3_5_27b_attention_block_sizes(qwen3_5_27b_model_dir, tmp_path_factory):
    """The attention block each TP size picks for the published Qwen3.5-27B,
    its engine, AISimulate timing and platform initialization for real: the
    automatic size, and what an explicit 400 becomes."""
    import subprocess
    import sys

    work = tmp_path_factory.mktemp("qwen3-5-27b-sizes")
    script = work / "sizes.py"
    script.write_text(ENGINE_BLOCK_SIZES)
    env = {
        **os.environ,
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_HOST_IP": "127.0.0.1",
        "GLOO_SOCKET_IFNAME": "lo",
        "VLLM_SSM_CONV_STATE_LAYOUT": "DS",
    }
    out = {}
    for tp in (1, 2, 4, 8):
        for asked in ("auto", "400"):
            result = work / f"sizes-{tp}-{asked}.json"
            done = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    qwen3_5_27b_model_dir,
                    str(tp),
                    asked,
                    str(result),
                    "Qwen/Qwen3.5-27B",
                    json.dumps({"language_model_only": True}),
                ],
                env=env,
                timeout=900,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            assert done.returncode == 0, done.stdout[-4000:]
            out[(tp, asked)] = json.loads(result.read_text())
    return out


@pytest.mark.parametrize(
    "tp, asked, want",
    [
        (1, "auto", 832),
        (2, "auto", 832),
        (4, "auto", 832),
        (8, "auto", 448),
        (1, "400", 800),
        (2, "400", 800),
        (4, "400", 800),
        (8, "400", 400),
    ],
    ids=[
        "tp1-auto",
        "tp2-auto",
        "tp4-auto",
        "tp8-auto",
        "tp1-400",
        "tp2-400",
        "tp4-400",
        "tp8-400",
    ],
)
def test_qwen3_5_27b_picks_its_attention_block_sizes(
    qwen3_5_27b_attention_block_sizes, tp, asked, want
):
    """The published Qwen3.5-27B's attention blocks from the real
    initialization (a simulation starts from 64 tokens, as the GPU
    platforms do, then the hybrid alignment): automatic 832 at TP 1/2/4 and
    448 at TP 8 (its 4 KV heads replicated), an explicit 400 aligned back to
    800 where a page must cover a state's page and kept at TP 8 (its state
    page fits)."""
    assert qwen3_5_27b_attention_block_sizes[(tp, asked)] == want


def test_qwen3_5_27bs_attention_block_sizes_predict_the_tp_pairs(
    qwen3_5_27b_model_dir, qwen3_5_27b_attention_block_sizes, ds_conv_layout
):
    """A size-derived prediction over the 12 directed unequal pairs of TP
    1, 2, 4, 8, from the sizes the real initialization picked: the state-side
    gate (`pairing_problem`, real engine configs) admits each — the GDN
    layout splits over both sizes, the 4 KV heads split or replicate evenly —
    and the handshake's block-size rule (`validate_state_peer`: this
    instance's block or a divisor of it, checked before any READ, bytes
    checked or not) pairs exactly the six without TP 8, all 832 blocks; TP
    8's automatic 448 divides 832 neither way. The rule itself is
    exercised at the real handshake by the refusal test (a larger producer
    refused); the six TP8 verdicts await the e2e handshakes (stage 3)."""
    from vllm.v1.worker.simulated import state_layout as sl

    sizes = {tp: qwen3_5_27b_attention_block_sizes[(tp, "auto")] for tp in (1, 2, 4, 8)}
    configs = {
        tp: engine_config(
            qwen3_5_27b_model_dir, dtype="bfloat16", tensor_parallel_size=tp
        )
        for tp in (1, 2, 4, 8)
    }
    layout = sl.layout_for(configs[1])
    assert layout.family == "gdn" and sl.layout_for(configs[8]) == layout
    accepted = {}
    for prefill in (1, 2, 4, 8):
        for decode in (1, 2, 4, 8):
            if decode == prefill:
                continue
            assert sl.pairing_problem(configs[decode], decode, prefill) is None, (
                decode,
                prefill,
            )
            # The peer validator's own condition
            # (`worker.block_size % metadata.block_size`), on the sizes the
            # engine really picked: a prediction while the guard runs at TP 1.
            accepted[(prefill, decode)] = sizes[decode] % sizes[prefill] == 0
    assert accepted == {
        (p, d): 8 not in (p, d) for p in (1, 2, 4, 8) for d in (1, 2, 4, 8) if d != p
    }


def _mtp_sizes(by_tp_depth):
    return {
        (tp, k): size
        for tp, sizes in by_tp_depth.items()
        for k, size in enumerate(sizes, 1)
    }


QWEN3_5_MTP_BLOCK_SIZES = {
    "Qwen3.5-27B": _mtp_sizes(
        {
            1: [832] * 5,
            2: [832] * 5,
            4: [832] * 5,
            8: [448] * 5,
        }
    ),
    "Qwen3.5-35B-A3B": _mtp_sizes(
        {1: [1088] * 5, 2: [1088] * 5, 4: [576] * 5, 8: [320] * 5}
    ),
}
# (prefill TP, decode TP, depth) whose prefill block does not divide the
# decode block, both prefix modes.
QWEN3_5_MTP_REFUSED = {
    name: {
        (p, d, k)
        for p, d in itertools.permutations((1, 2, 4, 8), 2)
        for k in range(1, 6)
        if sizes[(d, k)] % sizes[(p, k)]
    }
    for name, sizes in QWEN3_5_MTP_BLOCK_SIZES.items()
}


@pytest.fixture(scope="module")
def qwen3_5_mtp_model_dirs(tmp_path_factory):
    """The published Qwen3.5-27B and Qwen3.5-35B-A3B configurations
    (AISimulate's bundled ones, each with its one MTP layer)."""
    if not REAL:
        pytest.skip("the published Qwen3.5 configs come from AISimulate")
    import aisim_core

    dirs = {}
    for name in ("Qwen3.5-27B", "Qwen3.5-35B-A3B"):
        path = os.path.join(
            os.path.dirname(aisim_core.__file__),
            "model_configs",
            f"Qwen--{name}_config.json",
        )
        directory = tmp_path_factory.mktemp(name.lower())
        with open(path) as f:
            (directory / "config.json").write_text(f.read())
        dirs[name] = str(directory)
    return dirs


@pytest.fixture(scope="module")
def qwen3_5_mtp_block_sizes(qwen3_5_mtp_model_dirs, tmp_path_factory):
    """The attention block each TP size picks for each model at each MTP
    depth 1-5 (the depth widens the conv state, so the page a block must
    cover), its engine, AISimulate timing and platform initialization for
    real."""
    import subprocess
    import sys

    work = tmp_path_factory.mktemp("qwen3-5-mtp-sizes")
    script = work / "sizes.py"
    script.write_text(ENGINE_BLOCK_SIZES)
    env = {
        **os.environ,
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_HOST_IP": "127.0.0.1",
        "GLOO_SOCKET_IFNAME": "lo",
        "VLLM_SSM_CONV_STATE_LAYOUT": "DS",
    }
    out = {}
    for name, directory in qwen3_5_mtp_model_dirs.items():
        target = f"Qwen/{name}"
        for tp, k in itertools.product((1, 2, 4, 8), range(1, 6)):
            extra = {
                "language_model_only": True,
                "kv_cache_memory_bytes": 2 << 30,
                "speculative_config": {"method": "mtp", "num_speculative_tokens": k},
                "simulation_config": {
                    "simulate_forward": True,
                    "timing": "aisimulate",
                    "timing_args": {"gpu": "h100", "target_model": target},
                    "spec_acceptance_rates": [0.5] * k,
                },
            }
            result = work / f"{name}-{tp}-{k}.json"
            done = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    directory,
                    str(tp),
                    "auto",
                    str(result),
                    target,
                    json.dumps(extra),
                ],
                env=env,
                timeout=900,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            assert done.returncode == 0, done.stdout[-4000:]
            out[(name, tp, k)] = json.loads(result.read_text())
    return out


def test_qwen3_5s_mtp_pairs_unequal_tp_as_it_pairs_without(
    qwen3_5_mtp_model_dirs,
    qwen3_5_mtp_block_sizes,
    qwen3_5_27b_attention_block_sizes,
    ds_conv_layout,
):
    """#33, offline over the published Qwen3.5-27B and Qwen3.5-35B-A3B: at
    every TP size 1-8 and MTP depth 1-5 the state layout is the native
    allocation's (`gated_delta_net_state_shape`, its conv rows widened by the
    depth), and over the 12 directed pairs x 5 depths x prefix caching off
    and on (120 rows a model) the state-side gate admits each; the
    handshake's block-size rule, on the sizes the engine picks at each depth
    (the 27B's at depth 1 the same as without MTP), pairs a decode block
    that is a multiple of the prefill's and names the others."""
    from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import (
        simulated_tp_mismatch,
    )
    from vllm.model_executor.layers.mamba.mamba_utils import (
        MambaStateShapeCalculator,
    )

    from vllm.v1.worker.simulated import state_layout as sl

    for name, directory in qwen3_5_mtp_model_dirs.items():
        text = json.loads((Path(directory) / "config.json").read_text())
        text = text.get("text_config", text)
        configs = {}
        for tp in (1, 2, 4, 8):
            for k in range(1, 6):
                for prefix in (False, True):
                    configs[(tp, k, prefix)] = engine_config(
                        directory,
                        dtype="bfloat16",
                        tensor_parallel_size=tp,
                        language_model_only=True,
                        enable_prefix_caching=prefix,
                        speculative_config={
                            "method": "mtp",
                            "num_speculative_tokens": k,
                        },
                    )
                layout = sl.layout_for(configs[(tp, k, False)])
                conv, ssm = MambaStateShapeCalculator.gated_delta_net_state_shape(
                    tp,
                    text["linear_num_key_heads"],
                    text["linear_num_value_heads"],
                    text["linear_key_head_dim"],
                    text["linear_value_head_dim"],
                    text["linear_conv_kernel_dim"],
                    num_spec=k,
                )
                assert layout.family == "gdn" and layout.conv_rows == conv[1], (
                    name,
                    tp,
                    k,
                    conv,
                )
                assert layout.local_sizes(tp) == (
                    conv[0] * conv[1] * layout.conv_itemsize,
                    math.prod(ssm) * layout.ssm_itemsize,
                ), (name, tp, k)
        sizes = {
            (tp, k): qwen3_5_mtp_block_sizes[(name, tp, k)]
            for tp, k in itertools.product((1, 2, 4, 8), range(1, 6))
        }
        if name == "Qwen3.5-27B":
            assert {tp: sizes[(tp, 1)] for tp in (1, 2, 4, 8)} == {
                tp: qwen3_5_27b_attention_block_sizes[(tp, "auto")]
                for tp in (1, 2, 4, 8)
            }
        ledger = {}
        for (decode, k, prefix), config in configs.items():
            for prefill in (1, 2, 4, 8):
                if prefill == decode:
                    continue
                verdict = sl.pairing_problem(config, decode, prefill)
                assert verdict is None, (name, prefill, decode, k, prefix, verdict)
                assert (
                    simulated_tp_mismatch(config, decode, prefill, nixl_consumer=True)
                    is None
                )
                # Mooncake's connector re-shards no hybrid state.
                assert "unequal TP sizes" in simulated_tp_mismatch(
                    config, decode, prefill
                )
                block, peer = sizes[(decode, k)], sizes[(prefill, k)]
                ledger[(prefill, decode, k, prefix)] = (
                    None
                    if block % peer == 0
                    else f"prefill block {peer} not dividing decode's {block}"
                )
        assert len(ledger) == 120
        # The engine's sizes, pinned: no depth widens a state page past the
        # block the alignment picks from 64 tokens.
        assert sizes == QWEN3_5_MTP_BLOCK_SIZES[name]
        refused = {row for row, why in ledger.items() if why}
        assert {(p, d, k) for p, d, k, _ in refused} == QWEN3_5_MTP_REFUSED[name]
        assert all((p, d, k, not x) in refused for p, d, k, x in refused)
    # Every pair into or out of TP 8's 448, which divides 832 neither way.
    assert QWEN3_5_MTP_REFUSED["Qwen3.5-27B"] == {
        (p, 8, k) for p in (1, 2, 4) for k in range(1, 6)
    } | {(8, d, k) for d in (1, 2, 4) for k in range(1, 6)}


NEMOTRON_3_ULTRA_LAYERS = (
    ["mamba", "moe"] * 3
    + ["mamba"]
    + ["attention"]
    + ["moe", "mamba"] * 3
    + ["attention"]
    + ["moe", "mamba"] * 4
    + ["attention"]
    + ["moe", "mamba"] * 4
    + ["attention"]
    + ["moe", "mamba"] * 3
    + ["attention"]
    + ["moe", "mamba"] * 4
    + ["attention"]
    + ["moe", "mamba"] * 4
    + ["attention"]
    + ["moe", "mamba"] * 3
    + ["attention"]
    + ["moe", "mamba"] * 4
    + ["attention"]
    + ["moe", "mamba"] * 4
    + ["attention"]
    + ["moe", "mamba"] * 3
    + ["attention"]
    + ["moe", "mamba"] * 4
    + ["attention"]
    + ["moe", "mamba"] * 4
    + ["moe"]
)


# The published Nemotron-3-Ultra-550B-A55B config (BF16), pinned at
# sha256 8f92735a43afae0d94b73fb9e658910ed548818a188eb2fc51513e88c9e689cd
# (48 Mamba2, 12 attention and 48 MoE layers, and one attention + MoE
# MTP module, `num_nextn_predict_layers: 1`).
NEMOTRON_3_ULTRA = {
    "architectures": ["NemotronHForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 1,
    "chunk_size": 128,
    "conv_kernel": 4,
    "dtype": "bfloat16",
    "eos_token_id": 2,
    "expand": 2,
    "head_dim": 128,
    "hidden_dropout": 0.0,
    "hidden_size": 8192,
    "initializer_range": 0.02,
    "intermediate_size": 5120,
    "layer_norm_epsilon": 1e-05,
    "layers_block_type": NEMOTRON_3_ULTRA_LAYERS,
    "mamba_head_dim": 64,
    "mamba_hidden_act": "silu",
    "mamba_num_heads": 256,
    "mamba_proj_bias": False,
    "mamba_ssm_cache_dtype": "float32",
    "max_position_embeddings": 262144,
    "mlp_bias": False,
    "mlp_hidden_act": "relu2",
    "model_type": "nemotron_h",
    "moe_intermediate_size": 5120,
    "moe_latent_size": 2048,
    "moe_shared_expert_intermediate_size": 10240,
    "moe_shared_expert_overlap": False,
    "mtp_layers_block_type": ["attention", "moe"],
    "n_group": 1,
    "n_groups": 8,
    "n_routed_experts": 512,
    "n_shared_experts": 1,
    "norm_eps": 1e-05,
    "norm_topk_prob": True,
    "num_attention_heads": 64,
    "num_experts_per_tok": 22,
    "num_key_value_heads": 2,
    "num_logits_to_keep": 1,
    "num_nextn_predict_layers": 1,
    "pad_token_id": 0,
    "partial_rotary_factor": 1.0,
    "rescale_prenorm_residual": True,
    "residual_in_fp32": False,
    "rope_theta": 10000,
    "routed_scaling_factor": 5.0,
    "sliding_window": None,
    "ssm_state_size": 128,
    "tie_word_embeddings": False,
    "time_step_floor": 0.0001,
    "time_step_max": 0.1,
    "time_step_min": 0.001,
    "topk_group": 1,
    "transformers_version": "4.57.6",
    "use_bias": False,
    "use_cache": True,
    "use_conv_bias": True,
    "use_mamba_kernels": True,
    "vocab_size": 131072,
}


@pytest.fixture(scope="module")
def nemotron_ultra_model_dir(tmp_path_factory):
    """The published Nemotron-3-Ultra-550B-A55B configuration, the published
    Nemotron-H checkpoint whose MTP module and timing AISimulate has."""
    return write_model_dir(tmp_path_factory, "nemotron-3-ultra", NEMOTRON_3_ULTRA)


@pytest.fixture(scope="module")
def nemotron_ultra_mtp_block_sizes(nemotron_ultra_model_dir, tmp_path_factory):
    """The attention block each TP size picks for the published Ultra at
    each MTP depth 1-5 (the depth widens Mamba2's conv state, so the page a
    block must cover), its engine, AISimulate timing and platform
    initialization for real."""
    import subprocess
    import sys

    work = tmp_path_factory.mktemp("nemotron-ultra-mtp-sizes")
    script = work / "sizes.py"
    script.write_text(ENGINE_BLOCK_SIZES)
    env = {
        **os.environ,
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_HOST_IP": "127.0.0.1",
        "GLOO_SOCKET_IFNAME": "lo",
        "VLLM_SSM_CONV_STATE_LAYOUT": "DS",
    }
    target = "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16"
    out = {}
    for tp, k in itertools.product((1, 2, 4, 8), range(1, 6)):
        extra = {
            "kv_cache_memory_bytes": 8 << 30,
            "speculative_config": {"method": "mtp", "num_speculative_tokens": k},
            "simulation_config": {
                "simulate_forward": True,
                "timing": "aisimulate",
                "timing_args": {"gpu": "h100", "target_model": target},
                "spec_acceptance_rates": [0.5] * k,
            },
        }
        result = work / f"sizes-{tp}-{k}.json"
        done = subprocess.run(
            [
                sys.executable,
                str(script),
                nemotron_ultra_model_dir,
                str(tp),
                "auto",
                str(result),
                target,
                json.dumps(extra),
            ],
            env=env,
            timeout=900,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert done.returncode == 0, done.stdout[-4000:]
        out[(tp, k)] = json.loads(result.read_text())
    return out


NEMOTRON_MTP_BLOCK_SIZES = _mtp_sizes(
    {
        1: [8384, 8384, 8448, 8448, 8512],
        2: [8384, 8384, 8448, 8448, 8512],
        4: [4224, 4224, 4224, 4224, 4288],
        8: [2112, 2112, 2112, 2112, 2176],
    }
)
# (prefill TP, decode TP, depth) whose prefill block does not divide the
# decode block, both prefix modes.
NEMOTRON_MTP_REFUSED = {
    (p, d, k)
    for p, d in itertools.permutations((1, 2, 4, 8), 2)
    for k in range(1, 6)
    if NEMOTRON_MTP_BLOCK_SIZES[(d, k)] % NEMOTRON_MTP_BLOCK_SIZES[(p, k)]
}


def test_nemotron_hs_mtp_pairs_unequal_tp_as_it_pairs_without(
    nemotron_ultra_model_dir, nemotron_ultra_mtp_block_sizes, ds_conv_layout
):
    """#33, offline over the published Nemotron-3-Ultra: at every TP size
    1-8 and MTP depth 1-5 the state layout is the native allocation's
    (`mamba2_state_shape`, its conv rows widened by the depth); the two KV
    heads of 128 split at TP 2 and count one per rank at TP 4 and 8 (each
    rank's attention page 1,024 or 512 bytes a token of BF16 k and v),
    attention and state reconciled separately. Over the 12 directed pairs x
    5 depths x prefix caching off and on (120 rows) the state-side gate
    admits each; the handshake's block-size rule, on the sizes the engine
    picks at each depth (TP 1 and 2 raise their block with the state page,
    TP 4 and TP 8 halve it), pairs a decode block that is a multiple of the
    prefill's and names the others."""
    from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import (
        simulated_tp_mismatch,
    )
    from vllm.model_executor.layers.mamba.mamba_utils import (
        MambaStateShapeCalculator,
    )
    from vllm.v1.worker.simulated import state_layout as sl

    types = NEMOTRON_3_ULTRA["layers_block_type"]
    assert (
        types.count("mamba"),
        types.count("attention"),
        types.count("moe"),
    ) == (48, 12, 48)
    assert NEMOTRON_3_ULTRA["mtp_layers_block_type"] == ["attention", "moe"]

    configs = {}
    for tp in (1, 2, 4, 8):
        for k in range(1, 6):
            for prefix in (False, True):
                configs[(tp, k, prefix)] = engine_config(
                    nemotron_ultra_model_dir,
                    dtype="bfloat16",
                    tensor_parallel_size=tp,
                    enable_prefix_caching=prefix,
                    kv_cache_memory_bytes=1 << 30,
                    speculative_config={
                        "method": "mtp",
                        "num_speculative_tokens": k,
                    },
                )
            layout = sl.layout_for(configs[(tp, k, False)])
            conv, ssm = MambaStateShapeCalculator.mamba2_state_shape(
                tp,
                NEMOTRON_3_ULTRA["mamba_num_heads"]
                * NEMOTRON_3_ULTRA["mamba_head_dim"],
                NEMOTRON_3_ULTRA["n_groups"],
                NEMOTRON_3_ULTRA["mamba_num_heads"],
                NEMOTRON_3_ULTRA["mamba_head_dim"],
                NEMOTRON_3_ULTRA["ssm_state_size"],
                NEMOTRON_3_ULTRA["conv_kernel"],
                num_spec=k,
            )
            assert layout.family == "mamba2" and layout.conv_rows == conv[1], (
                tp,
                k,
                conv,
            )
            assert layout.local_sizes(tp) == (
                conv[0] * conv[1] * layout.conv_itemsize,
                math.prod(ssm) * layout.ssm_itemsize,
            ), (tp, k)
    # The attention page a rank prices, from the constructed configurations
    # themselves (`ModelConfig.get_num_kv_heads`): 2 KV heads of 128 at TP 1
    # and 2 (1,024 and 512 bytes a token of BF16 k and v), one per rank at
    # TP 4 and TP 8 (their weights replicated, 512 bytes) - separate from
    # the Mamba2 states' spans above.
    head_dim = NEMOTRON_3_ULTRA["head_dim"]
    heads = {
        tp: configs[(tp, 1, False)].model_config.get_num_kv_heads(
            configs[(tp, 1, False)].parallel_config
        )
        for tp in (1, 2, 4, 8)
    }
    assert heads == {1: 2, 2: 1, 4: 1, 8: 1}, heads
    assert [heads[tp] * head_dim * 2 * 2 for tp in (1, 2, 4, 8)] == [
        1024,
        512,
        512,
        512,
    ]

    sizes = {
        (tp, k): nemotron_ultra_mtp_block_sizes[(tp, k)]
        for tp, k in itertools.product((1, 2, 4, 8), range(1, 6))
    }
    ledger = {}
    for (decode, k, prefix), config in configs.items():
        for prefill in (1, 2, 4, 8):
            if prefill == decode:
                continue
            assert sl.pairing_problem(config, decode, prefill) is None, (
                prefill,
                decode,
                k,
                prefix,
            )
            assert (
                simulated_tp_mismatch(config, decode, prefill, nixl_consumer=True)
                is None
            )
            # Mooncake's connector re-shards no hybrid state.
            assert "unequal TP sizes" in simulated_tp_mismatch(config, decode, prefill)
            block, peer = sizes[(decode, k)], sizes[(prefill, k)]
            ledger[(prefill, decode, k, prefix)] = (
                None
                if block % peer == 0
                else f"prefill block {peer} not dividing decode's {block}"
            )
    assert len(ledger) == 120
    # The engine's sizes, pinned: the depths widen TP 1's and 2's state page
    # past 8,384 tokens (depth 3) and 8,448 (depth 5), both keeping the same
    # attention block, TP 4's past 4,224 and TP 8's past 2,112 (depth 5).
    assert sizes == NEMOTRON_MTP_BLOCK_SIZES
    refused = {row for row, why in ledger.items() if why}
    assert {(p, d, k) for p, d, k, _ in refused} == NEMOTRON_MTP_REFUSED
    assert all((p, d, k, not x) in refused for p, d, k, x in refused)
    # The pairing map, pinned: TP 1 and 2 are one and the same block at
    # every depth; TP 4's halves of them only where its block divides
    # (4,224 into 8,448 at depths 3 and 4), TP 8's quarter into TP 1's and
    # 2's 8,448 at those depths and its half into TP 4's 4,224 up to depth 4;
    # nothing else pairs.
    admitted = {
        (1, 2): range(1, 6),
        (2, 1): range(1, 6),
        (4, 1): (3, 4),
        (4, 2): (3, 4),
        (8, 1): (3, 4),
        (8, 2): (3, 4),
        (8, 4): (1, 2, 3, 4),
    }
    assert NEMOTRON_MTP_REFUSED == {
        (p, d, k)
        for p, d in itertools.permutations((1, 2, 4, 8), 2)
        for k in range(1, 6)
        if k not in admitted.get((p, d), ())
    }


def test_kimi_k3s_kda_state_dtypes_follow_kdas_own_rule(
    tmp_path_factory, ds_conv_layout
):
    """`kda_state_dtype`, as vLLM's configs resolve it: the conv state the
    cache's dtype (the model's on auto), the recurrent state FP32 on auto
    (not the conv's, as Mamba2 and GDN have it), else float32 or bfloat16
    as asked; another refused."""
    from vllm.v1.worker.simulated.state_layout import layout_for

    k3 = write_model_dir(tmp_path_factory, "tiny-kimi-k3-dtypes", KIMI_K3)

    def sizes(**cache):
        layout = layout_for(engine_config(k3, dtype="bfloat16", **cache))
        return layout.family, layout.conv_itemsize, layout.ssm_itemsize

    assert sizes() == ("kda", 2, 4)
    assert sizes(mamba_ssm_cache_dtype="bfloat16") == ("kda", 2, 2)
    assert sizes(mamba_ssm_cache_dtype="float32") == ("kda", 2, 4)
    assert sizes(mamba_cache_dtype="float32") == ("kda", 4, 4)
    with pytest.raises(ValueError, match="KDA recurrent state supports only"):
        sizes(mamba_ssm_cache_dtype="float16")


def test_kimi_k3s_state_specs_are_its_kda_layout_field_by_field(ds_conv_layout):
    """Kimi-K3's published KDA as its layer registers it (the native
    `kda_state_shape` and `kda_state_dtype`, GDN's backend tag) is the
    layout's at TP 4 and 8; another tag, a replicated state, a BF16
    recurrent state, the SD conv orientation or a non-splitting TP each fail."""
    import dataclasses

    from vllm.model_executor.layers.mamba.mamba_utils import (
        MambaStateDtypeCalculator,
        MambaStateShapeCalculator,
    )
    from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.kv_cache_interface import MambaSpec
    from vllm.v1.worker.simulated.state_layout import check_spec, layout_from_config

    def spec(tp, ssm="auto"):
        return MambaSpec(
            block_size=1536,
            shapes=MambaStateShapeCalculator.kda_state_shape(
                tp, 96, 128, conv_kernel_size=4
            ),
            dtypes=MambaStateDtypeCalculator.kda_state_dtype(
                torch.bfloat16, "auto", ssm
            ),
            mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        )

    text = KimiLinearConfig(
        num_hidden_layers=4,
        linear_attn_config={
            "num_heads": 96,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
            "kda_layers": [1, 2, 3],
            "full_attn_layers": [4],
        },
    )
    layout = layout_from_config(text, 2, 4)
    for tp in (4, 8):
        assert check_spec(layout, spec(tp), tp) == []
    mamba2 = dataclasses.replace(spec(4), mamba_type=MambaAttentionBackendEnum.MAMBA2)
    assert any("mamba_type" in p for p in check_spec(layout, mamba2, 4))
    assert check_spec(layout, dataclasses.replace(spec(4), tp_replicated=True), 4)
    assert any(
        "SSM element" in p for p in check_spec(layout, spec(4, ssm="bfloat16"), 4)
    )
    ds_conv_layout("SD")
    assert any("conv shape" in p for p in check_spec(layout, spec(4), 4))
    assert any("does not split" in p for p in check_spec(layout, spec(4), 64))


def test_nixl_ranks_bind_their_own_address_on_the_mooncake_backend(
    monkeypatch, model_dir
):
    from vllm.config import KVTransferConfig, VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1 import rank_kv
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import tent_config
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        _bind_rank_kv_address,
    )

    def config(backends, addresses=None):
        extra = {"backends": backends}
        if addresses is not None:
            extra["rank_addresses"] = addresses
        return engine_config(
            model_dir,
            kv_transfer={"kv_connector_extra_config": extra},
            tensor_parallel_size=2,
        )

    monkeypatch.setattr(rank_kv, "get_tensor_model_parallel_rank", lambda: 1)
    monkeypatch.setattr(rank_kv, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setenv(
        tent_config.ENV, json.dumps({"rpc_server_hostname": "10.100.0.1"})
    )
    monkeypatch.setenv("NIXL_MOONCAKE_IP_ADDR", "10.100.0.1")
    addresses = ["10.100.0.1", "10.101.0.1"]

    _bind_rank_kv_address(config(["Mooncake"]), ["Mooncake"])  # the host's
    assert os.environ["NIXL_MOONCAKE_IP_ADDR"] == "10.100.0.1"
    _bind_rank_kv_address(config(["Mooncake"], addresses), ["Mooncake"])
    assert os.environ["NIXL_MOONCAKE_IP_ADDR"] == "10.101.0.1"
    conf = json.loads(os.environ[tent_config.ENV])
    assert tent_config.lookup(conf, "rpc_server_hostname") == (True, "10.101.0.1")
    assert tent_config.lookup(conf, "transports/hp_tcp/bind_address") == (
        True,
        "10.101.0.1",
    )
    for backends in (["Mooncake", "UCX"],):
        with pytest.raises(ValueError, match="Mooncake backend only"):
            _bind_rank_kv_address(config(backends, addresses), backends)

    # Ordinary execution is left alone.
    monkeypatch.setenv("NIXL_MOONCAKE_IP_ADDR", "10.100.0.1")
    before = os.environ[tent_config.ENV]
    ordinary = VllmConfig(
        kv_transfer_config=KVTransferConfig(
            kv_connector="NixlConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config={"rank_addresses": addresses},
        )
    )
    _bind_rank_kv_address(ordinary, ["UCX"])
    assert os.environ["NIXL_MOONCAKE_IP_ADDR"] == "10.100.0.1"
    assert os.environ[tent_config.ENV] == before


RDMA_ADDRESSES = ["10.100.0.1", "10.101.0.1"]


def rdma_extra(**extra):
    return {
        "kv_transport": "rdma",
        "rank_addresses": RDMA_ADDRESSES,
        "rank_rdma_devices": ["mlx5_0", "mlx5_1:2"],
        **extra,
    }


@pytest.mark.parametrize(
    "connector, extra, problem",
    [
        ("NixlConnector", {"kv_transport": "roce"}, "kv_transport tcp or rdma"),
        (
            "NixlConnector",
            {"rank_rdma_devices": ["mlx5_0"]},
            "rank_rdma_devices only with kv_transport rdma",
        ),
        (
            "NixlConnector",
            rdma_extra(rank_rdma_devices=None),
            "one RDMA device per rank",
        ),
        ("NixlConnector", rdma_extra(rank_rdma_devices=[]), "one RDMA device per rank"),
        *(
            (
                "NixlConnector",
                rdma_extra(rank_rdma_devices=["mlx5_0", bad]),
                "is not an RDMA device",
            )
            for bad in ("mlx5_1:0", "mlx5_1:256", "mlx5_1:x", "mlx5_*", "", 1, ":1")
        ),
        ("NixlConnector", rdma_extra(rank_addresses=None), "rank_addresses"),
        (
            "NixlConnector",
            rdma_extra(rank_rdma_devices=["mlx5_0"]),
            "one rank_rdma_devices entry per rank_addresses entry",
        ),
        (
            "NixlConnector",
            rdma_extra(backends=["LIBFABRIC"]),
            "LIBFABRIC path has no verbs support",
        ),
        (
            "NixlConnector",
            rdma_extra(backends=["UCX", "Mooncake"]),
            "one UCX or Mooncake backend",
        ),
        (
            "MooncakeConnector",
            rdma_extra(mooncake_protocol="tcp"),
            "mooncake_protocol rdma",
        ),
        ("MooncakeConnector", rdma_extra(device_name="mlx5_1"), "no device_name"),
        (
            "MooncakeConnector",
            rdma_extra(mooncake_engine="tev1"),
            "mooncake_engine tent or classic",
        ),
        # No Mooncake engine moves the KV of NIXL's UCX backend.
        (
            "NixlConnector",
            rdma_extra(mooncake_engine="classic"),
            "mooncake_engine with MooncakeConnector or NIXL's Mooncake backend",
        ),
        # Managed TCP is hp_tcp, which only TENT has.
        *(
            (connector, {**tcp, "mooncake_engine": "classic"}, "kv_transport rdma only")
            for connector, tcp in (
                ("MooncakeConnector", {}),
                ("NixlConnector", {"backends": ["Mooncake"], "kv_transport": "tcp"}),
            )
        ),
    ],
)
def test_rdma_transport_configurations_are_refused_at_configuration(
    model_dir, connector, extra, problem
):
    extra = {k: v for k, v in extra.items() if v is not None}
    with pytest.raises(ValueError, match=re.escape(problem)):
        engine_config(
            model_dir,
            kv_transfer={"kv_connector": connector, "kv_connector_extra_config": extra},
            tensor_parallel_size=2,
        )


@pytest.mark.parametrize(
    "connector, extra",
    [
        ("NixlConnector", rdma_extra()),
        ("NixlConnector", rdma_extra(backends=["Mooncake"])),
        ("NixlPullConnector", rdma_extra(backends=["UCX"])),
        # Ranks may share a NIC.
        ("NixlConnector", rdma_extra(rank_rdma_devices=["mlx5_1", "mlx5_1"])),
        ("MooncakeConnector", rdma_extra()),
        ("MooncakeConnector", rdma_extra(mooncake_protocol="rdma")),
        ("MooncakeConnector", rdma_extra(mooncake_engine="classic")),
        (
            "NixlConnector",
            rdma_extra(backends=["Mooncake"], mooncake_engine="classic"),
        ),
        ("MooncakeConnector", {"mooncake_engine": "tent"}),
        # TCP stays the default; existing TCP configurations need nothing new.
        ("NixlConnector", {"backends": ["Mooncake"]}),
        ("MooncakeConnector", {"mooncake_protocol": "tcp"}),
        ("NixlConnector", {"kv_transport": "tcp", "rank_addresses": RDMA_ADDRESSES}),
    ],
)
def test_rdma_and_tcp_transport_configurations_are_taken(model_dir, connector, extra):
    from vllm.config import KVTransferConfig, VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import kv_transport

    config = engine_config(
        model_dir,
        kv_transfer={"kv_connector": connector, "kv_connector_extra_config": extra},
        tensor_parallel_size=2,
    )
    assert kv_transport(config.kv_transfer_config) == extra.get("kv_transport", "tcp")
    # Outside simulated execution the simulator's transport options are not
    # validated (the native connectors do not read them).
    VllmConfig(
        kv_transfer_config=KVTransferConfig(
            kv_connector=connector,
            kv_role="kv_consumer",
            kv_connector_extra_config={"kv_transport": "roce"},
        )
    )


def rdma_worker_config(model_dir, monkeypatch, rank, **extra):
    """A TP2 consumer's config, as its worker `rank` binds it."""
    from vllm.distributed.kv_transfer.kv_connector.v1 import rank_kv

    monkeypatch.setattr(rank_kv, "get_tensor_model_parallel_rank", lambda: rank)
    monkeypatch.setattr(rank_kv, "get_tensor_model_parallel_world_size", lambda: 2)
    return engine_config(
        model_dir,
        kv_transfer={"kv_connector_extra_config": rdma_extra(**extra)},
        tensor_parallel_size=2,
    )


def clear_transport_environment(monkeypatch):
    """Unset the variables a binding sets or reads; each is restored after
    the test, absent ones included (a bare delenv records nothing for them,
    and the binding then sets them)."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import tent_config

    for name in (
        "UCX_TLS",
        "UCX_NET_DEVICES",
        "UCX_CONFIG_FILE",
        "NIXL_MOONCAKE_IP_ADDR",
        "MC_USE_TENT",
        "MC_USE_TEV1",
        "MC_IB_PORT",
        "MC_TE_FILTERS",
        "MC_TE_FILTERS_EXCLUDE",
        "MC_FORCE_TCP",
        "MC_FORCE_HCA",
        "MC_CUSTOM_TOPO_JSON",
        "MOONCAKE_LOCAL_HOSTNAME",
        tent_config.ENV,
        *(k for k in os.environ if k.startswith("NIXL_UCX_")),
    ):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


@pytest.mark.parametrize(
    "rank, devices, expected",
    [
        (0, ["mlx5_0", "mlx5_1:2"], "mlx5_0:1"),  # the port defaults to 1
        (1, ["mlx5_0", "mlx5_1:2"], "mlx5_1:2"),
        (1, ["mlx5_1", "mlx5_1"], "mlx5_1:1"),  # a shared NIC
    ],
)
def test_nixl_ucx_ranks_bind_rc_on_their_rdma_device(
    monkeypatch, model_dir, rank, devices, expected
):
    """Managed UCX/RDMA, before NIXL creates its UCX backend: RC (UD for
    wireup) on the rank's device:port only, no TCP transport."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        _bind_rank_kv_address,
    )

    clear_transport_environment(monkeypatch)
    config = rdma_worker_config(model_dir, monkeypatch, rank, rank_rdma_devices=devices)
    binding = _bind_rank_kv_address(config, ["UCX"])
    assert (os.environ["UCX_TLS"], os.environ["UCX_NET_DEVICES"]) == (
        "rc,self",
        expected,
    )
    assert binding == {
        "transport": "rdma",
        "address": RDMA_ADDRESSES[rank],
        "device": expected.split(":")[0],
        "port": int(expected.split(":")[1]),
        "UCX_TLS": "rc,self",
        "UCX_NET_DEVICES": expected,
    }


@pytest.mark.parametrize(
    "env, extra, problem",
    [
        ({"UCX_TLS": "tcp,self"}, {}, "needs UCX_TLS=rc,self"),
        ({"UCX_NET_DEVICES": "mlx5_0:1"}, {}, "needs UCX_NET_DEVICES=mlx5_1:2"),
        ({"UCX_CONFIG_FILE": "/x"}, {}, "UCX_CONFIG_FILE"),
        ({"NIXL_UCX_DEVICE_LIST": "mlx5_0"}, {}, "NIXL_UCX overrides"),
        ({}, {"device_list": "mlx5_0"}, "backend/device_list overrides"),
    ],
)
def test_nixl_ucx_rdma_refuses_overrides_of_its_binding(
    monkeypatch, model_dir, env, extra, problem
):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        _bind_rank_kv_address,
    )

    clear_transport_environment(monkeypatch)
    config = rdma_worker_config(model_dir, monkeypatch, 1, **extra)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=re.escape(problem)):
        _bind_rank_kv_address(config, ["UCX"])


@pytest.mark.parametrize("extra", [{}, {"kv_transport": "tcp"}])
def test_nixl_mooncake_tcp_without_addresses_keeps_tents_rdma_off(
    monkeypatch, model_dir, extra
):
    """Over TCP on the host's address (no rank_addresses), NIXL's Mooncake
    backend still keeps TENT's RDMA off before the backend exists, and
    refuses a configuration enabling it."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import tent_config
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        _bind_rank_kv_address,
    )

    clear_transport_environment(monkeypatch)
    monkeypatch.setenv(tent_config.ENV, json.dumps({"log_level": "warning"}))
    config = engine_config(
        model_dir,
        kv_transfer={"kv_connector_extra_config": {"backends": ["Mooncake"], **extra}},
    )
    assert _bind_rank_kv_address(config, ["Mooncake"]) is None
    assert json.loads(os.environ[tent_config.ENV]) == {
        "log_level": "warning",
        "transports": {"rdma": {"enable": False}},
    }
    monkeypatch.setenv(tent_config.ENV, json.dumps({"transports/rdma/enable": True}))
    with pytest.raises(ValueError, match="keep TENT's RDMA transport off"):
        _bind_rank_kv_address(config, ["Mooncake"])


TENT_TUNING = {
    "log_level": "warning",
    "transports": {"rdma": {"endpoint": {"max_qp_wr": 128}}},
}


@pytest.mark.parametrize("existing", [None, "inline", "file"])
def test_nixl_mooncake_ranks_bind_tent_rdma_on_their_device(
    monkeypatch, model_dir, tmp_path, existing
):
    """Managed TENT/RDMA, before NIXL creates its Mooncake backend: TENT
    selected, its RDMA transport alone on the rank's bare device and port,
    every other transport off, its RPC on the rank address; other tuning
    kept, from an inline or file MC_TENT_CONF."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import tent_config
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        _bind_rank_kv_address,
    )

    clear_transport_environment(monkeypatch)
    if existing == "inline":
        monkeypatch.setenv(tent_config.ENV, json.dumps(TENT_TUNING))
    elif existing == "file":
        path = tmp_path / "tent.json"
        path.write_text(json.dumps(TENT_TUNING))
        monkeypatch.setenv(tent_config.ENV, str(path))
    config = rdma_worker_config(model_dir, monkeypatch, 1, backends=["Mooncake"])
    binding = _bind_rank_kv_address(config, ["Mooncake"])
    assert binding == {
        "transport": "rdma",
        "engine": "tent",
        "address": "10.101.0.1",
        "device": "mlx5_1",
        "port": 2,
        "tent_transports": ["rdma"],
    }
    assert os.environ["MC_USE_TENT"] == "1"
    assert os.environ["NIXL_MOONCAKE_IP_ADDR"] == "10.101.0.1"
    conf = json.loads(os.environ[tent_config.ENV])
    for key, value in (
        ("rpc_server_hostname", "10.101.0.1"),
        ("transports/rdma/enable", True),
        ("transports/rdma/device/port", 2),
        ("topology/rdma_whitelist", ["mlx5_1"]),
        ("transports/tcp/enable", False),
        ("transports/hp_tcp/enable", False),
        ("transports/shm/enable", False),
        ("transports/io_uring/enable", False),
    ):
        assert tent_config.lookup(conf, key) == (True, value), key
    if existing is not None:
        assert conf["log_level"] == "warning"
        assert conf["transports"]["rdma"]["endpoint"] == {"max_qp_wr": 128}


@pytest.mark.parametrize(
    "env, conf, problem",
    [
        *(
            ({name: value}, None, name)
            for name, value in (
                ("MC_IB_PORT", "1"),
                ("MC_TE_FILTERS", "mlx5_0"),
                ("MC_TE_FILTERS_EXCLUDE", "mlx5_1"),
                ("MC_FORCE_TCP", "1"),
                ("MOONCAKE_LOCAL_HOSTNAME", "10.100.0.1"),
            )
        ),
        ({}, {"transports": {"rdma": {"enable": False}}}, "transports/rdma/enable"),
        ({}, {"transports": {"rdma": {"device": {"port": 1}}}}, "device/port"),
        ({}, {"topology": {"rdma_whitelist": ["mlx5_0"]}}, "rdma_whitelist"),
        ({}, {"transports/hp_tcp/enable": True}, "transports/hp_tcp/enable"),
        ({}, {"transports": {"io_uring": {"enable": True}}}, "io_uring"),
        ({}, "{not json", "cannot read"),
    ],
)
def test_tent_rdma_refuses_settings_that_would_move_its_binding(
    monkeypatch, model_dir, env, conf, problem
):
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import tent_config
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        _bind_rank_kv_address,
    )

    clear_transport_environment(monkeypatch)
    config = rdma_worker_config(model_dir, monkeypatch, 1, backends=["Mooncake"])
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    if conf is not None:
        monkeypatch.setenv(
            tent_config.ENV, conf if isinstance(conf, str) else json.dumps(conf)
        )
    with pytest.raises(ValueError, match=re.escape(problem)):
        _bind_rank_kv_address(config, ["Mooncake"])
    # The rank's own address as MOONCAKE_LOCAL_HOSTNAME agrees with it.
    if env == {"MOONCAKE_LOCAL_HOSTNAME": "10.100.0.1"}:
        monkeypatch.setenv("MOONCAKE_LOCAL_HOSTNAME", "10.101.0.1")
        assert _bind_rank_kv_address(config, ["Mooncake"])["transport"] == "rdma"


def test_nixl_mooncake_ranks_bind_the_classic_engine_on_their_device(
    monkeypatch, model_dir
):
    """``mooncake_engine`` classic, before NIXL creates its Mooncake backend:
    TENT is not selected, and the classic engine's own settings name the
    rank's device and port and keep it from falling back to TCP."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import tent_config
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        _bind_rank_kv_address,
    )

    clear_transport_environment(monkeypatch)
    config = rdma_worker_config(
        model_dir, monkeypatch, 1, backends=["Mooncake"], mooncake_engine="classic"
    )
    assert _bind_rank_kv_address(config, ["Mooncake"]) == {
        "transport": "rdma",
        "engine": "classic",
        "address": "10.101.0.1",
        "device": "mlx5_1",
        "port": 2,
    }
    assert os.environ["NIXL_MOONCAKE_IP_ADDR"] == "10.101.0.1"
    assert os.environ["MC_TE_FILTERS"] == "mlx5_1"
    assert os.environ["MC_IB_PORT"] == "2"
    assert "MC_FORCE_HCA" in os.environ
    assert not {"MC_USE_TENT", "MC_USE_TEV1", tent_config.ENV} & set(os.environ)
    # Binding again, as a second connector of the process does, agrees.
    assert _bind_rank_kv_address(config, ["Mooncake"])["engine"] == "classic"


@pytest.mark.parametrize(
    "name, value",
    [
        ("MC_USE_TENT", "1"),
        ("MC_USE_TEV1", ""),
        ("MC_FORCE_TCP", "1"),
        ("MC_CUSTOM_TOPO_JSON", "/topology.json"),
        ("MC_TE_FILTERS", "mlx5_0"),
        ("MC_IB_PORT", "1"),
    ],
)
def test_classic_rdma_refuses_settings_that_would_move_its_binding(
    monkeypatch, model_dir, name, value
):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        _bind_rank_kv_address,
    )

    clear_transport_environment(monkeypatch)
    config = rdma_worker_config(
        model_dir, monkeypatch, 1, backends=["Mooncake"], mooncake_engine="classic"
    )
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        _bind_rank_kv_address(config, ["Mooncake"])


@pytest.mark.parametrize(
    "connector, dp_index, dp_size, tp_rank, name, steps",
    [
        (True, 0, 1, 0, "steps.jsonl", True),
        (True, 0, 1, 1, "steps.tp1.jsonl", True),
        (False, 0, 1, 1, None, True),  # without KV transfers: the output rank's
        # MoE DP: DP rank 0 logs the joint steps, the others their own KV.
        (True, 0, 2, 0, "steps.jsonl", True),
        (True, 1, 2, 0, "steps.dp1.jsonl", False),
        (True, 1, 2, 1, "steps.dp1.tp1.jsonl", False),
        (False, 1, 2, 0, None, False),
        # Dense DP: independent engines, each logging its own steps.
        (False, 2, 1, 0, "steps.dp2.jsonl", True),
    ],
)
def test_each_rank_logs_its_own_transfers(
    monkeypatch, tmp_path, connector, dp_index, dp_size, tp_rank, name, steps
):
    from vllm.config import KVTransferConfig
    from vllm.distributed import parallel_state
    from vllm.v1.worker.simulated.timing import logs_steps, step_log_path

    group = SimpleNamespace(rank_in_group=tp_rank, is_last_rank=True)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: group)
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: group)
    first = SimpleNamespace(rank_in_group=0)
    monkeypatch.setattr(parallel_state, "get_pcp_group", lambda: first)
    config = SimpleNamespace(
        simulation_config=SimpleNamespace(
            log_path=str(tmp_path / "steps.jsonl"), simulate_forward=True
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="NixlConnector", kv_role="kv_consumer"
        )
        if connector
        else None,
        # Dense DP engines run as DP=1, keeping their index.
        parallel_config=SimpleNamespace(
            data_parallel_index=dp_index,
            data_parallel_size=dp_size,
            data_parallel_rank=dp_index if dp_size > 1 else 0,
        ),
    )
    assert step_log_path(config) == (str(tmp_path / name) if name else None)
    assert logs_steps(config) is steps


def test_real_mode_rejects_an_explicit_offloading_connector(model_dir):
    """An OffloadingConnector under simulated compute is refused, with every
    other problem of the real-transfer checks."""
    with pytest.raises(ValueError, match="one of NixlConnector.*the real clock"):
        engine_config(
            model_dir,
            simulation={"clock": "virtual"},
            kv_transfer={"kv_connector": "OffloadingConnector", "kv_role": "kv_both"},
        )


def test_real_mode_rejects_offloading_that_would_replace_nixl(model_dir):
    """Regression: kv_offloading_size passed with the NixlConnector, then
    VllmConfig replaced it with an offloading connector (kv_role kv_both)."""
    with pytest.raises(ValueError, match="no KV offloading"):
        engine_config(model_dir, kv_offloading_size=1)


def stand_in_metadata(loads=()):
    """Metadata of the stand-in connectors, sent to (spawned) workers: a
    module-level class, so it pickles."""
    return StandInMetadata(list(loads))


def _metadata_base():
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata

    return KVConnectorMetadata


class StandInMetadata(_metadata_base()):  # type: ignore[misc]
    def __init__(self, loads):
        self.loads = loads


class RecordingConnector:
    """Stands in for the NIXL connector: keeps the KV tensors registered with
    it and, with several KV cache groups (`hma`), each finished request's
    blocks."""

    registered: list[dict] = []
    finished: list[tuple[str, tuple[list[int], ...]]] = []

    @classmethod
    def make(cls, hma=False):
        from vllm.distributed.kv_transfer.kv_connector.v1.base import (
            KVConnectorBase_V1,
            SupportsHMA,
        )

        class Connector(KVConnectorBase_V1, *((SupportsHMA,) if hma else ())):
            def request_finished_all_groups(self, request, block_ids):
                cls.finished.append((request.request_id, block_ids))
                return False, None

            def register_kv_caches(self, kv_caches):
                cls.registered.append(dict(kv_caches))

            def start_load_kv(self, forward_context, **kwargs):
                pass

            def wait_for_layer_load(self, layer_name):
                pass

            def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
                pass

            def wait_for_save(self):
                pass

            def get_num_new_matched_tokens(self, request, num_computed_tokens):
                return 0, False

            def update_state_after_alloc(self, request, blocks, num_external_tokens):
                pass

            def build_connector_meta(self, scheduler_output):
                return stand_in_metadata()

        return Connector


def expected_pages(llm):
    """The pattern a single-rank engine's layer page holds: each attention
    layer's KV heads, as the model runner maps them (head_map), else the
    rank's."""
    from vllm.v1.worker.simulated.kv_pattern import head_map, layer_pattern
    from vllm.v1.worker.simulated.kv_transfer import layer_specs

    engine = llm.llm_engine
    config = engine.engine_core.engine_core.scheduler.kv_cache_config
    heads = head_map(
        layer_specs(config.kv_cache_groups),
        engine.model_config.get_total_num_kv_heads(),
        0,
        1,
    )
    assert heads, "no layer keeps its heads' pattern"

    def page(req_id, layer, logical, size):
        return layer_pattern(req_id, layer, logical, size, 0, None, heads)

    return page


def test_producer_writes_the_pattern_into_its_kv_tensors(any_model_dir, monkeypatch):
    """With kv_pattern_fill, a prefill engine's real KV tensors hold each
    request's pattern in the blocks the request was given."""
    from vllm import LLM, SamplingParams
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    from vllm.v1.worker.simulated.kv_pattern import block_views

    connector = RecordingConnector.make()
    RecordingConnector.registered.clear()
    monkeypatch.setattr(
        KVConnectorFactory, "get_connector_class", classmethod(lambda cls, c: connector)
    )
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    llm = LLM(
        model=any_model_dir,
        skip_tokenizer_init=True,
        dtype="float32",
        max_model_len=256,
        block_size=32,
        kv_cache_memory_bytes=8 * 1024**2,
        enable_prefix_caching=False,
        enforce_eager=True,
        simulation_config={
            "simulate_forward": True,
            "kv_pattern_fill": True,
            "timing": "linear",
            "timing_args": {"fixed_us": 100},
        },
        kv_transfer_config={
            "kv_connector": "NixlConnector",
            "kv_role": "kv_producer",
            "kv_buffer_device": "cpu",
        },
    )
    try:
        (output,) = llm.generate(
            [{"prompt_token_ids": [5] * 70}],
            SamplingParams(max_tokens=1, ignore_eos=True, detokenize=False),
            use_tqdm=False,
        )
        caches = RecordingConnector.registered[0]
        num_blocks = next(iter(caches.values())).shape[0]
        views = block_views(caches, num_blocks)
        page = expected_pages(llm)
        # 70 tokens span logical blocks 0..2; each holds its pattern somewhere.
        for layer, view in views.items():
            for logical in range(3):
                want = page(output.request_id, layer, logical, view.shape[1])
                assert any(torch.equal(view[b], want) for b in range(num_blocks)), (
                    layer,
                    logical,
                )
    finally:
        del llm


def test_a_producer_fills_each_groups_blocks_through_a_chunked_window(
    gpt_oss_model_dir, monkeypatch, tmp_path
):
    """gpt-oss's sliding-window and full groups share memory. A prompt
    prefilled in chunks, in a pool of few blocks, leaves the window's head
    null and the request reuses blocks it freed: at the end each block it
    holds carries its group's pattern at its place, and the step log's
    allocations by group rebuild its blocks, reuse included."""
    from vllm import LLM, SamplingParams
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    from vllm.v1.worker.simulated.kv_pattern import block_views

    connector = RecordingConnector.make(hma=True)
    RecordingConnector.registered.clear()
    RecordingConnector.finished.clear()
    monkeypatch.setattr(
        KVConnectorFactory, "get_connector_class", classmethod(lambda cls, c: connector)
    )
    log = tmp_path / "steps.jsonl"
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    llm = LLM(
        model=gpt_oss_model_dir,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=256,
        block_size=16,
        # 28 blocks of 2 x 2 KiB (a layer of each group).
        kv_cache_memory_bytes=28 * 4096,
        max_num_batched_tokens=64,
        enable_prefix_caching=False,
        enforce_eager=True,
        simulation_config={
            "simulate_forward": True,
            "kv_pattern_fill": True,
            "timing": "linear",
            "timing_args": {"fixed_us": 100},
            "log_path": str(log),
        },
        kv_transfer_config={
            "kv_connector": "MooncakeConnector",
            "kv_role": "kv_producer",
            "kv_buffer_device": "cpu",
        },
    )
    try:
        llm.generate(
            [{"prompt_token_ids": [5] * 200}],
            SamplingParams(max_tokens=1, ignore_eos=True, detokenize=False),
            use_tqdm=False,
        )
        config = llm.llm_engine.engine_core.engine_core.scheduler.kv_cache_config
        kinds = [type(g.kv_cache_spec).__name__ for g in config.kv_cache_groups]
        assert sorted(kinds) == ["FullAttentionSpec", "SlidingWindowSpec"]
        ((req_id, block_ids),) = RecordingConnector.finished
        caches = RecordingConnector.registered[0]
        views = block_views(caches, config.num_blocks)
        page = expected_pages(llm)
        for group, held in zip(config.kv_cache_groups, block_ids):
            # 200 tokens: 13 blocks, the window's first ones null.
            assert len(held) == 13
            nulls = held.count(0)
            if kinds[config.kv_cache_groups.index(group)] == "SlidingWindowSpec":
                assert nulls > 0 and set(held[:nulls]) == {0}
                window = config.kv_cache_groups.index(group)
            else:
                assert nulls == 0
            for logical, block in enumerate(held):
                if block == 0:
                    continue
                for layer in group.layer_names:
                    view = views[layer]
                    want = page(req_id, layer, logical, view.shape[1])
                    assert torch.equal(view[block], want), (layer, logical, block)
        # Each group's blocks by place, as the step log gave them.
        places: list[dict[int, int]] = [{} for _ in block_ids]
        for record in log_records(log):
            events = record.get("kv_events") or {}
            for entry in events.get("allocated_groups", {}).get(req_id, []):
                for offset, block in enumerate(entry["blocks"]):
                    places[entry["group"]][entry["first"] + offset] = block
        for group, held in enumerate(block_ids):
            for logical, block in enumerate(held):
                if block:
                    assert places[group][logical] == block, (group, logical)
        # The window's freed blocks were given to it again, at later places.
        given = [block for block in places[window].values() if block]
        assert len(given) > len(set(given))
    finally:
        del llm


@pytest.mark.parametrize(
    "model, mamba_type",
    [
        ("qwen3_5_model_dir", "GDN_ATTN"),
        ("nemotron_h_model_dir", "MAMBA2"),
        ("nemotron_3_model_dir", "MAMBA2"),
    ],
    ids=["qwen3.5", "nemotron-h", "nemotron-3"],
)
def test_a_hybrid_producer_fills_each_groups_pages_padding_included(
    model, mamba_type, request, monkeypatch, tmp_path
):
    """Tiny Qwen3.5 (three delta-net groups; a vision-language wrapper
    served as its language model), Nemotron-H
    (Mamba2 groups, an MLP-only layer without KV) and Nemotron-3 (Mamba2
    groups, MoE layers without KV, their non-gated experts built as such):
    recurrent groups and an attention group in one allocation, the
    platform's attention block covering a state's page. A chunked prompt:
    each attention block holds its place's pattern, each recurrent layer's
    single state block (place 0) its pattern over the whole page, padding
    included; the layout record describes the padding."""
    from vllm import LLM, SamplingParams
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    from vllm.v1.worker.simulated.kv_pattern import block_views

    connector = RecordingConnector.make(hma=True)
    RecordingConnector.registered.clear()
    RecordingConnector.finished.clear()
    monkeypatch.setattr(
        KVConnectorFactory, "get_connector_class", classmethod(lambda cls, c: connector)
    )
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    log = tmp_path / "steps.jsonl"
    llm = LLM(
        model=request.getfixturevalue(model),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=256,
        kv_cache_memory_bytes=8 * 1024**2,
        max_num_batched_tokens=64,
        enable_prefix_caching=False,
        enforce_eager=True,
        language_model_only=model == "qwen3_5_model_dir",
        simulation_config={
            "simulate_forward": True,
            "kv_pattern_fill": True,
            "timing": "linear",
            "timing_args": {"fixed_us": 100},
            "log_path": str(log),
        },
        kv_transfer_config={
            "kv_connector": "MooncakeConnector",
            "kv_role": "kv_producer",
            "kv_buffer_device": "cpu",
        },
    )
    try:
        llm.generate(
            [{"prompt_token_ids": [5] * 200}],
            SamplingParams(max_tokens=1, ignore_eos=True, detokenize=False),
            use_tqdm=False,
        )
        config = llm.llm_engine.engine_core.engine_core.scheduler.kv_cache_config
        groups = config.kv_cache_groups
        kinds = [type(g.kv_cache_spec).__name__ for g in groups]
        assert sorted(set(kinds)) == ["FullAttentionSpec", "MambaSpec"]
        pages = {
            name: g.kv_cache_spec.page_size_bytes
            for g in groups
            for name in g.layer_names
        }
        views = block_views(RecordingConnector.registered[0], config.num_blocks, pages)
        page = expected_pages(llm)
        ((req_id, block_ids),) = RecordingConnector.finished
        for group, held in zip(groups, block_ids):
            spec = group.kv_cache_spec
            if type(spec).__name__ == "MambaSpec":
                # The state, one block, padded to the attention page.
                assert (
                    len(held) == 1 and spec.real_page_size_bytes < spec.page_size_bytes
                )
            for logical, block in enumerate(held):
                for layer in group.layer_names:
                    want = page(req_id, layer, logical, spec.page_size_bytes)
                    assert torch.equal(views[layer][block], want), (layer, logical)
        (layout,) = [r["kv_layout"] for r in log_records(log) if "kv_layout" in r]
        storages = {
            t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
            for t in RecordingConnector.registered[0].values()
        }
        assert layout["bytes"] == sum(storages.values())
        states = [g for g in layout["groups"] if g["kind"] == "MambaSpec"]
        assert {g["mamba_type"] for g in states} == {mamba_type}
        assert all(
            g["real_page_bytes"] < g["block_bytes"] == g["block_stride"] for g in states
        )
        if model == "qwen3_5_model_dir":
            # Text only: the vision tower is not built.
            (visual,) = llm.apply_model(lambda m: type(m.visual).__name__)
            assert visual == "StageMissingLayer"
        if model == "nemotron_3_model_dir":
            from vllm.model_executor.layers.fused_moe.activation import MoEActivation

            (experts,) = llm.apply_model(
                lambda m: {
                    name: (e.activation, tuple(e.w13_weight.shape))
                    for name, e in m.named_modules()
                    if hasattr(e, "w13_weight")
                }
            )
            # Layers 1 and 4, their up projection alone (not gate and up).
            assert len(experts) == 2
            assert set(experts.values()) == {(MoEActivation.RELU2_NO_MUL, (4, 32, 64))}
    finally:
        del llm


@pytest.mark.parametrize(
    "family, kwargs",
    [
        ("NEMOTRON_3", {}),
        ("QWEN3_5_MOE", {"language_model_only": True}),
        ("KIMI_K3", {}),
    ],
    ids=["nemotron-3", "qwen3.5", "kimi-k3"],
)
def test_a_hybrids_cached_states_are_reused_as_written(
    family, kwargs, tmp_path, monkeypatch, ds_conv_layout
):
    """With prefix caching a hybrid keeps a state a block (align mode) and a
    later prompt reuses the state cached at a block's end. The native step
    copies states between blocks around the forward; this runner computes
    none, so it must leave a cached state as the pattern wrote it: a prompt
    sharing a prefix hits it, every state byte compared with its content's."""
    from vllm import LLM, SamplingParams
    from vllm.v1.kv_cache_interface import MambaSpec

    config = globals()[family]
    # Prompts of several blocks, whatever block the platform picks.
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_HOST_IP", "127.0.0.1")
    monkeypatch.setenv("NIXL_MOONCAKE_IP_ADDR", "127.0.0.1")
    (tmp_path / "config.json").write_text(json.dumps(config))
    log = tmp_path / "steps.jsonl"
    llm = LLM(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=4096,
        kv_cache_memory_bytes=64 * 1024**2,
        max_num_batched_tokens=8192,
        enable_prefix_caching=True,
        enforce_eager=True,
        simulation_config={
            "simulate_forward": True,
            "kv_pattern_fill": True,
            "timing": "linear",
            "timing_args": {"fixed_us": 100},
            "log_path": str(log),
        },
        kv_transfer_config={
            "kv_connector": "NixlConnector",
            "kv_role": "kv_producer",
            "kv_buffer_device": "cpu",
            "kv_connector_extra_config": {"backends": ["Mooncake"]},
        },
        **kwargs,
    )
    try:
        engine = llm.llm_engine.engine_core.engine_core
        groups = engine.scheduler.kv_cache_config.kv_cache_groups
        states = [
            i for i, g in enumerate(groups) if isinstance(g.kv_cache_spec, MambaSpec)
        ]
        assert states
        assert {groups[i].kv_cache_spec.mamba_cache_mode for i in states} == {"align"}
        (block,) = {g.kv_cache_spec.block_size for g in groups}
        params = SamplingParams(max_tokens=1, ignore_eos=True, detokenize=False)
        shared = [5] * (2 * block)
        for tail in ([6] * 7, [7] * 5, [8] * (block + 3)):
            llm.generate([{"prompt_token_ids": shared + tail}], params, use_tqdm=False)
    finally:
        del llm
    records = [
        json.loads(line) for line in log.read_text().splitlines() if line.strip()
    ]
    checks = [r["kv_check"] for r in records if "kv_check" in r]
    assert all(check["ok"] for check in checks), [c for c in checks if not c["ok"]][:1]
    hits = [check for check in checks if check.get("kind") == "hit"]
    # The second and third prompts each reuse a cached state of every group.
    assert len(hits) == 2
    for hit in hits:
        compared = {g["group"]: g for g in hit["groups"]}
        assert set(states) <= set(compared)
        assert all(compared[i]["bytes"] > 0 for i in states)


# A tiny Nemotron-3 whose state groups differ: 3 Mamba2 layers in groups of
# two slots (2 and 1), so one group holds no layer in the second slot.
NEMOTRON_3_UNEQUAL = {
    **NEMOTRON_3,
    "num_hidden_layers": 7,
    "hybrid_override_pattern": "M*EM*EM",
}


@pytest.mark.parametrize(
    "config, kwargs",
    [
        (NEMOTRON_3_UNEQUAL, {}),
        (NEMOTRON_3, {}),
        (QWEN3_5_MOE, {"language_model_only": True}),
        (KIMI_K3, {}),
    ],
    ids=["nemotron-3-unequal", "nemotron-3", "qwen3.5", "kimi-k3"],
)
def test_nixl_checks_cover_a_hybrids_native_selection(
    config, kwargs, tmp_path, monkeypatch, ds_conv_layout
):
    """Over NIXL a hybrid's blocks move as the native worker selects them:
    deduplicated regions (a slot of each group's layers), each group's blocks
    in the regions of its own layers only, a state as its conv
    sub-projections then its SSM state, not its page's padding. The filler
    and the checker cover exactly that selection, in its order, and catch a
    changed conv or SSM byte, an unmoved span, a written or copied padding
    byte."""
    from vllm import LLM, SamplingParams
    from vllm.distributed.kv_transfer import get_kv_transfer_group
    from vllm.v1.kv_cache_interface import MambaSpec
    from vllm.v1.worker.simulated.kv_pattern import (
        POISON,
        SENTINEL,
        NativeChecker,
        NativeFiller,
    )

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_HOST_IP", "127.0.0.1")
    monkeypatch.setenv("NIXL_MOONCAKE_IP_ADDR", "127.0.0.1")
    (tmp_path / "config.json").write_text(json.dumps(config))
    llm = LLM(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=256,
        kv_cache_memory_bytes=8 * 1024**2,
        max_num_batched_tokens=64,
        enable_prefix_caching=False,
        enforce_eager=True,
        simulation_config={
            "simulate_forward": True,
            "kv_pattern_fill": True,
            "timing": "linear",
            "timing_args": {"fixed_us": 100},
        },
        kv_transfer_config={
            "kv_connector": "NixlConnector",
            "kv_role": "kv_producer",
            "kv_buffer_device": "cpu",
            "kv_connector_extra_config": {"backends": ["Mooncake"]},
        },
        **kwargs,
    )
    try:
        # The runtime path: a chunked prompt filled through the selection.
        llm.generate(
            [{"prompt_token_ids": [5] * 200}],
            SamplingParams(max_tokens=1, ignore_eos=True, detokenize=False),
            use_tqdm=False,
        )
        engine = llm.llm_engine.engine_core.engine_core
        runner = engine.model_executor.driver_worker.worker.model_runner
        groups = engine.scheduler.kv_cache_config.kv_cache_groups
        worker = get_kv_transfer_group().connector_worker
        filler = runner._kv_filler
        assert isinstance(filler, NativeFiller)
        s = filler.selection
        if config is KIMI_K3:
            # At equal TP too, K3's states follow its KDA layout (state-v1),
            # every registered state spec being the layout's.
            from vllm.v1.worker.simulated.state_layout import check_spec

            assert s.layout is not None and s.layout.family == "kda"
            specs = [
                g.kv_cache_spec
                for g in groups
                if isinstance(g.kv_cache_spec, MambaSpec)
            ]
            assert specs and all(check_spec(s.layout, spec, 1) == [] for spec in specs)

        # One deduplicated region a slot, each state region prepared as
        # three conv sub-projections and the SSM state.
        slots = max(len(group.layer_names) for group in groups)
        bases = worker.kv_caches_base_addr[worker.engine_id][worker.tp_rank]
        assert worker.num_regions == len(bases) == slots
        state_regions = sorted(set(worker._ssm_region_indices))
        for region in state_regions:
            assert sum(row.state and row.region == region for row in s.rows) == 4

        # Each group's spans a block, from its own spec: attention its page in
        # each region of its layers; a state, in each state region of its
        # layers, contiguous conv spans then the SSM state, together its real
        # page.
        for index, group in enumerate(groups):
            spec = group.kv_cache_spec
            spans = [
                (s.rows[row].region, s.rows[row].offset, s.rows[row].view.shape[1])
                for row, _, _ in s.select(index, [1])
            ]
            if isinstance(spec, MambaSpec):
                conv = spec.shapes[0]
                conv_bytes = math.prod(conv) * spec.dtypes[0].itemsize
                ssm_bytes = spec.real_page_size_bytes - conv_bytes
                want = []
                for region in state_regions:
                    if region not in s.members[index]:
                        continue
                    mine = [span for span in spans if span[0] == region]
                    assert [span[1] for span in mine[:3]] == [
                        0,
                        mine[0][2],
                        mine[0][2] + mine[1][2],
                    ]
                    assert sum(span[2] for span in mine[:3]) == conv_bytes
                    want += mine[:3] + [(region, conv_bytes, ssm_bytes)]
                assert spans == want
            else:
                assert spans == [
                    (r, 0, spec.page_size_bytes) for r in sorted(s.members[index])
                ]
            # A group moves in the regions of its own layers, and no other.
            assert len(s.members[index]) == len(group.layer_names)
            assert {s.rows[row].region for row, _, _ in s.select(index, [1])} == (
                s.members[index]
            )

        # A request's ordered, paired descriptors: the native ids over the
        # native local descriptors, block by block, duplicates included.
        free = iter(range(2, 2 + 4 * len(groups)))
        source = [[next(free), next(free)] for _ in groups]
        target = [[next(free), next(free)] for _ in groups]
        rows = worker.src_blocks_data
        for index, blocks in enumerate(source):
            lists = [[] for _ in groups]
            lists[index] = blocks
            native = [
                (int(rows[r][0] + (d - s.starts[r]) * rows[r][3]), int(rows[r][1]))
                for d in worker._compute_desc_ids(
                    lists, worker.num_blocks, None, 1, pairs=s.pairs
                )
                for r in [int(np.searchsorted(s.starts, d, side="right") - 1)]
            ]
            ours = [
                (s.rows[row].view[block].data_ptr(), s.rows[row].view.shape[1])
                for row, block, _ in s.select(index, blocks)
            ]
            assert ours == native
            assert len(ours) == len(blocks) * len(s.select(index, [1]))

        filler._extend("cmpl-a-0", source, replace=True)
        for index, blocks in enumerate(source):
            for region in s.state_regions(s.select(index, blocks)) & set(s.padding):
                assert bool((s.padding[region].view[blocks] == POISON).all())

        # The runner's own checker holds the filler's heads (an eligible hybrid's
        # attention groups are head patterns, its states state-v1).
        checker = NativeChecker(s, heads=filler.heads)
        posted_ids = {}
        if s.layout is not None:
            # An eligible hybrid is checked by the per-READ coverage rule
            # (tests of its own); this single-worker stand-in has no remote
            # engine, so it keeps asserting the posted descriptors are the
            # checked ones, never a state's scratch slot.
            def posted_only(expected, records):
                want = s.order(
                    {
                        g.group: [b for b in g.block_ids if b != 0]
                        for g in expected.groups
                    }
                )
                return {
                    "problems": []
                    if posted_ids.get("ids") == want
                    else ["posted descriptors differ"],
                    "reads": [],
                }

            checker._coverage = posted_only

        def post(blocks, extra=()):
            """The local descriptors NIXL posts for a read into `blocks`
            (`extra`: of other blocks besides, e.g. a state's scratch slot)."""
            checker.posted["cmpl-a-0"] = [
                int(d)
                for d in worker._compute_desc_ids(
                    blocks, worker.num_blocks, None, 1, pairs=s.pairs
                )
            ] + list(extra)
            posted_ids["ids"] = list(checker.posted["cmpl-a-0"])

        def read(corrupt=None, whole_page=False, skip=None, extra=(), swap=False):
            """The read NIXL would post: each selected span from the source
            block to the target block (`swap`: a state's from the source's
            other slot), then a corruption; its check."""
            checker.expect("cmpl-b-0", "cmpl-a-0", [0] * len(groups), target)
            post(target, extra)
            for index in range(len(groups)):
                pairs = zip(
                    s.select(index, source[index]), s.select(index, target[index])
                )
                for (row, src, place), (dst_row, dst, dst_place) in pairs:
                    assert (row, place) == (dst_row, dst_place)
                    if skip is not None and skip(index, row):
                        continue
                    if swap and s.rows[row].state:
                        src = source[index][1 - place]
                    s.rows[row].view[dst] = s.rows[row].view[src]
                if whole_page:
                    for region in s.state_regions(s.select(index, source[index])):
                        if region in s.padding:
                            pad = s.padding[region].view
                            pad[target[index]] = pad[source[index]]
            if corrupt is not None:
                corrupt()
            return checker._compare("cmpl-b-0", checker.pending.pop("cmpl-b-0"))

        result = read()
        assert result["ok"], result
        for index, g in enumerate(result["groups"]):
            per_block = sum(
                s.rows[row].view.shape[1] for row, _, _ in s.select(index, [1])
            )
            assert g["bytes"] == 2 * per_block
            assert g["descriptors"] == 2 * len(s.select(index, [1]))
            assert g["layers"] == len(groups[index].layer_names)
            if isinstance(groups[index].kv_cache_spec, MambaSpec):
                assert g["padding_bytes"] > 0
        assert sum(g["transfer_only_bytes"] for g in result["groups"]) == 0

        state = next(
            i for i, g in enumerate(groups) if isinstance(g.kv_cache_spec, MambaSpec)
        )
        conv_row = next(row for row, _, _ in s.select(state, [1]) if s.rows[row].state)
        ssm_row = [row for row, _, _ in s.select(state, [1]) if s.rows[row].state][3]
        padded = min(s.state_regions(s.select(state, [1])) & set(s.padding))

        def flip(row):
            def corrupt():
                s.rows[row].view[target[state][0], 0] ^= 1

            return corrupt

        def pad():
            s.padding[padded].view[target[state][1], 0] = 7

        assert not read(flip(conv_row))["ok"]
        assert not read(flip(ssm_row))["ok"]
        padding = read(pad)
        assert (
            not padding["ok"]
            and sum(g["padding_mismatched_bytes"] for g in padding["groups"]) == 1
        )
        assert not read(whole_page=True)["ok"]  # the padding was copied
        # A state's other slot copied (a scratch slot where the running one
        # belongs), or a READ writing a block beside the checked ones.
        assert not read(swap=True)["ok"]
        spare = next(
            int(d)
            for d in worker._compute_desc_ids(
                [
                    [worker.num_blocks - 1] if i == state else []
                    for i in range(len(groups))
                ],
                worker.num_blocks,
                None,
                1,
                pairs=s.pairs,
            )
        )
        stray = read(extra=[spare])
        assert stray["mismatched_bytes"] == 0 and not stray["posted_matches_checked"]
        assert not stray["ok"]
        unmoved = read(skip=lambda index, row: row == s.select(index, [1])[0][0])
        assert not unmoved["ok"]
        # Two reads pending into disjoint blocks of the same storages: the
        # second's initialization and a producer's fill of other blocks leave
        # the first's landed payload and its padding untouched.
        more = iter(range(2 + 4 * len(groups), worker.num_blocks))
        first, second, fresh = (
            [[next(more), next(more)] for _ in groups] for _ in range(3)
        )

        def land(blocks):
            for index in range(len(groups)):
                pairs = zip(
                    s.select(index, source[index]), s.select(index, blocks[index])
                )
                for (row, src, _), (_, dst, _) in pairs:
                    s.rows[row].view[dst] = s.rows[row].view[src]

        def snapshot(blocks):
            spans = [
                s.rows[row].view[block].clone()
                for index in range(len(groups))
                for row, block, _ in s.select(index, blocks[index])
            ]
            return spans + [
                s.padding[region].view[blocks[index]].clone()
                for index in range(len(groups))
                for region in sorted(
                    s.state_regions(s.select(index, blocks[index])) & set(s.padding)
                )
            ]

        def complete(req_id, blocks):
            post(blocks)
            return checker._compare(req_id, checker.pending.pop(req_id))

        checker.expect("cmpl-d-0", "cmpl-a-0", [0] * len(groups), first)
        land(first)
        before = snapshot(first)
        checker.expect("cmpl-e-0", "cmpl-a-0", [0] * len(groups), second)
        filler._extend("cmpl-f-0", fresh, replace=True)
        assert {"cmpl-d-0", "cmpl-e-0"} <= set(checker.pending)
        assert all(torch.equal(a, b) for a, b in zip(before, snapshot(first)))
        land(second)
        assert complete("cmpl-d-0", first)["ok"]
        assert complete("cmpl-e-0", second)["ok"]
        # Completed and released, its blocks reused by another read take the
        # sentinel again, and that read is checked on its own.
        checker.expect("cmpl-g-0", "cmpl-a-0", [0] * len(groups), first)
        assert all(
            bool((s.rows[row].view[block] == SENTINEL).all())
            for index in range(len(groups))
            for row, block, _ in s.select(index, first[index])
        )
        assert not complete("cmpl-g-0", first)["ok"]  # nothing landed this time
        checker.expect("cmpl-g-0", "cmpl-a-0", [0] * len(groups), first)
        land(first)
        assert complete("cmpl-g-0", first)["ok"]
        assert not checker.pending
        assert read()["ok"]
        # A remote of another geometry is refused, not assumed equal.
        worker = s.worker
        for name, value in (
            (
                "tp_mappings",
                {"remote": SimpleNamespace(all_source_ranks=(0, 1), local_consumers=1)},
            ),
            (
                "src_xfer_handles_by_block_size",
                {
                    **worker.src_xfer_handles_by_block_size,
                    worker.block_size + 1: object(),
                },
            ),
            ("src_xfer_handles_by_tp_ratio", {(-2, worker.block_size): []}),
        ):
            saved = getattr(worker, name)
            setattr(worker, name, value)
            try:
                if (
                    checker.heads is not None
                    and name != "src_xfer_handles_by_block_size"
                ):
                    # Head and state patterns are global: another TP size's
                    # sources are checked (their ownership by the coverage
                    # rule), only another block size is refused.
                    assert read()["ok"]
                else:
                    with pytest.raises(ValueError, match="equal (TP and )?block size"):
                        read()
            finally:
                setattr(worker, name, saved)
        assert read()["ok"]
    finally:
        del llm


@pytest.mark.parametrize(
    "flags, role",
    [({}, "kv_producer"), ({"kv_pattern_check": True}, "kv_consumer")],
    ids=["checks-off", "checks-on"],
)
def test_a_hybrid_peer_of_another_block_size_is_refused_whether_or_not_bytes_are_checked(
    flags, role, tmp_path, monkeypatch, ds_conv_layout
):
    """The block sizes a hybrid pairs are the peer validator's, not the
    pattern checker's (absent from performance runs): at the handshake, before
    NIXL's own (not-mamba) assertion could, an eligible hybrid refuses a peer
    of a larger block size, and one of a smaller size whose regions are not
    this instance's at that size (a divisor's, NIXL's block-size ratio, pairs:
    `test_state_native`)."""
    from vllm import LLM
    from vllm.distributed.kv_transfer import get_kv_transfer_group

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_HOST_IP", "127.0.0.1")
    monkeypatch.setenv("NIXL_MOONCAKE_IP_ADDR", "127.0.0.1")
    (tmp_path / "config.json").write_text(json.dumps(NEMOTRON_3))
    llm = LLM(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=256,
        kv_cache_memory_bytes=8 * 1024**2,
        max_num_batched_tokens=64,
        enable_prefix_caching=False,
        enforce_eager=True,
        simulation_config={
            "simulate_forward": True,
            "timing": "linear",
            "timing_args": {"fixed_us": 100},
            **({"log_path": str(tmp_path / "steps")} if flags else {}),
            **flags,
        },
        kv_transfer_config={
            "kv_connector": "NixlConnector",
            "kv_role": role,
            "kv_buffer_device": "cpu",
            "kv_connector_extra_config": {"backends": ["Mooncake"]},
        },
    )
    try:
        worker = get_kv_transfer_group().connector_worker
        for remote, match in (
            (worker.block_size * 2, "or a divisor of it"),
            (worker.block_size // 2, "of equal TP holds its regions otherwise"),
        ):
            peer = SimpleNamespace(
                ssm_sizes=tuple(worker._mamba_ssm_size),
                block_lens=list(worker.block_len_per_layer),
                block_size=remote,
            )
            with pytest.raises(ValueError, match=match):
                worker.add_remote_agent(peer, 0, worker.world_size)
    finally:
        del llm


@pytest.mark.parametrize(
    "flags, role",
    [
        ({}, "kv_producer"),
        ({"kv_pattern_check": True}, "kv_consumer"),
    ],
    ids=["checks-off", "checks-on"],
)
def test_qwen3_5_27bs_peer_of_the_reverse_blocks_is_refused_before_a_read(
    qwen3_5_27b_model_dir, tmp_path, monkeypatch, ds_conv_layout, flags, role
):
    """The published Qwen3.5-27B's peer validator, whether bytes are checked
    or not, against a peer's real `NixlAgentMetadata` (built from this
    worker's own registration, as the connector builds it): an instance of
    800-token blocks refuses a producer of 1,600 (higher and no divisor —
    the larger-producer arm the reverse pair's 800-into-400 arithmetic hits;
    the 27B's exact reverse numbers are the stage-3 handshake) and one of
    400 at equal TP, whose regions are another size's. Both refused at the
    handshake, before any READ. AISimulate prices the steps."""
    from vllm import LLM
    from vllm.distributed.kv_transfer import get_kv_transfer_group
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlAgentMetadata,
    )

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_HOST_IP", "127.0.0.1")
    monkeypatch.setenv("NIXL_MOONCAKE_IP_ADDR", "127.0.0.1")
    llm = LLM(
        model=qwen3_5_27b_model_dir,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=2600,
        kv_cache_memory_bytes=1 << 30,
        max_num_batched_tokens=2048,
        block_size=400,
        enable_prefix_caching=False,
        enforce_eager=True,
        language_model_only=True,
        simulation_config={
            "simulate_forward": True,
            "timing": "aisimulate",
            "timing_args": {"gpu": "h100", "target_model": "Qwen/Qwen3.5-27B"},
            **({"log_path": str(tmp_path / "steps")} if flags else {}),
            **flags,
        },
        kv_transfer_config={
            "kv_connector": "NixlConnector",
            "kv_role": role,
            "kv_buffer_device": "cpu",
            "kv_connector_extra_config": {"backends": ["Mooncake"]},
        },
    )
    try:
        worker = get_kv_transfer_group().connector_worker
        # The 400 request above aligned to the attention page's cover of a
        # state's page (the platform's hybrid alignment).
        assert worker.block_size == 800
        for remote, match in (
            (worker.block_size * 2, "or a divisor of it"),
            (worker.block_size // 2, "of equal TP holds its regions otherwise"),
        ):
            peer = NixlAgentMetadata(
                engine_id="other-engine",
                agent_metadata=b"",
                kv_caches_base_addr=[0],
                device_id=0,
                num_blocks=worker.num_blocks,
                block_lens=list(worker.block_len_per_layer),
                block_strides=list(worker.block_stride_per_layer),
                kv_cache_layout=worker.kv_cache_layout,
                block_size=remote,
                ssm_sizes=tuple(worker._mamba_ssm_size),
                attn_backend_name=worker.backend_name,
                physical_blocks_per_logical_kv_block=(
                    worker._physical_blocks_per_logical_kv_block
                ),
            )
            with pytest.raises(ValueError, match=match):
                worker.add_remote_agent(peer, 0, worker.world_size)
    finally:
        del llm


# One side of a NIXL pair, in a process of its own (the connector is a
# process-wide singleton): the producer serves one prompt and waits; the
# consumer reads it, recording the native descriptor lists and transfers.
NIXL_PEER = (
    r"""
import json, os, sys, time
import numpy as np

def descriptors(rows, ids):
    rows = np.asarray(rows, dtype=np.int64)
    starts = np.cumsum(rows[:, 4]) - rows[:, 4]
    out = []
    for d in ids:
        r = int(np.searchsorted(starts, d, side="right") - 1)
        out.append([int(rows[r, 0] + (d - starts[r]) * rows[r, 3]), int(rows[r, 1])])
    return out

def main():
    role, model, kwargs, out, memory = sys.argv[1:6]
    from vllm import LLM, SamplingParams
    from vllm.distributed.kv_transfer import get_kv_transfer_group
    producer = role == "producer"
    kwargs = json.loads(kwargs)
    # The pair's timing: AISimulate where a case asks for it, the linear
    # fixed-step the earlier peers ran on otherwise.
    timing = kwargs.pop("timing", "linear")
    timing_args = kwargs.pop(
        "timing_args", {"fixed_us": 100} if timing == "linear" else {}
    )
    max_model_len = kwargs.pop("max_model_len", 256)
    simulation = {"simulate_forward": True,
                  "timing": timing, "timing_args": timing_args}
    check = kwargs.pop("check", True)
    prompt_len = kwargs.pop("prompt_len", 200)
    # Consumer: a connector leaving a byte of a block's uncovered tail (one
    # nonzero byte after NIXL's own zeroing of what it did not transfer).
    dirty_tail = kwargs.pop("dirty_tail", False)
    simulation.update({"kv_pattern_fill": True} if producer
                      else {"kv_pattern_check": True, "log_path": out + ".steps"}
                      if check else {})
    speculative = kwargs.get("speculative_config")
    if speculative:
        simulation["spec_acceptance_rates"] = [0.7] * speculative["""
    r""""num_speculative_tokens"]
    llm = LLM(model=model, skip_tokenizer_init=True, dtype="bfloat16",
              max_model_len=max_model_len, kv_cache_memory_bytes=int(memory),
              max_num_batched_tokens=64, enable_prefix_caching=False,
              enforce_eager=True, simulation_config=simulation,
              kv_transfer_config={
                  "kv_connector": "NixlConnector",
                  "kv_role": "kv_producer" if producer else "kv_consumer",
                  "kv_buffer_device": "cpu",
                  "kv_connector_extra_config": {"backends": ["Mooncake"]}},
              **kwargs)
    engine = llm.llm_engine.engine_core.engine_core
    runner = engine.model_executor.driver_worker.worker.model_runner
    worker = get_kv_transfer_group().connector_worker
    mine = {"bases": [int(b) for b in worker.kv_caches_base_addr[worker.engine_id]["""
    r"""worker.tp_rank]],
            "strides": [int(b) for b in worker.block_stride_per_layer],
            "lens": [int(b) for b in worker.block_len_per_layer],
            "num_blocks": int(worker.num_blocks)}
    prompt = [{"prompt_token_ids": [5] * prompt_len}]
    dirtied = []
    if dirty_tail:
        import torch
        zero = worker.post_process_device_kv_on_receive

        def post_process(ratio, block_ids_list, *args, **kw):
            zero(ratio, block_ids_list, *args, **kw)
            for group, ids, covered in block_ids_list:
                whole, part = divmod(covered.stop, ratio)
                if not part:
                    continue
                for name in worker.kv_cache_config.transfer_groups[group].layer_names:
                    # The block's last byte: its last token's, never covered.
                    worker.device_kv_caches[name][ids[whole]].view(-1).view("""
    r"""torch.uint8)[-1] = 1
                    dirtied.append(name)

        worker.post_process_device_kv_on_receive = post_process
    if producer:
        params = SamplingParams(max_tokens=1, ignore_eos=True, detokenize=False,
                                extra_args={"kv_transfer_params": """
    r"""{"do_remote_decode": True}})
        (output,) = llm.generate(prompt, params, use_tqdm=False)
        with open(out + ".tmp", "w") as f:
            json.dump({**mine, "params": output.kv_transfer_params}, f)
        os.rename(out + ".tmp", out)
        while not os.path.exists(out + ".done"):
            time.sleep(0.2)
        return
    with open(sys.argv[6]) as f:
        remote = json.load(f)
    wrapper, checker = worker.nixl_wrapper, runner._kv_checker
    dlists, transfers, reads = {}, [], []
    prep, make = wrapper.prep_xfer_dlist, wrapper.make_prepped_xfer
    before = checker.before_step if checker is not None else None

    def prep_xfer_dlist(agent, blocks, *args, **kw):
        handle = prep(agent, blocks, *args, **kw)
        dlists[handle] = np.asarray(blocks).tolist()
        return handle

    def make_prepped_xfer(op, local, local_ids, remote_handle, remote_ids, *args, **kw):
        transfers.append([op, local, [int(i) for i in local_ids], remote_handle,
                          [int(i) for i in remote_ids]])
        return make(op, local, local_ids, remote_handle, remote_ids, *args, **kw)

    def record(scheduler_output):
        from vllm.v1.worker.simulated.kv_transfer import requested_reads
        for read in requested_reads(scheduler_output.kv_connector_metadata):
            if read.blocks:
                reads.append([[int(b) for b in ids] for ids in read.block_ids])
        return before(scheduler_output)

    wrapper.prep_xfer_dlist = prep_xfer_dlist
    wrapper.make_prepped_xfer = make_prepped_xfer
    if checker is not None:
        checker.before_step = record
    params = SamplingParams(max_tokens=2, ignore_eos=True, detokenize=False,
                            extra_args={"kv_transfer_params": remote["params"]})
    llm.generate(prompt, params, use_tqdm=False)
    if not transfers:  # the handshake refused the producer: no READ posted
        with open(out, "w") as f:
            json.dump({**mine, "transfers": 0, "reads": len(reads)}, f)
        return
    local_handle = worker.src_xfer_handles_by_block_size[worker.block_size]
    with open(out + ".steps") as f:
        checks = [json.loads(line)["kv_check"] for line in f if '"kv_check"' in line]
    if any(local != local_handle for _, local, *_ in transfers):
        # READs at a smaller producer block size (NIXL's block-size ratio)
        # use that size's local descriptors: not paired place by place.
        handles = set(worker.src_xfer_handles_by_block_size.values())
        assert all(op == "READ" and local in handles for op, local, *_ in transfers)
        with open(out, "w") as f:
            json.dump({**mine, "native": None, "ours": None, "checks": checks,
                       "transfers": len(transfers), "dirtied": dirtied}, f)
        return
    native = []
    for op, local, local_ids, remote_handle, remote_ids in transfers:
        assert (op, local) == ("READ", local_handle), (op, local)
        native += [a + b for a, b in zip(descriptors(worker.src_blocks_data, local_ids),
                                         descriptors(dlists[remote_handle],"""
    r""" remote_ids))]
    # Ours: the selection of the consumer's blocks, each span paired with the
    # same region and offset in the producer's block at the same place.
    (block_ids,) = reads
    ours = []
    s = getattr(checker, "selection", None)
    pairs = [(ids, remote_ids[len(remote_ids) - len(ids):])
             for ids, remote_ids in zip(block_ids,"""
    r""" remote["params"]["remote_block_ids"])]
    if s is None:
        # Not a hybrid: each region (a layer slot, which every group's
        # blocks index) a whole page of each block, region by region and,
        # within one, group by group.
        for region, (base, stride, length) in enumerate(
                zip(mine["bases"], mine["strides"], mine["lens"])):
            for ids, remote_ids in pairs:
                for place, block in enumerate(ids):
                    ours.append([base + block * stride, length,
                                 remote["bases"][region] """
    r"""+ remote_ids[place] * remote["strides"][region],
                                 remote["lens"][region]])
    # A selection's: each group's spans paired by place, in the native order
    # of every group's blocks together (region by region, then group).
    spans = {}
    for group, (ids, remote_ids) in enumerate(pairs):
        if s is None:
            break
        for row, block, place in s.select(group, ids):
            r = s.rows[row]
            spans[int(s.starts[row]) + block] = [
                r.view[block].data_ptr(), r.view.shape[1],
                remote["bases"][r.region] + r.offset
                + remote_ids[place] * remote["strides"][r.region],
                r.view.shape[1]]
    if s is not None:
        ours = [spans[d] for d in s.order(dict(enumerate(block_ids)))]
    with open(out, "w") as f:
        json.dump({**mine, "native": native, "ours": ours, "checks": checks,
                   "transfers": len(transfers), "dirtied": dirtied}, f)

if __name__ == "__main__":
    main()
"""
)


# A tiny DeepSeek-V3.2 (DSA): each layer a BF16 latent and an indexer key
# cache, of two pages, in one group.
DEEPSEEK_V32 = {
    **DEEPSEEK_V3,
    "architectures": ["DeepseekV32ForCausalLM"],
    "model_type": "deepseek_v32",
    "q_lora_rank": 64,
    "index_topk": 16,
    "index_head_dim": 128,
    "index_n_heads": 4,
}


# A tiny GLM-5 (DSA): its published config scaled down, an indexer on
# alternate layers ("full"), the others sharing the previous top-k.
GLM_5 = {
    "architectures": ["GlmMoeDsaForCausalLM"],
    "model_type": "glm_moe_dsa",
    "vocab_size": 128,
    "hidden_size": 256,
    "intermediate_size": 512,
    "moe_intermediate_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "kv_lora_rank": 512,
    "q_lora_rank": 64,
    "qk_nope_head_dim": 32,
    "qk_rope_head_dim": 64,
    "v_head_dim": 32,
    "n_routed_experts": 4,
    "n_shared_experts": 1,
    "num_experts_per_tok": 2,
    "first_k_dense_replace": 1,
    "moe_layer_freq": 1,
    "n_group": 1,
    "topk_group": 1,
    "norm_topk_prob": True,
    "routed_scaling_factor": 2.5,
    "moe_router_dtype": "float32",
    "index_topk": 16,
    "index_head_dim": 128,
    "index_n_heads": 4,
    "index_topk_freq": 2,
    "index_skip_topk_offset": 1,
    "index_topk_pattern": None,
    "indexer_rope_interleave": True,
    "indexer_types": ["full", "shared", "full", "shared"],
    "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
    "num_nextn_predict_layers": 0,
    "max_position_embeddings": 256,
    "rope_theta": 1000000,
    "hidden_act": "silu",
    "rms_norm_eps": 1e-05,
    "tie_word_embeddings": False,
    "torch_dtype": "float32",
}


def test_dsa_sparse_mla_builds_on_cpu_in_a_simulation_only(tmp_path, monkeypatch):
    """DeepSeek-V3.2's and GLM-5's sparse MLA: in a simulation the CPU
    platform keeps the GPU deployment's sparse backend for its caches (no
    kernel runs); each attention layer a BF16 latent, each layer with an
    indexer its FP8 keys and scales (132 bytes a token), GLM-5's on the
    layers its config marks full. Outside a simulation, refused."""
    from vllm import LLM, SamplingParams

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    for name, config, indexers in (("v32", DEEPSEEK_V32, 2), ("glm", GLM_5, 2)):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps(config))
        llm = LLM(
            model=str(directory),
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=256,
            kv_cache_memory_bytes=8 * 1024**2,
            max_num_batched_tokens=64,
            enable_prefix_caching=False,
            enforce_eager=True,
            block_size=64,
            simulation_config={
                "simulate_forward": True,
                "timing": "linear",
                "timing_args": {"fixed_us": 100},
            },
        )
        try:
            (out,) = llm.generate(
                [{"prompt_token_ids": [5] * 100}],
                SamplingParams(max_tokens=2, ignore_eos=True, detokenize=False),
                use_tqdm=False,
            )
            assert len(out.outputs[0].token_ids) == 2
            engine = llm.llm_engine.engine_core.engine_core
            runner = engine.model_executor.driver_worker.worker.model_runner
            specs = runner.get_kv_cache_spec()
            latents = {
                n: s for n, s in specs.items() if not n.endswith("indexer.k_cache")
            }
            keys = {n: s for n, s in specs.items() if n.endswith("indexer.k_cache")}
            assert len(latents) == config["num_hidden_layers"] and len(keys) == indexers
            assert {
                (s.head_size, s.dtype, s.page_size_bytes) for s in latents.values()
            } == {(576, torch.bfloat16, 64 * 576 * 2)}
            assert {
                (s.head_size, s.dtype, s.page_size_bytes) for s in keys.values()
            } == {(132, torch.uint8, 64 * 132)}
            (backends,) = llm.apply_model(
                lambda m: sorted(
                    {
                        a.get_attn_backend().get_name()
                        for a in m.modules()
                        if hasattr(a, "get_attn_backend")
                    }
                )
            )
            assert "CPU_SIMULATED_MLA_SPARSE" in backends, backends
        finally:
            del llm
    with pytest.raises(Exception, match="Sparse Attention is not supported on CPU"):
        LLM(
            model=str(tmp_path / "v32"),
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=256,
            enforce_eager=True,
            block_size=64,
        )


def test_mla_keeps_a_quantized_cache_in_a_simulation(tmp_path, monkeypatch):
    """A checkpoint that declares an FP8 KV cache starts as on its GPU: a
    sparse MLA latent in FlashMLA's packed format (656 bytes a token), a
    dense MLA latent a byte an element; the CPU kernels that take neither
    never run."""
    from vllm import LLM, SamplingParams

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    for name, config, cache_dtype, token_bytes in (
        ("v32", DEEPSEEK_V32, "fp8_ds_mla", 656),
        ("glm", GLM_5, "fp8_ds_mla", 656),
        ("v3", DEEPSEEK_V3, "fp8", 576),
    ):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps(config))
        llm = LLM(
            model=str(directory),
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=256,
            kv_cache_memory_bytes=8 * 1024**2,
            max_num_batched_tokens=64,
            enable_prefix_caching=False,
            enforce_eager=True,
            block_size=64,
            kv_cache_dtype="fp8",
            simulation_config={
                "simulate_forward": True,
                "timing": "linear",
                "timing_args": {"fixed_us": 100},
            },
        )
        try:
            (out,) = llm.generate(
                [{"prompt_token_ids": [5] * 100}],
                SamplingParams(max_tokens=2, ignore_eos=True, detokenize=False),
                use_tqdm=False,
            )
            assert len(out.outputs[0].token_ids) == 2
            engine = llm.llm_engine.engine_core.engine_core
            runner = engine.model_executor.driver_worker.worker.model_runner
            latents = [
                s
                for n, s in runner.get_kv_cache_spec().items()
                if not n.endswith("indexer.k_cache")
            ]
            assert {
                (s.cache_dtype_str, s.dtype, s.page_size_bytes) for s in latents
            } == {(cache_dtype, torch.uint8, 64 * token_bytes)}, name
        finally:
            del llm


def test_real_mode_takes_dsa_native_mtp_over_nixl_or_mooncake(tmp_path_factory):
    """DeepSeek-V3.2's and GLM-5's one MTP layer (its own latent and indexer
    keys) moves with the target's over NIXL or Mooncake: not two MTP
    layers."""
    kwargs = {"dtype": "bfloat16", "block_size": 64}

    def mtp(k=1):
        return {"method": "mtp", "num_speculative_tokens": k}

    for name, config in (("v32", DEEPSEEK_V32), ("glm", GLM_5)):
        one = write_model_dir(
            tmp_path_factory,
            f"tiny-{name}-mtp",
            {**config, "num_nextn_predict_layers": 1},
        )
        two = write_model_dir(
            tmp_path_factory,
            f"tiny-{name}-mtp-two",
            {**config, "num_nextn_predict_layers": 2},
        )
        for connector in ("NixlConnector", "NixlPullConnector", "MooncakeConnector"):
            for k in (1, 5):
                built = engine_config(
                    one,
                    kv_transfer={"kv_connector": connector},
                    speculative_config=mtp(k),
                    **kwargs,
                )
                assert built.speculative_config.draft_model_config.architectures == [
                    "DeepseekV32MTPModel"
                ]
        for model, changes, problem in (
            (one, {"speculative_config": mtp(6)}, "6 speculative tokens"),
            (two, {}, "2 MTP layers"),
            (
                two,
                {"kv_transfer": {"kv_connector": "MooncakeConnector"}},
                "2 MTP layers",
            ),
        ):
            changes.setdefault("speculative_config", mtp())
            with pytest.raises(ValueError, match=problem):
                engine_config(model, **changes, **kwargs)


def test_real_mode_takes_dsa_sparse_mla_with_a_bf16_latent(tmp_path_factory):
    """DeepSeek-V3.2's and GLM-5's sparse MLA over either connector, its
    latent BF16 as the deployment keeps it (`auto`) or FlashMLA's packed FP8
    (any FP8 cache dtype); other sparse MLA is refused."""
    v32 = write_model_dir(tmp_path_factory, "tiny-deepseek-v3.2", DEEPSEEK_V32)
    glm = write_model_dir(tmp_path_factory, "tiny-glm-5", GLM_5)
    kwargs = {"dtype": "bfloat16", "block_size": 64}
    for model in (v32, glm):
        for connector in ("NixlConnector", "MooncakeConnector"):
            for dtype in ("auto", "bfloat16", "fp8", "fp8_e4m3", "fp8_ds_mla"):
                engine_config(
                    model,
                    kv_transfer={"kv_connector": connector},
                    kv_cache_dtype=dtype,
                    **kwargs,
                )
        # `auto` takes the model's dtype: a float16 model's latent is not BF16.
        with pytest.raises(ValueError, match="BF16 sparse-MLA latent cache"):
            engine_config(model, kv_cache_dtype="auto", dtype="float16", block_size=64)
    other = write_model_dir(
        tmp_path_factory,
        "tiny-sparse-v3",
        {
            **DEEPSEEK_V32,
            "architectures": ["DeepseekV3ForCausalLM"],
            "model_type": "deepseek_v3",
        },
    )
    with pytest.raises(ValueError, match="no sparse MLA"):
        engine_config(other, **kwargs)


# A tiny MiMo-V2-Flash: full layers of 1 KV head, sliding ones (window 32,
# sink biases) of 2, K 48 / V 32 wide: equal pages, blocks of two sizes.
MIMO_V2_FLASH = {
    "architectures": ["MiMoV2FlashForCausalLM"],
    "model_type": "mimo_v2_flash",
    "vocab_size": 256,
    "hidden_size": 128,
    "intermediate_size": 256,
    "moe_intermediate_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 1,
    "head_dim": 48,
    "v_head_dim": 32,
    "swa_num_attention_heads": 4,
    "swa_num_key_value_heads": 2,
    "swa_head_dim": 48,
    "swa_v_head_dim": 32,
    "hybrid_layer_pattern": [0, 1, 1, 0],
    "moe_layer_freq": [0, 1, 1, 1],
    "sliding_window": 32,
    "sliding_window_size": 32,
    "attention_chunk_size": 32,
    "add_swa_attention_sink_bias": True,
    "add_full_attention_sink_bias": False,
    "attention_value_scale": 0.707,
    "partial_rotary_factor": 0.334,
    "rope_theta": 5000000,
    "swa_rope_theta": 10000,
    "n_routed_experts": 4,
    "n_shared_experts": None,
    "num_experts_per_tok": 2,
    "norm_topk_prob": True,
    "scoring_func": "sigmoid",
    "topk_method": "noaux_tc",
    "n_group": 1,
    "topk_group": 1,
    "hidden_act": "silu",
    "layernorm_epsilon": 1e-05,
    "max_position_embeddings": 512,
    "tie_word_embeddings": False,
    "torch_dtype": "float32",
}


# A tiny MiMo-V2-Flash whose attention groups differ (2 full, 3 sliding
# layers in groups of two slots: 2, 2 and 1), so the last group holds no
# layer in the second slot, which NIXL moves with it.
MIMO_V2_FLASH_UNEQUAL = {
    **MIMO_V2_FLASH,
    "num_hidden_layers": 5,
    "hybrid_layer_pattern": [0, 1, 1, 1, 0],
    "moe_layer_freq": [0, 1, 1, 1, 1],
}


def test_nixl_checks_cover_unequal_attention_groups(tmp_path, monkeypatch):
    """Attention groups of unequal layers over NIXL (MiMo-V2-Flash's 9 full
    and 39 sliding layers in groups of 9, 8 and 7, say): each block of a
    group moves in every layer slot, a slot holding none of a short group's
    layers included (transfer-only). The filler fills and the checker
    requires every selected span, a window's null head holding its places;
    the transfer-only bytes are counted apart, and an unmoved transfer-only
    span or a block of another place fails the check."""
    from vllm import LLM, SamplingParams
    from vllm.distributed.kv_transfer import get_kv_transfer_group
    from vllm.v1.worker.simulated.kv_pattern import NativeChecker, NativeFiller, pattern

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_HOST_IP", "127.0.0.1")
    monkeypatch.setenv("NIXL_MOONCAKE_IP_ADDR", "127.0.0.1")
    (tmp_path / "config.json").write_text(json.dumps(MIMO_V2_FLASH_UNEQUAL))
    llm = LLM(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=256,
        kv_cache_memory_bytes=8 * 1024**2,
        max_num_batched_tokens=64,
        enable_prefix_caching=False,
        enforce_eager=True,
        simulation_config={
            "simulate_forward": True,
            "kv_pattern_fill": True,
            "timing": "linear",
            "timing_args": {"fixed_us": 100},
        },
        kv_transfer_config={
            "kv_connector": "NixlConnector",
            "kv_role": "kv_producer",
            "kv_buffer_device": "cpu",
            "kv_connector_extra_config": {"backends": ["Mooncake"]},
        },
    )
    # The runtime path: a chunked prompt beyond the window.
    llm.generate(
        [{"prompt_token_ids": [5] * 200}],
        SamplingParams(max_tokens=1, ignore_eos=True, detokenize=False),
        use_tqdm=False,
    )
    engine = llm.llm_engine.engine_core.engine_core
    runner = engine.model_executor.driver_worker.worker.model_runner
    groups = engine.scheduler.kv_cache_config.kv_cache_groups
    worker = get_kv_transfer_group().connector_worker
    filler = runner._kv_filler
    assert isinstance(filler, NativeFiller)
    s = filler.selection

    # A region a slot; each group's block, a whole page, in the regions of
    # its own layers.
    slots = max(len(group.layer_names) for group in groups)
    assert sorted(len(group.layer_names) for group in groups) == [1, 2, 2]
    assert worker.num_regions == slots
    page = groups[0].kv_cache_spec.page_size_bytes
    for index, group in enumerate(groups):
        spans = [
            (s.rows[row].region, s.rows[row].offset, s.rows[row].view.shape[1])
            for row, _, _ in s.select(index, [1])
        ]
        assert spans == [(region, 0, page) for region in sorted(s.members[index])]
        assert len(s.members[index]) == len(group.layer_names)
    short = next(i for i, group in enumerate(groups) if len(group.layer_names) < slots)
    (spare,) = set(range(slots)) - s.members[short]
    assert spare not in {s.rows[row].region for row, _, _ in s.select(short, [1])}

    # A producer's blocks after a null head: each span's pattern is of its
    # place among the request's blocks, nulls counted.
    free = iter(range(2, worker.num_blocks))
    source = [[0, 0, next(free), next(free)] for _ in groups]
    target = [[0, 0, next(free), next(free)] for _ in groups]
    filler._extend("cmpl-a-0", source, replace=True)
    for index, blocks in enumerate(source):
        for row, block, place in s.select(index, blocks[2:]):
            view = s.rows[row].view
            assert torch.equal(
                view[block],
                pattern("cmpl-a-0", s.name(index, row), 2 + place, view.shape[1], 0),
            )

    checker = NativeChecker(s)

    def read(skip=None, shift=False):
        """The read NIXL would post into `target` (the null head unread),
        `skip`ping spans or `shift`ing a block to the other place; its check."""
        checker.expect("cmpl-b-0", "cmpl-a-0", [0] * len(groups), target)
        checker.posted["cmpl-a-0"] = [
            int(d)
            for d in worker._compute_desc_ids(
                [blocks[2:] for blocks in target],
                worker.num_blocks,
                None,
                1,
                pairs=s.pairs,
            )
        ]
        for index in range(len(groups)):
            src = source[index][2:][::-1] if shift else source[index][2:]
            pairs = zip(s.select(index, src), s.select(index, target[index][2:]))
            for (row, a, _), (_, b, _) in pairs:
                if skip is None or not skip(index, row):
                    s.rows[row].view[b] = s.rows[row].view[a]
        return checker._compare("cmpl-b-0", checker.pending.pop("cmpl-b-0"))

    result = read()
    assert result["ok"], result
    for index, g in enumerate(result["groups"]):
        layers = len(groups[index].layer_names)
        assert (g["blocks"], g["descriptors"], g["bytes"]) == (
            2,
            2 * layers,
            2 * layers * page,
        )
        assert g["layers"] == layers
        # The slot of none of its layers is not moved.
        assert g["transfer_only_bytes"] == 0
    unmoved = read(
        skip=lambda index, row: (
            index == short and s.rows[row].region in s.members[short]
        )
    )
    assert not unmoved["ok"]
    assert not read(shift=True)["ok"]


# Qwen3.5 with its one MTP layer, whose attention KV joins the target's.
QWEN3_5_MOE_MTP = {
    **QWEN3_5_MOE,
    "text_config": {**QWEN3_5_MOE["text_config"], "mtp_num_hidden_layers": 1},
}


def mtp(k):
    return {
        "language_model_only": True,
        "speculative_config": {"method": "mtp", "num_speculative_tokens": k},
    }


@pytest.mark.parametrize(
    "config, kwargs",
    [
        (NEMOTRON_3_UNEQUAL, {}),
        (QWEN3_5_MOE, {"language_model_only": True}),
        (QWEN3_5_MOE_MTP, mtp(1)),
        (QWEN3_5_MOE_MTP, mtp(3)),
        (DEEPSEEK_V32, {"block_size": 64}),
        (
            {**DEEPSEEK_V32, "num_nextn_predict_layers": 1},
            {
                "block_size": 64,
                "speculative_config": {"method": "mtp", "num_speculative_tokens": 1},
            },
        ),
        (
            {**DEEPSEEK_V32, "num_nextn_predict_layers": 1},
            {
                "block_size": 64,
                "speculative_config": {"method": "mtp", "num_speculative_tokens": 3},
            },
        ),
        (MIMO_V2_FLASH, {}),
        (MIMO_V2_FLASH_UNEQUAL, {}),
        (KIMI_K3, {}),
        # The published 27B config is resolved lazily: its file comes from
        # AISimulate's bundled model configs, and collection must not need it.
        (None, {"language_model_only": True, **QWEN3_5_27B_AISIMULATE}),
    ],
    ids=[
        "nemotron-3-unequal",
        "qwen3.5",
        "qwen3.5-mtp-k1",
        "qwen3.5-mtp-k3",
        "deepseek-v3.2",
        "deepseek-v3.2-mtp-k1",
        "deepseek-v3.2-mtp-k3",
        "mimo-v2-flash",
        "mimo-v2-flash-unequal",
        "kimi-k3",
        "qwen3.5-27b",
    ],
)
def test_nixl_peers_pair_a_hybrids_native_descriptors(config, kwargs, tmp_path):
    """A producer and a consumer of different pools (their own processes,
    backing addresses and block counts), joined by NIXL's own handshake: the
    consumer's native READs pair, in order and with duplicates, each span of
    our selection of its blocks with the same region and offset of the
    producer's block at the same place, and its byte check passes."""
    published = config is None
    if published:
        if not REAL:
            pytest.skip("the published Qwen3.5-27B config comes from AISimulate")
        config = qwen3_5_27b_config()
    p, c = run_nixl_peers(
        config,
        kwargs,
        tmp_path,
        memory=((512 << 20, 1 << 30) if published else (8 << 20, 12 << 20)),
    )
    # Distinct pools and backing storage.
    assert p["num_blocks"] != c["num_blocks"]
    assert not set(p["bases"]) & set(c["bases"])
    assert c["transfers"] >= 1
    # The native pairs, in order and with their multiplicity, are ours.
    assert c["native"] and c["native"] == c["ours"]
    assert [d[1] for d in c["native"]] == [d[3] for d in c["native"]]
    (check,) = c["checks"]
    assert check["ok"], check
    # A hybrid's check counts NIXL's selection; another model's, its layers'
    # pages, a descriptor each.
    if "descriptors" in check["groups"][0]:
        assert sum(g["descriptors"] for g in check["groups"]) == len(c["native"])
    assert check["bytes"] == sum(d[1] for d in c["native"])
    # Unequal attention groups: the slot holding none of the short group's
    # layers is not moved for it.
    if config is MIMO_V2_FLASH_UNEQUAL:
        assert sum(g["transfer_only_bytes"] for g in check["groups"]) == 0


@pytest.mark.parametrize("dirty", [False, True], ids=["zeroed", "dirty"])
def test_nixl_peers_check_kimi_k3s_uncovered_latent_tail_at_a_block_size_ratio(
    tmp_path, dirty
):
    """The tiny Kimi-K3 from a producer of 128-token blocks into a consumer
    of 256: NIXL reads each consumer block as two producer blocks. A
    99-token prefill covers half of the consumer's one latent block, and
    NIXL zeroes the other half on receive. The runner's own checker (the
    native selection, per-READ coverage at that ratio) passes, counting
    that half as zeroed bytes, and fails on one nonzero byte left in it."""
    p, c = run_nixl_peers(
        KIMI_K3,
        {"prompt_len": 100},
        tmp_path,
        consumer_kwargs={"prompt_len": 100, "block_size": 256, "dirty_tail": dirty},
    )
    assert c["transfers"] >= 1
    (check,) = c["checks"]
    assert check["coverage"]["problems"] == [], check["coverage"]
    (latent,) = [g for g in check["groups"] if g["pattern"] == "head-v1"]
    assert (latent["block_size_ratio"], latent["zeroed_bytes"]) == (
        2,
        latent["bytes"] // 2,
    )
    assert all(g["zeroed_bytes"] == 0 for g in check["groups"] if g is not latent)
    if dirty:
        assert c["dirtied"] == ["model.layers.3.self_attn"]
        assert not check["ok"] and check["mismatched_bytes"] == 1, check
    else:
        assert c["dirtied"] == [] and check["ok"], check


@pytest.mark.parametrize(
    "producer, consumer, check",
    [(128, 192, True), (256, 128, False)],
    ids=["not-a-divisor-checked", "larger-unchecked"],
)
def test_nixl_peers_refuse_kimi_k3_blocks_not_dividing_the_consumers(
    tmp_path, producer, consumer, check
):
    """The peer validator's block-size rule alone (the TP pair is the
    gate's), with byte checks on or off: a producer whose block size does
    not divide the consumer's, or is larger, is refused at the handshake,
    before any READ; a dividing one pairs (the uncovered-tail test)."""
    p, c = run_nixl_peers(
        KIMI_K3,
        {"prompt_len": 100, "block_size": producer},
        tmp_path,
        consumer_kwargs={"prompt_len": 100, "block_size": consumer, "check": check},
        logs=True,
    )
    assert c["transfers"] == 0
    assert (
        f"has block size {producer}, not this instance's {consumer} or a divisor of it"
        in c["log"]
    )


@pytest.mark.parametrize("check", [True, False], ids=["checked", "unchecked"])
def test_nixl_peers_of_other_mtp_depths_are_refused_before_a_read(tmp_path, check):
    """Qwen3.5 at MTP depths 2 and 3: the same attention blocks, conv states
    of other widths. The consumer's handshake refuses the producer, so no
    READ is posted, whether the consumer checks bytes or not."""
    p, c = run_nixl_peers(
        QWEN3_5_MOE_MTP,
        mtp(2),
        tmp_path,
        consumer_kwargs={**mtp(3), "check": check},
        logs=True,
    )
    assert c["transfers"] == 0 and c["reads"] == int(check)
    assert "holds its states otherwise" in c["log"]


# Prefix caching between NIXL peers: request A, then B sharing A's prompt
# and A's generated tokens (the fallback token, 0) on decode.
NIXL_PREFIX_PEER = (
    r"""
import json, os, sys, time

def main():
    role, model, kwargs, out, memory = sys.argv[1:6]
    from vllm import LLM, SamplingParams
    producer = role == "producer"
    kwargs = json.loads(kwargs)
    # Optional: more simulation fields, and (consumer) a byte of the last page
    # written at a step's completion flipped after the first request.
    corrupt = kwargs.pop("corrupt_completion_page", False)
    # Optional (consumer): prompts served from decode's own cache (no remote
    # handoff), and a state checkpoint (logical block) of the first request
    # whose byte is flipped after it.
    local = set(kwargs.pop("local_prompts", []))
    corrupt_state = kwargs.pop("corrupt_state_block", None)
    simulation = {"simulate_forward": True,
                  "timing": "linear", "timing_args": {"fixed_us": 100},
                  "log_path": out + ".steps",
                  ("kv_pattern_fill" if producer else "kv_pattern_check"): True,
                  **kwargs.pop("simulation", {})}
    llm = LLM(model=model, skip_tokenizer_init=True, dtype="bfloat16",
              max_model_len=256, kv_cache_memory_bytes=int(memory), block_size=16,
              max_num_batched_tokens=64, enable_prefix_caching=True,
              enforce_eager=True, simulation_config=simulation,
              kv_transfer_config={
                  "kv_connector": "NixlConnector",
                  "kv_role": "kv_producer" if producer else "kv_consumer",
                  "kv_buffer_device": "cpu",
                  "kv_connector_extra_config": {"backends": ["Mooncake"]}},
              **kwargs)
    prompts = json.loads(sys.argv[6])
    if producer:
        params = []
        for prompt in prompts:
            (output,) = llm.generate(
                [{"prompt_token_ids": prompt}],
                SamplingParams(max_tokens=1, ignore_eos=True, detokenize=False,
                               extra_args={"kv_transfer_params": """
    r"""{"do_remote_decode": True}}),
                use_tqdm=False)
            params.append(output.kv_transfer_params)
        with open(out + ".tmp", "w") as f:
            json.dump({"params": params}, f)
        os.rename(out + ".tmp", out)
        while not os.path.exists(out + ".done"):
            time.sleep(0.2)
    else:
        with open(sys.argv[7]) as f:
            remote = json.load(f)
        outputs = []
        for prompt, params, max_tokens in zip(prompts, remote["params"],"""
    r""" json.loads(sys.argv[8])):
            extra = {} if len(outputs) in local else {"kv_transfer_params": params}
            (output,) = llm.generate(
                [{"prompt_token_ids": prompt}],
                SamplingParams(max_tokens=max_tokens, ignore_eos=True, detokenize=False,
                               extra_args=extra),
                use_tqdm=False)
            outputs.append(list(output.outputs[0].token_ids))
            if corrupt_state is not None and len(outputs) == 1:
                engine = llm.llm_engine.engine_core.engine_core
                worker = engine.model_executor.driver_worker.worker
                checker = worker.model_runner._kv_checker
                group = min(checker.chains.state_groups)
                with open(out + ".steps") as f:
                    writes = [json.loads(line)["""
    r""""kv_write"] for line in f if '"kv_write"' in line]
                block = [w for w in writes if w["group"] == group
                         and w["logical_block"] == corrupt_state][-1]["block_id"]
                s = checker.selection
                row = next(r for r in s.rows
                           if r.state and r.region in s.members[group])
                row.view[block][0] ^= 0xFF
                corrupted = block
            if corrupt and len(outputs) == 1:
                with open(out + ".steps") as f:
                    writes = [json.loads(line)["""
    r""""kv_write"] for line in f if '"kv_write"' in line]
                block = [w for w in writes if w["phase"] == "completion"][-1]["""
    r""""block_id"]
                engine = llm.llm_engine.engine_core.engine_core
                runner = engine.model_executor.driver_worker.worker.model_runner
                for view in runner._kv_checker.views.values():
                    view[block][0] ^= 0xFF
                corrupted = block
        with open(out, "w") as f:
            json.dump({"outputs": outputs,"""
    r""" "corrupted": corrupted if corrupt or corrupt_state is not None else None}, f)
    with open(out + ".steps") as f:
        lines = [json.loads(line) for line in f]
    with open(out + ".checks", "w") as f:
        json.dump([r["kv_check"] for r in lines if "kv_check" in r], f)
    with open(out + ".writes", "w") as f:
        json.dump([r["kv_write"] for r in lines if "kv_write" in r], f)

if __name__ == "__main__":
    main()
"""
)


@pytest.mark.parametrize(
    "acceptance, corrupt", [(1.0, False), (0.0, False), (1.0, True)],
    ids=["accepted", "rejected", "corrupt-state"],
)
def test_nixl_peers_check_a_hybrids_decode_written_state_hit_with_mtp(
    tmp_path_factory, tmp_path, ds_conv_layout, acceptance, corrupt
):
    """#6 for a hybrid (tiny Qwen3.5, native MTP k 1, 16-token blocks): A
    (40 tokens) is pulled, its state keyed by its endpoint whichever slot NIXL
    writes, and decode generates 48 tokens, every state checkpoint kept
    (retention None). B, A's prompt, its 48 generated tokens and 10 more, runs
    on decode alone: its native hit (five matched blocks, none dropped for
    MTP: the connector's lookahead block hashes make the trailing block
    stable) reaches the state at 80 tokens, one decode computed after A's
    handoff, and compares equal with drafts accepted or rejected; with that
    state's byte flipped after A, B's hit fails exactly there."""
    import socket
    import subprocess
    import sys

    def free_port():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]

    text = QWEN3_5_MOE["text_config"]
    model = write_model_dir(
        tmp_path_factory,
        "tiny-qwen3.5-mtp-prefix",
        {**QWEN3_5_MOE, "text_config": {**text, "mtp_num_hidden_layers": 1}},
    )
    a = [(7 * i) % 120 + 1 for i in range(40)]
    b = a + [0] * 48 + [3] * 10
    prompts, max_tokens = json.dumps([a, b]), json.dumps([48, 2])
    spec = {
        "speculative_config": {"method": "mtp", "num_speculative_tokens": 1},
        "simulation": {"spec_acceptance_rates": [acceptance]},
        "language_model_only": True,
        "prefix_cache_retention_interval": None,
    }
    consumer_kwargs = {
        **spec,
        "local_prompts": [1],
        **({"corrupt_state_block": 4} if corrupt else {}),
    }
    script = tmp_path / "peer.py"
    script.write_text(NIXL_PREFIX_PEER)
    env = {
        **os.environ,
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_HOST_IP": "127.0.0.1",
        "NIXL_MOONCAKE_IP_ADDR": "127.0.0.1",
        "VLLM_NIXL_SIDE_CHANNEL_HOST": "127.0.0.1",
        "VLLM_SSM_CONV_STATE_LAYOUT": "DS",
    }
    produced, consumed = tmp_path / "producer.json", tmp_path / "consumer.json"
    producer = subprocess.Popen(
        [
            sys.executable,
            str(script),
            "producer",
            model,
            json.dumps(spec),
            str(produced),
            str(64 * 1024**2),
            json.dumps([a]),
        ],
        env={**env, "VLLM_NIXL_SIDE_CHANNEL_PORT": str(free_port())},
    )
    try:
        deadline = time.monotonic() + 600
        while not produced.exists():
            assert producer.poll() is None, "the producer exited"
            assert time.monotonic() < deadline, "no producer output"
            time.sleep(0.5)
        handoffs = json.loads(produced.read_text())
        # B has no handoff: decode serves it from its own cache.
        remote = tmp_path / "remote.json"
        remote.write_text(json.dumps({"params": handoffs["params"] + [None]}))
        consumer = subprocess.run(
            [
                sys.executable,
                str(script),
                "consumer",
                model,
                json.dumps(consumer_kwargs),
                str(consumed),
                str(64 * 1024**2),
                prompts,
                str(remote),
                max_tokens,
            ],
            env={**env, "VLLM_NIXL_SIDE_CHANNEL_PORT": str(free_port())},
            timeout=600,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert consumer.returncode == 0, consumer.stdout[-4000:]
    finally:
        (tmp_path / "producer.json.done").touch()
        try:
            producer.wait(timeout=60)
        finally:
            producer.kill()
    result = json.loads(consumed.read_text())
    assert result["outputs"][0] == [0] * 48
    steps = [json.loads(line) for line in (tmp_path / "consumer.json.steps").open()]
    (layout,) = [r["kv_layout"] for r in steps if "kv_layout" in r][:1]
    states = {
        i for i, g in enumerate(layout["groups"]) if g["kind"] == "MambaSpec"
    }
    assert states
    assert all(layout["groups"][g]["speculative_blocks"] == 1 for g in states)
    drafts = [r["spec_acceptance"] for r in steps if "spec_acceptance" in r]
    assert drafts, "no draft verified"
    # Each admission's events name the step record that scheduled it.
    scheduled = {
        r["step"]["step_index"]: {q["req_id"] for q in r["step"]["requests"]}
        for r in steps
        if "step" in r
    }
    admitted = [r for r in steps if (r.get("kv_events") or {}).get("admitted")]
    assert len(admitted) == 2
    for record in admitted:
        assert set(record["kv_events"]["admitted"]) <= scheduled[record["step_index"]]
    c_checks = json.loads((tmp_path / "consumer.json.checks").read_text())
    pulls = [c for c in c_checks if "kind" not in c]
    assert len(pulls) == 1 and pulls[0]["ok"], pulls
    (hit,) = [c for c in c_checks if c.get("kind") == "hit"]
    by_group = {g["group"]: g for g in hit["groups"]}
    # A computed 87 of its 88 tokens: five full blocks, so the hit reaches the
    # state at 80 tokens (logical block 4), past A's handoff (39 tokens): a
    # state decode computed and wrote.
    for group in states:
        assert by_group[group]["logical_blocks"][-1] == 4, hit
    if corrupt:
        assert not hit["ok"], hit
        assert {m[2] for m in hit["mismatched_blocks"]} == {result["corrupted"]}
    else:
        assert all(c["ok"] for c in c_checks), c_checks


def test_nixl_peers_check_prefix_hits_and_pages_completed_by_generation(
    model_dir, tmp_path
):
    """Prefix caching on both instances. A (40 tokens, its last page partial)
    is pulled, then decode generates 26 tokens, completing that page and a
    wholly generated one. B's prompt is A's, 24 of its generated tokens and
    10 more: prefill hits A's two full prompt pages, decode hits four pages
    (two completed by generation) and pulls the rest. Every check passes."""
    import socket
    import subprocess
    import sys

    def free_port():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]

    a = [(7 * i) % 120 + 1 for i in range(40)]
    b = a + [0] * 24 + [3] * 10
    prompts, max_tokens = json.dumps([a, b]), json.dumps([26, 2])
    script = tmp_path / "peer.py"
    script.write_text(NIXL_PREFIX_PEER)
    env = {
        **os.environ,
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_HOST_IP": "127.0.0.1",
        "NIXL_MOONCAKE_IP_ADDR": "127.0.0.1",
        "VLLM_NIXL_SIDE_CHANNEL_HOST": "127.0.0.1",
    }
    produced, consumed = tmp_path / "producer.json", tmp_path / "consumer.json"
    producer = subprocess.Popen(
        [
            sys.executable,
            str(script),
            "producer",
            model_dir,
            "{}",
            str(produced),
            str(8 * 1024**2),
            prompts,
        ],
        env={**env, "VLLM_NIXL_SIDE_CHANNEL_PORT": str(free_port())},
    )
    try:
        deadline = time.monotonic() + 600
        while not produced.exists():
            assert producer.poll() is None, "the producer exited"
            assert time.monotonic() < deadline, "no producer output"
            time.sleep(0.5)
        consumer = subprocess.run(
            [
                sys.executable,
                str(script),
                "consumer",
                model_dir,
                "{}",
                str(consumed),
                str(12 * 1024**2),
                prompts,
                str(produced),
                max_tokens,
            ],
            env={**env, "VLLM_NIXL_SIDE_CHANNEL_PORT": str(free_port())},
            timeout=600,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert consumer.returncode == 0, consumer.stdout[-4000:]
    finally:
        (tmp_path / "producer.json.done").touch()
        try:
            producer.wait(timeout=60)
        finally:
            producer.kill()
    assert json.loads(consumed.read_text())["outputs"][0] == [0] * 26
    p_checks = json.loads((tmp_path / "producer.json.checks").read_text())
    c_checks = json.loads((tmp_path / "consumer.json.checks").read_text())
    assert all(c["ok"] for c in p_checks + c_checks), p_checks + c_checks
    # Prefill: B hits A's two full prompt pages.
    (p_hit,) = p_checks
    assert p_hit["kind"] == "hit" and p_hit["groups"][0]["logical_blocks"] == [0, 1]
    # Decode: A's pull (3 pages), B's hit (4 pages, two completed by
    # generation) and B's pull after it (its last page, logical 4).
    pulls = [c for c in c_checks if "kind" not in c]
    hits = [c for c in c_checks if c.get("kind") == "hit"]
    assert [c["blocks"] for c in pulls] == [3, 1]
    (hit,) = hits
    assert hit["groups"][0]["logical_blocks"] == [0, 1, 2, 3]


@pytest.mark.parametrize(
    "acceptance, corrupt",
    [(1.0, False), (0.0, False), (1.0, True)],
    ids=["accepted", "rejected", "accepted-corrupted"],
)
def test_nixl_peers_check_pages_completed_by_accepted_mtp_drafts(
    tmp_path_factory, tmp_path, acceptance, corrupt
):
    """#6 on the native scheduler: DeepSeek-V3's native MTP (k 2) with prefix
    caching on both instances. A (40 tokens) is pulled and decode generates
    26 tokens; with every draft accepted, the pages its drafts complete are
    written at the step's completion, before A finishes. B's prompt is A's,
    24 of its generated tokens and 10 more: decode's genuine cache-manager
    hit covers pages completed by accepted drafts and compares equal; with
    every draft rejected only step writes occur and the hit still compares;
    with a completion page's byte flipped after A, B's hit fails there."""
    import socket
    import subprocess
    import sys

    def free_port():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]

    model = write_model_dir(
        tmp_path_factory, "tiny-deepseek-v3-mtp-prefix", deepseek_v3(1)
    )
    a = [(7 * i) % 120 + 1 for i in range(40)]
    b = a + [0] * 24 + [3] * 10
    prompts, max_tokens = json.dumps([a, b]), json.dumps([26, 2])
    spec = {
        "speculative_config": {"method": "mtp", "num_speculative_tokens": 2},
        "simulation": {"spec_acceptance_rates": [acceptance]},
    }
    consumer_kwargs = {**spec, "corrupt_completion_page": corrupt}
    script = tmp_path / "peer.py"
    script.write_text(NIXL_PREFIX_PEER)
    env = {
        **os.environ,
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_HOST_IP": "127.0.0.1",
        "NIXL_MOONCAKE_IP_ADDR": "127.0.0.1",
        "VLLM_NIXL_SIDE_CHANNEL_HOST": "127.0.0.1",
    }
    produced, consumed = tmp_path / "producer.json", tmp_path / "consumer.json"
    producer = subprocess.Popen(
        [
            sys.executable,
            str(script),
            "producer",
            model,
            json.dumps(spec),
            str(produced),
            str(16 * 1024**2),
            prompts,
        ],
        env={**env, "VLLM_NIXL_SIDE_CHANNEL_PORT": str(free_port())},
    )
    try:
        deadline = time.monotonic() + 600
        while not produced.exists():
            assert producer.poll() is None, "the producer exited"
            assert time.monotonic() < deadline, "no producer output"
            time.sleep(0.5)
        consumer = subprocess.run(
            [
                sys.executable,
                str(script),
                "consumer",
                model,
                json.dumps(consumer_kwargs),
                str(consumed),
                str(24 * 1024**2),
                prompts,
                str(produced),
                max_tokens,
            ],
            env={**env, "VLLM_NIXL_SIDE_CHANNEL_PORT": str(free_port())},
            timeout=600,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert consumer.returncode == 0, consumer.stdout[-4000:]
    finally:
        (tmp_path / "producer.json.done").touch()
        try:
            producer.wait(timeout=60)
        finally:
            producer.kill()
    result = json.loads(consumed.read_text())
    assert result["outputs"][0] == [0] * 26
    c_checks = json.loads((tmp_path / "consumer.json.checks").read_text())
    writes = json.loads((tmp_path / "consumer.json.writes").read_text())
    a_id = next(c["req_id"] for c in c_checks if "kind" not in c)
    completion = {
        w["logical_block"]
        for w in writes
        if w["req_id"] == a_id and w["phase"] == "completion"
    }
    # Every write ends within known, computed tokens: A's are 40 + 26 - 1.
    assert all(w["end"] <= 65 for w in writes if w["req_id"] == a_id), writes
    (hit,) = [c for c in c_checks if c.get("kind") == "hit"]
    hit_pages = set(hit["groups"][0]["logical_blocks"])
    if acceptance:
        # The cache manager's own hit (its replay margin respected) covers
        # pages accepted drafts completed.
        assert completion and completion & hit_pages, (completion, hit_pages)
    else:
        assert not completion
    if corrupt:
        assert not hit["ok"], hit
        assert {m[2] for m in hit["mismatched_blocks"]} == {result["corrupted"]}
    else:
        assert all(c["ok"] for c in c_checks), c_checks


def run_nixl_peers(
    config,
    kwargs,
    tmp_path,
    consumer_kwargs=None,
    logs=False,
    memory=(8 << 20, 12 << 20),
):
    """Run NIXL_PEER's producer and consumer; their JSON records (the
    consumer's with its output when `logs`)."""
    import socket
    import subprocess
    import sys

    def free_port():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]

    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_text(json.dumps(config))
    script = tmp_path / "peer.py"
    script.write_text(NIXL_PEER)
    env = {
        **os.environ,
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_HOST_IP": "127.0.0.1",
        "NIXL_MOONCAKE_IP_ADDR": "127.0.0.1",
        "VLLM_NIXL_SIDE_CHANNEL_HOST": "127.0.0.1",
        "VLLM_SSM_CONV_STATE_LAYOUT": "DS",
    }
    produced, consumed = tmp_path / "producer.json", tmp_path / "consumer.json"

    def run(role, out, memory, *extra):
        own = consumer_kwargs if role == "consumer" and consumer_kwargs else kwargs
        return [
            sys.executable,
            str(script),
            role,
            str(tmp_path / "model"),
            json.dumps(own),
            str(out),
            str(memory),
            *extra,
        ]

    producer = subprocess.Popen(
        run("producer", produced, memory[0]),
        env={**env, "VLLM_NIXL_SIDE_CHANNEL_PORT": str(free_port())},
    )
    try:
        deadline = time.monotonic() + 600
        while not produced.exists():
            assert producer.poll() is None, "the producer exited"
            assert time.monotonic() < deadline, "no producer output"
            time.sleep(0.5)
        consumer = subprocess.run(
            run("consumer", consumed, memory[1], str(produced)),
            env={**env, "VLLM_NIXL_SIDE_CHANNEL_PORT": str(free_port())},
            timeout=600,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert consumer.returncode == 0, consumer.stdout[-4000:]
        consumer_log = consumer.stdout
    finally:
        (tmp_path / "producer.json.done").touch()
        try:
            producer.wait(timeout=60)
        finally:
            producer.kill()
    p = json.loads(produced.read_text())
    c = json.loads(consumed.read_text())
    if logs:
        c["log"] = consumer_log
    return p, c


# A P/D pair over NIXL of tensor-parallel instances, each rank a worker
# process: what each rank holds and logs comes back by worker RPC and from
# its step log. With decode context parallelism, a rank's blocks are global
# pages (`kv_pattern.dcp_page`).
DCP_PEER = r"""
import json, os, sys, time

def main():
    role, model, kwargs, out, memory = sys.argv[1:6]
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    from vllm import LLM, SamplingParams
    producer = role == "producer"
    kwargs = json.loads(kwargs)
    prompt_len = kwargs.pop("prompt_len")
    # Requests run in order on both instances (a later one may hit an
    # earlier one's cached pages): their token ids.
    prompts = kwargs.pop("prompts", None) or [[5] * prompt_len]
    check = kwargs.pop("check", True)
    # Consumer: after NIXL reports a read done, change one byte of a payload
    # page, write into a page it left (padding it did not move), or zero a
    # padding page it moved in every layer (its sentinel).
    corrupt = kwargs.pop("corrupt", None)
    # Consumer: the prompts it pulls (by index), all by default.
    consume = kwargs.pop("consume", None)
    # Seconds a producer holds a request's blocks for its readers.
    lease = kwargs.pop("kv_lease_duration", None)
    extra = {"backends": ["Mooncake"],
             **({"kv_lease_duration": lease} if lease else {})}
    simulation = {"simulate_forward": True,
                  "timing": kwargs.pop("timing", "linear"),
                  "timing_args": kwargs.pop(
                      "timing_args", {"fixed_us": 100}),
                  "log_path": out + ".steps",
                  # Speculative decoding's acceptance rates, for instance.
                  **kwargs.pop("simulation", {})}
    if producer:
        simulation["kv_pattern_fill"] = True
    elif check:
        simulation["kv_pattern_check"] = True
    llm = LLM(model=model, skip_tokenizer_init=True, dtype="bfloat16",
              max_model_len=kwargs.pop("max_model_len", 256),
              kv_cache_memory_bytes=int(memory),
              max_num_batched_tokens=64,
              enable_prefix_caching=kwargs.pop("enable_prefix_caching", False),
              enforce_eager=True, block_size=kwargs.pop("block_size", 16),
              simulation_config=simulation,
              kv_transfer_config={
                  "kv_connector": "NixlConnector",
                  "kv_role": "kv_producer" if producer else "kv_consumer",
                  "kv_buffer_device": "cpu",
                  "kv_connector_extra_config": extra},
              **kwargs)

    def geometry(worker):
        runner = worker.model_runner
        return {"tp_rank": worker.rank,
                "dcp": getattr(runner, "_dcp_geometry", None),
                "dcp_size": runner.dcp_size, "dcp_rank": runner.dcp_rank}

    ranks = llm.collective_rpc(geometry)
    if producer:
        handoff = {"kv_transfer_params": {"do_remote_decode": True}}
        params = SamplingParams(max_tokens=1, ignore_eos=True, detokenize=False,
                                extra_args=handoff)
        handoffs = []
        for ids in prompts:
            (output,) = llm.generate([{"prompt_token_ids": ids}], params,
                                     use_tqdm=False)
            handoffs.append(output.kv_transfer_params)
        with open(out + ".tmp", "w") as f:
            json.dump({"ranks": ranks, "params": handoffs}, f)
        os.rename(out + ".tmp", out)
        # A producer frees a request's blocks once every reader notified it:
        # its engine steps until nothing is left to clean up.
        engine = llm.llm_engine.engine_core.engine_core
        deadline = time.monotonic() + 300
        while engine.scheduler.has_requests() and time.monotonic() < deadline:
            engine.step()
            time.sleep(0.02)
        released = not engine.scheduler.has_requests()
        while not os.path.exists(out + ".done"):
            time.sleep(0.2)
        with open(out + ".released", "w") as f:
            json.dump({"released": released}, f)
        return

    if corrupt is not None:
        def install(worker, mode, target):
            if worker.rank != target:
                return False
            import torch
            from vllm.distributed.kv_transfer import get_kv_transfer_group
            from vllm.v1.worker.simulated.kv_pattern import (
                SENTINEL,
                NativeChecker,
                dcp_page,
            )
            runner = worker.model_runner
            checker = runner._kv_checker
            connector = get_kv_transfer_group().connector_worker
            done = connector.get_transfer_results

            def is_attention(names):
                # A hybrid's other groups hold its states: Nemotron's Mamba
                # mixers, Qwen's gated delta nets.
                return all(
                    "self_attn" in n or ".mixer.attn" in n for n in names
                )

            def get_transfer_results():
                results = done()
                for req_id in results.finished_recving or ():
                    expected = checker.pending.get(req_id)
                    if expected is None:
                        continue
                    groups = connector.kv_cache_config.transfer_groups
                    if isinstance(checker, NativeChecker) and mode in (
                            "conv-spec", "ssm"):
                        # A pulled state's byte: its first region's conv row
                        # of column 0 past the kernel's (a speculative row),
                        # or its SSM state's first.
                        selection = checker.selection
                        layout = selection.layout
                        for group in expected.groups:
                            blocks = [b for b in group.block_ids if b]
                            regions = selection.members[group.group]
                            rows = sorted(
                                (r for r in selection.rows
                                 if r.state and r.region in regions),
                                key=lambda r: (r.region, r.offset))
                            if not blocks or not rows:
                                continue
                            first = [r for r in rows
                                     if r.region == rows[0].region]
                            row, byte = (
                                (first[0], (layout.conv_rows - 1)
                                 * layout.conv_itemsize)
                                if mode == "conv-spec" else (first[-1], 0))
                            row.view[blocks[-1]][byte] ^= 1
                            runner._dcp_corrupted = [
                                mode, group.group, int(blocks[-1])]
                            return results
                        continue
                    if isinstance(checker, NativeChecker):
                        # NIXL's checker spans a hybrid's groups: change one
                        # attention group's first payload byte.
                        if mode != "payload":
                            continue
                        for group in expected.groups:
                            names = groups[group.group].layer_names
                            if not is_attention(names):
                                continue
                            block = group.block_ids[0]
                            caches = [connector.device_kv_caches[n][block]
                                      for n in names]
                            caches[0].view(-1).view(torch.uint8)[0] ^= 1
                            runner._dcp_corrupted = [mode, 0, int(block)]
                            return results
                        continue
                    (group,) = expected.groups
                    tokens = checker.page_tokens[group.group]
                    pages = -(-expected.remote_num_tokens // tokens)
                    for offset, block in enumerate(group.block_ids):
                        page = dcp_page(group.first_logical_block + offset,
                                        checker.dcp_size, checker.dcp_rank)
                        if (page < pages) != (mode == "payload"):
                            continue
                        names = groups[group.group].layer_names
                        caches = [connector.device_kv_caches[n][block]
                                  for n in names]
                        data = caches[0].view(-1).view(torch.uint8)
                        if mode == "payload":
                            data[0] ^= 1
                        elif bool((data == SENTINEL).all()) != (
                            mode == "untouched"
                        ):
                            continue
                        elif mode == "untouched":
                            data[0] = 1
                        else:
                            for cache in caches:
                                cache.view(-1).view(torch.uint8).fill_(SENTINEL)
                        runner._dcp_corrupted = [mode, page, int(block)]
                        return results
                return results

            connector.get_transfer_results = get_transfer_results
            return True

        mode, target = corrupt
        assert any(llm.collective_rpc(install, args=(mode, target)))
    def count_reads(worker):
        from vllm.distributed.kv_transfer import get_kv_transfer_group
        wrapper = get_kv_transfer_group().connector_worker.nixl_wrapper
        make, runner = wrapper.make_prepped_xfer, worker.model_runner
        runner._dcp_posted = 0

        def counted(*args, **kw):
            runner._dcp_posted += 1
            return make(*args, **kw)

        wrapper.make_prepped_xfer = counted

    llm.collective_rpc(count_reads)
    with open(sys.argv[6]) as f:
        remote = json.load(f)
    tokens = []
    for index, (ids, handoff) in enumerate(zip(prompts, remote["params"])):
        if consume is not None and index not in consume:
            continue
        params = SamplingParams(max_tokens=2, ignore_eos=True, detokenize=False,
                                extra_args={"kv_transfer_params": handoff})
        (output,) = llm.generate([{"prompt_token_ids": ids}], params,
                                 use_tqdm=False)
        tokens.append(len(output.outputs[0].token_ids))
    corrupted = llm.collective_rpc(
        lambda worker: getattr(worker.model_runner, "_dcp_corrupted", None))
    posted = llm.collective_rpc(lambda worker: worker.model_runner._dcp_posted)
    with open(out, "w") as f:
        json.dump({"ranks": ranks, "tokens": tokens, "corrupted": corrupted,
                   "posted": posted}, f)

if __name__ == "__main__":
    main()
"""


def run_dcp_peers(
    config, producer_kwargs, consumer_kwargs, tmp_path, memory=(8 << 20, 12 << 20)
):
    """Run DCP_PEER's TP producer and consumer (None: the producer alone):
    their records, each rank's step log records (`<role>` rank r), and each
    one's output."""
    import socket
    import subprocess
    import sys

    def free_ports(n):
        # A rank's NIXL side channel is the base port plus its rank.
        while True:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                base = sock.getsockname()[1]
            try:
                held = []
                for port in range(base, base + n):
                    sock = socket.socket()
                    held.append(sock)
                    sock.bind(("127.0.0.1", port))
                return base
            except OSError:
                continue
            finally:
                for sock in held:
                    sock.close()

    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_text(json.dumps(config))
    script = tmp_path / "dcp_peer.py"
    script.write_text(DCP_PEER)
    env = {
        **os.environ,
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_HOST_IP": "127.0.0.1",
        "NIXL_MOONCAKE_IP_ADDR": "127.0.0.1",
        "VLLM_NIXL_SIDE_CHANNEL_HOST": "127.0.0.1",
        "VLLM_SSM_CONV_STATE_LAYOUT": "DS",
    }
    produced, consumed = tmp_path / "producer.json", tmp_path / "consumer.json"

    def command(role, own, out, memory, *extra):
        return [
            sys.executable,
            str(script),
            role,
            str(tmp_path / "model"),
            json.dumps(own),
            str(out),
            str(memory),
            *extra,
        ]

    tp = max(
        producer_kwargs.get("tensor_parallel_size", 1),
        (consumer_kwargs or {}).get("tensor_parallel_size", 1),
    )
    producer_log = tmp_path / "producer.log"
    producer = subprocess.Popen(
        command("producer", producer_kwargs, produced, memory[0]),
        env={**env, "VLLM_NIXL_SIDE_CHANNEL_PORT": str(free_ports(tp))},
        stdout=producer_log.open("w"),
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.monotonic() + 600
        while not produced.exists():
            assert producer.poll() is None, producer_log.read_text()[-4000:]
            assert time.monotonic() < deadline, "no producer output"
            time.sleep(0.5)
        consumer = consumer_kwargs and subprocess.run(
            command("consumer", consumer_kwargs, consumed, memory[1], str(produced)),
            env={**env, "VLLM_NIXL_SIDE_CHANNEL_PORT": str(free_ports(tp))},
            timeout=600,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    finally:
        (tmp_path / "producer.json.done").touch()
        try:
            producer.wait(timeout=120)
        finally:
            producer.kill()
    c = json.loads(consumed.read_text()) if consumed.exists() else {}
    c["log"] = consumer.stdout if consumer else ""
    p = json.loads(produced.read_text())
    p["log"] = producer_log.read_text()
    released = tmp_path / "producer.json.released"
    p["released"] = (
        json.loads(released.read_text())["released"] if released.exists() else None
    )

    def logs(out, ranks):
        records = {}
        for rank in range(ranks):
            # `step_log_path`: the rank's suffix before the extension.
            path = Path(f"{out}" + (f".tp{rank}" if rank else "") + ".steps")
            records[rank] = (
                [json.loads(line) for line in path.read_text().splitlines()]
                if path.exists()
                else []
            )
        return records

    p["logs"] = logs(produced, producer_kwargs.get("tensor_parallel_size", 1))
    c["logs"] = logs(consumed, (consumer_kwargs or {}).get("tensor_parallel_size", 1))
    return p, c


def dcp_scheduler_hit(prompts, i, dcp, page=16):
    """vLLM's prefix hit for the `i`th request of `prompts` (run in order) on
    an instance of DCP `dcp`: the longest prefix shared with an earlier
    request, at most all its tokens but the last, credited per scheduler
    block (`page * dcp` tokens)."""
    ids, shared = prompts[i], 0
    for earlier in prompts[:i]:
        n = 0
        while n < min(len(ids), len(earlier)) and ids[n] == earlier[n]:
            n += 1
        shared = max(shared, n)
    return min(shared, len(ids) - 1) // (page * dcp) * (page * dcp)


def dcp_pair_expectation(rank, producer, consumer, prompt_len, page=16, hit=0):
    """What NIXL should do for consumer TP rank `rank` of a (TP, DCP) pair,
    from page positions alone: its sources as vLLM maps them
    (`TransferTopology.dcp_source_ranks`, `compute_tp_mapping`), the
    producer ranks it reads (those holding pages it pulls: a rank holds its
    scheduler blocks' pages, DCP rank r every DCP-th from r, allocation
    padding included; it pulls those past its prefix hit of `hit` tokens),
    and its payload (pages under the handoff), moved padding and untouched
    pages."""
    (p_tp, p_dcp), (d_tp, d_dcp) = producer, consumer
    d_rank = rank % d_dcp
    if p_dcp == 1:
        sources = [rank * p_tp // d_tp]
    elif d_dcp <= p_dcp:
        sources = [r for r in range(p_tp) if r % d_dcp == d_rank]
    else:
        sources = [d_rank % p_dcp]
    pages = -(-prompt_len // page)
    first = hit // (page * d_dcp)
    blocks = -(-prompt_len // (page * d_dcp))
    held = {k * d_dcp + d_rank for k in range(first, blocks)}
    remote_blocks = -(-prompt_len // (page * p_dcp))
    reads = {}
    for source in sources:
        theirs = {k * p_dcp + source % p_dcp for k in range(remote_blocks)}
        if held & theirs:
            reads[source] = held & theirs
    moved = set().union(*reads.values())
    payload = {g for g in held if g < pages}
    return {
        "sources": sources,
        "read_from": sorted(reads),
        "first": first,
        "payload": len(payload),
        "padding": len(moved - payload),
        "untouched": len(held - moved),
        "payload_moved": payload <= moved,
    }


def assert_dcp_pair(p, c, producer, consumer, prompts):
    """A DCP pair's run of `prompts` (a prompt length: one request of it), in
    order on both instances, as `dcp_pair_expectation` predicts each from
    page positions: every rank's geometry; each consumer rank's checks, one a
    request, ok, each pull starting past its prefix hit, its pages split as
    predicted, its READs exactly from the producer ranks holding its pages (a
    mapped source holding none only notified), its checked bytes its read
    ones; each request's prefix hit (`dcp_scheduler_hit`) checked on both
    instances, ok; every producer rank released by its readers'
    notifications (no lease expired, no notification after one)."""
    if isinstance(prompts, int):
        prompts = [[5] * prompts]
    assert c.get("tokens") == [2] * len(prompts), c["log"][-4000:]
    for role, side, (tp, dcp) in (("producer", p, producer), ("consumer", c, consumer)):
        assert [r["dcp_size"] for r in side["ranks"]] == [dcp] * tp, role
        assert [r["dcp_rank"] for r in side["ranks"]] == [r % dcp for r in range(tp)]
        for r in side["ranks"]:
            geometry = (
                None
                if dcp == 1
                else {
                    "size": dcp,
                    "rank": r["dcp_rank"],
                    "page_tokens": [16],
                    "scheduler_block_tokens": [16 * dcp],
                    "interleave": 16,
                }
            )
            assert r["dcp"] == geometry, role
    assert p["released"] is True
    assert "Releasing expired KV blocks" not in p["log"], p["log"][-4000:]
    for role, side, (tp, dcp) in (("producer", p, producer), ("consumer", c, consumer)):
        for rank in range(tp):
            records = side["logs"][rank]
            checks = [r["kv_check"] for r in records if "kv_check" in r]
            hits = [x for x in checks if x.get("kind") == "hit"]
            want = [
                dcp_scheduler_hit(prompts, i, dcp) // (16 * dcp)
                for i in range(len(prompts))
            ]
            assert all(h["ok"] for h in hits), (role, rank, hits)
            assert [h["blocks"] for h in hits] == [w for w in want if w], (
                role,
                rank,
                hits,
                want,
            )
    for rank, records in p["logs"].items():
        done = [
            req
            for r in records
            if "kv_events" in r
            for req in r["kv_events"].get("sends_done", [])
        ]
        assert len(done) == len(prompts), f"producer rank {rank} sends {done}"
        leases = [
            r["kv_transfers"]["lease"]
            for r in records
            if "lease" in r.get("kv_transfers", {})
        ]
        assert not leases, (rank, leases)
    for rank in range(consumer[0]):
        records = c["logs"][rank]
        checks = [
            r["kv_check"]
            for r in records
            if "kv_check" in r and r["kv_check"].get("kind") != "hit"
        ]
        assert len(checks) == len(prompts), checks
        loads = [
            r["kv_transfers"]["load"]
            for r in records
            if "load" in r.get("kv_transfers", {})
        ]
        reads = [each for load in loads for each in load["each"]]
        assert all(each[0] > 0 for each in reads), reads
        assert sum(x["bytes"] for x in checks) == sum(
            load["bytes"] for load in loads
        ), (checks, loads)
        read_from = []
        for i, (ids, check) in enumerate(zip(prompts, checks)):
            hit = dcp_scheduler_hit(prompts, i, consumer[1])
            want = dcp_pair_expectation(rank, producer, consumer, len(ids), hit=hit)
            assert want["payload_moved"], want
            read_from += want["read_from"]
            assert check["ok"], check
            if producer[1] == consumer[1] == 1:
                assert "dcp" not in check, check
                continue
            assert check["dcp"] == {
                "size": consumer[1],
                "rank": rank % consumer[1],
                "remote_size": producer[1],
                "remote_num_tokens": len(ids),
            }
            (group,) = check["groups"]
            assert group["first_logical_block"] == want["first"], (group, want)
            got = {k: group[f"{k}_blocks"] for k in ("payload", "padding", "untouched")}
            assert got == {k: want[k] for k in got}, (i, group, want)
        peers = sorted(each[5] for each in reads)
        assert peers == sorted(read_from), (read_from, reads)


@pytest.mark.parametrize(
    "producer_dcp, consumer_dcp",
    [(1, 2), (2, 1), (2, 2), (1, 1)],
    ids=["p1-d2", "p2-d1", "p2-d2", "p1-d1"],
)
@pytest.mark.parametrize("prompt_len", [64, 70, 10], ids=["even", "odd", "one-page"])
def test_nixl_peers_move_mla_pages_by_global_position_under_dcp(
    mla_model_dir, tmp_path, producer_dcp, consumer_dcp, prompt_len
):
    """DeepSeek-V3's latent between TP2 instances over NIXL, decode context
    parallelism on either side or both (each side's DCP 1 or its TP, as vLLM
    requires), as `assert_dcp_pair` predicts it from page positions: every
    rank's blocks hold the global pages of its DCP rank, checked against the
    producer's pattern of that page; the handoff's pages are payload, a later
    one padding NIXL moved (both sides holding it) or left; each consumer
    rank reads exactly the producer ranks holding its pages, a rank of none
    by the notify-only path; every producer rank is released by its readers.
    64 tokens are 4 pages of 16, 70 tokens 5 (an odd count), 10 tokens one."""
    with open(Path(mla_model_dir) / "config.json") as f:
        config = json.load(f)
    sides = [(2, producer_dcp), (2, consumer_dcp)]
    p, c = run_dcp_peers(
        config,
        *(
            {
                "tensor_parallel_size": tp,
                "decode_context_parallel_size": dcp,
                "prompt_len": prompt_len,
            }
            for tp, dcp in sides
        ),
        tmp_path,
    )
    assert_dcp_pair(p, c, *sides, prompt_len)


@pytest.fixture(scope="module")
def mla4_model_dir(tmp_path_factory):
    """The tiny DeepSeek-V3 with four attention heads: shardable to TP4."""
    directory = tmp_path_factory.mktemp("tiny-deepseek-v3-4-heads")
    config = {**DEEPSEEK_V3, "num_attention_heads": 4, "num_key_value_heads": 4}
    (directory / "config.json").write_text(json.dumps(config))
    return str(directory)


@pytest.mark.parametrize(
    "producer, consumer",
    [
        ((1, 1), (2, 2)),
        ((4, 1), (2, 2)),
        ((2, 1), (4, 4)),
        ((2, 2), (4, 4)),
        ((4, 4), (2, 2)),
        ((4, 4), (2, 1)),
        ((2, 2), (4, 1)),
        ((2, 2), (1, 1)),
    ],
    ids=[
        "p-tp1_d-tp2-dcp2",
        "p-tp4_d-tp2-dcp2",
        "p-tp2_d-tp4-dcp4",
        "p-tp2-dcp2_d-tp4-dcp4",
        "p-tp4-dcp4_d-tp2-dcp2",
        "p-tp4-dcp4_d-tp2",
        "p-tp2-dcp2_d-tp4",
        "p-tp2-dcp2_d-tp1",
    ],
)
@pytest.mark.parametrize("prompt_len", [70, 10], ids=["odd", "one-page"])
def test_nixl_peers_move_mla_pages_under_dcp_at_unequal_tp(
    mla4_model_dir, tmp_path, producer, consumer, prompt_len
):
    """Decode context parallelism over NIXL at unequal TP sizes, one pair for
    each branch of vLLM's mapping: a replicated producer of a smaller or a
    larger TP (its unchosen replicas only notified), a consumer finer than a
    replicated or a sharded producer, a producer finer than a sharded
    consumer, and replicated consumers reading 1, 2 or 4 shards; each as
    `assert_dcp_pair` predicts it from page positions."""
    with open(Path(mla4_model_dir) / "config.json") as f:
        config = json.load(f)
    p, c = run_dcp_peers(
        config,
        *(
            {
                "tensor_parallel_size": tp,
                "decode_context_parallel_size": dcp,
                "prompt_len": prompt_len,
            }
            for tp, dcp in (producer, consumer)
        ),
        tmp_path,
    )
    assert_dcp_pair(p, c, producer, consumer, prompt_len)


# Two requests sharing a prefix, run in order (distinct tokens): a 64-token
# prompt, all of it shared by a 70-token one, ends on a scheduler block of
# 16-token pages at DCP 1, 2 and 4; two 70-token prompts sharing 48 tokens
# end inside a DCP2 block (32 tokens credited) and a DCP4 one (none).
SHARED_ON_BLOCK = [list(range(1, 65)), list(range(1, 65)) + list(range(90, 96))]
SHARED_INSIDE_BLOCK = [
    list(range(1, 49)) + list(range(100, 122)),
    list(range(1, 49)) + list(range(60, 82)),
]


@pytest.mark.parametrize(
    "producer, consumer",
    [
        ((2, 1), (2, 2)),
        ((2, 2), (2, 1)),
        ((2, 2), (2, 2)),
        ((2, 1), (4, 4)),
        ((4, 4), (2, 2)),
    ],
    ids=[
        "p-dcp1_d-dcp2",
        "p-dcp2_d-dcp1",
        "p-dcp2_d-dcp2",
        "p-tp2_d-tp4-dcp4",
        "p-tp4-dcp4_d-tp2-dcp2",
    ],
)
@pytest.mark.parametrize(
    "prompts", [SHARED_ON_BLOCK, SHARED_INSIDE_BLOCK], ids=["on-block", "inside-block"]
)
def test_nixl_peers_move_mla_pages_under_dcp_with_prefix_caching(
    mla4_model_dir, tmp_path, producer, consumer, prompts
):
    """Prefix caching on both instances of a DCP pair over NIXL: the second
    request hits the first one's cached pages on each instance, credited per
    scheduler block (page x DCP tokens), and checked by content; the consumer
    pulls only the pages past its hit, NIXL offsetting each rank's slice by
    it, each page checked by its content (padding by its padding identity),
    as `assert_dcp_pair` predicts from page positions. The shared prefix on
    a block leaves decode rank 1 of a DCP2 consumer of a DCP1 producer only
    untouched padding to pull (its producer only notified), and moves that
    padding from a DCP2 producer."""
    with open(Path(mla4_model_dir) / "config.json") as f:
        config = json.load(f)
    p, c = run_dcp_peers(
        config,
        *(
            {
                "tensor_parallel_size": tp,
                "decode_context_parallel_size": dcp,
                "prompt_len": len(prompts[0]),
                "prompts": prompts,
                "enable_prefix_caching": True,
            }
            for tp, dcp in (producer, consumer)
        ),
        tmp_path,
    )
    assert_dcp_pair(p, c, producer, consumer, prompts)


def test_a_producer_released_by_its_lease_logs_the_expiry(mla_model_dir, tmp_path):
    """A producer whose reader never comes frees the request's blocks when
    its lease expires: a finished send, as a notified release logs too,
    beside the expiry (`lease`) that tells them apart."""
    with open(Path(mla_model_dir) / "config.json") as f:
        config = json.load(f)
    p, _ = run_dcp_peers(
        config,
        {
            "tensor_parallel_size": 2,
            "decode_context_parallel_size": 2,
            "prompt_len": 64,
            "kv_lease_duration": 2,
        },
        None,
        tmp_path,
    )
    assert p["released"] is True
    assert "Releasing expired KV blocks" in p["log"]
    for rank, records in p["logs"].items():
        events = [r.get("kv_events", {}) for r in records]
        assert any(e.get("sends_done") for e in events), rank
        leases = [
            r["kv_transfers"]["lease"]
            for r in records
            if "lease" in r.get("kv_transfers", {})
        ]
        assert sum(lease["expired"] for lease in leases) == 1, (rank, leases)


@pytest.mark.parametrize(
    "mode, producer_dcp, prompt_len",
    [("payload", 1, 70), ("untouched", 1, 70), ("padding", 2, 10)],
    ids=["payload", "untouched", "padding"],
)
def test_nixl_peers_dcp_checks_find_a_changed_page(
    mla_model_dir, tmp_path, mode, producer_dcp, prompt_len
):
    """A byte changed in a payload page after NIXL moved it fails that page by
    exactly one byte; a page NIXL left (past the handoff, on rank 1 of a DCP2
    consumer of 70 tokens, 5 pages: its page 5 is not the producer's to
    move) written into fails; a padding page NIXL moved (rank 1's page 1 of
    one, DCP2 on both sides) zeroed in every layer fails as moved, though it
    then holds what an untouched page would."""
    with open(Path(mla_model_dir) / "config.json") as f:
        config = json.load(f)
    p, c = run_dcp_peers(
        config,
        {
            "tensor_parallel_size": 2,
            "decode_context_parallel_size": producer_dcp,
            "prompt_len": prompt_len,
        },
        {
            "tensor_parallel_size": 2,
            "decode_context_parallel_size": 2,
            "prompt_len": prompt_len,
            "corrupt": [mode, 1],
        },
        tmp_path,
    )
    assert c.get("tokens") == [2], c["log"][-4000:]
    corrupted = [x for x in c["corrupted"] if x]
    assert len(corrupted) == 1 and corrupted[0][0] == mode, c["corrupted"]
    _, page, block = corrupted[0]
    (bad,) = [r["kv_check"] for r in c["logs"][1] if "kv_check" in r]
    (good,) = [r["kv_check"] for r in c["logs"][0] if "kv_check" in r]
    assert good["ok"] and not bad["ok"], (good, bad)
    assert {(m[1], m[2]) for m in bad["mismatched_blocks"]} >= {(page, block)}, bad
    if mode == "payload":
        assert bad["mismatched_bytes"] == 1, bad
    if mode == "padding":
        (group,) = bad["groups"]
        assert (group["padding_blocks"], group["untouched_blocks"]) == (1, 0), bad
        layers = {m[0] for m in bad["mismatched_blocks"]}
        assert len(layers) == min(group["layers"], 16), bad


@pytest.mark.parametrize(
    "producer_dcp, consumer_dcp, ep_side, check",
    [
        (1, 2, "producer", True),
        (1, 2, "producer", False),
        (2, 1, "consumer", True),
        (2, 1, "consumer", False),
    ],
    ids=[
        "p-dcp1-ep_d-dcp2-checks",
        "p-dcp1-ep_d-dcp2",
        "p-dcp2_d-dcp1-ep-checks",
        "p-dcp2_d-dcp1-ep",
    ],
)
def test_nixl_peers_refuse_expert_parallelism_at_the_dcp1_endpoint(
    mla_model_dir, tmp_path, producer_dcp, consumer_dcp, ep_side, check
):
    """Expert parallelism is off on both sides of a pair with decode context
    parallelism, including the endpoint of DCP 1, whose own startup has
    nothing to refuse: the consumer refuses at the handshake, before any
    READ, a producer's from the scope its NIXL metadata states, its own from
    its config, checks on or off."""
    with open(Path(mla_model_dir) / "config.json") as f:
        config = json.load(f)
    sides = {
        role: {
            "tensor_parallel_size": 2,
            "decode_context_parallel_size": dcp,
            "prompt_len": 64,
            "enable_expert_parallel": role == ep_side,
        }
        for role, dcp in (("producer", producer_dcp), ("consumer", consumer_dcp))
    }
    sides["consumer"]["check"] = check
    p, c = run_dcp_peers(config, sides["producer"], sides["consumer"], tmp_path)
    log = c["log"]
    assert "pair decode context parallelism" in log, log[-4000:]
    problem = "the peer's expert parallelism" if ep_side == "producer" else "expert"
    assert f"not with {problem}" in log, log[-4000:]
    loads = [
        r
        for records in c["logs"].values()
        for r in records
        if "load" in r.get("kv_transfers", {})
    ]
    assert not loads, loads


def dcp_engine_config(model, **kwargs):
    """A TP2 NIXL consumer's config with real transfers under simulated
    compute, `kwargs` over it."""
    from vllm.engine.arg_utils import EngineArgs

    return EngineArgs(
        **{
            "model": model,
            "skip_tokenizer_init": True,
            "dtype": "bfloat16",
            "max_model_len": 256,
            "block_size": 16,
            "enforce_eager": True,
            "tensor_parallel_size": 2,
            "enable_prefix_caching": False,
            "kv_cache_memory_bytes": 8 * 1024**2,
            "simulation_config": {"simulate_forward": True},
            "kv_transfer_config": {
                "kv_connector": "NixlConnector",
                "kv_role": "kv_consumer",
                "kv_buffer_device": "cpu",
            },
            **kwargs,
        }
    ).create_engine_config()


def test_dcp_pairs_tp_sizes_one_dividing_the_other(mla4_model_dir):
    """With decode context parallelism on either side, the consumer pairs a
    producer of a TP size dividing its own or a multiple of it (NIXL maps
    each DCP slice to the ranks holding it) and refuses any other, before
    any READ; without DCP the rule is the one of plain MLA."""
    from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import (
        simulated_tp_mismatch,
    )

    config = dcp_engine_config(mla4_model_dir, decode_context_parallel_size=2)
    for remote_tp, remote_dcp in ((1, 1), (2, 2), (4, 1), (4, 4), (8, 8)):
        assert (
            simulated_tp_mismatch(
                config, 2, remote_tp, nixl_consumer=True, remote_dcp_size=remote_dcp
            )
            is None
        ), (remote_tp, remote_dcp)
    for remote_tp, remote_dcp in ((3, 1), (3, 3), (5, 5)):
        refusal = simulated_tp_mismatch(
            config, 2, remote_tp, nixl_consumer=True, remote_dcp_size=remote_dcp
        )
        assert refusal is not None, (remote_tp, remote_dcp)
        assert "TP sizes one dividing the other" in refusal
        assert f"local TP 2 and remote TP {remote_tp}" in refusal


def test_dcp1_consumer_of_a_dcp_producer_refuses_data_and_expert_parallelism(
    mla_model_dir,
):
    """A consumer of DCP 1 (its startup admits data and expert parallelism)
    refuses a producer of DCP 2 for them at the handshake; a producer of
    DCP 1 it pairs as before."""
    from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import (
        simulated_tp_mismatch,
    )

    config = dcp_engine_config(
        mla_model_dir, data_parallel_size=2, enable_expert_parallel=True
    )
    refusal = simulated_tp_mismatch(config, 2, 2, nixl_consumer=True, remote_dcp_size=2)
    assert refusal is not None
    assert "data parallelism 2" in refusal and "expert parallelism" in refusal
    assert simulated_tp_mismatch(config, 2, 2, nixl_consumer=True) is None


def agent_metadata(**changes):
    """A NIXL peer's handshake metadata: one MLA region of 16-token blocks,
    no decode context parallelism, in the simulated scope."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlAgentMetadata,
    )

    return NixlAgentMetadata(
        **{
            "engine_id": "prefill",
            "agent_metadata": b"agent",
            "kv_caches_base_addr": [4096],
            "device_id": 0,
            "num_blocks": 8,
            "block_lens": [16 * 576 * 2],
            "block_strides": [16 * 576 * 2],
            "kv_cache_layout": "NHD",
            "block_size": 16,
            "ssm_sizes": (0, 0),
            "attn_backend_name": "CPU_MLA",
            "physical_blocks_per_logical_kv_block": 1,
            "simulated_scope": [],
            **changes,
        }
    )


@pytest.mark.parametrize(
    "local_dcp, local_page, peer, problem",
    [
        (2, (16, 1), {}, None),
        (2, (16, 1), {"block_size": 32}, "block size"),
        (2, (16, 2), {}, "kernel blocks a block"),
        (2, (16, 1), {"physical_blocks_per_logical_kv_block": 2}, "kernel blocks"),
        (1, (16, 1), {"dcp_size": 2, "block_size": 32}, "block size"),
        (2, (16, 1), {"simulated_scope": ["expert parallelism"]}, "the peer's expert"),
        (1, (16, 1), {"dcp_size": 2, "simulated_scope": None}, "no simulated scope"),
        (1, (16, 2), {"block_size": 32, "simulated_scope": None}, None),
    ],
    ids=[
        "dcp-pages",
        "dcp-block-size",
        "local-kernel-blocks",
        "remote-kernel-blocks",
        "remote-dcp-block-size",
        "peer-expert-parallelism",
        "peer-scope-unknown",
        "no-dcp",
    ],
)
def test_dcp_peer_refusal_of_real_handshake_metadata(
    mla_model_dir, local_dcp, local_page, peer, problem
):
    """The NIXL handshake's DCP guard (`dcp_peer_refusal`) on a peer's real
    metadata, this instance's real config: with DCP on either side it pairs
    only a peer of this instance's page, one kernel block each on both
    sides, in scope as its metadata states; without DCP any peer."""
    from vllm.v1.worker.simulated.kv_transfer import dcp_peer_refusal

    config = dcp_engine_config(mla_model_dir, decode_context_parallel_size=local_dcp)
    metadata = agent_metadata(**peer)
    refusal = dcp_peer_refusal(config, local_dcp, local_page, 1, metadata)
    if problem is None:
        assert refusal is None
    else:
        assert refusal is not None and problem in refusal, refusal


def test_dcp_peer_scope_survives_metadata_schema_evolution(mla_model_dir):
    """`simulated_scope` over MessagePack, as NIXL's handshake encodes its
    metadata: a payload of the schema without it decodes as None, which the
    DCP guard refuses (an empty scope it pairs, a nonempty one it refuses);
    the schema without it decodes a payload carrying it; DCP 1 on both sides
    pairs a peer of either schema."""
    import dataclasses

    import msgspec

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlAgentMetadata,
    )
    from vllm.v1.worker.simulated.kv_transfer import dcp_peer_refusal

    def spec(f):
        if f.default is not dataclasses.MISSING:
            return f.name, f.type, dataclasses.field(default=f.default)
        if f.default_factory is not dataclasses.MISSING:
            return f.name, f.type, dataclasses.field(default_factory=f.default_factory)
        return f.name, f.type

    old_fields = [
        f for f in dataclasses.fields(NixlAgentMetadata) if f.name != "simulated_scope"
    ]
    old_schema = dataclasses.make_dataclass(
        "NixlAgentMetadata", [spec(f) for f in old_fields]
    )
    new = agent_metadata(dcp_size=2, simulated_scope=["expert parallelism"])
    old = old_schema(**{f.name: getattr(new, f.name) for f in old_fields})
    encode = msgspec.msgpack.Encoder().encode

    read_old = msgspec.msgpack.Decoder(NixlAgentMetadata).decode(encode(old))
    assert read_old.simulated_scope is None
    assert read_old == dataclasses.replace(new, simulated_scope=None)
    read_new = msgspec.msgpack.Decoder(old_schema).decode(encode(new))
    assert read_new == old

    dcp2 = dcp_engine_config(mla_model_dir, decode_context_parallel_size=2)
    dcp1 = dcp_engine_config(mla_model_dir)
    decode = msgspec.msgpack.Decoder(NixlAgentMetadata).decode
    for scope, problem in (
        (None, "no simulated scope"),
        ([], None),
        (["expert parallelism"], "the peer's expert parallelism"),
    ):
        payload = encode(dataclasses.replace(new, simulated_scope=scope))
        refusal = dcp_peer_refusal(dcp2, 2, (16, 1), 2, decode(payload))
        assert (refusal is None) if problem is None else problem in refusal, refusal
    plain = dataclasses.replace(new, dcp_size=1)
    old_plain = old_schema(**{f.name: getattr(plain, f.name) for f in old_fields})
    assert dcp_peer_refusal(dcp1, 1, (16, 1), 1, decode(encode(old_plain))) is None


@pytest.mark.parametrize(
    "producer, consumer, check",
    [((32, 1), (16, 2), True), ((16, 2), (32, 1), False)],
    ids=["p-block32-dcp1_d-block16-dcp2-checks", "p-block16-dcp2_d-block32-dcp1"],
)
def test_nixl_peers_refuse_another_page_size_under_dcp(
    mla_model_dir, tmp_path, producer, consumer, check
):
    """With decode context parallelism on either side, a peer of another
    page size (block size) is refused at the consumer's handshake, before
    any READ, checks on or off."""
    with open(Path(mla_model_dir) / "config.json") as f:
        config = json.load(f)
    sides = [
        {
            "tensor_parallel_size": 2,
            "block_size": block,
            "decode_context_parallel_size": dcp,
            "prompt_len": 64,
        }
        for block, dcp in (producer, consumer)
    ]
    sides[1]["check"] = check
    p, c = run_dcp_peers(config, *sides, tmp_path)
    log = c["log"]
    assert "DCP requires matching P/D logical block sizes" in log, log[-4000:]
    assert f"kernel blocks a block ({producer[0]}, 1), not ({consumer[0]}, 1)" in log
    loads = [
        r
        for records in c["logs"].values()
        for r in records
        if "load" in r.get("kv_transfers", {})
    ]
    assert not loads, loads


@pytest.mark.parametrize(
    "kwargs, problem",
    [
        (
            {
                "kv_transfer_config": {
                    "kv_connector": "MooncakeConnector",
                    "kv_role": "kv_consumer",
                    "kv_buffer_device": "cpu",
                }
            },
            "the MooncakeConnector connector",
        ),
        (
            {
                "kv_transfer_config": {
                    "kv_connector": "NixlPushConnector",
                    "kv_role": "kv_consumer",
                    "kv_buffer_device": "cpu",
                }
            },
            "the NixlPushConnector connector",
        ),
    ],
    ids=["mooncake", "nixl-push"],
)
def test_real_transfers_with_dcp_refuse_other_connectors(
    mla_model_dir, kwargs, problem
):
    """Real transfers with decode context parallelism: NIXL's pull connector
    only; Mooncake's connector, which slices no page by DCP rank, and NIXL's
    push connector are refused."""
    from vllm.engine.arg_utils import EngineArgs

    with pytest.raises(ValueError, match=problem):
        EngineArgs(
            model=mla_model_dir,
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=256,
            block_size=16,
            enforce_eager=True,
            tensor_parallel_size=2,
            decode_context_parallel_size=2,
            kv_cache_memory_bytes=8 * 1024**2,
            simulation_config={"simulate_forward": True},
            **kwargs,
        ).create_engine_config()


@pytest.mark.parametrize(
    "config, layer",
    [(FALCON_H1, "0 (FalconH1ParallelHybrid)"), (ZAMBA2, "1 (Zamba2HybridLayer)")],
    ids=["falcon-h1", "zamba2"],
)
def test_real_mode_refuses_a_mixer_beside_attention_whatever_the_timing(
    config, layer, monkeypatch, tmp_path
):
    """Falcon-H1 runs attention and a Mamba2 mixer in each layer, Zamba2's
    hybrid layers a shared transformer block beside theirs: refused as built,
    under linear timing too: the refusal does not depend on the timing."""
    from vllm import LLM
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    connector = RecordingConnector.make(hma=True)
    monkeypatch.setattr(
        KVConnectorFactory, "get_connector_class", classmethod(lambda cls, c: connector)
    )
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    model_dir = tmp_path / config["model_type"]
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(config))
    message = rf"decoder layer {re.escape(layer)} has 1 mixers and attention"
    with pytest.raises(Exception, match=message):
        LLM(
            model=str(model_dir),
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=256,
            kv_cache_memory_bytes=8 * 1024**2,
            enable_prefix_caching=False,
            enforce_eager=True,
            simulation_config={
                "simulate_forward": True,
                "timing": "linear",
                "timing_args": {"fixed_us": 100},
            },
            kv_transfer_config={
                "kv_connector": "MooncakeConnector",
                "kv_role": "kv_producer",
                "kv_buffer_device": "cpu",
            },
        )


@pytest.mark.parametrize("block_size", [32, 16])
def test_real_mode_allocates_and_registers_cpu_kv_tensors(
    any_model_dir, monkeypatch, block_size
):
    """An in-process engine in real mode allocates real CPU KV tensors within
    the KV budget and registers them with the connector; a request then runs
    its simulated steps over them. Blocks may be as small as a GPU's (16),
    below what the CPU attention kernels need: simulated steps never run them."""
    from vllm import LLM, SamplingParams
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    connector = RecordingConnector.make()
    RecordingConnector.registered.clear()
    monkeypatch.setattr(
        KVConnectorFactory, "get_connector_class", classmethod(lambda cls, c: connector)
    )
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    budget = 8 * 1024**2
    llm = LLM(
        model=any_model_dir,
        skip_tokenizer_init=True,
        dtype="float32",
        max_model_len=256,
        block_size=block_size,
        kv_cache_memory_bytes=budget,
        enable_prefix_caching=False,
        enforce_eager=True,
        simulation_config={
            "simulate_forward": True,
            "timing": "linear",
            "timing_args": {"fixed_us": 100},
        },
        kv_transfer_config={
            "kv_connector": "NixlConnector",
            "kv_role": "kv_consumer",
            "kv_buffer_device": "cpu",
        },
    )
    try:
        assert len(RecordingConnector.registered) == 1
        caches = RecordingConnector.registered[0]
        # One cache per attention layer of the two-layer model.
        assert len(caches) == 2
        storages = {}
        for name, tensor in caches.items():
            assert tensor.device.type == "cpu" and not tensor.is_meta, name
            # [blocks, KV heads, block size, K and V], or MLA's [blocks, 1,
            # block size, latent]: the GPU's block geometry.
            assert tensor.shape[2] == block_size, (name, tuple(tensor.shape))
            assert tensor.numel() > 0 and tensor.data_ptr() != 0, name
            storage = tensor.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
        allocated = sum(storages.values())
        assert 0 < allocated <= budget
        # Real, writable memory: a pattern written through one view reads back.
        tensor = next(iter(caches.values()))
        tensor.fill_(3)
        assert float(tensor.sum()) == 3 * tensor.numel()
        tensor.zero_()

        output = llm.generate(
            [{"prompt_token_ids": [5] * 40}],
            SamplingParams(max_tokens=2, ignore_eos=True, detokenize=False),
            use_tqdm=False,
        )
        assert len(output[0].outputs[0].token_ids) == 2
    finally:
        del llm


@pytest.mark.parametrize("simulated_first", [False, True])
def test_mla_backend_choice_is_cached_per_mode(monkeypatch, simulated_first):
    """On an AMX host ordinary runs take AMX_MLA and simulations CPU_MLA,
    whichever selects first: the selector's cache keys on the mode."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.simulation import SimulationConfig
    from vllm.v1.attention.selector import _cached_get_attn_backend, get_attn_backend

    monkeypatch.setattr(torch.cpu, "_is_amx_tile_supported", lambda: True)
    configs = [
        (VllmConfig(), "AMX_MLA"),
        (
            VllmConfig(simulation_config=SimulationConfig(simulate_forward=True)),
            "CPU_MLA",
        ),
    ]
    if simulated_first:
        configs.reverse()
    _cached_get_attn_backend.cache_clear()
    try:
        for config, name in configs * 2:
            with set_current_vllm_config(config):
                backend = get_attn_backend(LATENT, torch.bfloat16, "auto", use_mla=True)
            assert backend.get_name() == name, config.simulation_config.simulate_forward
    finally:
        _cached_get_attn_backend.cache_clear()


def test_only_a_simulation_keeps_a_quantized_mla_cache_on_cpu():
    """The CPU MLA kernels read no quantized cache: an ordinary run still
    refuses one; a simulation, which runs no kernel, keeps the backend."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.simulation import SimulationConfig
    from vllm.v1.attention.selector import _cached_get_attn_backend, get_attn_backend

    _cached_get_attn_backend.cache_clear()
    try:
        for dtype in ("fp8", "fp8_e4m3"):
            with (
                set_current_vllm_config(VllmConfig()),
                pytest.raises(
                    ValueError, match="not supported by MLA attention on CPU"
                ),
            ):
                get_attn_backend(LATENT, torch.bfloat16, dtype, use_mla=True)
            simulated = VllmConfig(
                simulation_config=SimulationConfig(simulate_forward=True)
            )
            with set_current_vllm_config(simulated):
                backend = get_attn_backend(LATENT, torch.bfloat16, dtype, use_mla=True)
            assert backend.get_name() == "CPU_MLA"
    finally:
        _cached_get_attn_backend.cache_clear()


@pytest.mark.parametrize("amx", [True, False])
def test_mla_blocks_stay_whole_on_any_host(mla_model_dir, monkeypatch, tmp_path, amx):
    """Without AMX the CPU MLA kernel takes 16-token blocks only, with AMX
    multiples of 32: a simulation registers the latent in the blocks it asks
    for (64 tokens here) on either host, and logs their bytes."""
    from vllm import LLM, SamplingParams
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    connector = RecordingConnector.make()
    RecordingConnector.registered.clear()
    monkeypatch.setattr(
        KVConnectorFactory, "get_connector_class", classmethod(lambda cls, c: connector)
    )
    monkeypatch.setattr(torch.cpu, "_is_amx_tile_supported", lambda: amx)
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    log = tmp_path / "steps.jsonl"
    llm = LLM(
        model=mla_model_dir,
        skip_tokenizer_init=True,
        dtype="float32",
        max_model_len=256,
        block_size=64,
        kv_cache_memory_bytes=8 * 1024**2,
        enable_prefix_caching=False,
        enforce_eager=True,
        simulation_config={
            "simulate_forward": True,
            "timing": "linear",
            "timing_args": {"fixed_us": 100},
            "log_path": str(log),
        },
        kv_transfer_config={
            "kv_connector": "NixlConnector",
            "kv_role": "kv_consumer",
            "kv_buffer_device": "cpu",
        },
    )
    try:
        caches = RecordingConnector.registered[0]
        assert len(caches) == 2
        num_blocks = next(iter(caches.values())).shape[0]
        for name, tensor in caches.items():
            # [blocks, one latent "head", block size, latent].
            assert tuple(tensor.shape) == (num_blocks, 1, 64, LATENT), name
        llm.generate(
            [{"prompt_token_ids": [5] * 100}],
            SamplingParams(max_tokens=2, ignore_eos=True, detokenize=False),
            use_tqdm=False,
        )
    finally:
        del llm
    (layout,) = [r["kv_layout"] for r in log_records(log) if "kv_layout" in r]
    assert layout["shape"] == [num_blocks, 1, 64, LATENT]
    assert layout["block_bytes"] == 64 * LATENT * 4  # float32
    assert layout["bytes"] == 2 * num_blocks * 64 * LATENT * 4


@pytest.mark.parametrize("real", [True, False])
def test_runner_uses_native_kv_tensors_only_in_real_mode(monkeypatch, real):
    """Real KV transfers allocate and register KV tensors, zero new blocks and
    apply copy-on-write through the native runner; without them none is done."""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.simulated.model_runner import SimulatedModelRunner

    calls = []
    for name in (
        "initialize_kv_cache_tensors",
        "_init_kv_zero_meta",
        "_apply_kv_cache_memory_updates",
    ):
        monkeypatch.setattr(
            GPUModelRunner,
            name,
            lambda self, *args, _name=name, **kwargs: calls.append(_name),
        )
    from vllm.config import VllmConfig

    runner = object.__new__(SimulatedModelRunner)
    runner._real_kv_transfer = real
    runner.vllm_config = VllmConfig()
    runner.kv_cache_config = type(
        "Config", (), {"kv_cache_groups": [], "num_blocks": 0}
    )
    runner.kv_caches = []
    runner.device = "cpu"
    runner.initialize_kv_cache_tensors(
        is_profiling=False, kv_cache_allocation_context=None
    )
    runner._init_kv_zero_meta()
    runner._apply_kv_cache_memory_updates(None)
    if real:
        assert calls == [
            "initialize_kv_cache_tensors",
            "_init_kv_zero_meta",
            "_apply_kv_cache_memory_updates",
        ]
    else:
        assert calls == [] and runner.kv_caches == []


# The CPU platform spawns its workers: a test's monkeypatch never reaches them.
# This sitecustomize, on their PYTHONPATH, makes the connector factory build
# the stand-in that VLLM_SIM_TEST_CONNECTOR names (a function and its
# arguments), imported once a worker first asks for its connector.
SITECUSTOMIZE = """
import json, os

_spec = os.environ.get("VLLM_SIM_TEST_CONNECTOR")
if _spec:
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    _made = {}

    def _get_connector_class(cls, config):
        if "class" not in _made:
            import importlib

            target, *args = json.loads(_spec)
            module, _, name = target.rpartition(".")
            _made["class"] = getattr(importlib.import_module(module), name)(*args)
        return _made["class"]

    KVConnectorFactory.get_connector_class = classmethod(_get_connector_class)
"""


@pytest.fixture
def stand_in_connector(monkeypatch, tmp_path):
    """Make this process and the spawned workers build a stand-in connector:
    a module-level function of this file and its arguments."""
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    def install(function, *args):
        site = tmp_path / "site"
        site.mkdir()
        (site / "sitecustomize.py").write_text(SITECUSTOMIZE)
        # The repository root too: a served engine's processes do not start
        # in it, yet import the stand-in from this module.
        root = str(Path(__file__).resolve().parents[4])
        monkeypatch.setenv(
            "PYTHONPATH",
            os.pathsep.join(
                [str(site), root, *filter(None, [os.environ.get("PYTHONPATH")])]
            ),
        )
        monkeypatch.setenv(
            "VLLM_SIM_TEST_CONNECTOR",
            json.dumps([f"{__name__}.{function.__name__}", *args]),
        )
        connector = function(*args)
        monkeypatch.setattr(
            KVConnectorFactory,
            "get_connector_class",
            classmethod(lambda cls, c: connector),
        )

    return install


def recording_connector():
    return RecordingConnector.make()


def slow_rank_connector(directory):
    return SlowRankConnector.make(directory)


def log_records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize("model", ["model_dir", "mla_model_dir"])
def test_tensor_parallel_ranks_register_and_log_their_own_kv(
    model, request, monkeypatch, tmp_path, stand_in_connector
):
    """On 2 ranks each worker registers its own KV heads (1 of the model's 2),
    or the whole MLA latent, which every rank holds; logs them in its own
    step log and serves TENT's metrics on its own port."""
    from vllm import LLM, SamplingParams

    model_dir = request.getfixturevalue(model)

    stand_in_connector(recording_connector)
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("TENT_METRICS_HTTP_PORT", "9100")
    monkeypatch.delenv("VLLM_SIM_TENT_METRICS_BASE_PORT", raising=False)
    log = tmp_path / "steps.jsonl"
    llm = LLM(
        model=model_dir,
        skip_tokenizer_init=True,
        dtype="float32",
        max_model_len=256,
        block_size=32,
        kv_cache_memory_bytes=8 * 1024**2,
        enable_prefix_caching=False,
        enforce_eager=True,
        tensor_parallel_size=2,
        simulation_config={
            "simulate_forward": True,
            "kv_pattern_fill": True,
            "timing": "linear",
            "timing_args": {"fixed_us": 100},
            "log_path": str(log),
        },
        kv_transfer_config={
            "kv_connector": "MooncakeConnector",
            "kv_role": "kv_producer",
            "kv_buffer_device": "cpu",
        },
    )
    try:
        llm.generate(
            [{"prompt_token_ids": [5] * 70}],
            SamplingParams(max_tokens=1, ignore_eos=True, detokenize=False),
            use_tqdm=False,
        )
    finally:
        del llm
    for rank, path in ((0, log), (1, tmp_path / "steps.tp1.jsonl")):
        records = log_records(path)
        (layout,) = [r["kv_layout"] for r in records if "kv_layout" in r]
        assert (layout["tp_rank"], layout["tp_size"]) == (rank, 2)
        assert layout["tent_metrics_port"] == str(9100 + rank)
        if model == "mla_model_dir":
            # [blocks, 1, block size, latent]: not split across ranks.
            assert layout["shape"][1:] == [1, 32, LATENT], layout
            assert layout["block_bytes"] == 32 * LATENT * 4
        else:
            # [blocks, KV heads, block size, K and V]: 1 of the model's 2 heads.
            assert layout["shape"][1] == 1, layout
        assert any("step" in r for r in records)


def test_dp_attention_ranks_log_their_own_kv_apart_from_the_joint_steps(
    moe_model_dir, tmp_path, stand_in_connector
):
    """Served with DP=2 and EP in real mode, each DP rank logs its own KV
    records under its global DP rank (DP rank 1 into `steps.dp1.jsonl`);
    only DP rank 0's log holds the timing record and the joint steps, which
    keep the request's DP rank."""
    import requests

    from tests.utils import RemoteOpenAIServer

    stand_in_connector(recording_connector)
    log = tmp_path / "steps.jsonl"
    simulation = {
        "kv_pattern_fill": True,
        "timing": "linear",
        "timing_args": {"fixed_us": 100},
        "log_path": str(log),
    }
    kv_transfer = {
        "kv_connector": "MooncakeConnector",
        "kv_role": "kv_producer",
        "kv_buffer_device": "cpu",
    }
    args = [
        "--skip-tokenizer-init",
        "--dtype", "float32",
        "--max-model-len", "256",
        "--block-size", "32",
        "--kv-cache-memory-bytes", str(8 * 1024**2),
        "--no-enable-prefix-caching",
        "--enforce-eager",
        "--data-parallel-size", "2",
        "--enable-expert-parallel",
        "--simulate-forward",
        "--simulation-config", json.dumps(simulation),
        "--kv-transfer-config", json.dumps(kv_transfer),
    ]  # fmt: skip
    with RemoteOpenAIServer(moe_model_dir, args, max_wait_seconds=600) as server:
        response = requests.post(
            server.url_for("v1/completions"),
            json={
                "model": moe_model_dir,
                "prompt": [5] * 70,
                "max_tokens": 1,
                "ignore_eos": True,
            },
            headers={"X-data-parallel-rank": "1"},
            timeout=120,
        )
        response.raise_for_status()
    joint, own = log_records(log), log_records(tmp_path / "steps.dp1.jsonl")
    for records, rank in ((joint, 0), (own, 1)):
        (layout,) = [r["kv_layout"] for r in records if "kv_layout" in r]
        assert (layout["dp_rank"], layout["dp_local_rank"]) == (rank, rank)
    # The request ran on DP rank 1: its KV events are in its own log.
    assert any("kv_events" in r for r in own)
    assert not any("kv_events" in r for r in joint)
    assert not any("step" in r or "timing" in r for r in own)
    assert sum("timing" in r for r in joint) == 1
    steps = [r for r in joint if "step" in r]
    assert steps
    assert all(q["dp_rank"] == 1 for s in steps for q in s["step"]["requests"])


class SlowRankConnector:
    """Stands in for a consumer's connector: every request's KV but its last
    token loads asynchronously, and TP rank r reports a load finished at its
    (1 + 5 r)-th poll, writing when into `<directory>/rank<r>`."""

    @classmethod
    def make(cls, directory):
        from vllm.distributed.kv_transfer.kv_connector.v1.base import (
            KVConnectorBase_V1,
        )

        class Connector(KVConnectorBase_V1):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.to_load, self.matched, self.polls = [], set(), {}

            def get_num_new_matched_tokens(self, request, num_computed_tokens):
                if request.request_id in self.matched:
                    return 0, False
                self.matched.add(request.request_id)
                return request.num_prompt_tokens - 1 - num_computed_tokens, True

            def update_state_after_alloc(self, request, blocks, num_external_tokens):
                if num_external_tokens:
                    self.to_load.append(request.request_id)

            def build_connector_meta(self, scheduler_output):
                loads, self.to_load = self.to_load, []
                return stand_in_metadata(loads)

            def register_kv_caches(self, kv_caches):
                pass

            def start_load_kv(self, forward_context, **kwargs):
                for req_id in self._get_connector_metadata().loads:
                    self.polls.setdefault(req_id, 0)

            def get_finished(self, finished_req_ids):
                from vllm.distributed.parallel_state import get_tp_group

                rank = get_tp_group().rank_in_group
                done = set()
                for req_id in list(self.polls):
                    self.polls[req_id] += 1
                    if self.polls[req_id] >= 1 + 5 * rank:
                        del self.polls[req_id]
                        done.add(req_id)
                        with open(f"{directory}/rank{rank}", "a") as f:
                            f.write(
                                json.dumps({"req_id": req_id, "t": time.monotonic()})
                                + "\n"
                            )
                return None, done or None

            def wait_for_layer_load(self, layer_name):
                pass

            def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
                pass

            def wait_for_save(self):
                pass

        return Connector


def test_a_slower_rank_holds_the_request_until_its_load_finishes(
    model_dir, monkeypatch, tmp_path, stand_in_connector
):
    """Decode resumes a request only once every rank's load finished: the
    executor aggregates the ranks' reports (rank 1 reports 5 polls later)."""
    from vllm import LLM, SamplingParams

    stand_in_connector(slow_rank_connector, str(tmp_path))
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    log = tmp_path / "steps.jsonl"
    llm = LLM(
        model=model_dir,
        skip_tokenizer_init=True,
        dtype="float32",
        max_model_len=256,
        block_size=32,
        kv_cache_memory_bytes=8 * 1024**2,
        enable_prefix_caching=False,
        enforce_eager=True,
        tensor_parallel_size=2,
        simulation_config={
            "simulate_forward": True,
            "timing": "linear",
            "timing_args": {"fixed_us": 2000},
            "log_path": str(log),
        },
        kv_transfer_config={
            "kv_connector": "MooncakeConnector",
            "kv_role": "kv_consumer",
            "kv_buffer_device": "cpu",
        },
    )
    try:
        (output,) = llm.generate(
            [{"prompt_token_ids": [5] * 64}],
            SamplingParams(max_tokens=2, ignore_eos=True, detokenize=False),
            use_tqdm=False,
        )
        assert len(output.outputs[0].token_ids) == 2
    finally:
        del llm
    (rank0,) = log_records(tmp_path / "rank0")
    (rank1,) = log_records(tmp_path / "rank1")
    assert rank0["t"] < rank1["t"]
    # The request's first step on decode: only its last prompt token.
    first = next(
        r
        for r in log_records(log)
        if "step" in r
        and any(q["num_computed_tokens"] == 63 for q in r["step"]["requests"])
    )
    assert first["t_start"] >= rank1["t"]


@pytest.mark.parametrize("dp_local_size", [2, 1])
@pytest.mark.parametrize(
    "dp_local_rank, tp_rank, port",
    [(0, 0, 9100), (0, 1, 9101), (1, 0, 9102), (1, 1, 9103)],
)
def test_dp_ranks_on_a_host_serve_tent_metrics_on_their_own_ports(
    monkeypatch, dp_local_size, dp_local_rank, tp_rank, port
):
    """Two DP engines of TP=2 on one host: four transfer engines, four ports,
    whether served together or launched one by one (local size 1, keeping
    their local ranks)."""
    from vllm.distributed import parallel_state
    from vllm.v1.worker.simulated import worker

    for name in (
        "TENT_METRICS_HTTP_PORT",
        "VLLM_SIM_TENT_METRICS_BASE_PORT",
        "MC_TENT_CONF",
    ):
        monkeypatch.delenv(name, raising=False)
    group = SimpleNamespace(rank_in_group=tp_rank, world_size=2)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: group)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_rank_local=dp_local_rank,
            data_parallel_size_local=dp_local_size,
        )
    )
    worker._rank_tent_metrics_port(config)
    assert os.environ["TENT_METRICS_HTTP_PORT"] == str(port)


@pytest.mark.parametrize(
    "supervised_rank, tp_rank, port",
    [(0, 0, 9100), (0, 1, 9101), (1, 0, 9102), (1, 1, 9103)],
)
def test_supervised_dp_servers_on_a_host_serve_tent_metrics_on_their_own_ports(
    monkeypatch, supervised_rank, tp_rank, port
):
    """The same two DP engines of TP=2, a server each under the multi-port
    external-LB supervisor: every server's own local rank is 0, its place on
    the host is the supervisor's."""
    from vllm.distributed import parallel_state
    from vllm.v1.worker.simulated import worker

    for name in (
        "TENT_METRICS_HTTP_PORT",
        "VLLM_SIM_TENT_METRICS_BASE_PORT",
        "MC_TENT_CONF",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("VLLM_DP_SUPERVISED_RANK_LOCAL", str(supervised_rank))
    monkeypatch.setenv("VLLM_DP_SUPERVISED_SIZE_LOCAL", "2")
    group = SimpleNamespace(rank_in_group=tp_rank, world_size=2)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: group)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=2,
            data_parallel_rank_local=0,
            data_parallel_size_local=1,
            data_parallel_external_lb=True,
        )
    )
    worker._rank_tent_metrics_port(config)
    assert os.environ["TENT_METRICS_HTTP_PORT"] == str(port)


@pytest.mark.parametrize(
    "env, conf, rank, port, conf_port",
    [
        ({}, None, 1, 9101, None),  # TENT's default port
        ({"TENT_METRICS_HTTP_PORT": "9200"}, None, 1, 9201, None),
        ({}, "inline", 1, 9301, 9301),  # MC_TENT_CONF's metrics/http_port wins
        ({"TENT_METRICS_HTTP_PORT": "9200"}, "file", 1, 9301, 9301),
        ({}, "flat", 1, 9401, 9401),  # TENT's flat-key fallback
        ({}, "both", 1, 9301, 9301),  # the nested path before the flat key
        ({}, None, 0, 9100, None),
    ],
)
def test_each_rank_serves_tent_metrics_on_its_own_port(
    monkeypatch, tmp_path, env, conf, rank, port, conf_port
):
    from vllm.distributed import parallel_state
    from vllm.v1.worker.simulated import worker

    for name in (
        "TENT_METRICS_HTTP_PORT",
        "VLLM_SIM_TENT_METRICS_BASE_PORT",
        "MC_TENT_CONF",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    tent = {"transports": {"hp_tcp": {"enable": True}}, "metrics": {"http_port": 9300}}
    flat = {"transports": tent["transports"], "metrics/http_port": 9400}
    if conf == "inline":
        monkeypatch.setenv("MC_TENT_CONF", json.dumps(tent))
    elif conf == "flat":
        monkeypatch.setenv("MC_TENT_CONF", json.dumps(flat))
    elif conf == "both":
        monkeypatch.setenv("MC_TENT_CONF", json.dumps({**tent, **flat}))
    elif conf == "file":
        (tmp_path / "tent.json").write_text(json.dumps(tent))
        monkeypatch.setenv("MC_TENT_CONF", str(tmp_path / "tent.json"))
    group = SimpleNamespace(rank_in_group=rank, world_size=2)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: group)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_rank_local=None, data_parallel_size_local=1
        )
    )

    # A second initialization (a restarted connector) keeps the port.
    for _ in range(2):
        worker._rank_tent_metrics_port(config)
        assert os.environ["TENT_METRICS_HTTP_PORT"] == str(port)
        if conf_port is not None:
            resolved = json.loads(os.environ["MC_TENT_CONF"])
            if conf == "flat":
                assert resolved["metrics/http_port"] == conf_port
            else:
                assert resolved["metrics"]["http_port"] == conf_port
            if conf == "both":
                assert resolved["metrics/http_port"] == 9400  # TENT ignores it
            assert resolved["transports"] == tent["transports"]


def test_nixl_two_attention_groups_are_seeded_by_their_global_heads(
    gpt_oss_model_dir, monkeypatch
):
    """The runner's own selection for the tiny gpt-oss's two attention groups
    over NIXL (sliding and full layers of 2 KV heads): its filler is
    head-aware (`heads` the rank's global heads), so each selected span is
    its heads' slabs, the same bytes on any TP size, not the rank's pattern;
    a checker over that selection accepts a read of them and fails a flipped
    byte."""
    from vllm import LLM, SamplingParams
    from vllm.distributed.kv_transfer import get_kv_transfer_group
    from vllm.v1.worker.simulated.kv_pattern import (
        NativeChecker,
        NativeFiller,
        _stream,
        get_base_request_id,
        pattern,
    )

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_HOST_IP", "127.0.0.1")
    monkeypatch.setenv("NIXL_MOONCAKE_IP_ADDR", "127.0.0.1")
    llm = LLM(
        model=gpt_oss_model_dir,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=256,
        kv_cache_memory_bytes=8 * 1024**2,
        max_num_batched_tokens=64,
        enable_prefix_caching=False,
        enforce_eager=True,
        simulation_config={
            "simulate_forward": True,
            "kv_pattern_fill": True,
            "timing": "linear",
            "timing_args": {"fixed_us": 100},
        },
        kv_transfer_config={
            "kv_connector": "NixlConnector",
            "kv_role": "kv_producer",
            "kv_buffer_device": "cpu",
            "kv_connector_extra_config": {"backends": ["Mooncake"]},
        },
    )
    llm.generate(
        [{"prompt_token_ids": [5] * 100}],
        SamplingParams(max_tokens=1, ignore_eos=True, detokenize=False),
        use_tqdm=False,
    )
    engine = llm.llm_engine.engine_core.engine_core
    runner = engine.model_executor.driver_worker.worker.model_runner
    groups = engine.scheduler.kv_cache_config.kv_cache_groups
    worker = get_kv_transfer_group().connector_worker
    filler = runner._kv_filler
    assert isinstance(filler, NativeFiller)
    assert filler.heads == ((0, 1),) * len(groups)
    s = filler.selection
    free = iter(range(2, worker.num_blocks))
    source = [[next(free), next(free)] for _ in groups]
    target = [[next(free), next(free)] for _ in groups]
    filler._extend("cmpl-a-0", source, replace=True)
    base = get_base_request_id("cmpl-a-0")
    for index, blocks in enumerate(source):
        for row, block, place in s.select(index, blocks):
            view = s.rows[row].view
            size = view.shape[1]
            want = torch.cat(
                [
                    _stream(f"{base}|h{head}|{s.name(index, row)}|{place}", size // 2)
                    for head in (0, 1)
                ]
            )
            assert torch.equal(view[block], want)
            assert not torch.equal(
                view[block], pattern("cmpl-a-0", s.name(index, row), place, size, 0)
            )

    # A read of them (what NIXL posts: every group's target blocks) checks.
    checker = NativeChecker(s, heads=filler.heads)

    def read(corrupt=False):
        checker.expect("cmpl-b-0", "cmpl-a-0", [0] * len(groups), target)
        ids = [
            int(d) for d in worker._compute_desc_ids(
                target, worker.num_blocks, None, 1, pairs=s.pairs
            )
        ]
        checker.posted["cmpl-a-0"] = ids
        checker.reads["cmpl-a-0"] = [ids]
        for index in range(len(groups)):
            for (row, src, _), (_, dst, _) in zip(
                s.select(index, source[index]), s.select(index, target[index])
            ):
                s.rows[row].view[dst] = s.rows[row].view[src]
        if corrupt:
            s.rows[0].view[target[0][0], 0] ^= 1
        return checker._compare("cmpl-b-0", checker.pending.pop("cmpl-b-0"))

    result = read()
    assert result["ok"]
    # What the harness requires of every transfer check's groups.
    assert all(
        g["pattern"] == "head-v1" and g["global_heads"] == [0, 1]
        for g in result["groups"]
    ) and len(result["groups"]) == len(groups)
    assert not read(corrupt=True)["ok"]


@pytest.mark.parametrize("fill", [True, False], ids=["patterned", "unpatterned"])
def test_nixl_attention_groups_take_a_peer_of_another_tp_size(
    gpt_oss_model_dir, monkeypatch, fill
):
    """The hybrid-state guard (a peer's conv/SSM sizes and block lengths must
    equal ours) is not installed on attention-only groups, with byte patterns
    on or off: a peer whose blocks are twice as long (another TP size) is
    not refused by it. The hybrid's refusal is kept in both modes
    (test_nixl_peers_of_other_mtp_depths_are_refused_before_a_read)."""
    from types import SimpleNamespace

    from vllm import LLM
    from vllm.distributed.kv_transfer import get_kv_transfer_group

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_HOST_IP", "127.0.0.1")
    monkeypatch.setenv("NIXL_MOONCAKE_IP_ADDR", "127.0.0.1")
    llm = LLM(  # kept: its engine owns the transfer group
        model=gpt_oss_model_dir,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=256,
        kv_cache_memory_bytes=8 * 1024**2,
        max_num_batched_tokens=64,
        enable_prefix_caching=False,
        enforce_eager=True,
        simulation_config={
            "simulate_forward": True,
            **({"kv_pattern_fill": True} if fill else {}),
            "timing": "linear",
            "timing_args": {"fixed_us": 100},
        },
        kv_transfer_config={
            "kv_connector": "NixlConnector",
            "kv_role": "kv_producer",
            "kv_buffer_device": "cpu",
            "kv_connector_extra_config": {"backends": ["Mooncake"]},
        },
    )
    worker = get_kv_transfer_group().connector_worker
    peer = SimpleNamespace(
        ssm_sizes=tuple(worker._mamba_ssm_size),
        block_lens=[2 * n for n in worker.block_len_per_layer],
    )
    try:
        worker.add_remote_agent(peer)
    except Exception as e:  # the stand-in peer fails NIXL's own checks, not ours
        assert "holds its states otherwise" not in str(e)
    assert llm is not None


# The published Nemotron-3-Nano, the one AISimulate's bundled configs carry
# (the issue-3 model, BF16): 52 layers of the hybrid pattern, 32 attention
# heads over 2 KV heads of head_dim 128, a Mamba2 mixer of 64 heads of 64
# over 8 groups of a 128-wide state, a 4-wide conv, the state FP32.
NEMOTRON_3_NANO_AISIMULATE = {
    "timing": "aisimulate",
    "timing_args": {
        "gpu": "h100",
        "target_model": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
    },
}

_NEMOTRON_3_NANO_CONFIG = None


def nemotron_3_nano_config():
    """The published Nemotron-3-Nano configuration, from AISimulate's
    bundled configs (the one its timing provider compares against)."""
    global _NEMOTRON_3_NANO_CONFIG
    if _NEMOTRON_3_NANO_CONFIG is None:
        import aisim_core

        path = os.path.join(
            os.path.dirname(aisim_core.__file__),
            "model_configs",
            "nvidia--NVIDIA-Nemotron-3-Nano-30B-A3B-BF16_config.json",
        )
        with open(path) as f:
            _NEMOTRON_3_NANO_CONFIG = json.load(f)
    return _NEMOTRON_3_NANO_CONFIG


@pytest.fixture(scope="module")
def nemotron_3_nano_model_dir(tmp_path_factory):
    directory = tmp_path_factory.mktemp("nemotron-3-nano")
    if not REAL:
        pytest.skip("the published Nemotron-3-Nano config comes from AISimulate")
    (directory / "config.json").write_text(json.dumps(nemotron_3_nano_config()))
    return str(directory)


@pytest.fixture(scope="module")
def nemotron_3_nano_attention_block_sizes(nemotron_3_nano_model_dir, tmp_path_factory):
    """The published Nemotron-3-Nano's attention blocks at real
    initialization (AISimulate prices it, the platform aligns the hybrid):
    the automatic sizes, and what an explicit 1,088 becomes at each TP."""
    import subprocess
    import sys

    work = tmp_path_factory.mktemp("nemotron-3-nano-sizes")
    script = work / "sizes.py"
    script.write_text(ENGINE_BLOCK_SIZES)
    env = {
        **os.environ,
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_HOST_IP": "127.0.0.1",
        "GLOO_SOCKET_IFNAME": "lo",
        "VLLM_SSM_CONV_STATE_LAYOUT": "DS",
    }
    out = {}
    for tp in (1, 2, 4, 8):
        for asked in ("auto", "1088"):
            result = work / f"sizes-{tp}-{asked}.json"
            done = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    nemotron_3_nano_model_dir,
                    str(tp),
                    asked,
                    str(result),
                    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
                    "{}",
                ],
                env=env,
                timeout=900,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            assert done.returncode == 0, done.stdout[-4000:]
            out[(tp, asked)] = json.loads(result.read_text())
    return out


@pytest.mark.parametrize(
    "tp,asked,want",
    [
        (1, "auto", 2112),
        (2, "auto", 2112),
        (4, "auto", 1088),
        (8, "auto", 576),
        (1, "1088", 2176),
        (2, "1088", 2176),
        (4, "1088", 1088),
        (8, "1088", 1088),
    ],
    ids=[
        "tp1-auto",
        "tp2-auto",
        "tp4-auto",
        "tp8-auto",
        "tp1-1088",
        "tp2-1088",
        "tp4-1088",
        "tp8-1088",
    ],
)
def test_nemotron_3_nano_picks_its_attention_block_sizes(
    nemotron_3_nano_attention_block_sizes, tp, asked, want
):
    """The published Nemotron-3-Nano's attention blocks at real
    initialization: automatic 2,112 at TP 1 and 2, 1,088 at TP 4 and 576 at
    TP 8 (the automatic page must reach the rank's state page). An
    explicit 1,088 becomes the alignment's own base, so it is kept where
    one such page already covers the state (TP 4 and 8) and doubles to
    2,176 at TP 1 and 2, where it does not."""
    assert nemotron_3_nano_attention_block_sizes[(tp, asked)] == want


@pytest.mark.parametrize("dirty", [False, True], ids=["clean", "dirty"])
def test_nixl_peers_pair_nemotron_3_nano_from_prefill_tp8_to_decode_tp4_at_1088(
    tmp_path, dirty
):
    """The round's Nemotron-3-Nano candidate over real NIXL: prefill TP 8
    (544-token attention blocks, what a block size of 32 is aligned to) to
    decode TP 4 reading 1,088 (each consumer block two producer blocks,
    block-size ratio 2). A 1,500-token prompt leaves the second consumer
    block's last producer sub-block uncovered; NIXL zeroes it, the states
    arrive 1:1 (padded past the producer's page), and every consumer rank's
    byte check passes. With `dirty`, one payload byte of rank 0's first
    attention page is changed after the READ, and only that rank's check
    fails, by exactly one byte."""
    if not REAL:
        pytest.skip("the published Nemotron-3-Nano config comes from AISimulate")
    consumer = {
        "tensor_parallel_size": 4,
        "block_size": 1088,
        "max_model_len": 2600,
        "prompt_len": 1500,
        **NEMOTRON_3_NANO_AISIMULATE,
    }
    if dirty:
        consumer["corrupt"] = ["payload", 0]
    p, c = run_dcp_peers(
        nemotron_3_nano_config(),
        {
            "tensor_parallel_size": 8,
            "block_size": 32,
            "max_model_len": 2600,
            "prompt_len": 1500,
            **NEMOTRON_3_NANO_AISIMULATE,
        },
        consumer,
        tmp_path,
        memory=(1 << 30, 1 << 30),
    )
    assert (len(p["ranks"]), len(c["ranks"])) == (8, 4)
    assert p["released"], p["log"][-4000:]
    assert c["tokens"] == [2], c["log"][-4000:]
    corrupted = [mark for mark in c["corrupted"] if mark]
    assert [mark[0] for mark in corrupted] == (["payload"] if dirty else []), c["log"][
        -6000:
    ]
    for rank in range(4):
        (check,) = [r["kv_check"] for r in c["logs"][rank] if "kv_check" in r]
        assert check["ok"] == (not dirty or rank != 0), check
        assert check["coverage"]["problems"] == [], check["coverage"]
        assert check["bytes"] == 18955264, check["bytes"]
        assert check["mismatched_bytes"] == (0 if not dirty or rank != 0 else 1), check
        assert [g["pattern"] for g in check["groups"]] == (
            ["state-v1"] * 4 + ["head-v1"]
        )
        for state, padding in zip(
            check["groups"][:4], (141312, 141312, 141312, 117760)
        ):
            assert (state["zeroed_bytes"], state["padding_bytes"]) == (0, padding)
        (attention,) = [g for g in check["groups"] if g["pattern"] == "head-v1"]
        assert (attention["blocks"], attention["block_size_ratio"]) == (2, 2)
        assert attention["zeroed_bytes"] == 1671168, attention
        assert attention["mismatched_bytes"] == (0 if not dirty or rank != 0 else 1), (
            attention
        )


def test_nixl_peers_pair_qwen3_5_27b_from_prefill_tp4_to_decode_tp8_at_1600(
    tmp_path,
):
    """The round's Qwen3.5-27B candidate, a consumer with more ranks than its
    producer: prefill TP 4 (800-token attention blocks) to decode TP 8
    reading 1,600 (ratio 2, one KV head a rank, the gated delta-net states
    from the producer each span overlaps). A 1,900-token prompt leaves the
    second consumer block's last producer sub-block uncovered; every consumer
    rank's byte check passes with it zeroed and the states 1:1."""
    if not REAL:
        pytest.skip("the published Qwen3.5-27B config comes from AISimulate")
    p, c = run_dcp_peers(
        qwen3_5_27b_config(),
        {
            "tensor_parallel_size": 4,
            "block_size": 32,
            "max_model_len": 2600,
            "prompt_len": 1900,
            "language_model_only": True,
            **QWEN3_5_27B_AISIMULATE,
        },
        {
            "tensor_parallel_size": 8,
            "block_size": 1600,
            "max_model_len": 2600,
            "prompt_len": 1900,
            "language_model_only": True,
            **QWEN3_5_27B_AISIMULATE,
        },
        tmp_path,
        memory=(1 << 30, 1 << 30),
    )
    assert (len(p["ranks"]), len(c["ranks"])) == (4, 8)
    assert p["released"], p["log"][-4000:]
    assert c["tokens"] == [2], c["log"][-4000:]
    for rank in range(8):
        (check,) = [r["kv_check"] for r in c["logs"][rank] if "kv_check" in r]
        assert check["ok"] and check["mismatched_bytes"] == 0, check
        assert check["coverage"]["problems"] == [], check["coverage"]
        assert check["bytes"] == 71671808, check["bytes"]
        assert [g["pattern"] for g in check["groups"]] == (
            ["state-v1"] * 3 + ["head-v1"]
        )
        for state in check["groups"][:3]:
            assert (state["zeroed_bytes"], state["padding_bytes"]) == (
                0,
                19800064,
            )
        (attention,) = [g for g in check["groups"] if g["pattern"] == "head-v1"]
        assert (attention["blocks"], attention["block_size_ratio"]) == (2, 2)
        assert attention["zeroed_bytes"] == 13107200, attention


@pytest.mark.parametrize(
    "producer_tp,consumer_tp,peer_size,instance_size",
    [(4, 8, 1056, 544), (8, 4, 544, 1056)],
    ids=["larger-prefill", "neither-divides"],
)
@pytest.mark.parametrize("check", [True, False], ids=["checked", "unchecked"])
def test_nixl_peers_refuse_nemotron_3_nanos_unequal_blocks(
    tmp_path, check, producer_tp, consumer_tp, peer_size, instance_size
):
    """The refusals issue 25 item 3 must keep, in both directions:
    Nemotron-3-Nano prefill TP 4 (1,056-token attention blocks, aligned
    from a block size of 32) to decode TP 8 (544) — the decode block is
    smaller and does not divide; prefill TP 8 (544) to decode TP 4 (1,056) —
    neither divides.
    The consumer's handshake refuses the producer before any READ, whether
    or not it checks bytes."""
    if not REAL:
        pytest.skip("the published Nemotron-3-Nano config comes from AISimulate")
    p, c = run_dcp_peers(
        nemotron_3_nano_config(),
        {
            "tensor_parallel_size": producer_tp,
            "block_size": 32,
            "max_model_len": 2600,
            "prompt_len": 1500,
            **NEMOTRON_3_NANO_AISIMULATE,
        },
        {
            "tensor_parallel_size": consumer_tp,
            "block_size": 32,
            "max_model_len": 2600,
            "prompt_len": 1500,
            "check": check,
            **NEMOTRON_3_NANO_AISIMULATE,
        },
        tmp_path,
        memory=(1 << 30, 1 << 30),
    )
    assert c["tokens"] == [0], c["log"][-4000:]
    assert (
        f"A hybrid model's NIXL peer has block size {peer_size}, not this "
        f"instance's {instance_size} or a divisor of it"
    ) in c["log"]
    assert (len(p["ranks"]), len(c["ranks"])) == (producer_tp, consumer_tp)
    assert [r["tp_rank"] for r in c["ranks"]] == list(range(consumer_tp))
    assert sorted(c["logs"]) == list(range(consumer_tp))
    for rank in range(consumer_tp):
        checks = [r["kv_check"] for r in c["logs"][rank] if "kv_check" in r]
        if not check:
            assert checks == []
            continue
        (failed,) = checks
        assert (failed["ok"], failed["error"]) == (False, "receive failed")
        assert "coverage" not in failed and "groups" not in failed


@pytest.mark.parametrize(
    "model,kwargs,producer_tp,consumer_tp,consumer_block",
    [
        ("nemotron", NEMOTRON_3_NANO_AISIMULATE, 4, 1, None),
        ("qwen", QWEN3_5_27B_AISIMULATE, 8, 2, 832),
    ],
    ids=["nemotron-3-nano-p4-d1", "qwen3.5-27b-p8-d2"],
)
def test_nixl_peers_under_more_producer_ranks_refuse_head_sharded_blocks(
    model, kwargs, producer_tp, consumer_tp, consumer_block, tmp_path
):
    """The pair classes the stage-1 matrix deferred (issue 25 item 2): a
    decode rank whose page holds more than one KV head (Nemotron 2,112-token
    blocks at TP 1, Qwen 832-token blocks at TP 2) reading a producer of
    more ranks at ratio 2. NIXL's own assertion refuses head-sharded
    attention reads with P_TP > D_TP and heterogeneous block sizes before
    any READ, so the consumer's request fails as `receive failed`, with no
    groups."""
    if not REAL:
        pytest.skip("the published configs come from AISimulate")
    if model == "nemotron":
        config, extra = nemotron_3_nano_config(), {}
    else:
        config, extra = qwen3_5_27b_config(), {"language_model_only": True}
    producer = {
        "tensor_parallel_size": producer_tp,
        "block_size": 32,
        "max_model_len": 2600,
        "prompt_len": 1500,
        **extra,
        **kwargs,
    }
    consumer = {
        "tensor_parallel_size": consumer_tp,
        "block_size": 32 if consumer_block is None else consumer_block,
        "max_model_len": 2600,
        "prompt_len": 1500,
        **extra,
        **kwargs,
    }
    p, c = run_dcp_peers(
        config, producer, consumer, tmp_path, memory=(1 << 30, 1 << 30)
    )
    assert (len(p["ranks"]), len(c["ranks"])) == (producer_tp, consumer_tp)
    assert c["tokens"] == [0], c["log"][-4000:]
    assert (
        "Head-sharded attention reads with P_TP > D_TP and heterogeneous "
        "block sizes are not supported"
    ) in c["log"]
    for rank in range(consumer_tp):
        (failed,) = [r["kv_check"] for r in c["logs"][rank] if "kv_check" in r]
        assert (failed["ok"], failed["error"]) == (False, "receive failed")
        assert "coverage" not in failed and "groups" not in failed


def test_published_kimi_k3_prefix_scope_is_specific_to_each_endpoint(
    tmp_path, ds_conv_layout
):
    """Only the verified producer advertises the capability; only its prospective
    consumer can get past the local guard. Keep the prefix-off pairing."""
    from copy import deepcopy

    from tests.v1.worker.simulated.test_aisimulate_timing import bundled_config
    from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import (
        simulated_tp_mismatch,
    )

    raw = bundled_config("moonshotai/Kimi-K3")
    (tmp_path / "config.json").write_text(json.dumps(raw))

    def config(producer):
        return engine_config(
            str(tmp_path),
            simulation={
                "timing": "aisimulate",
                "timing_args": {"gpu": "b200", "target_model": "moonshotai/Kimi-K3"},
                "kv_pattern_grain": 768,
                "kv_pattern_fill": producer,
                "kv_pattern_check": not producer,
                "log_path": str(tmp_path / "steps"),
            },
            kv_transfer={"kv_role": "kv_producer" if producer else "kv_consumer"},
            tensor_parallel_size=8 if producer else 4,
            max_model_len=4096,
            max_num_batched_tokens=1536,
            block_size=768 if producer else 1536,
            dtype="bfloat16",
            language_model_only=True,
            enable_prefix_caching=True,
        )

    p, d = config(True), config(False)
    assert simulated_tp_mismatch(d, 4, 8, nixl_consumer=True) is None

    from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import (
        KIMI_K3_PREFIX_CAPABILITY,
        KIMI_K3_PREFIX_REFUSAL,
        simulated_dcp_scope,
    )

    assert KIMI_K3_PREFIX_CAPABILITY in simulated_dcp_scope(p), (
        p.cache_config, p.parallel_config.world_size,
        p.model_config.hf_config.model_type, p.model_config.quantization,
        p.model_config.model_arch_config.quantization_config,
        p.simulation_config, p.scheduler_config.disable_hybrid_kv_cache_manager,
    )
    assert KIMI_K3_PREFIX_CAPABILITY not in simulated_dcp_scope(d)
    assert "at TP sizes other than" in simulated_tp_mismatch(
        p, 8, 4, nixl_consumer=True
    )

    for section, field, value in (
        ("cache_config", "enable_prefix_caching", False),
        ("cache_config", "mamba_cache_mode", "none"),
        ("cache_config", "mamba_block_size", 1536),
        ("cache_config", "kv_offloading_size", 1.0),
        ("simulation_config", "kv_pattern_fill", False),
        ("simulation_config", "kv_pattern_grain", None),
        ("simulation_config", "kv_pattern_grain", 384),
        ("simulation_config", "kv_kernel_backend", "FLASHMLA"),
        ("parallel_config", "decode_context_parallel_size", 2),
        ("parallel_config", "prefill_context_parallel_size", 2),
        ("parallel_config", "enable_expert_parallel", True),
        ("kv_transfer_config", "kv_connector", "NixlPushConnector"),
        (
            "kv_transfer_config",
            "kv_connector_extra_config",
            {"enforce_handshake_compat": False},
        ),
    ):
        bad = deepcopy(p)
        setattr(getattr(bad, section), field, value)
        assert KIMI_K3_PREFIX_CAPABILITY not in simulated_dcp_scope(bad), field

    for section, field, value in (
        ("simulation_config", "kv_pattern_check", False),
        ("simulation_config", "kv_pattern_grain", None),
        ("simulation_config", "kv_pattern_grain", 384),
        ("cache_config", "mamba_ssm_cache_dtype", "bfloat16"),
        ("cache_config", "block_size", 768),
    ):
        bad = deepcopy(d)
        setattr(getattr(bad, section), field, value)
        assert KIMI_K3_PREFIX_REFUSAL in simulated_tp_mismatch(
            bad, 4, 8, nixl_consumer=True
        ), field

    bad = deepcopy(d)
    bad.model_config.hf_text_config.linear_attn_config["head_dim"] = 64
    assert KIMI_K3_PREFIX_REFUSAL in simulated_tp_mismatch(
        bad, 4, 8, nixl_consumer=True
    )
    d.cache_config.enable_prefix_caching = False
    assert simulated_tp_mismatch(d, 4, 8, nixl_consumer=True) is None


def test_published_kimi_k3_prefix_refuses_bad_peers_before_native_registration(
    tmp_path, ds_conv_layout
):
    """Capture all eight producer headers from real registration, then check
    each consumer rank with its two mapped sources. Rejected headers leave
    native agent registration and transfer state empty."""
    import subprocess
    import sys

    from tests.v1.worker.simulated.test_aisimulate_timing import bundled_config

    raw = bundled_config("moonshotai/Kimi-K3")
    (tmp_path / "config.json").write_text(json.dumps(raw))
    script = tmp_path / "peer_check.py"
    script.write_text(
        r"""
from dataclasses import replace
from pathlib import Path

import msgspec
import sys

from vllm import LLM


def registration(self):
    from vllm.distributed.kv_transfer import get_kv_transfer_group

    worker = get_kv_transfer_group().connector_worker
    return (worker.tp_rank, worker.xfer_handshake_metadata.agent_metadata_bytes)


def check(self, producer_headers):
    from vllm.distributed.kv_transfer import get_kv_transfer_group
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlAgentMetadata,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import (
        KIMI_K3_PREFIX_REFUSAL,
        qualifies_kimi_k3_prefix,
    )
    from vllm.v1.worker.simulated.kv_transfer import (
        _kimi_k3_regions,
        kimi_k3_prefix_peer_refusal,
    )

    worker = get_kv_transfer_group().connector_worker
    for rank in (2 * worker.tp_rank, 2 * worker.tp_rank + 1):
        peer = msgspec.msgpack.decode(producer_headers[rank], type=NixlAgentMetadata)
        refusal = kimi_k3_prefix_peer_refusal(worker, (1536, 1), rank, 8, 1, peer)
        assert refusal is None, (
            refusal,
            qualifies_kimi_k3_prefix(worker.vllm_config, producer=False),
            _kimi_k3_regions(worker),
            worker.region_names, worker.region_group_ids, worker._mamba_ssm_size,
            peer,
        )
        for changes in (
            {"simulated_scope": None},
            {"simulated_scope": ["kimi-k3-prefix-tp8-768-v0"]},
            {"physical_blocks_per_logical_kv_block": 2, "block_size": 384},
            {"region_names": peer.region_names[::-1]},
            {"region_group_ids": [0] * 24},
            {"block_lens": [884735] * 24},
            {"block_strides": [884737] * 24},
            {"ssm_sizes": (27648, 1572864)},
            {"dcp_size": 2},
        ):
            try:
                worker.add_remote_agent(replace(peer, **changes), rank, 8)
            except ValueError as exc:
                assert KIMI_K3_PREFIX_REFUSAL in str(exc), (changes, exc)
            else:
                raise AssertionError(changes)
        assert KIMI_K3_PREFIX_REFUSAL in kimi_k3_prefix_peer_refusal(
            worker, (1536, 1), (rank + 2) % 8, 8, 1, peer
        )
        assert peer.engine_id not in worker.dst_num_blocks
        assert peer.engine_id not in worker._remote_agents
    assert not worker._recving_transfers
    assert worker.xfer_stats.is_empty()
    return worker.tp_rank


if __name__ == "__main__":
    path = Path(sys.argv[1])
    producer = sys.argv[2] == "produce"
    llm = LLM(
        model=str(path),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        language_model_only=True,
        max_model_len=4096,
        kv_cache_memory_bytes=1 << 29,
        max_num_batched_tokens=1536,
        block_size=768 if producer else 1536,
        tensor_parallel_size=8 if producer else 4,
        enable_prefix_caching=True,
        enforce_eager=True,
        simulation_config={
            "simulate_forward": True,
            "timing": "aisimulate",
            "timing_args": {"gpu": "b200", "target_model": "moonshotai/Kimi-K3"},
            "kv_pattern_grain": 768,
            "kv_pattern_fill": producer,
            "kv_pattern_check": not producer,
            "log_path": str(path / f"{sys.argv[2]}.jsonl"),
        },
        kv_transfer_config={
            "kv_connector": "NixlConnector",
            "kv_role": "kv_producer" if producer else "kv_consumer",
            "kv_buffer_device": "cpu",
            "kv_connector_extra_config": {"backends": ["Mooncake"]},
        },
    )
    headers = path / "producer.msgpack"
    try:
        if producer:
            ranks = dict(llm.collective_rpc(registration))
            assert sorted(ranks) == list(range(8))
            headers.write_bytes(msgspec.msgpack.encode(ranks))
        else:
            ranks = msgspec.msgpack.decode(headers.read_bytes(), type=dict[int, bytes])
            observed = sorted(llm.collective_rpc(check, args=(ranks,)))
            assert observed == [0, 1, 2, 3]
            (path / "checked-ranks.msgpack").write_bytes(msgspec.msgpack.encode(observed))
    finally:
        llm.llm_engine.engine_core.shutdown()
"""
    )
    env = {
        **os.environ,
        "VLLM_HOST_IP": "127.0.0.1",
        "NIXL_MOONCAKE_IP_ADDR": "127.0.0.1",
        "VLLM_ALLOW_INSECURE_SERIALIZATION": "1",  # Own callbacks, local workers.
    }
    for mode in ("produce", "consume"):
        subprocess.run(
            [sys.executable, "-u", str(script), str(tmp_path), mode],
            env=env,
            check=True,
        )


def test_published_kimi_k3_cold_pairing_scope(tmp_path, ds_conv_layout):
    """The real consumer config admits only the checked cold direction."""
    from copy import deepcopy

    from tests.v1.worker.simulated.test_aisimulate_timing import bundled_config
    from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import (
        simulated_tp_mismatch,
    )

    (tmp_path / "config.json").write_text(
        json.dumps(bundled_config("moonshotai/Kimi-K3"))
    )
    config = engine_config(
        str(tmp_path),
        simulation={
            "timing": "aisimulate",
            "timing_args": {"gpu": "b200", "target_model": "moonshotai/Kimi-K3"},
            "kv_pattern_check": True,
            "log_path": str(tmp_path / "steps"),
        },
        tensor_parallel_size=8,
        max_model_len=4096,
        max_num_batched_tokens=1536,
        block_size=768,
        dtype="bfloat16",
        language_model_only=True,
    )
    admit = simulated_tp_mismatch
    assert admit(config, 8, 4, nixl_consumer=True) is None
    old_scope = "other than prefill TP8 to decode TP4"
    assert admit(config, 8, 2, nixl_consumer=True) is None
    assert "one dividing the other" in admit(config, 8, 3, nixl_consumer=True)
    assert admit(config, 8, 4, nixl_consumer=False) is not None
    for section, field, value in (
        ("cache_config", "enable_prefix_caching", True),
        ("cache_config", "cache_dtype", "fp8"),
        ("cache_config", "block_size", 1536),
        ("cache_config", "kv_offloading_size", 1.0),
        ("simulation_config", "kv_pattern_check", False),
        ("simulation_config", "kv_pattern_grain", 768),
        ("simulation_config", "kv_kernel_backend", "FLASHMLA"),
        ("parallel_config", "data_parallel_size", 2),
        ("parallel_config", "pipeline_parallel_size", 2),
        ("parallel_config", "prefill_context_parallel_size", 2),
        ("parallel_config", "enable_expert_parallel", True),
        ("kv_transfer_config", "kv_connector", "NixlPushConnector"),
        (
            "kv_transfer_config",
            "kv_connector_extra_config",
            {"enforce_handshake_compat": False},
        ),
    ):
        bad = deepcopy(config)
        setattr(getattr(bad, section), field, value)
        assert old_scope in admit(bad, 8, 4, nixl_consumer=True), field
    bad = deepcopy(config)
    bad.model_config.hf_text_config.linear_attn_config["num_heads"] = 64
    assert old_scope in admit(bad, 8, 4, nixl_consumer=True)


def test_published_kimi_k3_cold_pull_checks_native_source_ranges(tmp_path):
    """The real planner splits the producer MLA page and keeps KDA's stride."""
    from tests.v1.worker.simulated.test_aisimulate_timing import bundled_config

    options = {
        "language_model_only": True,
        "timing": "aisimulate",
        "timing_args": {"gpu": "b200", "target_model": "moonshotai/Kimi-K3"},
        "max_model_len": 4096,
        "prompt_len": 1602,
    }
    p, d = run_dcp_peers(
        bundled_config("moonshotai/Kimi-K3"),
        {**options, "tensor_parallel_size": 4, "block_size": 1536},
        {**options, "tensor_parallel_size": 8, "block_size": 768},
        tmp_path,
        memory=(512 << 20, 512 << 20),
    )
    assert d.get("tokens") == [2], d["log"][-5000:]
    assert p["released"], p["log"][-5000:]
    for rank in range(8):
        (check,) = [row["kv_check"] for row in d["logs"][rank] if "kv_check" in row]
        assert check["ok"] and check["bytes"] == 119_872_512, check
        cover = check["coverage"]
        assert not cover["problems"], cover
        (read,) = cover["reads"]
        assert (read["rank"], read["descriptors"], read["completed"]) == (
            rank // 2, 348, True
        )
        audit = cover["cold_k3_sources"]
        assert audit["handoff_tokens"] == 1601 and len(audit["pairs"]) == 348
        mla = [pair for pair in audit["pairs"] if pair[3] == 884_736]
        assert len(mla) == 72
        assert sorted({pair[5] for pair in mla}) == [0, 884_736]
        assert sum(g["padding_bytes"] for g in check["groups"]) == 4_875_264
        assert sum(g["zeroed_bytes"] for g in check["groups"]) == 0


def test_published_kimi_k3_cold_raw_header(
    tmp_path, ds_conv_layout
):
    """Check raw producer pages using live consumer registration on all ranks."""
    import subprocess
    import sys

    from tests.v1.worker.simulated.test_aisimulate_timing import bundled_config

    raw = bundled_config("moonshotai/Kimi-K3")
    (tmp_path / "config.json").write_text(json.dumps(raw))
    script = tmp_path / "peer_check.py"
    script.write_text(
        r"""
from dataclasses import replace
from pathlib import Path

import msgspec
import sys

from vllm import LLM


def registration(self):
    from vllm.distributed.kv_transfer import get_kv_transfer_group

    worker = get_kv_transfer_group().connector_worker
    return (worker.tp_rank, worker.xfer_handshake_metadata.agent_metadata_bytes)


def check(self, producer_headers):
    from vllm.distributed.kv_transfer import get_kv_transfer_group
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlAgentMetadata,
    )
    worker = get_kv_transfer_group().connector_worker
    rank = worker.tp_rank // 2
    peer = msgspec.msgpack.decode(producer_headers[rank], type=NixlAgentMetadata)
    hint = "matching whole-page 1536-to-768 MLA/KDA registration"
    if sys.argv[2] == "base-guard":
        try:
            worker.add_remote_agent(peer, rank, 4)
        except ValueError as exc:
            assert "has block size 1536" in str(exc)
            assert "or a divisor of it" in str(exc)
            return str(exc)
        raise AssertionError("base raw registration did not refuse")
    blocks_before = dict(worker.dst_num_blocks)
    agents_before = set(worker._remote_agents)
    assert peer.engine_id not in blocks_before and peer.engine_id not in agents_before
    for changes, source in (
        ({"block_size": 768, "physical_blocks_per_logical_kv_block": 2}, rank),
        ({"block_size": 3072}, rank),
        ({"region_names": peer.region_names[::-1]}, rank),
        ({"region_group_ids": [0] * 24}, rank),
        ({"block_lens": [1769471] * 24}, rank),
        ({"block_strides": [1769473] * 24}, rank),
        ({"ssm_sizes": (27648, 786432)}, rank),
        ({"region_num_blocks": [1] * 24}, rank),
        ({"dcp_size": 2}, rank),
        ({}, (rank + 1) % 4),
    ):
        try:
            worker.add_remote_agent(replace(peer, **changes), source, 4)
        except ValueError as exc:
            assert hint in str(exc), (changes, str(exc))
        else:
            raise AssertionError(changes)
    assert worker.dst_num_blocks == blocks_before
    assert set(worker._remote_agents) == agents_before
    assert not worker._recving_transfers
    assert worker.xfer_stats.is_empty()
    return worker.tp_rank


if __name__ == "__main__":
    path = Path(sys.argv[1])
    producer = sys.argv[2] == "produce"
    llm = LLM(
        model=str(path),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        language_model_only=True,
        max_model_len=4096,
        kv_cache_memory_bytes=1 << 29,
        max_num_batched_tokens=1536,
        block_size=1536 if producer else 768,
        tensor_parallel_size=4 if producer else 8,
        enable_prefix_caching=False,
        enforce_eager=True,
        simulation_config={
            "simulate_forward": True,
            "timing": "aisimulate",
            "timing_args": {"gpu": "b200", "target_model": "moonshotai/Kimi-K3"},
            "kv_pattern_fill": producer,
            "kv_pattern_check": not producer,
            "log_path": str(path / f"{sys.argv[2]}.jsonl"),
        },
        kv_transfer_config={
            "kv_connector": "NixlConnector",
            "kv_role": "kv_producer" if producer else "kv_consumer",
            "kv_buffer_device": "cpu",
            "kv_connector_extra_config": {"backends": ["Mooncake"]},
        },
    )
    headers = path / "producer.msgpack"
    try:
        if producer:
            ranks = dict(llm.collective_rpc(registration))
            assert sorted(ranks) == list(range(4))
            headers.write_bytes(msgspec.msgpack.encode(ranks))
        else:
            ranks = msgspec.msgpack.decode(headers.read_bytes(), type=dict[int, bytes])
            observed = sorted(llm.collective_rpc(check, args=(ranks,)))
            if sys.argv[2] == "base-guard":
                print(observed, flush=True)
            else:
                assert observed == list(range(8))
            (path / "checked-ranks.msgpack").write_bytes(
                msgspec.msgpack.encode(observed)
            )
    finally:
        llm.llm_engine.engine_core.shutdown()
"""
    )
    env = {
        **os.environ,
        "VLLM_HOST_IP": "127.0.0.1",
        "NIXL_MOONCAKE_IP_ADDR": "127.0.0.1",
        "VLLM_ALLOW_INSECURE_SERIALIZATION": "1",  # Own callbacks, local workers.
    }
    consumer = "base-guard" if os.environ.get("K3_BASE_RAW") else "consume"
    for mode in ("produce", consumer):
        subprocess.run(
            [sys.executable, "-u", str(script), str(tmp_path), mode],
            env=env,
            check=True,
        )


def test_published_kimi_k3_cold_detects_corruption_after_native_read(
    tmp_path, monkeypatch
):
    """Perturb real completed descriptors and cache bytes on rank 0, then restore."""
    import sys

    from tests.v1.worker.simulated.test_aisimulate_timing import bundled_config

    callback = r"""

    # Keep actual pools and the scheduler; just choose a noncontiguous
    # free-list order before either scheduler allocates any request.
    core = llm.llm_engine.engine_core.engine_core
    queue = core.scheduler.kv_cache_manager.block_pool.free_block_queue
    free = queue.get_all_free_blocks()
    for block in free:
        queue.remove(block)
    queue.append_n(free[::-2] + free[-2::-2])

    if not producer:
        def instrument(worker, output):
            if worker.rank != 0:
                return
            from dataclasses import replace
            from pathlib import Path

            checker = worker.model_runner._kv_checker
            selection = checker.selection
            compare = checker._compare
            coverage = checker._coverage
            evidence = {}

            def audit(expected, records):
                valid = coverage(expected, records)
                if "coverage" in evidence:
                    return valid
                assert not valid["problems"], valid
                source_audit = valid["cold_k3_sources"]
                assert source_audit["producer_blocks"][3][0] > (
                    source_audit["producer_blocks"][3][1] + 1
                )
                assert source_audit["consumer_blocks"][3][0] > (
                    source_audit["consumer_blocks"][3][1] + 1
                )
                (read,) = records
                sources = list(read.source_ranges)
                sources[0] = (sources[0][0] + 1, sources[0][1])
                # Keep the transport's exact sizes when swapping sources.
                # The first two entries are KDA components of equal size.
                swapped = list(read.source_ranges)
                assert swapped[0][1] == swapped[1][1]
                swapped[0], swapped[1] = swapped[1], swapped[0]
                changes = {
                    "address": [replace(read, source_ranges=sources)],
                    "swapped": [replace(read, source_ranges=swapped)],
                    "missing-piece": [
                        replace(read, pieces=read.pieces[:-1],
                                source_ranges=read.source_ranges[:-1])
                    ],
                    "duplicate-piece": [
                        replace(read, pieces=[*read.pieces, read.pieces[0]],
                                source_ranges=[
                                    *read.source_ranges, read.source_ranges[0]
                                ],
                        )
                    ],
                    "missing": [],
                    "duplicate": [read, read],
                    "unresolved": [replace(read, source_ranges=None)],
                    "rank": [replace(read, rank=1)],
                    "incomplete": [replace(read, done=False)],
                }
                evidence["coverage"] = {}
                for name, invalid in changes.items():
                    result = coverage(expected, invalid)
                    assert result["problems"], (name, result)
                    evidence["coverage"][name] = result["problems"]
                return valid

            def check(req, expected, *args):
                selected = {}
                for group in expected.groups:
                    for idx, block, place in selection.select(
                        group.group, group.block_ids
                    ):
                        row = selection.rows[idx]
                        name = ("half-" + str(place) if not row.state
                                else row.span.component)
                        selected.setdefault(name, row.view[block][0:1])
                        if not row.state and place == 2:
                            selected.setdefault("patterned-tail",
                                                row.view[block][256 * 1152:][:1])
                        if row.state:
                            pad = selection.padding[row.region]
                            selected.setdefault("padding", pad.view[block][:1])
                names = ("half-0", "half-1", "patterned-tail", "Q", "K", "V",
                         "ssm", "padding")
                evidence["bytes"] = {}
                for name in names:
                    byte = selected[name]
                    byte[0] ^= 1
                    try:
                        # Byte comparison consumes observation records. Reuse
                        # the actual records for each trial and for the result.
                        prepared = checker.prepared
                        take = prepared.take
                        prepared.take = lambda request: list(
                            prepared.records[request]
                        )
                        try:
                            bad = compare(req, expected, *args)
                        finally:
                            prepared.take = take
                        assert bad["mismatched_bytes"] == 1, (name, bad)
                        assert not bad["ok"] and bad["posted_matches_checked"]
                        evidence["bytes"][name] = bad["mismatched_blocks"]
                    finally:
                        byte[0] ^= 1
                Path(output).write_text(json.dumps(evidence))
                return compare(req, expected, *args)

            checker._coverage = audit
            checker._compare = check

        llm.collective_rpc(instrument, args=(out + ".corruption",))

"""
    # Same real planner and transfer fixture; the extra callback only mutates
    # real observations and destination bytes during the comparison.
    module = sys.modules[__name__]
    patched = DCP_PEER.replace(
        "    ranks = llm.collective_rpc(geometry)",
        callback + "    ranks = llm.collective_rpc(geometry)",
    )
    monkeypatch.setattr(module, "DCP_PEER", patched)
    options = {
        "language_model_only": True,
        "timing": "aisimulate",
        "timing_args": {"gpu": "b200", "target_model": "moonshotai/Kimi-K3"},
        "max_model_len": 4096,
        "prompt_len": 1602,
    }
    p, d = run_dcp_peers(
        bundled_config("moonshotai/Kimi-K3"),
        {**options, "tensor_parallel_size": 4, "block_size": 1536},
        {**options, "tensor_parallel_size": 8, "block_size": 768},
        tmp_path,
        memory=(512 << 20, 512 << 20),
    )
    assert d.get("tokens") == [2], d["log"][-5000:]
    assert p["released"]
    records = json.loads((tmp_path / "consumer.json.corruption").read_text())
    assert len(records["coverage"]) == 9 and len(records["bytes"]) == 8


@pytest.mark.parametrize(
    "ptp, dtp, pp, dp, n, descriptors, moved, zero, padding",
    [
        (1, 8, 5760, 768, 1008, (348,), 88_022_016, 10_616_832, 4_875_264),
        (8, 1, 768, 5760, 1008, (348,) + (276,) * 7,
         481_222_656, 127_401_984, 8_478_720),
    ],
    ids=["eight-consumers", "eight-sources"],
)
def test_published_kimi_k3_cold_common_unit_native_read(
    tmp_path, monkeypatch, ptp, dtp, pp, dp, n, descriptors, moved, zero, padding
):
    """Native READs with distinct whole pages, including zeros and release."""
    import sys

    from tests.v1.worker.simulated.test_aisimulate_timing import bundled_config

    controls = r"""
    if not producer:
        def instrument(worker, output):
            from dataclasses import replace
            from pathlib import Path

            from vllm.distributed.kv_transfer import get_kv_transfer_group

            connector = get_kv_transfer_group().connector_worker
            checker = worker.model_runner._kv_checker
            native_peer = connector.add_remote_agent
            path = Path(output + ".controls.tp" + str(worker.rank))
            rejected = {}
            mistakes = {}

            def add(meta, rank, size, *args, **kwargs):
                snapshot = dict(connector.dst_num_blocks)
                agent_count = sum(len(a) for a in connector._remote_agents.values())
                mutations = {
                    "factor": {"physical_blocks_per_logical_kv_block": 2},
                    "stride": {"block_strides": [n + 1 for n in meta.block_strides]},
                    "members": {"region_group_ids": [0] * 24},
                    "layers": {
                        "region_members": [
                            list(m) for m in reversed(meta.region_members)
                        ]
                    },
                    "layer groups": {
                        "layer_group_ids": {
                            name: group + 1
                            for name, group in meta.layer_group_ids.items()
                        }
                    },
                    "ssm": {"ssm_sizes": (1, 1)},
                }
                invalid = [(name, replace(meta, **fields), rank)
                           for name, fields in mutations.items()]
                invalid += [("rank", meta, size)]
                for name, item, bad_rank in invalid:
                    try:
                        native_peer(item, bad_rank, size, *args, **kwargs)
                    except ValueError as err:
                        assert "matching whole-page" in str(err), str(err)
                        rejected.setdefault(str(rank), {})[name] = str(err)
                    else:
                        raise AssertionError(name)
                    assert connector.dst_num_blocks == snapshot
                    assert sum(len(a) for a in connector._remote_agents.values()) == (
                        agent_count
                    )
                return native_peer(meta, rank, size, *args, **kwargs)

            connector.add_remote_agent = add

            baseline = checker._compare
            def compare(req, expected, *args, **kwargs):
                if worker.rank == 0:
                    selection = checker.selection
                    cases = []
                    for group in expected.groups:
                        rows = selection.select(group.group, group.block_ids)
                        if not rows or selection.rows[rows[0][0]].state:
                            continue
                        values = {}
                        for i, block, place in rows:
                            values.setdefault(place, selection.rows[i].view[block])
                        if connector.world_size == 8:
                            # H=1007: token 255 in the second D page is in
                            # its partially filled row, the last one NIXL
                            # copies (it pairs up to the sub-block holding
                            # the last token, 1,152 in all); token 384 is in
                            # the next row, zeroed.
                            cases = [("partial-tail", values[1], 255 * 1152),
                                     ("zero", values[1], 384 * 1152)]
                        else:
                            # H=1007: eight-rank P supplied 1,152 tokens.
                            cases = [("zero", values[0], 1152 * 1152)]
                    assert cases
                    prepared = checker.prepared
                    take = prepared.take
                    prepared.take = lambda key: list(prepared.records[key])
                    try:
                        for name, view, offset in cases:
                            view[offset] ^= 1
                            try:
                                wrong = baseline(req, expected, *args, **kwargs)
                                assert not wrong["ok"], wrong
                                assert wrong["mismatched_bytes"] == 1, wrong
                                assert wrong["posted_matches_checked"], wrong
                                mistakes[name] = wrong["mismatched_blocks"]
                            finally:
                                view[offset] ^= 1
                    finally:
                        prepared.take = take
                path.write_text(json.dumps({"header": rejected, "bytes": mistakes}))
                return baseline(req, expected, *args, **kwargs)

            checker._compare = compare
        llm.collective_rpc(instrument, args=(out,))
"""
    module = sys.modules[__name__]
    marker = "    ranks = llm.collective_rpc(geometry)"
    monkeypatch.setattr(module, "DCP_PEER", DCP_PEER.replace(marker, controls + marker))

    options = {
        "language_model_only": True,
        "timing": "aisimulate",
        "timing_args": {"gpu": "b200", "target_model": "moonshotai/Kimi-K3"},
        "max_model_len": 6144,
        "prompt_len": n,
    }
    p, d = run_dcp_peers(
        bundled_config("moonshotai/Kimi-K3"),
        {**options, "tensor_parallel_size": ptp, "block_size": pp},
        {**options, "tensor_parallel_size": dtp, "block_size": dp},
        tmp_path,
        memory=(5 << 28, 5 << 28),
    )
    assert d.get("tokens") == [2], d["log"][-5000:]
    assert p["released"], p["log"][-5000:]
    assert "Releasing expired KV blocks" not in p["log"]
    for rank, rows in d["logs"].items():
        (check,) = [row["kv_check"] for row in rows if "kv_check" in row]
        assert check["ok"] and check["bytes"] == moved + zero, check
        cover = check["coverage"]
        assert cover["problems"] == [], cover
        reads = sorted(cover["reads"], key=lambda r: r["rank"])
        ranks = list(range(rank * ptp // dtp, rank * ptp // dtp + len(descriptors)))
        assert [r["rank"] for r in reads] == ranks
        assert [r["descriptors"] for r in reads] == list(descriptors)
        assert sum(r["bytes"] for r in reads) == moved
        assert all(r["completed"] for r in reads)
        audit = cover["cold_k3_sources"]
        assert audit["handoff_tokens"] == n - 1
        assert [len(audit["pairs_by_rank"][str(r)]) for r in ranks] == list(descriptors)
        assert sum(g["padding_bytes"] for g in check["groups"]) == padding
        assert sum(g["zeroed_bytes"] for g in check["groups"]) == zero

        controls = json.loads(
            (tmp_path / f"consumer.json.controls.tp{rank}").read_text()
        )
        assert sorted(map(int, controls["header"])) == ranks
        assert all(len(errors) == 7 for errors in controls["header"].values())
        if rank == 0:
            assert set(controls["bytes"]) == (
                {"partial-tail", "zero"} if ptp == 1 else {"zero"}
            )
