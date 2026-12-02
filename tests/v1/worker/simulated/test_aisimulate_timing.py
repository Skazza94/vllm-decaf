# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The AISimulate timing provider: its target deployment, feature gate and
step metrics, against a stand-in AISimulate package, and against the real
pinned package when it is installed."""

import dataclasses
import importlib.util
import json
import math
import os
import re
import sys
import types
from types import SimpleNamespace

import pytest

from tests.v1.worker.simulated.utils import sim_req, sim_step
from vllm.platforms import current_platform
from vllm.v1.worker.simulated.timing import get_timing_provider

REAL = importlib.util.find_spec("aisim_core") is not None

QWEN3_MOE = {
    "architectures": ["Qwen3MoeForCausalLM"],
    "hidden_size": 2048,
    "num_hidden_layers": 48,
    "num_attention_heads": 32,
    "num_key_value_heads": 4,
    "head_dim": 128,
}
DEEPSEEK_V3 = {
    "architectures": ["DeepseekV3ForCausalLM"],
    "hidden_size": 7168,
    "num_hidden_layers": 61,
    "num_attention_heads": 128,
    "num_key_value_heads": 128,
    "kv_lora_rank": 512,
    "qk_rope_head_dim": 64,
    "qk_nope_head_dim": 128,
    "v_head_dim": 128,
    "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
    "num_nextn_predict_layers": 1,
}
GPT_OSS = {
    "architectures": ["GptOssForCausalLM"],
    "hidden_size": 2880,
    "num_hidden_layers": 24,
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "head_dim": 64,
    "sliding_window": 128,
    "layer_types": ["sliding_attention", "full_attention"] * 12,
    "quantization_config": {"quant_method": "mxfp4"},
}
NEMOTRON_H = {
    "architectures": ["NemotronHForCausalLM"],
    "hidden_size": 4480,
    "num_hidden_layers": 4,
    "num_attention_heads": 40,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "hybrid_override_pattern": "M-*M",
    "mamba_num_heads": 128,
    "mamba_head_dim": 80,
    "n_groups": 8,
    "ssm_state_size": 128,
    "conv_kernel": 4,
}
BUNDLED = {
    "Qwen/Qwen3-30B-A3B": QWEN3_MOE,
    "deepseek-ai/DeepSeek-V3": DEEPSEEK_V3,
    "openai/gpt-oss-20b": GPT_OSS,
    "nvidia/Nemotron-H-Test": NEMOTRON_H,
    # ModelOpt checkpoints: their quantization is in a sidecar only.
    "nvidia/Qwen3-30B-A3B-NVFP4": QWEN3_MOE,
    "nvidia/Qwen3-30B-A3B-FP8": QWEN3_MOE,
    "nvidia/Qwen3-30B-A3B-Mixed": QWEN3_MOE,
    "nvidia/Qwen3-30B-A3B-Other": QWEN3_MOE,
}
SIDECARS = {
    "nvidia/Qwen3-30B-A3B-NVFP4": {"quantization": {"quant_algo": "NVFP4"}},
    "nvidia/Qwen3-30B-A3B-FP8": {"quantization": {"quant_algo": "FP8"}},
    "nvidia/Qwen3-30B-A3B-Mixed": {"quantization": {"quant_algo": "MIXED_PRECISION"}},
    "nvidia/Qwen3-30B-A3B-Other": {"quantization": {"quant_algo": "W4A8_AWQ"}},
}


class FakeModel:
    """Stands in for RustForwardPassPerfModel: records its config and
    queries, returns `ms` per query."""

    instances: list["FakeModel"] = []
    readiness = "ready"
    source = "aic"
    ms: float | None = 7.0

    def __init__(self, config):
        self.config = config
        self.queries = []

    @classmethod
    def best_available(cls, config):
        model = cls(config)
        cls.instances.append(model)
        return model

    def diagnostics(self):
        return {
            "source": self.source,
            "readiness": self.readiness,
            "last_warning": None if self.readiness == "ready" else "unsupported",
            "provenance": {
                "config": {**self.config.kwargs, "backend_version": "0.24.0"}
            },
        }

    def estimate_forward_pass_time_ms(self, metrics):
        self.queries.append(metrics)
        return self.ms


class FakeConfig:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def infer_quantization(raw):
    quant = raw.get("quantization_config") or {}
    if quant.get("quant_method") == "fp8" and quant.get("weight_block_size"):
        return {"quant_algo": "fp8_block", "quant_dynamic": True}
    if quant.get("quant_method") == "mxfp4":
        return {"quant_algo": "mxfp4"}
    # A ModelOpt checkpoint's sidecar, which only the full config holds.
    sidecar = (raw.get("hf_quant_config") or {}).get("quantization") or {}
    if sidecar.get("quant_algo"):
        return {"quant_algo": sidecar["quant_algo"].lower()}
    return {}


def load_full_config(bundle):
    """Stands in for AISimulate's loader: a bundled or snapshot config with
    its quantization sidecar, as `hf_quant_config` and `quant_algo`."""

    def load(model):
        if os.path.isdir(model):
            config, sidecar = (
                os.path.join(model, "config.json"),
                os.path.join(model, "hf_quant_config.json"),
            )
        else:
            stem = os.path.join(bundle, model.replace("/", "--"))
            config, sidecar = f"{stem}_config.json", f"{stem}_hf_quant_config.json"
        with open(config) as f:
            raw = json.load(f)
        if os.path.isfile(sidecar):
            with open(sidecar) as f:
                raw["hf_quant_config"] = json.load(f)
        raw.update(infer_quantization(raw))
        return raw

    return load


def infer_quant_modes(raw):
    """Stands in for AISimulate's reading of a full config's modes."""
    algo = raw.get("quant_algo")
    if algo == "nvfp4":
        return {"gemm_quant_mode": "nvfp4", "moe_quant_mode": "nvfp4"}
    if algo == "fp8":
        return {"gemm_quant_mode": "fp8_static", "moe_quant_mode": "fp8"}
    if algo == "mixed_precision":
        return {"gemm_quant_mode": "fp8_block", "moe_quant_mode": "nvfp4"}
    raise ValueError(f"Unsupported quant algorithm: {algo}")


@pytest.fixture
def fake_aisimulate(tmp_path, monkeypatch):
    """A stand-in AISimulate package with the bundled configs above."""
    configs = tmp_path / "aisim_core" / "model_configs"
    configs.mkdir(parents=True)
    for name, config in BUNDLED.items():
        (configs / f"{name.replace('/', '--')}_config.json").write_text(
            json.dumps(config)
        )
    core = types.ModuleType("aisim_core")
    core.__file__ = str(tmp_path / "aisim_core" / "__init__.py")
    sdk = types.ModuleType("aisim_core.sdk")
    sdk.ForwardPassPerfModelConfig = FakeConfig
    sdk.RustForwardPassPerfModel = FakeModel
    utils = types.ModuleType("aisim_core.sdk.utils")
    utils._infer_quantization_fields = infer_quantization
    utils._load_model_config_from_model_path = load_full_config(str(configs))
    models = types.ModuleType("aisim_core.sdk.models")
    helpers = types.ModuleType("aisim_core.sdk.models.helpers")
    helpers._infer_quant_modes_from_raw_config = infer_quant_modes
    # Every bundled config here is one the package lists as pre-downloaded.
    common = types.ModuleType("aisim_core.sdk.common")
    common.DefaultHFModels = set(BUNDLED)
    for name, module in (
        ("aisim_core", core),
        ("aisim_core.sdk", sdk),
        ("aisim_core.sdk.utils", utils),
        ("aisim_core.sdk.common", common),
        ("aisim_core.sdk.models", models),
        ("aisim_core.sdk.models.helpers", helpers),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    for name, sidecar in SIDECARS.items():
        (configs / f"{name.replace('/', '--')}_hf_quant_config.json").write_text(
            json.dumps(sidecar)
        )
    FakeModel.instances = []
    monkeypatch.setattr(FakeModel, "readiness", "ready")
    monkeypatch.setattr(FakeModel, "source", "aic")
    monkeypatch.setattr(FakeModel, "ms", 7.0)
    return FakeModel


class HfConfig(dict):
    """A stand-in config class resolving no defaults: the tests' configs
    spell out their geometry."""

    __getattr__ = dict.get

    @classmethod
    def from_dict(cls, config):
        return cls(config)

    def to_dict(self):
        return dict(self)


def engine_config(
    model="Qwen/Qwen3-30B-A3B",
    local=None,
    *,
    is_moe=None,
    dtype="bfloat16",
    cache_dtype="auto",
    role=None,
    speculative=None,
    **parallel,
):
    """The engine configuration the provider reads."""
    local = local or BUNDLED.get(model, QWEN3_MOE)
    defaults = {
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "data_parallel_size": 1,
        "data_parallel_size_local": parallel.get("data_parallel_size", 1),
        "data_parallel_rank_local": None,
        "data_parallel_external_lb": False,
        "prefill_context_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "enable_expert_parallel": False,
        "enable_eplb": False,
        "nnodes": 1,
    }
    return SimpleNamespace(
        model_config=SimpleNamespace(
            model=model,
            dtype=dtype,
            architectures=local["architectures"],
            is_moe=(
                "Moe" in local["architectures"][0]
                or "Deepseek" in local["architectures"][0]
                or "GptOss" in local["architectures"][0]
            )
            if is_moe is None
            else is_moe,
            hf_text_config=HfConfig(local),
            quantization=None,
            supports_multimodal_inputs=False,
        ),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        parallel_config=SimpleNamespace(**{**defaults, **parallel}),
        kv_transfer_config=SimpleNamespace(kv_role=role) if role else None,
        speculative_config=speculative,
    )


def provider(config, **timing_args):
    from vllm.v1.worker.simulated.aisimulate_timing import AisimulateTimingProvider

    return AisimulateTimingProvider(config, **timing_args)


def model_dir(tmp_path, name, config, derived=False):
    directory = tmp_path / name / "0123abcd"
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(json.dumps(config))
    if derived:
        (directory / "DERIVED.md").write_text("weights converted to BF16")
    return str(directory)


def test_a_native_moe_target_is_timed_with_its_own_modes(fake_aisimulate):
    p = provider(engine_config(role="kv_consumer"), gpu="h200")
    config = fake_aisimulate.instances[0].config.kwargs
    assert config["model"] == "Qwen/Qwen3-30B-A3B"
    assert config["system"] == "h200_sxm"
    assert config["worker_type"] == "decode"
    assert (
        config["tp"],
        config["attention_dp"],
        config["moe_tp_size"],
        config["moe_ep_size"],
    ) == (1, 1, 1, 1)
    assert (config["gemm_quant_mode"], config["moe_quant_mode"]) == (
        "bfloat16",
        "bfloat16",
    )
    assert config["kvcache_quant_mode"] == "bfloat16"
    assert config["comm_quant_mode"] == "half"
    assert (config["database_mode"], config["fallback_policy"]) == ("SILICON", "deny")
    assert (config["dcp"], config["cp_size"], config["enable_eplb"]) == (None, 1, False)
    record = p.assumptions()["aisimulate"]
    assert record["target_quantization"] is None
    assert not record["target_modified"]
    assert record["resolved_config"]["backend_version"] == "0.24.0"
    assert record["compared_geometry"]["num_key_value_heads"] == 4


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_a_dense_dp_ranks_engine_is_timed_as_its_tensor_parallel_deployment(
    fake_aisimulate, tmp_path, tp
):
    """A non-MoE model's DP ranks run as engines of data parallelism 1
    (their index kept): the provider holds that view, so each rank is the
    tensor-parallel deployment it is, no attention data parallelism and no
    expert groups; the front end's DP n config is refused as before."""
    dense = {**QWEN3_MOE, "architectures": ["Qwen3ForCausalLM"]}
    configs = tmp_path / "aisim_core" / "model_configs"
    (configs / "Qwen--Qwen3-8B-Test_config.json").write_text(json.dumps(dense))
    engine = engine_config(
        "Qwen/Qwen3-8B-Test",
        dense,
        tensor_parallel_size=tp,
        data_parallel_size=1,
        data_parallel_index=1,
    )
    p = provider(engine)
    config = fake_aisimulate.instances[0].config.kwargs
    assert (config["tp"], config["attention_dp"]) == (tp, 1)
    assert (config["moe_tp_size"], config["moe_ep_size"]) == (None, None)
    assert p.num_ranks == 1
    record = p.assumptions()["aisimulate"]
    assert record["topology"]["modeled_gpus"] == tp
    assert not any("slowest rank" in note for note in record["approximations"])
    with pytest.raises(ValueError, match="data parallelism of a model without experts"):
        provider(
            engine_config(
                "Qwen/Qwen3-8B-Test",
                dense,
                tensor_parallel_size=tp,
                data_parallel_size=2,
            )
        )


def test_only_moe_dp_attention_carries_the_slowest_rank_approximation(
    fake_aisimulate,
):
    for parallel, expected in (
        ({}, False),
        ({"tensor_parallel_size": 2}, False),
        ({"data_parallel_size": 2, "enable_expert_parallel": True}, True),
    ):
        record = provider(engine_config(**parallel)).assumptions()["aisimulate"]
        notes = record["approximations"]
        assert any("slowest rank" in note for note in notes) is expected


@pytest.mark.parametrize(
    "role, worker_type",
    [("kv_producer", "prefill"), ("kv_consumer", "decode"), (None, "aggregated")],
)
def test_the_worker_type_follows_the_kv_role(fake_aisimulate, role, worker_type):
    provider(engine_config(role=role))
    assert fake_aisimulate.instances[0].config.kwargs["worker_type"] == worker_type


def test_a_dense_target_maps_tensor_parallelism_only(fake_aisimulate, tmp_path):
    dense = {**QWEN3_MOE, "architectures": ["Qwen3ForCausalLM"]}
    configs = tmp_path / "aisim_core" / "model_configs"
    (configs / "Qwen--Qwen3-8B-Test_config.json").write_text(json.dumps(dense))
    provider(engine_config("Qwen/Qwen3-8B-Test", dense, tensor_parallel_size=2))
    config = fake_aisimulate.instances[0].config.kwargs
    assert (config["tp"], config["moe_tp_size"], config["moe_ep_size"]) == (
        2,
        None,
        None,
    )


def test_derived_and_native_published_targets(fake_aisimulate, tmp_path):
    # A canonical directory names its own published model.
    native = model_dir(tmp_path, "openai--gpt-oss-20b", GPT_OSS)
    p = provider(engine_config(native, GPT_OSS))
    config = fake_aisimulate.instances[-1].config.kwargs
    assert config["model"] == "openai/gpt-oss-20b"
    assert (config["gemm_quant_mode"], config["moe_quant_mode"]) == (
        "bfloat16",
        "w4a16_mxfp4",
    )
    assert p.assumptions()["aisimulate"]["local_config"]["config_sha256"]
    # GQA: no plain-MLA prefix approximation.
    approximations = p.assumptions()["aisimulate"]["approximations"]
    assert not any("cached-prefix timing limitation for plain-MLA" in a for a in approximations)
    # A BF16 copy must name its target; `-bf16` is never stripped.
    bf16 = {k: v for k, v in DEEPSEEK_V3.items() if k != "quantization_config"}
    derived = model_dir(tmp_path, "deepseek-ai--DeepSeek-V3-bf16", bf16, derived=True)
    with pytest.raises(ValueError, match="DERIVED.md"):
        provider(engine_config(derived, bf16))
    p = provider(engine_config(derived, bf16), target_model="deepseek-ai/DeepSeek-V3")
    config = fake_aisimulate.instances[-1].config.kwargs
    assert (config["gemm_quant_mode"], config["moe_quant_mode"]) == (
        "fp8_block",
        "fp8_block",
    )
    record = p.assumptions()["aisimulate"]
    assert record["target_quantization"] == "fp8_block"
    assert (
        "published deepseek-ai/DeepSeek-V3 (fp8_block weights)" in record["deployment"]
    )
    # Plain MLA: its cached-prefix timing limitation is stated.
    assert any("cached-prefix timing limitation for plain-MLA" in a for a in record["approximations"])
    # A directory without the canonical name names nothing.
    plain = str(tmp_path / "plain")
    (tmp_path / "plain").mkdir()
    with pytest.raises(ValueError, match="target_model"):
        provider(engine_config(plain, QWEN3_MOE))


def test_an_override_labels_a_modified_target(fake_aisimulate):
    p = provider(engine_config(), quant_modes={"moe_quant_mode": "fp8_block"})
    assert fake_aisimulate.instances[0].config.kwargs["moe_quant_mode"] == "fp8_block"
    assert p.assumptions()["aisimulate"]["deployment"].startswith("modified published")
    with pytest.raises(ValueError, match="Unknown quant_modes"):
        provider(engine_config(), quant_modes={"kv_mode": "fp8"})


def test_kv_or_state_geometry_must_match(fake_aisimulate, tmp_path):
    # (Defaults resolve through the real config classes: the real-config
    # test below.)
    configs = tmp_path / "aisim_core" / "model_configs"
    with pytest.raises(ValueError, match="num_key_value_heads"):
        provider(
            engine_config("Qwen/Qwen3-30B-A3B", {**QWEN3_MOE, "num_key_value_heads": 8})
        )
    # A Mamba2 state dimension differs while attention is unchanged.
    provider(engine_config("nvidia/Nemotron-H-Test", NEMOTRON_H, is_moe=False))
    with pytest.raises(ValueError, match="ssm_state_size"):
        provider(
            engine_config(
                "nvidia/Nemotron-H-Test",
                {**NEMOTRON_H, "ssm_state_size": 64},
                is_moe=False,
            )
        )
    # An architecture whose compatibility is not established.
    configs.joinpath("org--Other_config.json").write_text(
        json.dumps({**QWEN3_MOE, "architectures": ["OtherForCausalLM"]})
    )
    with pytest.raises(ValueError, match="cannot establish KV compatibility"):
        provider(
            engine_config(
                "org/Other", {**QWEN3_MOE, "architectures": ["OtherForCausalLM"]}
            )
        )
    with pytest.raises(ValueError, match="bundled config"):
        provider(engine_config("org/Missing", QWEN3_MOE))


@pytest.mark.parametrize(
    "cache_dtype, dtype, mode",
    [
        ("auto", "bfloat16", "bfloat16"),
        ("auto", "float16", "bfloat16"),
        ("fp8", "bfloat16", "fp8"),
        ("fp8_e4m3", "bfloat16", "fp8"),
    ],
)
def test_the_kv_cache_dtype_is_passed_explicitly(
    fake_aisimulate, cache_dtype, dtype, mode
):
    provider(engine_config(cache_dtype=cache_dtype, dtype=dtype))
    assert fake_aisimulate.instances[0].config.kwargs["kvcache_quant_mode"] == mode


def test_an_unmapped_kv_cache_dtype_is_refused(fake_aisimulate):
    with pytest.raises(ValueError, match="KV cache dtypes"):
        provider(engine_config(dtype="float32"))
    with pytest.raises(ValueError, match="KV cache dtypes"):
        provider(engine_config(cache_dtype="fp8_ds_mla"))


@pytest.mark.parametrize(
    "parallel, problem",
    [
        ({"pipeline_parallel_size": 2}, "pipeline parallelism"),
        ({"prefill_context_parallel_size": 2}, "prefill context parallelism"),
        ({"enable_eplb": True}, "EPLB"),
        ({"nnodes": 2}, "several nodes"),
        ({"tensor_parallel_size": 3}, "tensor parallelism 3"),
        (
            {
                "data_parallel_size": 6,
                "enable_expert_parallel": True,
                "tensor_parallel_size": 4,
            },
            "6 data-parallel ranks of tensor parallelism 4 .*24 modeled GPUs",
        ),
        ({"tensor_parallel_size": 32}, "tensor parallelism 32"),
        (
            {
                "data_parallel_size": 4,
                "data_parallel_size_local": 2,
                "enable_expert_parallel": True,
            },
            "2 local",
        ),
        (
            {"data_parallel_size": 32, "enable_expert_parallel": True},
            "32 modeled GPUs, up to 8 or 16",
        ),
    ],
)
def test_unsupported_layouts_are_refused(fake_aisimulate, parallel, problem):
    # No real connector: the provider's own gate refuses them.
    with pytest.raises(ValueError, match=problem):
        provider(engine_config(**parallel))
    assert not fake_aisimulate.instances


@pytest.mark.parametrize(
    "parallel, attention_dp, moe_tp, moe_ep",
    [
        # one GPU: no parallel experts, whatever the flag says
        ({"enable_expert_parallel": True}, 1, 1, 1),
        # tensor parallelism with expert parallelism: each GPU owns experts
        ({"tensor_parallel_size": 4, "enable_expert_parallel": True}, 1, 1, 4),
        # data parallelism without it: the experts tensor-parallel over all
        ({"data_parallel_size": 2}, 2, 2, 1),
        ({"tensor_parallel_size": 2, "data_parallel_size": 4}, 4, 8, 1),
    ],
)
def test_an_moe_models_experts_are_laid_out_as_vllm_does(
    fake_aisimulate, parallel, attention_dp, moe_tp, moe_ep
):
    """`FusedMoEParallelConfig`'s rule: the experts span every GPU of every
    rank, each owning whole experts with expert parallelism and tensor-parallel
    over all of them without."""
    p = provider(engine_config(**parallel))
    config = fake_aisimulate.instances[0].config.kwargs
    assert (config["attention_dp"], config["moe_tp_size"], config["moe_ep_size"]) == (
        attention_dp,
        moe_tp,
        moe_ep,
    )
    gpus = parallel.get("tensor_parallel_size", 1) * attention_dp
    assert p.assumptions()["aisimulate"]["topology"]["expert_group"] == gpus


def test_a_dense_model_has_no_experts_whatever_the_flag_says(
    fake_aisimulate, tmp_path
):
    dense = {**QWEN3_MOE, "architectures": ["Qwen3ForCausalLM"]}
    configs = tmp_path / "aisim_core" / "model_configs"
    (configs / "Qwen--Qwen3-8B-Test_config.json").write_text(json.dumps(dense))
    provider(
        engine_config(
            "Qwen/Qwen3-8B-Test",
            dense,
            tensor_parallel_size=2,
            enable_expert_parallel=True,
        )
    )
    config = fake_aisimulate.instances[0].config.kwargs
    assert (config["tp"], config["moe_tp_size"], config["moe_ep_size"]) == (
        2,
        None,
        None,
    )


def test_a_step_aisimulate_refuses_is_named_with_its_shape(
    fake_aisimulate, monkeypatch
):
    """Startup establishes two shapes only: a later batch AISimulate has no
    data for is reported as that batch of that deployment."""
    p = provider(engine_config(tensor_parallel_size=2))

    def refuse(self, metrics):
        raise RuntimeError("no silicon data for this shape")

    monkeypatch.setattr(fake_aisimulate, "estimate_forward_pass_time_ms", refuse)
    step = sim_step(7, sim_req("a", 512, 0, 1000), sim_req("b", 1, 2000, 900))
    with pytest.raises(ValueError) as error:
        p.estimate(step)
    message = str(error.value)
    assert "cannot time step 7 (1 prefill request(s), 512 token(s); 1 de" in message
    assert "Qwen/Qwen3-30B-A3B" in message and "'tp': 2" in message
    assert "no silicon data for this shape" in message


def mtp(
    k=1, method="mtp", draft="deepseek_mtp", modules=1, arch="DeepSeekMTPModel", **fields
):
    """A speculative configuration: DeepSeek MTP of depth k by default."""
    spec = SimpleNamespace(
        method=method,
        num_speculative_tokens=k,
        kv_cache_dtype=None,
        draft_lm_head_quantization=None,
        draft_model_config=SimpleNamespace(
            architectures=[arch],
            hf_config=SimpleNamespace(
                model_type=draft,
                architectures=[arch],
                num_nextn_predict_layers=modules,
            ),
        ),
        model=None,
        draft_tensor_parallel_size=None,
        quantization=None,
    )
    spec.__dict__.update(fields)
    spec.use_multi_module_mtp = lambda: method == "mtp" and min(modules, k) > 1
    return spec


V3 = "deepseek-ai/DeepSeek-V3"


def test_deepseek_v3_mtp_is_timed_as_aisimulates_mtp_depth(fake_aisimulate):
    p = provider(engine_config(V3, DEEPSEEK_V3, speculative=mtp(k=2)))
    assert fake_aisimulate.instances[0].config.kwargs["nextn"] == 2
    record = p.assumptions()["aisimulate"]
    assert record["speculation"]["verify_width"] == 3
    assert any("k + 1 tokens" in a for a in record["approximations"])
    # The startup decode probe is a verify step: the token and its drafts.
    probe = next(r for r in record["startup_probes"] if r["kind"] == "decode")
    assert probe["metrics"]["scheduled_requests"]["extend_lengths"] == [3] * 4
    # Without speculation: no depth, no speculation record or step fields.
    plain = provider(engine_config(V3, DEEPSEEK_V3))
    assert plain.config["nextn"] == 0
    assert plain.assumptions()["aisimulate"]["speculation"] is None
    cost = plain.estimate(sim_step(0, sim_req("d", 1, 10, 5)))
    assert cost.breakdown == {"aisimulate_ms": 7.0}


def test_a_step_records_its_drafts_against_the_width(fake_aisimulate):
    p = provider(engine_config(V3, DEEPSEEK_V3, speculative=mtp(k=2)))
    full = dataclasses.replace(sim_req("a", 3, 100, 50), num_spec_tokens=2)
    fewer = dataclasses.replace(sim_req("b", 2, 100, 50), num_spec_tokens=1)
    none = sim_req("c", 1, 100, 50)
    cost = p.estimate(sim_step(0, full, fewer, none, sim_req("p", 64, 0, 64)))
    assert cost.breakdown["spec_draft_tokens"] == 3.0
    assert cost.breakdown["spec_requests_below_width"] == 2.0
    # The decode requests stay logical requests (the estimator applies k + 1).
    work = fake_aisimulate.instances[0].queries[-1]["scheduled_requests"]
    assert work["num_decode_requests"] == 3
    assert work["extend_lengths"] == [3, 2, 1, 64]


@pytest.mark.parametrize(
    "target, spec, problem",
    [
        (V3, mtp(method="ngram"), "method ngram"),
        (V3, mtp(method="eagle3", draft="llama"), "method eagle3"),
        (V3, mtp(k=2, modules=2), "multi-module MTP"),
        # A checkpoint of several MTP layers, even at depth 1.
        (V3, mtp(modules=2), r"\[1, 2\] MTP layers"),
        (V3, mtp(arch="DeepSeekV4MTPModel"), "draft architectures"),
        (V3, mtp(k=6), "6 speculative tokens"),
        (V3, mtp(model="org/other-mtp"), "draft checkpoint"),
        (V3, mtp(draft_tensor_parallel_size=2), "draft tensor parallelism 2"),
        (V3, mtp(quantization="fp8"), "draft quantization fp8"),
        ("Qwen/Qwen3-30B-A3B", mtp(), "target"),
    ],
)
def test_other_speculative_configurations_are_refused(
    fake_aisimulate, target, spec, problem
):
    local = DEEPSEEK_V3 if target == V3 else QWEN3_MOE
    with pytest.raises(ValueError, match=problem):
        provider(engine_config(target, local, speculative=spec))


def test_dp_attention_with_expert_parallelism_is_mapped(fake_aisimulate):
    provider(engine_config(data_parallel_size=8, enable_expert_parallel=True))
    config = fake_aisimulate.instances[0].config.kwargs
    assert (
        config["tp"],
        config["attention_dp"],
        config["moe_tp_size"],
        config["moe_ep_size"],
    ) == (1, 8, 1, 8)


@pytest.mark.parametrize("tp, dp", [(2, 2), (2, 4), (4, 2)])
def test_tensor_parallelism_inside_dp_spreads_the_experts_over_every_gpu(
    fake_aisimulate, tp, dp
):
    """As vLLM lays them out with expert parallelism: attention on each
    rank's `tp` GPUs, the experts over all `tp * dp`."""
    provider(
        engine_config(
            tensor_parallel_size=tp, data_parallel_size=dp, enable_expert_parallel=True
        )
    )
    config = fake_aisimulate.instances[0].config.kwargs
    assert (
        config["tp"],
        config["attention_dp"],
        config["moe_tp_size"],
        config["moe_ep_size"],
    ) == (tp, dp, 1, tp * dp)


# Modeled GPUs (tensor parallelism times data-parallel ranks): every total
# the provider already timed up to one node (also 3, 5, 6 and 7), and
# exactly two nodes.
@pytest.mark.parametrize(
    "tp, dp",
    [
        (1, 3),
        (1, 5),
        (1, 6),
        (1, 7),
        (2, 3),
        (1, 8),
        (8, 1),
        (1, 16),
        (2, 8),
        (4, 4),
        (8, 2),
    ],
)
def test_modeled_gpus_up_to_a_node_or_exactly_two_nodes_are_admitted(
    fake_aisimulate, tp, dp
):
    provider(
        engine_config(
            tensor_parallel_size=tp,
            data_parallel_size=dp,
            enable_expert_parallel=dp > 1,
        )
    )
    config = fake_aisimulate.instances[0].config.kwargs
    assert (config["tp"], config["attention_dp"]) == (tp, dp)
    assert config["moe_ep_size"] == (tp * dp if dp > 1 else 1)


@pytest.mark.parametrize(
    "tp, dp", [(1, 9), (2, 5), (4, 3), (2, 7), (1, 15), (1, 17), (2, 9), (4, 5), (8, 3)]
)
def test_modeled_gpus_between_and_above_one_and_two_nodes_are_refused(
    fake_aisimulate, tp, dp
):
    with pytest.raises(ValueError, match=f"{tp * dp} modeled GPUs"):
        provider(
            engine_config(
                tensor_parallel_size=tp,
                data_parallel_size=dp,
                enable_expert_parallel=True,
            )
        )


@pytest.mark.parametrize("tp, dp", [(16, 1), (16, 2), (2, 16), (32, 1)])
def test_tensor_parallelism_above_a_node_stays_refused(fake_aisimulate, tp, dp):
    """Sixteen modeled GPUs are TP up to 8 times DP: a TP group of 16 is not
    timed (the CPU simulation's tensor-parallel groups stop at 8 ranks), and
    neither are more GPUs than two nodes."""
    with pytest.raises(ValueError, match="tensor parallelism|modeled GPUs"):
        provider(
            engine_config(
                tensor_parallel_size=tp,
                data_parallel_size=dp,
                enable_expert_parallel=dp > 1,
            )
        )
    assert not fake_aisimulate.instances


def test_the_topology_record_names_the_groups_and_the_nodes(fake_aisimulate):
    """TP8 x DP2: attention groups of eight, one expert group of sixteen GPUs
    across two of AISimulate's 8-GPU nodes."""
    nodes = "ceil\\(GPUs / 8\\)"

    def record(**kwargs):
        return provider(engine_config(**kwargs)).assumptions()["aisimulate"]

    two = record(
        tensor_parallel_size=8, data_parallel_size=2, enable_expert_parallel=True
    )
    assert two["topology"] == {
        "modeled_gpus": 16,
        "node_gpus": 8,
        "nodes": 2,
        "attention_group": 8,
        "expert_group": 16,
    }
    assert any(re.search(nodes, note) for note in two["approximations"])
    one = record(tensor_parallel_size=8)
    assert one["topology"] == {
        "modeled_gpus": 8,
        "node_gpus": 8,
        "nodes": 1,
        "attention_group": 8,
        "expert_group": 8,
    }
    assert not any(re.search(nodes, note) for note in one["approximations"])


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.parametrize("gpu", ["a100", "h100", "h200", "b200"])
def test_the_gpu_systems_have_the_eight_gpu_nodes_the_provider_counts(gpu):
    """AISimulate takes no node count: its systems' node width is what the
    provider's node count assumes."""
    from aisim_core.sdk.perf_database import get_database

    from vllm.v1.worker.simulated.aisimulate_timing import GPU_SYSTEMS, NODE_GPUS

    node = get_database(GPU_SYSTEMS[gpu], "vllm", "current").system_spec["node"]
    assert node["num_gpus_per_node"] == NODE_GPUS
    assert 0 < node["inter_node_bw"] < node["intra_node_bw"]


def sdk_reference(model, system, tp, dp, worker, **modes):
    """A direct SDK model of a data-parallel MoE layout, from explicit
    values: attention on each rank's `tp` GPUs, the experts over all of them."""
    from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel

    return RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(
            model=model,
            system=system,
            backend="vllm",
            worker_type=worker,
            backend_version=None,
            tp=tp,
            pp=1,
            attention_dp=dp,
            dcp=None,
            cp_size=1,
            moe_tp_size=1,
            moe_ep_size=tp * dp,
            enable_eplb=False,
            nextn=0,
            comm_quant_mode="half",
            estimation_mode="op_level",
            database_mode="SILICON",
            fallback_policy="deny",
            **modes,
        )
    )


def rank_lists(step, dp):
    from vllm.v1.worker.simulated.aisimulate_timing import rank_metrics

    return [
        rank_metrics([r for r in step.requests if r.dp_rank == rank])
        for rank in range(dp)
    ]


BF16 = dict(
    gemm_quant_mode="bfloat16",
    moe_quant_mode="bfloat16",
    fmha_quant_mode="bfloat16",
    kvcache_quant_mode="bfloat16",
)
FP8_BLOCK = {**BF16, "gemm_quant_mode": "fp8_block", "moe_quant_mode": "fp8_block"}


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.parametrize(
    "target, modes, tp, dp",
    [
        ("Qwen/Qwen3-30B-A3B", BF16, 8, 2),
        ("deepseek-ai/DeepSeek-V3", FP8_BLOCK, 8, 2),
        ("deepseek-ai/DeepSeek-V3", FP8_BLOCK, 4, 4),
        ("Qwen/Qwen3-30B-A3B", BF16, 1, 16),
    ],
)
def test_the_real_package_times_two_nodes_as_its_own_estimate(target, modes, tp, dp):
    """Sixteen modeled GPUs are the pinned estimator's own layout for them
    (collectives past eight GPUs priced between nodes): the provider's steps,
    ranks idle included, equal direct SDK calls of an expected configuration."""
    local = bundled_config(target)
    layout = {
        "tensor_parallel_size": tp,
        "data_parallel_size": dp,
        "enable_expert_parallel": True,
    }
    p = provider(
        engine_config(target, local, **layout), gpu="h200", target_model=target
    )
    record = p.assumptions()["aisimulate"]
    assert (record["source"], record["readiness"]) == ("aic", "ready")
    assert record["resolved_config"]["estimation_mode"] == "op_level"
    assert record["topology"]["modeled_gpus"] == 16
    assert record["topology"]["nodes"] == 2
    direct = sdk_reference(target, "h200_sxm", tp, dp, "aggregated", **modes)
    steps = [
        sim_step(0, on_rank(sim_req("p", 1024, 0, 1024), 0)),  # the rest idle
        sim_step(
            1,
            on_rank(sim_req("d", 1, 4000, 3000), dp - 1),
            on_rank(sim_req("c", 257, 2049, 4096), 0),
        ),  # the first and the last busy
    ]
    for step in steps:
        expected = direct.estimate_forward_pass_time_ms(rank_lists(step, dp))
        assert p.estimate(step).device_s * 1000 == pytest.approx(expected, rel=1e-9)


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.parametrize(
    "tp, dp, role, worker",
    [(8, 2, "kv_producer", "prefill"), (4, 2, "kv_consumer", "decode")],
)
def test_kimi_k3_prefill_and_decode_data_parallel_layouts_match_the_sdk(
    tmp_path, monkeypatch, tp, dp, role, worker
):
    """Prefill TP8 x DP2 (sixteen GPUs, two nodes) and decode TP4 x DP2 (one
    node): the worker type follows the role, and every DP workload list the
    startup captured, idle ranks included, is what a direct SDK call of the
    expected layout gets; so are busy/busy and busy/idle steps."""
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", "DS")
    target = "moonshotai/Kimi-K3"
    raw = bundled_config(target)
    text = {k: v for k, v in raw["text_config"].items() if k != "quantization_config"}
    config = real_engine_config(
        tmp_path,
        "kimi-k3",
        {**raw, "text_config": text},
        derived=True,
        language_model_only=True,
        tensor_parallel_size=tp,
        data_parallel_size=dp,
        enable_expert_parallel=True,
        kv_cache_memory_bytes=1 << 28,
        kv_transfer_config={"kv_connector": "NixlConnector", "kv_role": role},
    )
    p = provider(config, gpu="b200", target_model=target)
    record = p.assumptions()["aisimulate"]
    assert record["config"]["worker_type"] == worker
    assert record["resolved_config"]["worker_type"] == worker
    assert (record["config"]["tp"], record["config"]["attention_dp"]) == (tp, dp)
    assert (record["config"]["moe_tp_size"], record["config"]["moe_ep_size"]) == (
        1,
        tp * dp,
    )
    assert record["topology"] == {
        "modeled_gpus": tp * dp,
        "node_gpus": 8,
        "nodes": 2 if tp * dp > 8 else 1,
        "attention_group": tp,
        "expert_group": tp * dp,
    }
    # The published checkpoint's precision, as the provider infers it.
    direct = sdk_reference(
        target,
        "b200_sxm",
        tp,
        dp,
        worker,
        gemm_quant_mode="bfloat16",
        moe_quant_mode="w4a16_mxfp4",
        fmha_quant_mode="bfloat16",
        kvcache_quant_mode="bfloat16",
    )
    for probe in record["startup_probes"]:
        assert len(probe["metrics"]) == dp
        idle = probe["metrics"][1:]
        assert all(m["scheduled_requests"]["extend_lengths"] == [] for m in idle)
        assert probe["ms"] == pytest.approx(
            direct.estimate_forward_pass_time_ms(probe["metrics"]), rel=1e-9
        )
    for step in (
        sim_step(0, on_rank(sim_req("p", 1024, 0, 1024), 0)),  # busy and idle
        sim_step(
            1,
            on_rank(sim_req("p", 1024, 0, 1024), 0),
            on_rank(sim_req("d", 1, 4000, 3000), dp - 1),
        ),  # busy and busy
    ):
        assert p.estimate(step).device_s * 1000 == pytest.approx(
            direct.estimate_forward_pass_time_ms(rank_lists(step, dp)), rel=1e-9
        )


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.skipif(not current_platform.is_cpu(), reason="Tests the CPU platform.")
@pytest.mark.parametrize(
    "target", ["deepseek-ai/DeepSeek-V3", "deepseek-ai/DeepSeek-V3.2"]
)
def test_mla_decode_context_parallelism_at_tp16_is_refused(tmp_path, target):
    kwargs = dict(tensor_parallel_size=16, decode_context_parallel_size=2)
    if target.endswith("V3.2"):
        config = sparse_dcp_config(tmp_path, target, 16, 2)
    else:
        raw = bundled_config(target)
        raw.pop("quantization_config")
        config = real_engine_config(
            tmp_path, target.replace("/", "--"), raw, derived=True, **kwargs
        )
    with pytest.raises(ValueError, match="tensor parallelism 16"):
        provider(config, gpu="h200", target_model=target)


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.skipif(not current_platform.is_cpu(), reason="Tests the CPU platform.")
@pytest.mark.parametrize("tp, dcp", [(16, 2), (16, 4), (32, 2)])
def test_gqa_decode_context_parallelism_above_tp8_is_refused(tmp_path, tp, dcp):
    """Natively valid for the model, outside the timed tensor-parallel sizes."""
    target = "Qwen/Qwen3-30B-A3B"
    config = _gqa_dcp_config(tmp_path, target=target, tp=tp, dcp=dcp)
    with pytest.raises(ValueError, match=f"tensor parallelism {tp}"):
        provider(config, gpu="h200", target_model=target)


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.parametrize("target", ["Qwen/Qwen3-30B-A3B", "deepseek-ai/DeepSeek-V3"])
def test_the_real_package_times_tensor_parallelism_inside_dp(target):
    """The provider's joint step of a TP-inside-DP server is the pinned
    estimator's own for that layout, and not the one of DP ranks of one GPU."""
    from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel

    from vllm.v1.worker.simulated.aisimulate_timing import rank_metrics

    local = bundled_config(target)
    layout = {"data_parallel_size": 2, "enable_expert_parallel": True}
    p = provider(engine_config(target, local, tensor_parallel_size=2, **layout))
    record = p.assumptions()["aisimulate"]
    assert (record["source"], record["readiness"]) == ("aic", "ready")
    resolved = record["resolved_config"]
    assert (
        resolved["tp"],
        resolved["attention_dp"],
        resolved["moe_tp_size"],
        resolved["moe_ep_size"],
        resolved["estimation_mode"],
    ) == (2, 2, 1, 4, "op_level")
    direct = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(
            **{**p.config, "tp": 2, "attention_dp": 2, "moe_tp_size": 1, "moe_ep_size": 4}
        )
    )
    step = sim_step(
        0,
        on_rank(sim_req("p", 1024, 0, 1024), 0),
        on_rank(sim_req("d", 1, 4000, 3000), 1),
    )
    ranks = [
        rank_metrics([r for r in step.requests if r.dp_rank == rank])
        for rank in range(2)
    ]
    ms = p.estimate(step).device_s * 1000
    assert ms == pytest.approx(direct.estimate_forward_pass_time_ms(ranks), rel=1e-9)
    one_gpu_ranks = provider(engine_config(target, local, **layout))
    assert ms != pytest.approx(one_gpu_ranks.estimate(step).device_s * 1000, rel=1e-3)


def supervised(monkeypatch, rank, size):
    """As the multi-port external-LB supervisor exports a server's place on
    its host."""
    monkeypatch.setenv("VLLM_DP_SUPERVISED_RANK_LOCAL", str(rank))
    monkeypatch.setenv("VLLM_DP_SUPERVISED_SIZE_LOCAL", str(size))


def supervised_rank_config(dp, **overrides):
    """A DP server launched by the multi-port supervisor: external LB, one
    local rank."""
    return engine_config(
        **{
            "data_parallel_size": dp,
            "data_parallel_size_local": 1,
            "data_parallel_external_lb": True,
            "enable_expert_parallel": True,
            **overrides,
        }
    )


def test_ranks_a_supervisor_launched_on_one_host_are_local(fake_aisimulate, monkeypatch):
    """A server for each DP rank on one host is the layout of the ranks one
    server launches: the same model configuration, the same joint step."""
    together = provider(engine_config(data_parallel_size=8, enable_expert_parallel=True))
    supervised(monkeypatch, 3, 8)
    apart = provider(supervised_rank_config(8))
    one, other = fake_aisimulate.instances
    assert one.config.kwargs == other.config.kwargs
    step = sim_step(
        0,
        on_rank(sim_req("p", 1024, 0, 1024), 0),
        on_rank(sim_req("d", 1, 4000, 3000), 5),
    )
    assert together.estimate(step) == apart.estimate(step)
    assert one.queries[-1] == other.queries[-1]
    assert len(one.queries[-1]) == 8


@pytest.mark.parametrize(
    "exported, match",
    [
        (None, "1 local"),  # a rank on a host of its own
        ((1, 4), "4 local"),  # half of the ranks on this host
    ],
)
def test_ranks_on_other_hosts_stay_refused(fake_aisimulate, monkeypatch, exported, match):
    if exported:
        supervised(monkeypatch, *exported)
    with pytest.raises(ValueError, match=match):
        provider(supervised_rank_config(8))


def test_a_supervised_place_needs_an_external_lb_rank_server(fake_aisimulate, monkeypatch):
    supervised(monkeypatch, 0, 8)
    with pytest.raises(ValueError, match="multi-port external-LB supervisor"):
        provider(engine_config(data_parallel_size=8, enable_expert_parallel=True))


def test_startup_probes_cover_a_prefill_and_a_decode_step(fake_aisimulate):
    p = provider(engine_config())
    prefill, decode = fake_aisimulate.instances[0].queries
    assert prefill["scheduled_requests"]["sum_prefill_tokens"] == 1024
    assert decode["scheduled_requests"]["num_decode_requests"] == 4
    record = p.assumptions()["aisimulate"]["startup_probes"]
    assert [(r["kind"], r["ms"]) for r in record] == [("prefill", 7.0), ("decode", 7.0)]
    saved = record[0]["metrics"]["scheduled_requests"]
    assert (saved["extend_lengths"], saved["past_kv_lengths"]) == ([1024], [0])
    saved = record[1]["metrics"]["scheduled_requests"]
    assert (saved["extend_lengths"], saved["past_kv_lengths"]) == ([1] * 4, [1024] * 4)
    # Data-parallel attention: rank 0 busy, the others idle, in order.
    p = provider(engine_config(data_parallel_size=4, enable_expert_parallel=True))
    saved = p.assumptions()["aisimulate"]["startup_probes"][0]["metrics"]
    busy = [r["scheduled_requests"]["num_prefill_requests"] for r in saved]
    assert busy == [1, 0, 0, 0]
    assert fake_aisimulate.instances[1].queries[0] == saved


def test_unresolved_v4_geometry_has_no_fallback(fake_aisimulate):
    from vllm.v1.worker.simulated.aisimulate_timing import V4_FIELDS, _geometry

    config = HfConfig({name: 1 for name in V4_FIELDS if name != "head_dim"})
    config["hidden_size"] = 4096
    with pytest.raises(ValueError, match="head_dim"):
        _geometry(config, V4_FIELDS)


def test_decilm_geometry_is_each_layers_attention(fake_aisimulate):
    """Llama-3.3-Nemotron-Super (DeciLM): each layer's attention by its block
    config, none, linear or of its own KV grouping (a window, sinks), so a
    layer of another kind or grouping differs."""
    from vllm.v1.worker.simulated.aisimulate_timing import DECILM_FIELDS, _geometry

    def attention(no_op=False, linear=False, group=8, window=None, sinks=None):
        return SimpleNamespace(
            attention=SimpleNamespace(
                no_op=no_op,
                replace_with_linear=linear,
                n_heads_in_group=None if no_op or linear else group,
                window_length=window,
                num_sink_tokens=sinks,
            )
        )

    def config(blocks):
        return SimpleNamespace(
            num_hidden_layers=len(blocks),
            num_attention_heads=64,
            hidden_size=8192,
            block_configs=blocks,
        )

    published = [attention(), attention(no_op=True), attention(), attention(linear=True)]
    geometry = _geometry(config(published), DECILM_FIELDS)
    assert geometry["block_attention"] == [
        (False, False, 8, None, None),
        (True, False, None, None, None),
        (False, False, 8, None, None),
        (False, True, None, None, None),
    ]
    for changed in (attention(group=4), attention(no_op=True), attention(window=1024)):
        other = _geometry(config([changed] + published[1:]), DECILM_FIELDS)
        assert other["block_attention"] != geometry["block_attention"]


@pytest.mark.parametrize("ms", [None, math.nan, 0.0])
def test_a_failing_startup_probe_is_refused(fake_aisimulate, monkeypatch, ms):
    monkeypatch.setattr(fake_aisimulate, "ms", ms)
    with pytest.raises(ValueError, match="for a prefill step"):
        provider(engine_config())


def test_an_estimator_without_data_for_the_shapes_is_refused(
    fake_aisimulate, monkeypatch
):
    def missing(self, metrics):
        raise RuntimeError("perf database error: MoE data missing")

    monkeypatch.setattr(fake_aisimulate, "estimate_forward_pass_time_ms", missing)
    with pytest.raises(
        ValueError, match="cannot time a prefill step.*MoE data missing"
    ):
        provider(engine_config())


def test_an_unready_estimator_is_refused(fake_aisimulate, monkeypatch):
    monkeypatch.setattr(fake_aisimulate, "readiness", "unsupported_config")
    monkeypatch.setattr(fake_aisimulate, "source", "fallback_regression")
    with pytest.raises(ValueError, match="no timing"):
        provider(engine_config())


@pytest.mark.parametrize("mode", ["interpolation", "regression", None])
def test_only_op_level_estimates_are_taken(fake_aisimulate, monkeypatch, mode):
    """The provider asks for op-level estimates and refuses any other
    resolution, or none recorded."""
    diagnostics = fake_aisimulate.diagnostics

    def resolved(self):
        d = diagnostics(self)
        d["provenance"]["config"]["estimation_mode"] = mode
        return d

    monkeypatch.setattr(fake_aisimulate, "diagnostics", resolved)
    with pytest.raises(ValueError, match=f"estimation mode {mode!r}, not op_level"):
        provider(engine_config())
    assert fake_aisimulate.instances[-1].config.kwargs["estimation_mode"] == "op_level"


def test_a_missing_package_is_a_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "aisim_core", None)
    with pytest.raises(ImportError, match="needs the aisim package"):
        provider(engine_config())


@pytest.mark.parametrize(
    "args, match",
    [
        ({"host_us": -1.0}, "host_us"),
        ({"host_us": math.inf}, "host_us"),
        ({"gpu": "l4"}, "GPUs"),
    ],
)
def test_bad_arguments_are_refused(fake_aisimulate, args, match):
    with pytest.raises(ValueError, match=match):
        provider(engine_config(), **args)


def on_rank(request, rank):
    return dataclasses.replace(request, dp_rank=rank)


def test_a_step_becomes_one_workload(fake_aisimulate):
    p = provider(engine_config(), host_us=50.0)
    step = sim_step(
        3,
        sim_req("fresh", 512, 0, 1000),  # a first chunk
        sim_req("chunk", 488, 512, 1000),  # its continuation
        sim_req("handoff", 1, 1023, 1024),  # the native N - 1 handoff
        sim_req("decode", 1, 2000, 1500),  # decode: context 2000
        sim_req("decode2", 1, 1000, 900),
    )
    cost = p.estimate(step)
    _, _, query = fake_aisimulate.instances[0].queries  # two startup probes first
    work = query["scheduled_requests"]
    assert (work["num_prefill_requests"], work["sum_prefill_tokens"]) == (3, 1001)
    assert work["sum_prefill_kv_tokens"] == 512 + 1023
    prompts = [1000, 1000, 1024]
    mean = sum(prompts) / 3
    assert work["var_prefill_length"] == pytest.approx(
        sum((x - mean) ** 2 for x in prompts) / 3
    )
    assert (work["num_decode_requests"], work["sum_decode_kv_tokens"]) == (2, 3000)
    assert work["var_decode_kv_tokens"] == pytest.approx(250000.0)
    assert work["extend_lengths"] == [512, 488, 1, 1, 1]
    assert work["past_kv_lengths"] == [0, 512, 1023, 2000, 1000]
    assert cost.device_s == pytest.approx(0.007)
    assert cost.host_s == pytest.approx(50e-6)
    assert cost.breakdown == {"aisimulate_ms": 7.0}


def test_data_parallel_ranks_are_passed_in_order_idle_included(fake_aisimulate):
    p = provider(engine_config(data_parallel_size=4, enable_expert_parallel=True))
    step = sim_step(
        0,
        on_rank(sim_req("a", 1, 100, 50), 2),
        on_rank(sim_req("b", 256, 0, 256), 0),
        on_rank(sim_req("c", 1, 300, 50), 2),
    )
    p.estimate(step)
    _, _, query = fake_aisimulate.instances[0].queries  # two startup probes first
    assert isinstance(query, list) and len(query) == 4
    counts = [
        (
            q["scheduled_requests"]["num_prefill_requests"],
            q["scheduled_requests"]["num_decode_requests"],
        )
        for q in query
    ]
    assert counts == [(1, 0), (0, 0), (0, 2), (0, 0)]
    with pytest.raises(ValueError, match="rank 4 of 4"):
        p.estimate(sim_step(1, on_rank(sim_req("d", 1, 10, 5), 4)))


def test_an_empty_step_costs_nothing_without_a_query(fake_aisimulate):
    p = provider(engine_config())
    assert p.estimate(sim_step(0)).device_s == 0.0
    assert len(fake_aisimulate.instances[0].queries) == 2  # the startup probes only


@pytest.mark.parametrize("ms", [None, math.nan, math.inf, -1.0])
def test_an_invalid_estimate_raises(fake_aisimulate, monkeypatch, ms):
    p = provider(engine_config())
    monkeypatch.setattr(fake_aisimulate, "ms", ms)
    with pytest.raises(ValueError, match="AISimulate returned"):
        p.estimate(sim_step(0, sim_req("r", 1, 10, 5)))


def test_it_is_chosen_by_name(fake_aisimulate):
    p = get_timing_provider("aisimulate", {"gpu": "h100"}, engine_config())
    assert type(p).__name__ == "AisimulateTimingProvider"


# --- The real pinned package -------------------------------------------------


def bundled_config(target):
    import os

    import aisim_core

    path = os.path.join(
        os.path.dirname(aisim_core.__file__),
        "model_configs",
        f"{target.replace('/', '--')}_config.json",
    )
    with open(path) as f:
        return json.load(f)


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
def test_the_real_package_prices_handoff_mixed_and_uneven_dp_steps():
    import importlib.metadata

    from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel

    # Qwen3-30B-A3B, the decode role: the consumer's first step is the
    # native N - 1 handoff (a one-token prefill), then mixed/chunked work.
    qwen = bundled_config("Qwen/Qwen3-30B-A3B")
    p = provider(engine_config("Qwen/Qwen3-30B-A3B", qwen, role="kv_consumer"))
    record = p.assumptions()["aisimulate"]
    assert record["package_version"] == importlib.metadata.version("aisim")
    assert (record["source"], record["readiness"]) == ("aic", "ready")
    handoff = p.estimate(sim_step(0, sim_req("h", 1, 1023, 1024))).device_s
    mixed = p.estimate(
        sim_step(
            1,
            sim_req("h", 1, 1023, 1024),
            sim_req("c", 512, 512, 2048),
            sim_req("d", 1, 3000, 2000),
        )
    ).device_s
    assert 0 < handoff < mixed < 1.0

    # DeepSeek-V3 on 8 local DP ranks with EP: uneven ranks, idle ones.
    v3 = bundled_config("deepseek-ai/DeepSeek-V3")
    p = provider(
        engine_config(
            "deepseek-ai/DeepSeek-V3",
            v3,
            data_parallel_size=8,
            enable_expert_parallel=True,
        )
    )
    busy = p.estimate(
        sim_step(
            0,
            on_rank(sim_req("p", 1024, 0, 1024), 0),
            on_rank(sim_req("d", 1, 4000, 3000), 5),
        )
    ).device_s
    light = p.estimate(sim_step(1, on_rank(sim_req("d", 1, 4000, 3000), 5))).device_s
    # The same ranks as a server each (a multi-port supervisor's): the same costs.
    with pytest.MonkeyPatch.context() as patch:
        supervised(patch, 5, 8)
        apart = provider(
            supervised_rank_config(8, model="deepseek-ai/DeepSeek-V3", local=v3)
        )
        assert apart.assumptions() == p.assumptions()
        assert (
            apart.estimate(
                sim_step(
                    0,
                    on_rank(sim_req("p", 1024, 0, 1024), 0),
                    on_rank(sim_req("d", 1, 4000, 3000), 5),
                )
            ).device_s,
            apart.estimate(
                sim_step(1, on_rank(sim_req("d", 1, 4000, 3000), 5))
            ).device_s,
        ) == (busy, light)
    assert 0 < light < busy

    # The weight and attention modes passed are the ones AISimulate infers
    # for the published checkpoints: the same estimate with and without them,
    # at the local KV cache's precision (ours, passed explicitly).
    for target, kwargs in (
        ("deepseek-ai/DeepSeek-V3", {"tp": 8, "moe_tp_size": 8, "moe_ep_size": 1}),
        ("openai/gpt-oss-20b", {"tp": 1}),
        ("Qwen/Qwen3-30B-A3B", {"tp": 1, "moe_tp_size": 1, "moe_ep_size": 1}),
    ):
        local = bundled_config(target)
        parallel = {"tensor_parallel_size": kwargs["tp"]}
        explicit = provider(engine_config(target, local, **parallel))
        default = RustForwardPassPerfModel.best_available(
            ForwardPassPerfModelConfig(
                model=target,
                system="h100_sxm",
                backend="vllm",
                worker_type="aggregated",
                estimation_mode="auto",
                fallback_policy="deny",
                kvcache_quant_mode=explicit.config["kvcache_quant_mode"],
                **kwargs,
            )
        )
        step = sim_step(0, sim_req("p", 1024, 0, 1024), sim_req("d", 1, 2048, 1024))
        from vllm.v1.worker.simulated.aisimulate_timing import rank_metrics

        assert explicit.estimate(step).device_s * 1000 == pytest.approx(
            default.estimate_forward_pass_time_ms(rank_metrics(list(step.requests))),
            rel=1e-9,
        ), target
    # AISimulate's own default for DeepSeek-V3 is an FP8 KV cache; the local
    # BF16 cache is what is timed.
    fp8_kv = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(
            model="deepseek-ai/DeepSeek-V3",
            system="h100_sxm",
            backend="vllm",
            worker_type="aggregated",
            tp=8,
            moe_tp_size=8,
            moe_ep_size=1,
            kvcache_quant_mode="fp8",
        )
    )
    v3_default = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(
            model="deepseek-ai/DeepSeek-V3",
            system="h100_sxm",
            backend="vllm",
            worker_type="aggregated",
            tp=8,
            moe_tp_size=8,
            moe_ep_size=1,
        )
    )
    work = rank_metrics(list(step.requests))
    assert v3_default.estimate_forward_pass_time_ms(
        work
    ) == fp8_kv.estimate_forward_pass_time_ms(work)
    v3_modes = provider(
        engine_config("deepseek-ai/DeepSeek-V3", v3, tensor_parallel_size=8)
    )
    assert v3_modes.config["kvcache_quant_mode"] == "bfloat16"
    assert v3_modes.config["moe_quant_mode"] == "fp8_block"
    oss = provider(
        engine_config("openai/gpt-oss-20b", bundled_config("openai/gpt-oss-20b"))
    )
    assert oss.config["moe_quant_mode"] == "w4a16_mxfp4"


def real_engine_config(tmp_path, name, raw, derived=False, **kwargs):
    """A real engine configuration of a model directory holding `raw`."""
    from vllm.engine.arg_utils import EngineArgs

    directory = model_dir(tmp_path, name, raw, derived=derived)
    return EngineArgs(
        model=directory,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=4096,
        enable_prefix_caching=False,
        enforce_eager=True,
        simulation_config={"simulate_forward": True},
        **kwargs,
    ).create_engine_config()


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
def test_real_configs_are_compared_through_their_own_classes(tmp_path):
    # Positive controls: Qwen3 (defaults spelled out) and GPT-oss, a BF16
    # copy of its MXFP4 checkpoint, layer types generated by its class.
    qwen = bundled_config("Qwen/Qwen3-30B-A3B")
    provider(real_engine_config(tmp_path, "Qwen--Qwen3-30B-A3B", qwen))
    oss = {
        k: v
        for k, v in bundled_config("openai/gpt-oss-20b").items()
        if k not in ("quantization_config", "layer_types")
    }
    p = provider(
        real_engine_config(tmp_path, "openai--gpt-oss-20b-bf16", oss, derived=True),
        target_model="openai/gpt-oss-20b",
    )
    assert p.config["moe_quant_mode"] == "w4a16_mxfp4"
    # DeepSeek-V3, native and the BF16 derivative: its class gives the MLA
    # layout (the raw JSON has no head size; none is invented).
    v3 = bundled_config("deepseek-ai/DeepSeek-V3")
    native = provider(
        real_engine_config(tmp_path, "deepseek-ai--DeepSeek-V3", v3),
        gpu="h200",
    )
    assert (
        native.assumptions()["aisimulate"]["compared_geometry"]["kv_lora_rank"] == 512
    )
    bf16 = {k: v for k, v in v3.items() if k != "quantization_config"}
    p = provider(
        real_engine_config(
            tmp_path, "deepseek-ai--DeepSeek-V3-bf16", bf16, derived=True
        ),
        target_model="deepseek-ai/DeepSeek-V3",
    )
    assert p.config["gemm_quant_mode"] == "fp8_block"
    # Mixtral leaves its head size unset; the model's fallback, hidden size
    # over heads, is compared: implicit and explicit 128 pass, a hidden size
    # giving 256 does not.
    mixtral = bundled_config("mistralai/Mixtral-8x7B-v0.1")
    assert "head_dim" not in mixtral or mixtral["head_dim"] is None
    for name, local in (
        ("implicit", mixtral),
        ("explicit", {**mixtral, "head_dim": 128}),
    ):
        p = provider(
            real_engine_config(
                tmp_path, f"mistralai--Mixtral-{name}", local, derived=True
            ),
            target_model="mistralai/Mixtral-8x7B-v0.1",
        )
        assert p.assumptions()["aisimulate"]["compared_geometry"]["head_dim"] == 128
    with pytest.raises(ValueError, match="head_dim"):
        provider(
            real_engine_config(
                tmp_path,
                "mistralai--Mixtral-wide",
                {**mixtral, "hidden_size": 8192},
                derived=True,
            ),
            target_model="mistralai/Mixtral-8x7B-v0.1",
        )
    # A changed latent or rope width is not the target's KV.
    for field, value in (("kv_lora_rank", 256), ("qk_rope_head_dim", 32)):
        changed = {**bf16, field: value}
        with pytest.raises(ValueError, match=field):
            provider(
                real_engine_config(
                    tmp_path, f"deepseek-ai--DeepSeek-V3-{field}", changed, derived=True
                ),
                target_model="deepseek-ai/DeepSeek-V3",
            )


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.parametrize(
    "target, gpu", [("Qwen/Qwen3.5-27B", "h100"), ("Qwen/Qwen3.5-35B-A3B", "h200")]
)
def test_a_multimodal_model_is_timed_as_its_language_model_only(tmp_path, target, gpu):
    """Qwen3.5, published as a vision-language model: its language model's
    geometry (the nested text config) is compared, and it is timed only
    when no multimodal input can reach the encoders AISimulate does not
    time."""
    raw = bundled_config(target)
    text = raw["text_config"]
    name = target.replace("/", "--")

    def config(suffix, local=raw, **kwargs):
        return real_engine_config(
            tmp_path, f"{name}-{suffix}", local, derived=True, **kwargs
        )

    for suffix, kwargs in (
        ("text", {"language_model_only": True}),
        ("zero", {"limit_mm_per_prompt": {"image": 0, "video": 0}}),
    ):
        p = provider(config(suffix, **kwargs), gpu=gpu, target_model=target)
        geometry = p.assumptions()["aisimulate"]["compared_geometry"]
        assert geometry["linear_num_value_heads"] == text["linear_num_value_heads"]
        assert geometry["num_key_value_heads"] == text["num_key_value_heads"]
    for suffix, kwargs in (
        ("default", {}),
        ("image-off", {"limit_mm_per_prompt": {"image": 0}}),
        (
            "embeds",
            {"limit_mm_per_prompt": {"image": 0, "video": 0}, "enable_mm_embeds": True},
        ),
    ):
        with pytest.raises(ValueError, match="language model only"):
            provider(config(suffix, **kwargs), gpu=gpu, target_model=target)
    # A changed delta-net width is not the target's state.
    wide = {**raw, "text_config": {**text, "linear_num_value_heads": 64}}
    with pytest.raises(ValueError, match="linear_num_value_heads"):
        provider(
            config("wide", wide, language_model_only=True), gpu=gpu, target_model=target
        )


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
def test_an_engine_runs_on_aisimulate_timing(tmp_path, monkeypatch):
    """`timing: aisimulate` through the engine: Qwen3-30B-A3B built on the
    meta device, one request completed, each step priced by AISimulate."""
    from vllm import LLM, SamplingParams

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    directory = model_dir(
        tmp_path, "Qwen--Qwen3-30B-A3B", bundled_config("Qwen/Qwen3-30B-A3B")
    )
    log = tmp_path / "steps.jsonl"
    llm = LLM(
        model=directory,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=4096,
        kv_cache_memory_bytes=1 << 30,
        enable_prefix_caching=False,
        enforce_eager=True,
        simulation_config={
            "simulate_forward": True,
            "timing": "aisimulate",
            "timing_args": {"gpu": "h100"},
            "log_path": str(log),
        },
    )
    try:
        (output,) = llm.generate(
            [{"prompt_token_ids": [5] * 1024}],
            SamplingParams(max_tokens=4, ignore_eos=True, detokenize=False),
            use_tqdm=False,
        )
        assert len(output.outputs[0].token_ids) == 4
        records = [json.loads(line) for line in log.read_text().splitlines()]
        (timing,) = [r["timing"] for r in records if "timing" in r]
        assert timing["aisimulate"]["target_model"] == "Qwen/Qwen3-30B-A3B"
        assert timing["aisimulate"]["source"] == "aic"
        steps = [r for r in records if "step" in r]
        assert steps and all(r["cost"]["breakdown"]["aisimulate_ms"] > 0 for r in steps)
    finally:
        del llm


V4 = "deepseek-ai/DeepSeek-V4-Flash"


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
def test_deepseek_v4_ratios_are_compared_as_the_native_helper_resolves_them(
    tmp_path,
):
    published = bundled_config(V4)
    p = provider(
        real_engine_config(tmp_path, "deepseek-ai--DeepSeek-V4-Flash", published),
        gpu="b200",
    )
    record = p.assumptions()["aisimulate"]
    assert record["compared_geometry"]["compress_ratios"][:4] == [0, 0, 4, 128]
    assert (record["expert_dtype"], p.config["moe_quant_mode"]) == (
        "fp4",
        "w4a8_mxfp4_mxfp8",
    )
    assert (record["kv_cache_format"], p.config["kvcache_quant_mode"]) == (
        "fp8_ds_mla",
        "fp8",
    )
    # The legacy spelling: layer 2's ratio 4 -> 128.
    legacy = {**published, "compress_ratios": list(published["compress_ratios"])}
    legacy["compress_ratios"][2] = 128
    with pytest.raises(ValueError, match="compress_ratios"):
        provider(
            real_engine_config(tmp_path, "deepseek-ai--DeepSeek-V4-legacy", legacy),
            gpu="b200",
            target_model=V4,
        )
    # The class's own spelling (layer types and their rates), one rate changed.
    from vllm.engine.arg_utils import EngineArgs  # noqa: F401

    native = (
        type(
            real_engine_config(
                tmp_path, "deepseek-ai--DeepSeek-V4-x", published
            ).model_config.hf_text_config
        )
        .from_dict(published)
        .to_dict()
    )
    native.pop("compress_ratios", None)
    rate = next(k for k, v in native["compress_rates"].items() if v == 4)
    native["compress_rates"] = {**native["compress_rates"], rate: 128}
    with pytest.raises(ValueError, match="compress_ratios"):
        provider(
            real_engine_config(tmp_path, "deepseek-ai--DeepSeek-V4-rates", native),
            gpu="b200",
            target_model=V4,
        )


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
def test_deepseek_v4_modes_and_cache_precision_with_the_real_package():
    from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel

    from vllm.v1.worker.simulated.aisimulate_timing import rank_metrics

    published = HfConfig(bundled_config(V4))
    tp4 = engine_config(V4, published, tensor_parallel_size=4)
    explicit = provider(tp4, gpu="b200")
    # BF16 attention over the packed FP8 cache resolves to op-level estimates.
    resolved = explicit.assumptions()["aisimulate"]["resolved_config"]
    assert (resolved["estimation_mode"], resolved["kvcache_quant_mode"]) == (
        "op_level",
        "fp8",
    )
    default = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(
            model=V4,
            system="b200_sxm",
            backend="vllm",
            worker_type="aggregated",
            tp=4,
            moe_tp_size=4,
            moe_ep_size=1,
            fallback_policy="deny",
        )
    )
    step = sim_step(0, sim_req("p", 1024, 0, 1024), sim_req("d", 1, 2048, 1024))
    assert explicit.estimate(step).device_s * 1000 == pytest.approx(
        default.estimate_forward_pass_time_ms(rank_metrics(list(step.requests))),
        rel=1e-9,
    )
    # An explicit FP8 cache is the same; BF16 has no V4 tables.
    provider(engine_config(V4, published, cache_dtype="fp8"), gpu="b200")
    with pytest.raises(ValueError, match="packed FP8 cache"):
        provider(engine_config(V4, published, cache_dtype="bfloat16"), gpu="b200")
    # Ready on H200 at TP1, but no MoE data for its shapes: refused at startup.
    with pytest.raises(ValueError, match="cannot time a"):
        provider(engine_config(V4, published), gpu="h200")


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.parametrize("cache_dtype", ["auto", "fp8"])
def test_a_deepseek_v4_engine_runs_on_aisimulate_timing(
    tmp_path, monkeypatch, cache_dtype
):
    """The provider is built before the model (cache dtype still `auto`):
    V4-Flash on the meta device, one request, every step priced."""
    from vllm import LLM, SamplingParams

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    directory = model_dir(
        tmp_path, "deepseek-ai--DeepSeek-V4-Flash", bundled_config(V4)
    )
    log = tmp_path / "steps.jsonl"
    llm = LLM(
        model=directory,
        skip_tokenizer_init=True,
        max_model_len=4096,
        kv_cache_memory_bytes=4 << 30,
        kv_cache_dtype=cache_dtype,
        enable_prefix_caching=False,
        enforce_eager=True,
        simulation_config={
            "simulate_forward": True,
            "timing": "aisimulate",
            "timing_args": {"gpu": "b200"},
            "log_path": str(log),
        },
    )
    try:
        (output,) = llm.generate(
            [{"prompt_token_ids": [5] * 1024}],
            SamplingParams(max_tokens=4, ignore_eos=True, detokenize=False),
            use_tqdm=False,
        )
        assert len(output.outputs[0].token_ids) == 4
        records = [json.loads(line) for line in log.read_text().splitlines()]
        (timing,) = [r["timing"]["aisimulate"] for r in records if "timing" in r]
        assert (timing["kv_cache_dtype"], timing["kv_cache_format"]) == (
            cache_dtype,
            "fp8_ds_mla",
        )
        steps = [r for r in records if "step" in r and r["step"]["requests"]]
        costs = [r["cost"]["breakdown"]["aisimulate_ms"] for r in steps]
        assert steps and all(math.isfinite(c) and c > 0 for c in costs)
    finally:
        del llm


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.parametrize("k", [1, 3])
def test_deepseek_v3_mtp_depths_match_the_pinned_estimator(k):
    from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel

    from vllm.v1.worker.simulated.aisimulate_timing import rank_metrics

    local = HfConfig(bundled_config(V3))
    p = provider(
        engine_config(V3, local, tensor_parallel_size=8, speculative=mtp(k=k)),
        gpu="h200",
    )
    direct = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(
            model=V3,
            system="h200_sxm",
            backend="vllm",
            worker_type="aggregated",
            tp=8,
            moe_tp_size=8,
            moe_ep_size=1,
            nextn=k,
            kvcache_quant_mode="bfloat16",
            fallback_policy="deny",
        )
    )
    drafted = dataclasses.replace(sim_req("d", 1 + k, 1024, 512), num_spec_tokens=k)
    step = sim_step(
        0, *[dataclasses.replace(drafted, req_id=f"d{i}") for i in range(8)]
    )
    ms = p.estimate(step).device_s * 1000
    assert ms == pytest.approx(
        direct.estimate_forward_pass_time_ms(rank_metrics(list(step.requests))),
        rel=1e-9,
    )
    # A partial-width step is priced at the configured width.
    partial = sim_step(1, *[sim_req(f"e{i}", 1, 1024, 512) for i in range(8)])
    assert p.estimate(partial).device_s * 1000 == pytest.approx(ms, rel=1e-9)


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.parametrize(
    "target, local",
    [
        ("deepseek-ai/DeepSeek-V3.2", "deepseek-ai/DeepSeek-V3.2"),
        ("zai-org/GLM-5.2-FP8", "zai-org/GLM-5.2"),
    ],
)
def test_dsa_sparse_mla_is_timed_with_its_indexer_geometry(tmp_path, target, local):
    """DeepSeek-V3.2's and GLM-5's sparse MLA (DSA), timed as the published
    FP8 deployment from a BF16 local copy: the latent's and the indexer's
    geometry compared (GLM-5's indexer layers included), op-level estimates
    over a BF16 cache."""
    raw = {k: v for k, v in bundled_config(local).items() if k != "quantization_config"}
    name = local.replace("/", "--")

    def config(suffix, changed=raw, **kwargs):
        return real_engine_config(
            tmp_path, f"{name}-{suffix}", changed, derived=True,
            tensor_parallel_size=8, **kwargs,
        )

    p = provider(config("bf16"), gpu="h200", target_model=target)
    a = p.assumptions()["aisimulate"]
    assert (a["resolved_config"]["estimation_mode"], a["config"]["kvcache_quant_mode"]) == (
        "op_level", "bfloat16",
    )
    for field in ("index_n_heads", "index_head_dim", "index_topk", "index_topk_freq"):
        assert a["compared_geometry"][field] == raw.get(field)
    # Sparse MLA: not stated.
    assert not any("cached-prefix timing limitation for plain-MLA" in x for x in a["approximations"])
    # Another indexer is not the target's.
    with pytest.raises(ValueError, match="index_n_heads"):
        provider(
            config("indexer", {**raw, "index_n_heads": raw["index_n_heads"] * 2}),
            gpu="h200", target_model=target,
        )
    # An FP8 cache, under any of its names, is FlashMLA's packed one, timed
    # in one FP8 mode: the provider's estimate is the pinned estimator's.
    from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel

    from vllm.v1.worker.simulated.aisimulate_timing import rank_metrics

    step = sim_step(0, *[sim_req(f"d{i}", 1, 1024, 512) for i in range(8)])
    estimates = set()
    for alias in ("fp8", "fp8_e4m3", "fp8_ds_mla"):
        packed = config(alias, kv_cache_dtype=alias)
        q = provider(packed, gpu="h200", target_model=target)
        b = q.assumptions()["aisimulate"]
        assert (b["kv_cache_format"], b["config"]["kvcache_quant_mode"]) == (
            "fp8_ds_mla", "fp8",
        )
        # What was configured stays on record beside the effective format.
        assert b["kv_cache_dtype"] == packed.cache_config.cache_dtype
        estimates.add(q.estimate(step).device_s * 1000)
    (ms,) = estimates
    direct = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(**{**b["config"], "fallback_policy": "deny"})
    )
    assert b["config"]["kvcache_quant_mode"] == "fp8"
    assert ms == pytest.approx(
        direct.estimate_forward_pass_time_ms(rank_metrics(list(step.requests))),
        rel=1e-9,
    )
    assert ms != pytest.approx(p.estimate(step).device_s * 1000, rel=1e-9)
    if local == "zai-org/GLM-5.2":
        # On B200 a GPU resolves its `auto` cache to FP8, this host to BF16:
        # the cache is named, or already resolved by the checkpoint's sidecar.
        with pytest.raises(ValueError, match="kv_cache_dtype fp8 .* or bfloat16"):
            provider(config("b200"), gpu="b200", target_model=target)
        formats = {
            dtype: provider(
                config(f"b200-{dtype}", kv_cache_dtype=dtype), gpu="b200",
                target_model=target,
            ).assumptions()["aisimulate"]["kv_cache_format"]
            for dtype in ("bfloat16", "fp8", "fp8_e4m3")
        }
        assert formats == {
            "bfloat16": "bfloat16", "fp8": "fp8_ds_mla", "fp8_e4m3": "fp8_ds_mla",
        }


def dcp_engine_config(tmp_path, local, dcp, **kwargs):
    """A BF16 local copy of a published MLA model at TP2 and DCP `dcp`."""
    raw = {
        k: v for k, v in bundled_config(local).items() if k != "quantization_config"
    }
    return real_engine_config(
        tmp_path / f"dcp{dcp}-{len(kwargs)}",
        local.replace("/", "--"),
        raw,
        derived=True,
        tensor_parallel_size=2,
        decode_context_parallel_size=dcp,
        **kwargs,
    )


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
def test_the_real_package_times_dense_mla_decode_context_parallelism(tmp_path):
    """DeepSeek-V3 at DCP2 is the pinned estimator's own DCP2 profile, given
    the requests' global lengths (it stripes the decode KV and adds the
    merge itself): a cached-context prefill chunk and decodes of odd
    contexts. DCP1 keeps the profile without a DCP size."""
    from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel

    from vllm.v1.worker.simulated.aisimulate_timing import rank_metrics

    target = "deepseek-ai/DeepSeek-V3"
    p = provider(
        dcp_engine_config(tmp_path, target, 2), gpu="h200", target_model=target
    )
    record = p.assumptions()["aisimulate"]
    assert (record["source"], record["readiness"]) == ("aic", "ready")
    assert record["resolved_config"]["estimation_mode"] == "op_level"
    assert (p.config["dcp"], p.config["worker_type"]) == (2, "aggregated")
    assert record["decode_context_parallel"] == {
        "size": 2,
        "comm_backend": "ag_rs",
        "q_replicate": False,
    }
    assert all(probe["ms"] > 0 for probe in record["startup_probes"])
    one = provider(
        dcp_engine_config(tmp_path, target, 1), gpu="h200", target_model=target
    )
    assert one.config["dcp"] is None
    assert one.assumptions()["aisimulate"]["decode_context_parallel"] is None
    direct = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(**p.config)
    )
    for step in (
        sim_step(0, sim_req("chunk", 512, 1001, 2000), sim_req("d", 1, 1023, 1000)),
        sim_step(1, *[sim_req(f"d{i}", 1, 3001 + i, 3000) for i in range(4)]),
    ):
        ms = p.estimate(step).device_s * 1000
        assert ms == pytest.approx(
            direct.estimate_forward_pass_time_ms(rank_metrics(list(step.requests))),
            rel=1e-9,
        )
        assert ms != pytest.approx(one.estimate(step).device_s * 1000, rel=1e-3)


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.parametrize(
    "variant, problem",
    [
        ({"dcp_comm_backend": "a2a"}, "dcp_comm_backend a2a"),
        ({"dcp_q_replicate": True}, "dcp_q_replicate"),
    ],
)
def test_dcp_merge_variants_the_estimator_cannot_set_are_refused(
    tmp_path, variant, problem
):
    """The estimator's forward-pass config sets the DCP size alone, pricing
    vLLM's default merge: another merge is refused, not timed as it."""
    config = dcp_engine_config(tmp_path, "deepseek-ai/DeepSeek-V3", 2, **variant)
    with pytest.raises(ValueError, match=problem):
        provider(config, gpu="h200", target_model="deepseek-ai/DeepSeek-V3")


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
def test_glm_5s_dcp_defaults_leave_it_timed_without_dcp(tmp_path):
    """GLM-5 sets the a2a merge and Q replication even without DCP: they
    apply only when DCP is on, so GLM-5 at DCP1 is timed as before."""
    raw = {
        k: v
        for k, v in bundled_config("zai-org/GLM-5.2").items()
        if k != "quantization_config"
    }
    config = real_engine_config(
        tmp_path, "zai-org--GLM-5.2", raw, derived=True, tensor_parallel_size=8
    )
    assert (
        config.parallel_config.dcp_comm_backend,
        config.parallel_config.dcp_q_replicate,
    ) == ("a2a", True)
    p = provider(config, gpu="h200", target_model="zai-org/GLM-5.2-FP8")
    assert p.config["dcp"] is None
    assert p.assumptions()["aisimulate"]["decode_context_parallel"] is None


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
def test_a_bundled_config_the_package_would_download_is_read_locally(tmp_path):
    """Kimi-K2-Instruct's and Mixtral's configs ship with the package, which
    lists them as not pre-downloaded and would fetch the published ones:
    the provider hands it a directory of its own bundled config instead."""
    import json as json_module
    import os

    from aisim_core.sdk.common import DefaultHFModels

    for target, gpu, tp in (
        ("moonshotai/Kimi-K2-Instruct", "b200", 8),
        ("mistralai/Mixtral-8x7B-v0.1", "h100", 2),
    ):
        assert target not in DefaultHFModels
        raw = {k: v for k, v in bundled_config(target).items() if k != "quantization_config"}
        p = provider(
            real_engine_config(tmp_path, target.replace("/", "--") + "-local", raw,
                               derived=True, tensor_parallel_size=tp),
            gpu=gpu, target_model=target,
        )
        a = p.assumptions()["aisimulate"]
        directory = p.config["model"]
        assert os.path.isdir(directory) and a["target_config_source"] == "bundled, local copy"
        with open(os.path.join(directory, "config.json")) as f:
            assert json_module.load(f) == bundled_config(target)
        assert a["resolved_config"]["estimation_mode"] == "op_level"
    # A listed target is named as before.
    p = provider(engine_config(), gpu="h100")
    assert p.config["model"] == "Qwen/Qwen3-30B-A3B"


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.parametrize(
    "target, gpu, kwargs, field, changed",
    [
        # Gemma4: its global layers' KV heads (a per-layer field its
        # heterogeneous config reads only as published).
        ("google/gemma-4-26B-A4B", "h100", {"language_model_only": True},
         "num_global_key_value_heads", 4),
        ("XiaomiMiMo/MiMo-V2-Flash", "h200", {}, "swa_num_key_value_heads", 16),
        ("meta-models/Muse-Glimmer-30B", "h200", {"language_model_only": True},
         "sliding_window", 4096),
    ],
)
def test_sliding_window_families_are_timed_with_their_layer_kinds(
    tmp_path, target, gpu, kwargs, field, changed
):
    """Gemma4, MiMo-V2-Flash and Muse-Glimmer: sliding and full layers of
    their own KV heads and widths, compared kind by kind (a changed one is not
    the target's); op-level estimates over a BF16 cache."""
    raw = {k: v for k, v in bundled_config(target).items() if k != "quantization_config"}
    name = target.replace("/", "--")

    def config(suffix, local):
        return real_engine_config(tmp_path, f"{name}-{suffix}", local, derived=True, **kwargs)

    p = provider(config("bf16", raw), gpu=gpu, target_model=target)
    a = p.assumptions()["aisimulate"]
    assert (a["resolved_config"]["estimation_mode"], a["config"]["kvcache_quant_mode"]) == (
        "op_level", "bfloat16",
    )
    text = raw.get("text_config", raw)
    if field == "num_global_key_value_heads":
        # Held per layer: the global layers' own heads and width.
        per_layer = a["compared_geometry"]["per_layer_kv"]
        full = [i for i, kind in enumerate(text["layer_types"]) if kind == "full_attention"]
        assert {per_layer[i] for i in full} == {(text["global_head_dim"], text[field])}
        assert {per_layer[i] for i in range(len(per_layer)) if i not in full} == {
            (text["head_dim"], text["num_key_value_heads"])
        }
        field = "per_layer_kv"
    else:
        assert a["compared_geometry"][field] == text[field]
    changed_text = {**text, ("num_global_key_value_heads" if field == "per_layer_kv" else field): changed}
    local = {**raw, "text_config": changed_text} if "text_config" in raw else changed_text
    with pytest.raises(ValueError, match=field):
        provider(config("changed", local), gpu=gpu, target_model=target)


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
def test_mimo_v2_flash_is_priced_with_its_own_layer_kinds(tmp_path):
    """The SDK reads MiMo's published pattern as 9 full and 39 sliding layers."""
    from aisim_core.sdk import config as sdk_config
    from aisim_core.sdk.models import get_model

    target = "XiaomiMiMo/MiMo-V2-Flash"
    raw = {k: v for k, v in bundled_config(target).items() if k != "quantization_config"}
    local = real_engine_config(tmp_path, "mimo-bf16", raw, derived=True)
    p = provider(local, gpu="h200", target_model=target)
    a = p.assumptions()["aisimulate"]
    assert a["target_config_source"] == "bundled"
    assert p.config["model"] == target
    assert a["compared_geometry"]["hybrid_layer_pattern"] == raw["hybrid_layer_pattern"]
    model = get_model(
        p.config["model"],
        sdk_config.ModelConfig(tp_size=1, moe_tp_size=1, moe_ep_size=1),
        "vllm",
    )
    assert model._count_layer_types() == {
        "global_dense": 1, "global_moe": 8, "swa_moe": 39, "swa_dense": 0,
    }
    # Each phase's attention: (layers, window, KV heads) of each kind.
    window = raw["sliding_window_size"]
    for ops in (model.context_ops, model.generation_ops):
        attention = sorted(
            (op._scale_factor, op._window_size, op._n_kv)
            for op in ops
            if type(op).__name__.endswith("Attention")
        )
        assert attention == [
            (1.0, 0, raw["num_key_value_heads"]),
            (8.0, 0, raw["num_key_value_heads"]),
            (39.0, window, raw["swa_num_key_value_heads"]),
        ]


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.parametrize(
    "target, gpu, tp, kwargs, derived, modes",
    [
        # MiniMax-M2.x: a BF16 copy of its FP8 checkpoint, timed as published
        # (AISimulate has no TP8 for it).
        ("MiniMaxAI/MiniMax-M2.5", "h200", 4, {}, True, ("fp8_block", "fp8_block")),
        ("MiniMaxAI/MiniMax-M2.7", "h200", 4, {}, True, ("fp8_block", "fp8_block")),
        # Qwen3-VL, dense and MoE, served as its language model.
        ("Qwen/Qwen3-VL-8B-Instruct", "h100", 1, {"language_model_only": True}, False,
         ("bfloat16", "bfloat16")),
        ("Qwen/Qwen3-VL-30B-A3B-Instruct", "h100", 2, {"language_model_only": True}, False,
         ("bfloat16", "bfloat16")),
    ],
)
def test_full_attention_families_are_timed_as_published(
    tmp_path, target, gpu, tp, kwargs, derived, modes
):
    """MiniMax-M2.x and Qwen3-VL: full attention of their own KV heads,
    compared (a changed head count is not the target's); op-level estimates
    of the published precision over a BF16 cache."""
    raw = bundled_config(target)
    local_raw = (
        {k: v for k, v in raw.items() if k not in ("quantization_config", "auto_map")}
        if derived
        else raw
    )
    name = target.replace("/", "--")

    def config(suffix, local):
        return real_engine_config(
            tmp_path, f"{name}-{suffix}", local, derived=derived,
            tensor_parallel_size=tp, **kwargs,
        )

    p = provider(config("local", local_raw), gpu=gpu, target_model=target)
    a = p.assumptions()["aisimulate"]
    assert a["resolved_config"]["estimation_mode"] == "op_level"
    assert (a["config"]["gemm_quant_mode"], a["config"]["moe_quant_mode"]) == modes
    assert a["config"]["kvcache_quant_mode"] == "bfloat16"
    text = local_raw.get("text_config", local_raw)
    assert a["compared_geometry"]["num_key_value_heads"] == text["num_key_value_heads"]
    changed_text = {**text, "num_key_value_heads": text["num_key_value_heads"] // 2}
    changed = {**local_raw, "text_config": changed_text} if "text_config" in local_raw else changed_text
    with pytest.raises(ValueError, match="num_key_value_heads"):
        provider(config("changed", changed), gpu=gpu, target_model=target)


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.parametrize("tp", [4, 8])
def test_kimi_k3_is_timed_with_its_mla_modules(tmp_path, tp):
    """Kimi-K3 (KDA and MLA layers, latent SiTU experts): a BF16 copy of its
    MXFP4-expert checkpoint timed as published (BF16 GEMMs, w4a16_mxfp4
    experts) over a BF16 cache, its MLA and linear attention geometry
    compared (a changed KDA head width is not the target's). AISimulate
    prices its MLA layers from MLA-module rows, falling back silently to a
    GQA stack where a module row is missing: the rows answer, both phases."""
    from aisim_core.sdk import config as sdk_config
    from aisim_core.sdk.engine import _evaluate_single_op
    from aisim_core.sdk.models import get_model
    from aisim_core.sdk.operations.overlap import FallbackOp
    from aisim_core.sdk.perf_database import get_database

    target = "moonshotai/Kimi-K3"
    raw = bundled_config(target)
    text = {k: v for k, v in raw["text_config"].items() if k != "quantization_config"}
    local = {**raw, "text_config": text}

    def config(suffix, local):
        return real_engine_config(
            tmp_path, f"kimi-k3-{suffix}", local, derived=True,
            language_model_only=True, tensor_parallel_size=tp,
        )

    p = provider(config("bf16", local), gpu="b200", target_model=target)
    a = p.assumptions()["aisimulate"]
    assert a["resolved_config"]["estimation_mode"] == "op_level"
    c = a["config"]
    assert (c["gemm_quant_mode"], c["moe_quant_mode"], c["kvcache_quant_mode"]) == (
        "bfloat16", "w4a16_mxfp4", "bfloat16",
    )
    assert a["compared_geometry"]["linear_attn_config"] == text["linear_attn_config"]
    assert a["compared_geometry"]["kv_lora_rank"] == text["kv_lora_rank"]
    assert any("cached-prefix timing limitation for plain-MLA" in x for x in a["approximations"])

    model = get_model(
        p.config["model"],
        sdk_config.ModelConfig(tp_size=tp, moe_tp_size=1, moe_ep_size=tp),
        "vllm",
    )
    # The data the estimator resolved (backend_version None: its default).
    database = get_database("b200_sxm", "vllm", a["resolved_config"]["backend_version"])
    for context, ops, shape in (
        (True, model.context_ops, {"batch_size": 1, "s": 1024, "prefix": 0}),
        (False, model.generation_ops, {"batch_size": 4, "s": 1024, "prefix": 0}),
    ):
        (block,) = [op for op in ops if isinstance(op, FallbackOp)]
        result = _evaluate_single_op(
            database, block._primary, is_context=context, x=None,
            imbalance_correction_scale=1.0, **shape,
        )
        assert float(getattr(result, "latency", result)) > 0

    kda = {**text["linear_attn_config"], "head_dim": 64}
    changed = {**raw, "text_config": {**text, "linear_attn_config": kda}}
    with pytest.raises(ValueError, match="linear_attn_config"):
        provider(config("changed", changed), gpu="b200", target_model=target)


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
def test_each_caller_reads_its_own_bundled_snapshot(tmp_path):
    """A bundled config the package would download is copied, with its
    quantization sidecar or explicitly without one, into a snapshot private
    to its caller, intact for as long as the caller keeps it: ranks starting
    together never read another's half-written copy."""
    import json as json_module
    import os
    import threading

    from vllm.v1.worker.simulated.aisimulate_timing import _offline_model

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    config = {"architectures": ["MixtralForCausalLM"], "pad": "x" * 200_000}
    with_sidecar = bundle / "org--with_config.json"
    with_sidecar.write_text(json_module.dumps(config))
    (bundle / "org--with_hf_quant_config.json").write_text('{"quantization": {}}')
    without = bundle / "org--without_config.json"
    without.write_text(json_module.dumps(config))

    model, snapshot = _offline_model("org/with", str(with_sidecar))
    assert sorted(os.listdir(model)) == ["config.json", "hf_quant_config.json"]
    # No sidecar bundled: none in the snapshot, whatever another one held.
    other, other_snapshot = _offline_model("org/without", str(without))
    assert other != model and os.listdir(other) == ["config.json"]
    # A listed model is named, not copied.
    assert _offline_model("Qwen/Qwen3-30B-A3B", "unused") == ("Qwen/Qwen3-30B-A3B", None)

    errors, held = [], []

    def start():
        try:
            directory, keep = _offline_model("org/with", str(with_sidecar))
            held.append(keep)
            for _ in range(50):
                with open(os.path.join(directory, "config.json")) as f:
                    assert json_module.load(f) == config
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=start) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == [] and len({keep.name for keep in held}) == 8
    # The first snapshot is still whole while kept, gone once released.
    with open(os.path.join(model, "config.json")) as f:
        assert json_module.load(f) == config
    snapshot.cleanup()
    assert not os.path.exists(model)


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
def test_kimi_k2_5_is_timed_with_its_mixed_precision(tmp_path):
    """Kimi-K2.5 (a vision-language wrapper served as its language model), a
    BF16 local copy timed as the published checkpoint: AISimulate's own
    reading of its compressed-tensors groups, BF16 GEMMs and int4 experts,
    and the nested text config's MLA geometry compared."""
    target = "moonshotai/Kimi-K2.5"
    raw = bundled_config(target)
    raw = {**raw, "text_config": {k: v for k, v in raw["text_config"].items()
                                  if k != "quantization_config"}}
    raw.pop("quantization_config", None)
    p = provider(
        real_engine_config(tmp_path, "moonshotai--Kimi-K2.5-bf16", raw, derived=True,
                           tensor_parallel_size=8, language_model_only=True,
                           trust_remote_code=True),
        gpu="b200", target_model=target,
    )
    a = p.assumptions()["aisimulate"]
    assert {k: a["config"][k] for k in ("gemm_quant_mode", "moe_quant_mode", "fmha_quant_mode")} == {
        "gemm_quant_mode": "bfloat16", "moe_quant_mode": "int4_wo", "fmha_quant_mode": "bfloat16",
    }
    assert a["resolved_config"]["estimation_mode"] == "op_level"
    assert a["compared_geometry"]["kv_lora_rank"] == raw["text_config"]["kv_lora_rank"]


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.parametrize("k", [1, 3])
@pytest.mark.parametrize(
    "target, local",
    [
        ("deepseek-ai/DeepSeek-V3.2", "deepseek-ai/DeepSeek-V3.2"),
        ("zai-org/GLM-5.2-FP8", "zai-org/GLM-5.2"),
    ],
)
def test_dsa_mtp_depths_match_the_pinned_estimator(tmp_path, target, local, k):
    """DeepSeek-V3.2's and GLM-5's one MTP layer is AISimulate's MTP depth k,
    its estimates the estimator's own (op-level, BF16 cache)."""
    from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel

    from vllm.v1.worker.simulated.aisimulate_timing import rank_metrics

    raw = {key: v for key, v in bundled_config(local).items() if key != "quantization_config"}
    p = provider(
        real_engine_config(
            tmp_path, f"{local.replace('/', '--')}-mtp{k}", raw, derived=True,
            tensor_parallel_size=8,
            speculative_config={"method": "mtp", "num_speculative_tokens": k},
        ),
        gpu="h200",
        target_model=target,
    )
    speculation = p.assumptions()["aisimulate"]["speculation"]
    assert (p.config["nextn"], speculation["draft_architectures"]) == (
        k, ["DeepseekV32MTPModel"],
    )
    direct = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(
            model=target, system="h200_sxm", backend="vllm", worker_type="aggregated",
            tp=8, moe_tp_size=8, moe_ep_size=1, nextn=k,
            gemm_quant_mode="fp8_block", moe_quant_mode="fp8_block",
            fmha_quant_mode="bfloat16", comm_quant_mode="half",
            kvcache_quant_mode="bfloat16", estimation_mode="op_level",
            fallback_policy="deny",
        )
    )
    drafted = dataclasses.replace(sim_req("d", 1 + k, 1024, 512), num_spec_tokens=k)
    step = sim_step(0, *[dataclasses.replace(drafted, req_id=f"d{i}") for i in range(8)])
    assert p.estimate(step).device_s * 1000 == pytest.approx(
        direct.estimate_forward_pass_time_ms(rank_metrics(list(step.requests))), rel=1e-9,
    )


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.parametrize("k", [1, 3])
def test_qwen3_5_mtp_depths_match_the_pinned_estimator(tmp_path, k):
    """Qwen3.5's one MTP layer (in its text config), served as its language
    model, is AISimulate's MTP depth k like DeepSeek's."""
    from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel

    from vllm.v1.worker.simulated.aisimulate_timing import rank_metrics

    target = "Qwen/Qwen3.5-35B-A3B"
    p = provider(
        real_engine_config(
            tmp_path,
            f"Qwen--Qwen3.5-35B-A3B-mtp{k}",
            bundled_config(target),
            derived=True,
            language_model_only=True,
            speculative_config={"method": "mtp", "num_speculative_tokens": k},
        ),
        gpu="h200",
        target_model=target,
    )
    speculation = p.assumptions()["aisimulate"]["speculation"]
    assert (p.config["nextn"], speculation["draft_architectures"]) == (
        k,
        ["Qwen3_5MoeMTP"],
    )
    # Its drafter priced as the hybrid target's layers: stated.
    assert any(
        "full-attention layer, is priced as the hybrid target's" in a
        for a in p.assumptions()["aisimulate"]["approximations"]
    )
    direct = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(
            model=target,
            system="h200_sxm",
            backend="vllm",
            worker_type="aggregated",
            tp=1,
            moe_tp_size=1,
            moe_ep_size=1,
            nextn=k,
            kvcache_quant_mode="bfloat16",
            estimation_mode="op_level",
            fallback_policy="deny",
        )
    )
    drafted = dataclasses.replace(sim_req("d", 1 + k, 1024, 512), num_spec_tokens=k)
    step = sim_step(
        0, *[dataclasses.replace(drafted, req_id=f"d{i}") for i in range(8)]
    )
    assert p.estimate(step).device_s * 1000 == pytest.approx(
        direct.estimate_forward_pass_time_ms(rank_metrics(list(step.requests))),
        rel=1e-9,
    )


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.parametrize("k", [1, 2])
def test_nemotron_hs_mtp_depths_match_the_pinned_estimator(tmp_path, k):
    """Nemotron-H's one MTP module (the published Ultra's, its
    `num_nextn_predict_layers`) is AISimulate's MTP depth k like DeepSeek's
    and Qwen3.5's: the provider's estimate is the estimator's own, and the
    drafter priced as the target's attention / Mamba2 / MoE mix is
    stated."""
    from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel

    from vllm.v1.worker.simulated.aisimulate_timing import rank_metrics

    target = "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16"
    p = provider(
        real_engine_config(
            tmp_path,
            f"nvidia--NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16-mtp{k}",
            bundled_config(target),
            speculative_config={
                "method": "mtp",
                "num_speculative_tokens": k,
            },
        ),
        gpu="h100",
        target_model=target,
    )
    speculation = p.assumptions()["aisimulate"]["speculation"]
    assert (p.config["nextn"], speculation["draft_architectures"]) == (
        k,
        ["NemotronHMTPModel"],
    )
    # Its drafter priced as the hybrid target's layers: stated.
    assert any(
        "reuses the target's attention-plus-MoE stack" in a
        for a in p.assumptions()["aisimulate"]["approximations"]
    )
    direct = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(
            model=target,
            system="h100_sxm",
            backend="vllm",
            worker_type="aggregated",
            tp=1,
            moe_tp_size=1,
            moe_ep_size=1,
            nextn=k,
            kvcache_quant_mode="bfloat16",
            estimation_mode="op_level",
            fallback_policy="deny",
        )
    )
    drafted = dataclasses.replace(sim_req("d", 1 + k, 1024, 512), num_spec_tokens=k)
    step = sim_step(
        0, *[dataclasses.replace(drafted, req_id=f"d{i}") for i in range(8)]
    )
    assert p.estimate(step).device_s * 1000 == pytest.approx(
        direct.estimate_forward_pass_time_ms(rank_metrics(list(step.requests))),
        rel=1e-9,
    )


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
def test_a_deepseek_v3_mtp_engine_runs_on_aisimulate_timing(tmp_path, monkeypatch):
    """Native single-module MTP through the engine: drafts scheduled and
    accepted (sampled), every step priced at depth 1."""
    from vllm import LLM, SamplingParams

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    directory = model_dir(tmp_path, "deepseek-ai--DeepSeek-V3", bundled_config(V3))
    log = tmp_path / "steps.jsonl"
    llm = LLM(
        model=directory,
        skip_tokenizer_init=True,
        max_model_len=4096,
        kv_cache_memory_bytes=1 << 30,
        enable_prefix_caching=False,
        enforce_eager=True,
        speculative_config={"method": "mtp", "num_speculative_tokens": 1},
        simulation_config={
            "simulate_forward": True,
            "timing": "aisimulate",
            "timing_args": {"gpu": "h200"},
            "spec_acceptance_rates": [0.7],
            "log_path": str(log),
        },
    )
    try:
        (output,) = llm.generate(
            [{"prompt_token_ids": [5] * 512}],
            SamplingParams(max_tokens=16, ignore_eos=True, detokenize=False),
            use_tqdm=False,
        )
        assert len(output.outputs[0].token_ids) == 16
        records = [json.loads(line) for line in log.read_text().splitlines()]
        (timing,) = [r["timing"]["aisimulate"] for r in records if "timing" in r]
        assert timing["config"]["nextn"] == 1
        assert timing["speculation"]["verify_width"] == 2
        steps = [r for r in records if "step" in r and r["step"]["requests"]]
        drafted = [r for r in steps if r["cost"]["breakdown"].get("spec_draft_tokens")]
        assert drafted, "no step scheduled drafts"
        assert all(r["cost"]["breakdown"]["aisimulate_ms"] > 0 for r in steps)
        # Accepted drafts are recorded (sampled), not priced.
        assert any(r["cost"].get("num_accepted") for r in drafted)
        # The rank's own acceptance records: every drafted request, each step,
        # as the step's counts.
        logged = {
            r["spec_acceptance"]["step_index"]: r["spec_acceptance"]["requests"]
            for r in records
            if "spec_acceptance" in r
        }
        for r in drafted:
            expected = {
                q["req_id"]: [q["num_spec_tokens"], a]
                for q, a in zip(r["step"]["requests"], r["cost"]["num_accepted"])
                if q["num_spec_tokens"]
            }
            assert logged.pop(r["step"]["step_index"]) == expected
        assert not logged
    finally:
        del llm


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
def test_deepseek_v3_mtp_draft_precision_through_native_configs(tmp_path):
    """Real `EngineArgs`/`SpeculativeConfig`: the draft inheriting the
    target's precision is accepted; its own KV cache dtype or LM-head
    quantization is not."""
    v3 = bundled_config(V3)
    spec = {"method": "mtp", "num_speculative_tokens": 1}
    config = real_engine_config(
        tmp_path, "deepseek-ai--DeepSeek-V3", v3, speculative_config=spec
    )
    assert config.speculative_config.draft_model_config.architectures == [
        "DeepSeekMTPModel"
    ]
    p = provider(config, gpu="h200")
    assert p.config["nextn"] == 1
    for name, extra, problem in (
        ("kv", {"kv_cache_dtype": "fp8"}, "draft KV cache dtype fp8"),
        (
            "head",
            {"draft_lm_head_quantization": "fp8"},
            "draft LM head quantization fp8",
        ),
    ):
        config = real_engine_config(
            tmp_path,
            f"deepseek-ai--DeepSeek-V3-{name}",
            v3,
            speculative_config={**spec, **extra},
        )
        with pytest.raises(ValueError, match=problem):
            provider(config, gpu="h200", target_model=V3)


V4_FLASH = "deepseek-ai/DeepSeek-V4-Flash"


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
def test_a_deepseek_v4_mtp_engine_builds_its_draft_layer_on_aisimulate_timing(
    tmp_path, monkeypatch
):
    """Native single-module MTP of DeepSeek-V4 through the engine: the CPU
    drafter is built for simulation, its one MTP layer (sliding-window,
    compress ratio 0) a KV cache layer of the target's groups, every step
    priced at depth 1 with V4's draft architecture."""
    from vllm import LLM, SamplingParams
    from vllm.v1.kv_cache_interface import SlidingWindowMLASpec

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    v4 = bundled_config(V4_FLASH)
    directory = model_dir(tmp_path, "deepseek-ai--DeepSeek-V4-Flash", v4)
    log = tmp_path / "steps.jsonl"
    llm = LLM(
        model=directory,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=4096,
        kv_cache_memory_bytes=2 << 30,
        enable_prefix_caching=False,
        enforce_eager=True,
        speculative_config={"method": "mtp", "num_speculative_tokens": 1},
        simulation_config={
            "simulate_forward": True,
            "timing": "aisimulate",
            "timing_args": {"gpu": "b200"},
            "spec_acceptance_rates": [0.7],
            "log_path": str(log),
        },
    )
    try:
        mtp_layer = v4["num_hidden_layers"]
        groups = llm.llm_engine.engine_core.engine_core.scheduler.kv_cache_config
        drafted = [
            (group.kv_cache_spec, name)
            for group in groups.kv_cache_groups
            for name in group.layer_names
            if f".layers.{mtp_layer}." in name
        ]
        assert [name for _, name in drafted] == [f"model.layers.{mtp_layer}.attn.swa_cache"]
        ((spec, _),) = drafted
        assert isinstance(spec, SlidingWindowMLASpec)
        assert (spec.sliding_window, spec.block_size) == (128, 64)
        (output,) = llm.generate(
            [{"prompt_token_ids": [5] * 512}],
            SamplingParams(max_tokens=16, ignore_eos=True, detokenize=False),
            use_tqdm=False,
        )
        assert len(output.outputs[0].token_ids) == 16
        records = [json.loads(line) for line in log.read_text().splitlines()]
        (timing,) = [r["timing"]["aisimulate"] for r in records if "timing" in r]
        assert timing["config"]["nextn"] == 1
        assert timing["speculation"]["draft_architectures"] == ["DeepSeekV4MTPModel"]
        steps = [r for r in records if "step" in r and r["step"]["requests"]]
        assert any(r["cost"]["breakdown"].get("spec_draft_tokens") for r in steps)
        assert all(r["cost"]["breakdown"]["aisimulate_ms"] > 0 for r in steps)
    finally:
        del llm


def test_deepseek_v4_mtp_does_not_run_on_cpu_outside_simulation():
    from vllm.config import VllmConfig
    from vllm.models.deepseek_v4.cpu.mtp import DeepSeekV4MTP

    with pytest.raises(NotImplementedError, match="not implemented on CPU"):
        DeepSeekV4MTP(vllm_config=VllmConfig())


@pytest.mark.parametrize(
    "target, quant, modes",
    [
        ("nvidia/Qwen3-30B-A3B-NVFP4", "nvfp4", ("nvfp4", "nvfp4")),
        ("nvidia/Qwen3-30B-A3B-FP8", "fp8", ("fp8_static", "fp8")),
        ("nvidia/Qwen3-30B-A3B-Mixed", "mixed_precision", ("fp8_block", "nvfp4")),
    ],
)
def test_a_sidecar_only_quantization_is_read_and_timed_as_the_checkpoints(
    fake_aisimulate, target, quant, modes
):
    """A ModelOpt checkpoint may declare its quantization in
    `hf_quant_config.json` only: it is read from the full config (never as
    unquantized, timed BF16) and its modes are AISimulate's own reading;
    attention stays BF16 and the KV mode the engine's cache dtype."""
    p = provider(engine_config(target), gpu="b200")
    config = fake_aisimulate.instances[0].config.kwargs
    assert (config["gemm_quant_mode"], config["moe_quant_mode"]) == modes
    assert config["fmha_quant_mode"] == "bfloat16"
    assert config["kvcache_quant_mode"] == "bfloat16"
    record = p.assumptions()["aisimulate"]
    assert record["target_quantization"] == quant
    assert f"({quant} weights)" in record["deployment"]


def test_a_quantization_without_modes_is_refused(fake_aisimulate):
    with pytest.raises(ValueError, match="does not map .*'w4a8_awq'"):
        provider(engine_config("nvidia/Qwen3-30B-A3B-Other"))


def online_method(name):
    """A stand-in for one of vLLM's online quantization methods."""
    cls = type(name, (), {})
    cls.__module__ = "vllm.model_executor.layers.quantization.online.fp8"
    return cls()


def checkpoint_method():
    cls = type("Fp8LinearMethod", (), {})
    cls.__module__ = "vllm.model_executor.layers.quantization.fp8"
    return cls()


def built_model(*methods):
    import torch

    model = torch.nn.Module()
    for i, method in enumerate(methods):
        layer = torch.nn.Module()
        layer.quant_method = method
        model.add_module(f"layer{i}", layer)
    model.add_module("plain", torch.nn.Module())
    return model


def test_a_kv_cache_dtype_set_while_the_model_is_built_is_not_timed_as_another(
    fake_aisimulate,
):
    """The provider resolves the KV cache's precision before the model is
    built. A checkpoint declaring its own KV-cache scheme sets the dtype while
    its attention layers are built (`auto` becomes fp8): the provider then
    refuses, where it would time a BF16 cache for an FP8 one."""
    config = engine_config()
    p = provider(config)
    p.bind_model(built_model(checkpoint_method()))
    assert config.cache_config.cache_dtype == "auto"
    config.cache_config.cache_dtype = "fp8"  # as the attention layers do
    with pytest.raises(ValueError, match="pass --kv-cache-dtype fp8"):
        p.bind_model(built_model(checkpoint_method()))


def test_layers_quantized_online_are_timed_only_as_configured(fake_aisimulate):
    """`--quantization fp8` on an unquantized checkpoint is timed as that
    precision, the built layers checked against it; layers quantized online
    any other way (another method, a config beside a quantized checkpoint)
    are refused, where they would be timed under another deployment's name."""
    p = provider(engine_config())
    assert p.assumptions()["aisimulate"]["online_quantization"] is None
    p.bind_model(built_model(checkpoint_method(), None))
    per_tensor = built_model(
        online_method("Fp8PerTensorOnlineLinearMethod"),
        online_method("Fp8PerTensorOnlineMoEMethod"),
        checkpoint_method(),
    )
    with pytest.raises(ValueError) as error:
        p.bind_model(per_tensor)
    message = str(error.value)
    assert "published Qwen/Qwen3-30B-A3B (unquantized weights)" in message
    assert (
        "quantizes online (Fp8PerTensorOnlineLinearMethod, "
        "Fp8PerTensorOnlineMoEMethod)" in message
    )

    def online(name):
        from vllm.config.quantization import resolve_quantization_config

        config = engine_config()
        config.model_config.quantization = name
        config.model_config.quantization_config = (
            resolve_quantization_config(name, None)
            if name in ("fp8_per_tensor", "fp8_per_block")
            else None
        )
        return provider(config)

    for name in ("fp8", "fp8_per_tensor"):
        q = online(name)
        record = q.assumptions()["aisimulate"]
        assert (record["online_quantization"], record["target_modified"]) == (name, True)
        q.bind_model(per_tensor)
        # Another online method than the one timed, or none built.
        with pytest.raises(ValueError, match="Fp8PerBlockOnlineLinearMethod"):
            q.bind_model(built_model(online_method("Fp8PerBlockOnlineLinearMethod")))
        with pytest.raises(ValueError, match="no layer of the built model"):
            q.bind_model(built_model(checkpoint_method()))
    online("fp8_per_block").bind_model(
        built_model(online_method("Fp8PerBlockOnlineLinearMethod"))
    )
    # A method AISimulate has no mode for is not configured, and refused built.
    unmapped = online("fp8_per_channel")
    assert unmapped.assumptions()["aisimulate"]["online_quantization"] is None
    with pytest.raises(ValueError, match="Fp8PtpcOnlineLinearMethod"):
        unmapped.bind_model(built_model(online_method("Fp8PtpcOnlineLinearMethod")))


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
def test_online_fp8_is_timed_only_as_the_plain_shorthand(tmp_path):
    """Through vLLM's own argument resolution: the three shorthands alone
    are timed; one with a `--quantization-config` of its own (experts
    ignored, per-layer targets, another precision) quantizes other layers
    than the modes say, and is refused before any layer is built."""
    target = "Qwen/Qwen3-30B-A3B"
    raw = bundled_config(target)
    name = target.replace("/", "--")

    def config(suffix, **kwargs):
        return real_engine_config(tmp_path / suffix, name, raw, **kwargs)

    for online, modes in (
        ("fp8", ("fp8", "fp8")),
        ("fp8_per_tensor", ("fp8", "fp8")),
        ("fp8_per_block", ("fp8_block", "fp8_block")),
    ):
        for extra in ({}, {"quantization_config": {}}):
            suffix = f"{online}-{len(extra)}"
            (tmp_path / suffix).mkdir()
            record = provider(
                config(suffix, quantization=online, **extra), gpu="h100"
            ).assumptions()["aisimulate"]
            assert record["online_quantization"] == online
            assert (
                record["config"]["gemm_quant_mode"],
                record["config"]["moe_quant_mode"],
            ) == modes
        for i, custom in enumerate((
            {"ignore": ["*.experts"]},
            {"moe": "fp8_per_channel"},
            {"linear": {"weight": "fp8_per_tensor_static",
                        "activation": "fp8_per_tensor_static"}},
        )):
            suffix = f"{online}-custom{i}"
            (tmp_path / suffix).mkdir()
            with pytest.raises(ValueError, match="not with a quantization_config"):
                provider(
                    config(suffix, quantization=online, quantization_config=custom),
                    gpu="h100",
                )


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.parametrize(
    "target, online, modes",
    [
        ("Qwen/Qwen3-8B", "fp8", ("fp8", "fp8")),
        ("Qwen/Qwen3-30B-A3B", "fp8", ("fp8", "fp8")),
        ("Qwen/Qwen3-30B-A3B", "fp8_per_block", ("fp8_block", "fp8_block")),
    ],
)
def test_online_fp8_is_timed_as_the_pinned_estimator_times_it(target, online, modes):
    """Online FP8 of a published BF16 model: the estimator's FP8 modes, its
    own estimate for them, and not the published precision's."""
    from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel

    from vllm.v1.worker.simulated.aisimulate_timing import rank_metrics

    from vllm.config.quantization import resolve_quantization_config

    local = bundled_config(target)
    published = provider(engine_config(target, local), gpu="h100")
    config = engine_config(target, local)
    config.model_config.quantization = online
    config.model_config.quantization_config = (
        None if online == "fp8" else resolve_quantization_config(online, None)
    )
    p = provider(config, gpu="h100")
    record = p.assumptions()["aisimulate"]
    assert (record["online_quantization"], record["target_modified"]) == (online, True)
    assert (
        record["config"]["gemm_quant_mode"], record["config"]["moe_quant_mode"]
    ) == modes
    step = sim_step(0, *[sim_req(f"d{i}", 1, 1024, 512) for i in range(8)])
    direct = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(**{**record["config"], "fallback_policy": "deny"})
    )
    ms = p.estimate(step).device_s * 1000
    assert ms == pytest.approx(
        direct.estimate_forward_pass_time_ms(rank_metrics(list(step.requests))),
        rel=1e-9,
    )
    assert ms != pytest.approx(published.estimate(step).device_s * 1000, rel=1e-9)


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.parametrize(
    "target, gpu, tp, quant, modes",
    [
        ("nvidia/MiniMax-M2.5-NVFP4", "b200", 4, "nvfp4", ("nvfp4", "nvfp4")),
        ("nvidia/Qwen3-235B-A22B-NVFP4", "b200", 8, "nvfp4", ("nvfp4", "nvfp4")),
        # Quantization in the sidecar only: read as unquantized before.
        ("nvidia/Llama-3.1-70B-Instruct-FP8", "h200", 4, "fp8", ("fp8_static", "fp8")),
    ],
)
def test_modelopt_checkpoints_are_timed_with_their_own_precision(
    tmp_path, target, gpu, tp, quant, modes
):
    """ModelOpt NVFP4 and per-tensor FP8 checkpoints, timed as published:
    AISimulate's own reading of the full config, op-level estimates."""
    raw = bundled_config(target)
    p = provider(
        real_engine_config(
            tmp_path, target.replace("/", "--"), raw, tensor_parallel_size=tp
        ),
        gpu=gpu,
    )
    a = p.assumptions()["aisimulate"]
    assert a["target_quantization"] == quant
    assert (a["config"]["gemm_quant_mode"], a["config"]["moe_quant_mode"]) == modes
    assert a["config"]["fmha_quant_mode"] == "bfloat16"
    assert a["resolved_config"]["estimation_mode"] == "op_level"
    step = sim_step(0, sim_req("a", 1024, 0, 1024), sim_req("b", 1, 512, 512))
    assert p.estimate(step).device_s > 0


def sparse_dcp_config(
    tmp_path, target, tp, dcp, *, kv_cache_dtype="fp8_ds_mla", **kwargs
):
    """Use the published geometry without requiring GPU weight kernels."""
    from vllm.engine.arg_utils import EngineArgs

    raw = bundled_config(target)
    raw.pop("quantization_config", None)
    directory = model_dir(tmp_path, "sparse-dcp", raw, derived=True)
    return EngineArgs(
        model=directory,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=4096,
        enable_prefix_caching=False,
        enforce_eager=True,
        tensor_parallel_size=tp,
        decode_context_parallel_size=dcp,
        kv_cache_dtype=kv_cache_dtype,
        simulation_config={"simulate_forward": True, "timing": "aisimulate"},
        **kwargs,
    ).create_engine_config()


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.skipif(not current_platform.is_cpu(), reason="Tests the CPU platform.")
@pytest.mark.parametrize(
    "target, gpu, tp, dcp, weight_mode, alias",
    [
        ("deepseek-ai/DeepSeek-V3.2", "h200", 8, 2, "fp8_block", "fp8"),
        ("deepseek-ai/DeepSeek-V3.2", "h200", 8, 4, "fp8_block", "fp8_ds_mla"),
        ("nvidia/GLM-5-NVFP4", "b200", 4, 2, "nvfp4", "fp8_e4m3"),
        ("nvidia/GLM-5-NVFP4", "b200", 4, 4, "nvfp4", "fp8_ds_mla"),
    ],
)
def test_sparse_mla_dcp_prices_global_lengths(
    tmp_path, monkeypatch, target, gpu, tp, dcp, weight_mode, alias
):
    from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel

    monkeypatch.delenv("VLLM_DCP_Q_REPLICATE", raising=False)
    reference_config = {
        "model": target,
        "system": f"{gpu}_sxm",
        "backend": "vllm",
        "worker_type": "aggregated",
        "tp": tp,
        "pp": 1,
        "attention_dp": 1,
        "dcp": dcp,
        "moe_tp_size": tp,
        "moe_ep_size": 1,
        "cp_size": 1,
        "gemm_quant_mode": weight_mode,
        "moe_quant_mode": weight_mode,
        "fmha_quant_mode": "bfloat16",
        "kvcache_quant_mode": "fp8",
        "comm_quant_mode": "half",
        "nextn": 0,
        "estimation_mode": "op_level",
        "database_mode": "SILICON",
        "fallback_policy": "deny",
    }
    query = {
        "scheduled_requests": {
            "num_prefill_requests": 1,
            "sum_prefill_tokens": 257,
            "var_prefill_length": 0,
            "sum_prefill_kv_tokens": 2049,
            "num_decode_requests": 2,
            "sum_decode_kv_tokens": 3074,
            "var_decode_kv_tokens": 256,
            "extend_lengths": [257, 1, 1],
            "past_kv_lengths": [2049, 1521, 1553],
        }
    }
    step = sim_step(
        0,
        sim_req("chunk", 257, 2049, 3000),
        sim_req("shorter", 1, 1521, 1500),
        sim_req("longer", 1, 1553, 1500),
    )
    for size in (1, dcp):
        config = sparse_dcp_config(
            tmp_path / str(size),
            target,
            tp,
            size,
            kv_cache_dtype=alias,
            dcp_comm_backend="ag_rs",
            dcp_q_replicate=False,
        )
        p = provider(config, gpu=gpu, target_model=target)
        timing = p.assumptions()["aisimulate"]
        assert (timing["source"], timing["readiness"]) == ("aic", "ready")
        assert timing["target_model"] == target
        assert timing["kv_cache_format"] == "fp8_ds_mla"
        assert timing["decode_context_parallel"] == (
            {
                "size": size,
                "comm_backend": "ag_rs",
                "q_replicate": False,
                "attention_backend": "FLASHMLA_SPARSE",
                "kv_cache_format": "fp8_ds_mla",
                "indexer_kv_cache_dtype": "fp8",
            }
            if size > 1
            else None
        )
        expected = {**reference_config, "dcp": size if size > 1 else None}
        assert all(
            timing["resolved_config"][key] == val for key, val in expected.items()
        )
        sdk = RustForwardPassPerfModel.best_available(
            ForwardPassPerfModelConfig(**expected)
        )
        cost = p.estimate(step)
        assert cost.device_s * 1000 == pytest.approx(
            sdk.estimate_forward_pass_time_ms(query), rel=1e-9
        )


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.skipif(not current_platform.is_cpu(), reason="Tests the CPU platform.")
@pytest.mark.parametrize(
    "cache, gpu, overrides, problems",
    [
        (
            "bfloat16",
            "b200",
            {"dcp_comm_backend": "ag_rs", "dcp_q_replicate": False},
            ("requires packed fp8_ds_mla",),
        ),
        ("auto", "b200", {}, ("standard FP8 with FlashInfer", "packed FlashMLA")),
        ("fp8", "b200", {}, ("dcp_comm_backend a2a", "dcp_q_replicate")),
        (
            "fp8",
            "b200",
            {
                "dcp_comm_backend": "ag_rs",
                "dcp_q_replicate": False,
                "attention_config": {"indexer_kv_dtype": "mxfp4"},
            },
            ("indexer KV cache mxfp4",),
        ),
    ],
)
def test_sparse_mla_dcp_refuses_a_different_cache_or_merge(
    tmp_path, monkeypatch, cache, gpu, overrides, problems
):
    monkeypatch.delenv("VLLM_DCP_Q_REPLICATE", raising=False)
    target = "nvidia/GLM-5-NVFP4"
    config = sparse_dcp_config(
        tmp_path, target, 4, 2, kv_cache_dtype=cache, **overrides
    )
    with pytest.raises(ValueError) as failure:
        provider(config, gpu=gpu, target_model=target)
    for problem in problems:
        assert problem in str(failure.value)


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.skipif(not current_platform.is_cpu(), reason="Tests the CPU platform.")
@pytest.mark.parametrize(
    "sparse, env, config_flag, accepted",
    [
        (True, "1", False, False),
        (True, "0", True, True),
        (True, None, True, False),
        (True, None, False, True),
        (False, "1", False, False),
        (False, "0", True, True),
    ],
)
def test_dcp_q_replication_follows_native_env_precedence(
    tmp_path, monkeypatch, sparse, env, config_flag, accepted
):
    if env is None:
        monkeypatch.delenv("VLLM_DCP_Q_REPLICATE", raising=False)
    else:
        monkeypatch.setenv("VLLM_DCP_Q_REPLICATE", env)
    if sparse:
        target = "deepseek-ai/DeepSeek-V3.2"
        config = sparse_dcp_config(
            tmp_path,
            target,
            8,
            2,
            dcp_comm_backend="ag_rs",
            dcp_q_replicate=config_flag,
        )
    else:
        target = "deepseek-ai/DeepSeek-V3"
        config = dcp_engine_config(tmp_path, target, 2, dcp_q_replicate=config_flag)
    if accepted:
        p = provider(config, gpu="h200", target_model=target)
        assert (
            p.assumptions()["aisimulate"]["decode_context_parallel"]["q_replicate"]
            is False
        )
    else:
        match = "dcp_q_replicate"
        if env == "1":
            match += " from VLLM_DCP_Q_REPLICATE"
        with pytest.raises(ValueError, match=match):
            provider(config, gpu="h200", target_model=target)


def _gqa_dcp_config(
    tmp_path, *, dcp=2, tp=8, target="Qwen/Qwen3-30B-A3B", **overrides
):
    from vllm.engine.arg_utils import EngineArgs

    path = model_dir(tmp_path, target.replace("/", "--"), bundled_config(target))
    kwargs = dict(
        model=path,
        skip_tokenizer_init=True,
        tensor_parallel_size=tp,
        decode_context_parallel_size=dcp,
        dtype="bfloat16",
        max_model_len=256,
        block_size=32,
        simulation_config={"simulate_forward": True, "timing": "aisimulate"},
    )
    return EngineArgs(**(kwargs | overrides)).create_engine_config()


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.skipif(not current_platform.is_cpu(), reason="Tests the CPU platform.")
@pytest.mark.parametrize("gpu", ["h100", "h200"])
def test_gqa_dcp_uses_global_lengths_and_the_qualified_profile(tmp_path, gpu):
    from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel

    target = "Qwen/Qwen3-30B-A3B"
    step = sim_step(
        0,
        sim_req("chunk", 257, 2049, 4096),
        sim_req("decode-a", 1, 1023, 1023),
        sim_req("decode-b", 1, 2047, 2047),
    )
    metrics = {
        "scheduled_requests": {
            "num_prefill_requests": 1,
            "sum_prefill_tokens": 257,
            "var_prefill_length": 0,
            "sum_prefill_kv_tokens": 2049,
            "num_decode_requests": 2,
            "sum_decode_kv_tokens": 3070,
            "var_decode_kv_tokens": 262144,
            "extend_lengths": [257, 1, 1],
            "past_kv_lengths": [2049, 1023, 2047],
        }
    }
    for size in (1, 2):
        config = _gqa_dcp_config(tmp_path / str(size), dcp=size)
        timing = provider(config, gpu=gpu, target_model=target)
        record = timing.assumptions()["aisimulate"]
        expected = dict(
            model=target,
            system=f"{gpu}_sxm",
            backend="vllm",
            backend_version="0.24.0" if size == 2 else "0.30.0",
            worker_type="aggregated",
            tp=8,
            pp=1,
            attention_dp=1,
            dcp=2 if size == 2 else None,
            cp_size=1,
            moe_tp_size=8,
            moe_ep_size=1,
            nextn=0,
            gemm_quant_mode="bfloat16", moe_quant_mode="bfloat16",
            fmha_quant_mode="bfloat16", kvcache_quant_mode="bfloat16",
            comm_quant_mode="half", estimation_mode="op_level",
            database_mode="SILICON", fallback_policy="deny",
        )
        assert (record["source"], record["readiness"]) == ("aic", "ready")
        assert record["target_model"] == target
        assert all(
            record["resolved_config"][key] == val for key, val in expected.items()
        )
        assert record["config"]["backend_version"] == ("0.24.0" if size == 2 else None)
        assert record["resolved_config"]["attention_backend"] is None
        if size == 2:
            assert record["decode_context_parallel"] == {
                "size": 2,
                "comm_backend": "ag_rs",
                "q_replicate": False,
                "native_attention_backend": "FLASH_ATTN",
                "native_flash_attn_version": 3,
                "sdk_attention_selector": "default",
                "sdk_backend_version": "0.24.0",
                "kv_cache_format": "bfloat16",
                "interleave": 1,
            }
            assert any(
                "cached-context prefill with a KV gather" in note
                for note in record["approximations"]
            )
        else:
            assert record["decode_context_parallel"] is None
        sdk = RustForwardPassPerfModel.best_available(
            ForwardPassPerfModelConfig(**expected)
        )
        ms = sdk.estimate_forward_pass_time_ms(metrics)
        assert ms > 0
        assert timing.estimate(step).device_s * 1000 == pytest.approx(ms, rel=1e-9)


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.skipif(not current_platform.is_cpu(), reason="Tests the CPU platform.")
@pytest.mark.parametrize(
    "engine_kwargs, timing_kwargs, reason",
    [
        ({}, {"gpu": "b200"}, "requires H100 or H200"),
        ({"hf_overrides": {"num_experts_per_tok": 4}}, {}, "compute geometry"),
        ({"dtype": "float16"}, {}, "model or KV cache dtype other than BF16"),
        ({}, {"backend_version": "0.25.0"}, "requires 0.24.0"),
        ({}, {"target_model": "Qwen/Qwen3-30B-A3B-FP8"}, "GQA timing target"),
        (
            {},
            {"quant_modes": {"fmha_quant_mode": "fp8"}},
            "timing quantization override",
        ),
        ({"dcp_comm_backend": "a2a"}, {}, "dcp_comm_backend a2a"),
        ({"dcp_q_replicate": True}, {}, "dcp_q_replicate"),
        ({"cp_kv_cache_interleave_size": 2}, {}, "GQA interleave other than 1, 16"),
        ({"cp_kv_cache_interleave_size": 8}, {}, "GQA interleave other than 1, 16"),
        ({"dcp_kv_cache_interleave_size": 2}, {}, "GQA interleave other than 1, 16"),
        (
            {"cp_kv_cache_interleave_size": 16, "dcp_kv_cache_interleave_size": 32},
            {},
            "GQA interleave other than 1, 16 or 32",
        ),
        (
            {"target": "Qwen/Qwen3-235B-A22B"},
            {"target_model": "nvidia/Qwen3-235B-A22B-NVFP4"},
            "GQA timing target",
        ),
        ({"kv_cache_dtype": "fp8"}, {}, "model or KV cache dtype other than BF16"),
        (
            {"attention_config": {"backend": "FLASHINFER"}},
            {},
            "causal FlashAttention 3",
        ),
        (
            {"attention_config": {"flash_attn_version": 4}},
            {},
            "causal FlashAttention 3",
        ),
    ],
)
def test_gqa_dcp_refuses_unqualified_deployments(
    tmp_path, engine_kwargs, timing_kwargs, reason
):
    config = _gqa_dcp_config(tmp_path, **engine_kwargs)
    args = {"gpu": "h200", "target_model": "Qwen/Qwen3-30B-A3B"} | timing_kwargs
    with pytest.raises(ValueError, match=reason):
        provider(config, **args)


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.skipif(not current_platform.is_cpu(), reason="Tests the CPU platform.")
@pytest.mark.parametrize(
    "tp, dcp, overrides, reason",
    [
        (4, 2, {}, "greater than the model's total number of KV heads"),
        (8, 3, {}, "must be divisible by dcp_size"),
        (8, 4, {}, "exceeds the maximum supported value"),
        (
            24,
            4,
            {"hf_overrides": {"num_attention_heads": 24}},
            "query heads per KV head",
        ),
        (
            8,
            2,
            {"simulation_config": {"simulate_forward": True, "timing": "linear"}},
            "GQA DCP without timing aisimulate",
        ),
        (
            8,
            2,
            {
                "kv_transfer_config": {
                    "kv_connector": "NixlConnector",
                    "kv_role": "kv_both",
                }
            },
            "a model other than dense MLA",
        ),
    ],
)
def test_gqa_dcp_keeps_native_head_and_simulator_scope_checks(
    tmp_path, tp, dcp, overrides, reason
):
    with pytest.raises(ValueError, match=reason):
        _gqa_dcp_config(tmp_path, tp=tp, dcp=dcp, **overrides)


GQA_DCP_MODELS = ("Qwen/Qwen3-30B-A3B", "Qwen/Qwen3-235B-A22B")


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.skipif(not current_platform.is_cpu(), reason="Tests the CPU platform.")
@pytest.mark.parametrize("target", GQA_DCP_MODELS)
@pytest.mark.parametrize("gpu", ["h100", "h200"])
@pytest.mark.parametrize("interleave", [1, 16, 32])
def test_gqa_dcp_models_and_interleaves_match_the_sdk(
    tmp_path, target, gpu, interleave
):
    """The SDK takes global lengths and no interleave: each admitted model and
    interleave is the same estimate as a direct SDK call."""
    from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel

    config = _gqa_dcp_config(
        tmp_path, target=target, cp_kv_cache_interleave_size=interleave
    )
    timing = provider(config, gpu=gpu, target_model=target)
    record = timing.assumptions()["aisimulate"]
    assert (record["source"], record["readiness"]) == ("aic", "ready")
    assert record["decode_context_parallel"] == {
        "size": 2,
        "comm_backend": "ag_rs",
        "q_replicate": False,
        "native_attention_backend": "FLASH_ATTN",
        "native_flash_attn_version": 3,
        "sdk_attention_selector": "default",
        "sdk_backend_version": "0.24.0",
        "kv_cache_format": "bfloat16",
        "interleave": interleave,
    }
    sdk = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(
            model=target,
            system=f"{gpu}_sxm",
            backend="vllm",
            backend_version="0.24.0",
            worker_type="aggregated",
            tp=8,
            pp=1,
            attention_dp=1,
            dcp=2,
            cp_size=1,
            moe_tp_size=8,
            moe_ep_size=1,
            nextn=0,
            gemm_quant_mode="bfloat16",
            moe_quant_mode="bfloat16",
            fmha_quant_mode="bfloat16",
            kvcache_quant_mode="bfloat16",
            comm_quant_mode="half",
            estimation_mode="op_level",
            database_mode="SILICON",
            fallback_policy="deny",
        )
    )
    cases = [
        (
            sim_step(
                0, sim_req("a", 1, 1023, 1023), sim_req("b", 1, 2047, 2047)
            ),
            {
                "num_prefill_requests": 0, "sum_prefill_tokens": 0,
                "var_prefill_length": 0, "sum_prefill_kv_tokens": 0,
                "num_decode_requests": 2, "sum_decode_kv_tokens": 3070,
                "var_decode_kv_tokens": 262144, "extend_lengths": [1, 1],
                "past_kv_lengths": [1023, 2047],
            },
        ),
        (
            sim_step(
                1,
                sim_req("chunk", 257, 2049, 4096),
                sim_req("a", 1, 1023, 1023),
                sim_req("b", 1, 2047, 2047),
            ),
            {
                "num_prefill_requests": 1, "sum_prefill_tokens": 257,
                "var_prefill_length": 0, "sum_prefill_kv_tokens": 2049,
                "num_decode_requests": 2, "sum_decode_kv_tokens": 3070,
                "var_decode_kv_tokens": 262144, "extend_lengths": [257, 1, 1],
                "past_kv_lengths": [2049, 1023, 2047],
            },
        ),
    ]
    for step, metrics in cases:
        ms = sdk.estimate_forward_pass_time_ms({"scheduled_requests": metrics})
        assert ms > 0
        assert timing.estimate(step).device_s * 1000 == pytest.approx(ms, rel=1e-9)


@pytest.mark.skipif(not REAL, reason="aisim is not installed")
@pytest.mark.skipif(not current_platform.is_cpu(), reason="Tests the CPU platform.")
@pytest.mark.parametrize(
    "target, tp, dcp, overrides, reason",
    [
        ("Qwen/Qwen3-235B-A22B", 8, 4, {}, "exceeds the maximum supported value"),
        ("Qwen/Qwen3-235B-A22B", 4, 2, {}, "greater than the model's total number"),
        ("Qwen/Qwen3-8B", 8, 2, {}, "a model other than dense MLA"),
        # A natively valid layout of a GQA model outside the qualified set.
        ("Qwen/Qwen3-8B", 16, 2, {}, "a model other than dense MLA"),
        (
            "Qwen/Qwen3-235B-A22B",
            8,
            2,
            {
                "kv_transfer_config": {
                    "kv_connector": "NixlConnector",
                    "kv_role": "kv_both",
                }
            },
            "a model other than dense MLA",
        ),
    ],
)
def test_gqa_dcp_refuses_models_and_layouts_outside_the_qualified_set(
    tmp_path, target, tp, dcp, overrides, reason
):
    with pytest.raises(ValueError, match=reason):
        _gqa_dcp_config(tmp_path, target=target, tp=tp, dcp=dcp, **overrides)


V32 = "deepseek-ai/DeepSeek-V3.2"
GLM5 = "nvidia/GLM-5-NVFP4"
SPARSE_MTP_TARGETS = (V32, GLM5)
# Per target: GPU, the estimator's weight mode, its KV mode, the page size.
MTP_DCP_PROFILES = {
    V3: ("h200", "fp8_block", "bfloat16", 16),
    V32: ("h200", "fp8_block", "fp8", 64),
    GLM5: ("b200", "nvfp4", "fp8", 64),
}
MTP_DCP_LAYOUTS = {
    V3: ((2, 2), (4, 2), (4, 4), (8, 2), (8, 4), (8, 8)),
    V32: ((8, 2), (8, 4)),
    GLM5: ((4, 2), (4, 4)),
}
MTP_DCP_DEPTHS = (1, 2, 3, 4, 5)
MTP_DCP_CELLS = [
    pytest.param(
        target, tp, dcp, k, id=f"{target.split('/')[1]}-tp{tp}-dcp{dcp}-k{k}"
    )
    for target, layouts in MTP_DCP_LAYOUTS.items()
    for tp, dcp in layouts
    for k in MTP_DCP_DEPTHS
]


def _mtp_dcp_engine_config(tmp_path, *, tp=2, dcp=2, target=V3, spec=None, **opts):
    from pathlib import Path

    from vllm.engine.arg_utils import EngineArgs

    # The evidence run uses the exact published snapshot read-only; CPU CI can
    # use the same published architecture bundled with AISimulate.
    published = os.environ.get("ROUND22_PUBLISHED_V3")
    raw = (
        json.loads(Path(published).read_text())
        if target == V3 and published
        else bundled_config(target)
    )
    sparse = target in SPARSE_MTP_TARGETS
    if sparse:
        # Published geometry without the weight kernels a CPU never loads.
        raw = {k: v for k, v in raw.items() if k != "quantization_config"}
    path = model_dir(tmp_path, target.replace("/", "--"), raw, derived=sparse)
    speculative = {"method": "mtp", "num_speculative_tokens": 1} | (spec or {})
    kwargs = dict(
        model=path,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        tensor_parallel_size=tp,
        decode_context_parallel_size=dcp,
        max_model_len=2048,
        block_size=MTP_DCP_PROFILES.get(target, (None,) * 4)[3] or 16,
        kv_cache_memory_bytes=1 << 29,
        enable_prefix_caching=False,
        speculative_config=speculative,
        simulation_config={"simulate_forward": True, "timing": "aisimulate"},
    )
    if sparse:
        # GLM-5 defaults to the all-to-all merge with Q replication (#28).
        kwargs |= dict(
            kv_cache_dtype="fp8_ds_mla",
            dcp_comm_backend="ag_rs",
            dcp_q_replicate=False,
        )
    return EngineArgs(**(kwargs | opts)).create_engine_config()


requires_mtp_dcp = pytest.mark.skipif(
    not REAL or not current_platform.is_cpu(),
    reason="Requires AISimulate and the CPU platform.",
)


@requires_mtp_dcp
@pytest.mark.parametrize("target,tp,dcp,k", MTP_DCP_CELLS)
def test_admits_native_mtp_dcp_cells(tmp_path, target, tp, dcp, k):
    from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import dcp_scope_problems

    config = _mtp_dcp_engine_config(
        tmp_path, tp=tp, dcp=dcp, target=target, spec={"num_speculative_tokens": k}
    )
    assert dcp_scope_problems(config, transfers=False) == []
    transfers = dcp_scope_problems(config, transfers=True)
    assert transfers[-1] == SPECULATIVE_DCP_TRANSFERS
    # Sparse MLA has no transfers under DCP: its model is refused too.
    assert len(transfers) == (1 if target == V3 else 2)
    assert config.speculative_config.draft_model_config.architectures == [
        "DeepSeekMTPModel" if target == V3 else "DeepseekV32MTPModel"
    ]
    assert config.num_lookahead_tokens == k


@requires_mtp_dcp
@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize(
    "target_kv,draft_kv", [("auto", None), ("auto", "bfloat16"), ("bfloat16", "auto")]
)
def test_admits_equivalent_bf16_kv_settings(tmp_path, tp, target_kv, draft_kv):
    from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import dcp_scope_problems

    config = _mtp_dcp_engine_config(
        tmp_path, tp=tp, dcp=tp, kv_cache_dtype=target_kv,
        spec={"kv_cache_dtype": draft_kv},
    )
    assert dcp_scope_problems(config, transfers=False) == []
    assert config.model_config.quantization == "fp8"


@requires_mtp_dcp
@pytest.mark.parametrize(
    "target,options,spec,reason",
    [
        (
            V3,
            {"enable_prefix_caching": True},
            {"disable_lookahead_block_hashes": True},
            "prefix caching with speculative",
        ),
        (V3, {"tp": 16, "dcp": 2}, {}, "requires TP/DCP 2/2, 4/2, 4/4, 8/2, 8/4"),
        (V32, {"tp": 4, "dcp": 2}, {}, "requires TP/DCP 8/2, 8/4 for DeepSeek-V3.2"),
        (
            V32,
            {"tp": 8, "dcp": 8},
            {"num_speculative_tokens": 2},
            "requires TP/DCP 8/2, 8/4 for DeepSeek-V3.2",
        ),
        (GLM5, {"tp": 8, "dcp": 2}, {}, "requires TP/DCP 4/2, 4/4 for GLM-5"),
        (V3, {"block_size": 32}, {}, "requires 16-token pages for DeepSeek-V3"),
        (V32, {"block_size": 32}, {}, "requires 64-token pages for DeepSeek-V3.2"),
        (GLM5, {"block_size": 128}, {}, "requires 64-token pages for GLM-5"),
        (V3, {"cp_kv_cache_interleave_size": 2}, {}, "requires interleave 1 for"),
        (V3, {"dcp_kv_cache_interleave_size": 2}, {}, "requires interleave 1 for"),
        (V3, {"kv_offloading_size": 1}, {}, "KV offloading with speculative"),
        (V3, {"kv_cache_dtype": "fp8"}, {}, "published FP8 weights and BF16"),
        (V3, {"dtype": "float16"}, {}, "published FP8 weights and BF16"),
        (V3, {}, {"kv_cache_dtype": "fp8"}, "published FP8 weights and BF16"),
        (V32, {"kv_cache_dtype": "bfloat16"}, {}, "packed FP8 KV cache"),
        (GLM5, {"dtype": "float16"}, {}, "packed FP8 KV cache"),
        (V3, {}, {"draft_tensor_parallel_size": 1}, "draft tensor parallelism 1"),
        (V32, {}, {"draft_tensor_parallel_size": 1}, "draft tensor parallelism 1"),
        (V3, {}, {"num_speculative_tokens": 6}, "6 speculative tokens with DCP"),
        (V32, {}, {"num_speculative_tokens": 6}, "requires 1 to 5"),
        (GLM5, {}, {"num_speculative_tokens": 6}, "requires 1 to 5"),
        (
            V3,
            {"simulation_config": {"simulate_forward": True, "timing": "linear"}},
            {},
            "speculative decoding with DCP requires timing aisimulate",
        ),
        (
            "Qwen/Qwen3.5-27B",
            {"language_model_only": True},
            {},
            "requires DeepSeek-V3, DeepSeek-V3.2 or GLM-5",
        ),
        (V3, {}, {"method": "ngram", "prompt_lookup_max": 3}, "method ngram"),
        (V32, {}, {"method": "ngram", "prompt_lookup_max": 3}, "method ngram"),
    ],
)
def test_mtp_dcp_scope_refusals(tmp_path, target, options, spec, reason):
    tp, dcp = {V32: (8, 2), GLM5: (4, 2)}.get(target, (2, 2))
    options = {"tp": tp, "dcp": dcp} | options
    with pytest.raises(ValueError, match=reason):
        _mtp_dcp_engine_config(tmp_path, target=target, spec=spec, **options)


@requires_mtp_dcp
@pytest.mark.parametrize(
    "method,target,reason",
    [
        ("eagle3", V3, "speculative method eagle3"),
        ("draft_model", "Qwen/Qwen3-30B-A3B", "requires DeepSeek-V3, DeepSeek-V3.2"),
        ("mtp", V3, "requires the target checkpoint"),
        ("mtp", V32, "requires the target checkpoint"),
        ("mtp", "Qwen/Qwen3-30B-A3B", "requires DeepSeek-V3, DeepSeek-V3.2"),
    ],
)
def test_mtp_dcp_drafter_source_and_method(tmp_path, method, target, reason):
    draft_target = "Qwen/Qwen3-8B" if method in ("eagle3", "draft_model") else V3
    raw = bundled_config(draft_target)
    external = model_dir(tmp_path, "external-draft", raw)
    with pytest.raises(ValueError, match=reason):
        _mtp_dcp_engine_config(
            tmp_path,
            target=target,
            tp={V3: 2, V32: 8}.get(target, 8),
            spec={"method": method, "model": external},
        )


@requires_mtp_dcp
@pytest.mark.parametrize("target,tp", [(V3, 2), (V32, 8), (GLM5, 4)])
def test_mtp_dcp_requires_one_native_layer(tmp_path, target, tp):
    reason = "target and draft to have one native MTP layer"
    with pytest.raises(ValueError, match=reason):
        _mtp_dcp_engine_config(
            tmp_path, target=target, tp=tp, hf_overrides={"num_nextn_predict_layers": 2}
        )


# vLLM resolves NIXL's DCP interleave to the block size, and refuses MTP
# above interleave 1 on the CPU MLA backend: the transfer-scope problem.
SPECULATIVE_DCP_TRANSFERS = (
    "speculative decoding (over NIXL with DCP the interleave is the block "
    "size, and the simulated CPU MLA backend does not run MTP at an "
    "interleave above 1)"
)


@requires_mtp_dcp
@pytest.mark.parametrize("check", [False, True], ids=["unchecked", "checked"])
def test_mtp_dcp_refuses_transfer_in_config_and_both_handshake_directions(
    tmp_path, check
):
    """A DCP>1 instance with MTP and a connector is refused when its config
    is checked; a DCP1 endpoint with MTP starts, advertises the problem, and
    is refused at the handshake by a DCP peer, and refuses one itself,
    byte checks on or off."""
    import msgspec

    from tests.v1.worker.simulated.test_real_kv_transfer import agent_metadata
    from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import (
        dcp_scope_problems,
        simulated_dcp_scope,
        simulated_tp_mismatch,
    )
    from vllm.v1.worker.simulated.kv_transfer import dcp_peer_refusal

    def real(role):
        simulation = {"simulate_forward": True, "timing": "aisimulate"}
        if check:
            flag = "kv_pattern_fill" if role == "kv_producer" else "kv_pattern_check"
            simulation |= {flag: True, "log_path": "steps.jsonl"}
        return {
            "kv_transfer_config": {
                "kv_connector": "NixlConnector", "kv_role": role,
                "kv_buffer_device": "cpu",
            },
            "simulation_config": simulation,
        }

    with pytest.raises(ValueError, match=re.escape(SPECULATIVE_DCP_TRANSFERS)):
        _mtp_dcp_engine_config(tmp_path / "refused", **real("kv_consumer"))
    source = _mtp_dcp_engine_config(tmp_path / "source", dcp=1, **real("kv_producer"))
    consumer = _mtp_dcp_engine_config(
        tmp_path / "consumer", dcp=1, **real("kv_consumer")
    )
    assert dcp_scope_problems(source, transfers=True) == [SPECULATIVE_DCP_TRANSFERS]
    assert simulated_dcp_scope(source) == [SPECULATIVE_DCP_TRANSFERS]
    assert simulated_tp_mismatch(
        consumer, 2, 2, nixl_consumer=True, remote_dcp_size=2
    ) == (
        "Simulated real KV transfers pair decode context parallelism (local DCP 1, "
        "remote DCP 2) for a dense MLA model over tensor parallelism alone on both "
        "sides, TP sizes one dividing the other, without speculative decoding, "
        f"not with {SPECULATIVE_DCP_TRANSFERS}."
    )
    metadata = agent_metadata(simulated_scope=simulated_dcp_scope(source))
    metadata = msgspec.msgpack.decode(
        msgspec.msgpack.encode(metadata), type=type(metadata)
    )
    replica = _mtp_dcp_engine_config(
        tmp_path / "replica", speculative_config=None, **real("kv_consumer")
    )
    assert dcp_peer_refusal(replica, 2, (16, 1), 1, metadata) == (
        "Simulated real KV transfers pair decode context parallelism (local DCP 2, "
        "remote DCP 1) for a dense MLA model over tensor parallelism alone on both "
        "sides, TP sizes one dividing the other, without speculative decoding, "
        f"not with the peer's {SPECULATIVE_DCP_TRANSFERS}."
    )
    assert dcp_peer_refusal(consumer, 1, (16, 1), 1, metadata) is None

    # The real-KV wrapper still compares raw cache settings at DCP1.
    with pytest.raises(ValueError, match="draft KV cache dtype bfloat16"):
        _mtp_dcp_engine_config(
            tmp_path / "raw-dtype", dcp=1,
            spec={"kv_cache_dtype": "bfloat16"}, **real("kv_producer"),
        )
    for prefix in (True, False):
        no_spec = _mtp_dcp_engine_config(
            tmp_path / f"prefix-{prefix}", speculative_config=None,
            enable_prefix_caching=prefix, **real("kv_consumer"),
        )
        assert simulated_dcp_scope(no_spec) == []


@requires_mtp_dcp
@pytest.mark.parametrize(
    "target,opts,timing_opts,env,reason",
    [
        (V3, {}, {"gpu": "h100"}, None, "requires the published profile"),
        (V32, {}, {"gpu": "b200"}, None, "requires the published profile"),
        (GLM5, {}, {"gpu": "h200"}, None, "requires the published profile"),
        (V3, {}, {"backend_version": "0.23.0"}, None, "vLLM 0.24.0 timing tables"),
        (V32, {}, {"backend_version": "0.23.0"}, None, "vLLM 0.24.0 timing tables"),
        (
            V3,
            {},
            {"quant_modes": {"gemm_quant_mode": "bfloat16"}},
            None,
            "published fp8_block timing modes",
        ),
        (
            GLM5,
            {},
            {"quant_modes": {"moe_quant_mode": "bfloat16"}},
            None,
            "published nvfp4 timing modes",
        ),
        (
            V3,
            {"hf_overrides": {"num_experts_per_tok": 4}},
            {}, None, "published deepseek-ai/DeepSeek-V3 compute and weight geometry",
        ),
        (
            V32,
            {"hf_overrides": {"num_experts_per_tok": 4}},
            {}, None, "published deepseek-ai/DeepSeek-V3.2 compute and weight geometry",
        ),
        (
            GLM5,
            {"hf_overrides": {"num_experts_per_tok": 4}},
            {}, None, "published nvidia/GLM-5-NVFP4 compute and weight geometry",
        ),
        (
            V3,
            {"attention_config": {"backend": "TRITON_MLA"}},
            {}, None, "requires the default attention and MoE selection",
        ),
        (V3, {"dcp_comm_backend": "a2a"}, {}, None, "dcp_comm_backend a2a"),
        (V3, {"dcp_q_replicate": True}, {}, None, "dcp_q_replicate"),
        (V32, {"dcp_comm_backend": "a2a"}, {}, None, "dcp_comm_backend a2a"),
        (GLM5, {"dcp_q_replicate": True}, {}, None, "dcp_q_replicate"),
        (
            V3,
            {"dcp_q_replicate": False}, {}, "1",
            "dcp_q_replicate from VLLM_DCP_Q_REPLICATE",
        ),
        (
            GLM5,
            {"dcp_q_replicate": False}, {}, "1",
            "dcp_q_replicate from VLLM_DCP_Q_REPLICATE",
        ),
    ],
)
def test_mtp_dcp_refuses_other_timing_profiles(
    tmp_path, monkeypatch, target, opts, timing_opts, env, reason
):
    monkeypatch.delenv("VLLM_DCP_Q_REPLICATE", raising=False)
    if env is not None:
        monkeypatch.setenv("VLLM_DCP_Q_REPLICATE", env)
    tp, dcp = {V32: (8, 2), GLM5: (4, 2)}.get(target, (2, 2))
    config = _mtp_dcp_engine_config(tmp_path, target=target, tp=tp, dcp=dcp, **opts)
    gpu = MTP_DCP_PROFILES[target][0]
    with pytest.raises(ValueError, match=reason):
        provider(config, **({"gpu": gpu, "target_model": target} | timing_opts))


@requires_mtp_dcp
def test_mtp_dcp_sparse_page_size_left_to_the_backend_is_checked_by_the_provider(
    tmp_path,
):
    """An unspecified page size resolves to the default 64, the qualified one;
    if the backend then sets another size, a provider built on it refuses."""
    from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import dcp_scope_problems

    unspecified = _mtp_dcp_engine_config(
        tmp_path, target=V32, tp=8, dcp=2, block_size=None
    )
    assert not unspecified.cache_config.user_specified_block_size
    assert unspecified.cache_config.block_size == 64
    assert dcp_scope_problems(unspecified, transfers=False) == []
    provider(unspecified, gpu="h200", target_model=V32)
    unspecified.cache_config.block_size = 16
    with pytest.raises(ValueError, match="requires 64-token pages for DeepSeek-V3.2"):
        provider(unspecified, gpu="h200", target_model=V32)


def _mtp_dcp_direct_sdk(target, tp, dcp, k):
    from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel

    gpu, weights, kv, _ = MTP_DCP_PROFILES[target]
    return RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(
            model=target,
            system=f"{gpu}_sxm",
            backend="vllm",
            backend_version="0.24.0" if dcp > 1 else "0.30.0",
            worker_type="aggregated",
            tp=tp,
            pp=1,
            attention_dp=1,
            dcp=None if dcp == 1 else dcp,
            cp_size=1,
            moe_tp_size=tp,
            moe_ep_size=1,
            nextn=k,
            gemm_quant_mode=weights,
            moe_quant_mode=weights,
            fmha_quant_mode="bfloat16",
            kvcache_quant_mode=kv,
            comm_quant_mode="half",
            estimation_mode="op_level",
            database_mode="SILICON",
            fallback_policy="deny",
        )
    )


@requires_mtp_dcp
@pytest.mark.parametrize(
    "target,tp,dcp,k",
    [pytest.param(V3, 2, 1, 1, id="DeepSeek-V3-tp2-dcp1-k1"),
     pytest.param(V3, 4, 1, 1, id="DeepSeek-V3-tp4-dcp1-k1"), *MTP_DCP_CELLS],
)
def test_mtp_dcp_passes_global_full_width_metrics_to_sdk(
    tmp_path, monkeypatch, target, tp, dcp, k
):
    monkeypatch.setenv("VLLM_DCP_Q_REPLICATE", "0")
    config = _mtp_dcp_engine_config(
        tmp_path, target=target, tp=tp, dcp=dcp, dcp_q_replicate=dcp > 1,
        spec={"num_speculative_tokens": k} | (
            {"kv_cache_dtype": "bfloat16"} if dcp > 1 and target == V3 else {}
        ),
    )
    gpu, weights, kv, _ = MTP_DCP_PROFILES[target]
    timed = provider(config, gpu=gpu, target_model=target)
    record = timed.assumptions()["aisimulate"]
    resolved = record["resolved_config"]
    assert (record["source"], record["readiness"]) == ("aic", "ready")
    assert record["target_model"] == target
    assert record["target_quantization"] == weights
    assert (resolved["tp"], resolved["dcp"], resolved["nextn"]) == (
        tp, dcp if dcp > 1 else None, k
    )
    assert resolved["backend_version"] == ("0.24.0" if dcp > 1 else "0.30.0")
    assert resolved["estimation_mode"] == "op_level"
    assert resolved["kvcache_quant_mode"] == kv
    assert record["speculation"] == {
        "method": "mtp", "num_speculative_tokens": k, "verify_width": k + 1,
        "draft_architectures": [
            "DeepSeekMTPModel" if target == V3 else "DeepseekV32MTPModel"
        ],
    }
    if dcp > 1:
        expected = {
            "size": dcp, "comm_backend": "ag_rs", "q_replicate": False,
            "kv_cache_format": "bfloat16" if target == V3 else "fp8_ds_mla",
            "interleave": 1, "sdk_backend_version": "0.24.0",
        }
        if target != V3:
            expected |= {
                "attention_backend": "FLASHMLA_SPARSE",
                "indexer_kv_cache_dtype": "fp8",
            }
        assert record["decode_context_parallel"] == expected
        probe = next(p for p in record["startup_probes"] if p["kind"] == "decode")
        assert probe["metrics"]["scheduled_requests"]["extend_lengths"] == [k + 1] * 4
    else:
        assert record["decode_context_parallel"] is None
    assert "acceptance does not enter the cost" in record["approximations"]

    # Independently specify global lengths, including the cached prefill.
    sdk = _mtp_dcp_direct_sdk(target, tp, dcp, k)
    width = k + 1
    requests = [
        dataclasses.replace(sim_req("d1", width, 1025, 1025), num_spec_tokens=k),
        dataclasses.replace(sim_req("d2", width, 1041, 1041), num_spec_tokens=k),
    ]
    metrics = {
        "num_prefill_requests": 0, "sum_prefill_tokens": 0, "var_prefill_length": 0,
        "sum_prefill_kv_tokens": 0, "num_decode_requests": 2,
        "sum_decode_kv_tokens": 2066, "var_decode_kv_tokens": 64,
        "extend_lengths": [width, width], "past_kv_lengths": [1025, 1041],
    }
    for has_prefill in (False, True):
        step = sim_step(0, *requests)
        if has_prefill:
            step = sim_step(1, sim_req("p", 256, 513, 1024), *requests)
            metrics = metrics | {
                "num_prefill_requests": 1, "sum_prefill_tokens": 256,
                "sum_prefill_kv_tokens": 513,
                "extend_lengths": [256, width, width],
                "past_kv_lengths": [513, 1025, 1041],
            }
        ms = sdk.estimate_forward_pass_time_ms({"scheduled_requests": metrics})
        assert ms > 0
        cost = timed.estimate(step)
        assert cost.device_s * 1000 == pytest.approx(ms, rel=1e-9)
        assert cost.breakdown["spec_draft_tokens"] == 2 * k
        assert cost.breakdown["spec_requests_below_width"] == 0


@requires_mtp_dcp
@pytest.mark.parametrize("target", [V3, V32, GLM5])
def test_mtp_dcp_refuses_another_sdk_target(tmp_path, target):
    tp, dcp = {V32: (8, 2), GLM5: (4, 2)}.get(target, (2, 2))
    config = _mtp_dcp_engine_config(tmp_path, target=target, tp=tp, dcp=dcp)
    reason = "requires the published profile of DeepSeek-V3"
    with pytest.raises(ValueError, match=reason):
        provider(
            config,
            gpu=MTP_DCP_PROFILES[target][0],
            target_model="deepseek-ai/DeepSeek-R1",
        )


@requires_mtp_dcp
@pytest.mark.parametrize("target,tp,dcp,k", MTP_DCP_CELLS)
def test_admits_mtp_prefix_dcp_cells(tmp_path, target, tp, dcp, k):
    """Default one-token hash proof admits every qualified prefix/MTP cell."""
    from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import dcp_scope_problems

    config = _mtp_dcp_engine_config(
        tmp_path,
        target=target,
        tp=tp,
        dcp=dcp,
        enable_prefix_caching=True,
        spec={"num_speculative_tokens": k},
    )
    assert dcp_scope_problems(config, transfers=False) == []
    assert dcp_scope_problems(config, transfers=True)[-1] == SPECULATIVE_DCP_TRANSFERS
    assert config.num_lookahead_tokens == k
    assert config.num_prefill_lookahead_tokens == config.num_hash_lookahead_tokens == 1
    assert not config.speculative_config.use_multi_module_mtp()


@requires_mtp_dcp
@pytest.mark.parametrize("target,tp,dcp,k", MTP_DCP_CELLS)
@pytest.mark.parametrize(
    "policy", ["disable_lookahead_block_hashes", "disable_eagle_block_drop"]
)
def test_mtp_prefix_dcp_keeps_unqualified_hash_policies_refused(
    tmp_path, target, tp, dcp, k, policy
):
    with pytest.raises(ValueError, match="prefix caching with speculative decoding"):
        _mtp_dcp_engine_config(
            tmp_path,
            target=target,
            tp=tp,
            dcp=dcp,
            enable_prefix_caching=True,
            spec={"num_speculative_tokens": k, policy: True},
        )


@requires_mtp_dcp
@pytest.mark.parametrize("target,tp,dcp,k", MTP_DCP_CELLS)
def test_mtp_prefix_dcp_cached_and_mixed_steps_match_direct_sdk(
    tmp_path, target, tp, dcp, k
):
    """Price global cached lengths independently, preserving the SDK limitation."""
    from vllm.v1.worker.simulated.aisimulate_timing import MLA_PREFIX_APPROXIMATION

    page = MTP_DCP_PROFILES[target][3]
    span = page * dcp
    config = _mtp_dcp_engine_config(
        tmp_path,
        target=target,
        tp=tp,
        dcp=dcp,
        enable_prefix_caching=True,
        spec={"num_speculative_tokens": k},
    )
    timed = provider(config, gpu=MTP_DCP_PROFILES[target][0], target_model=target)
    assumptions = timed.assumptions()["aisimulate"]
    assert (assumptions["source"], assumptions["readiness"]) == ("aic", "ready")
    assert assumptions["speculation"]["verify_width"] == k + 1
    if target == V3:
        assert MLA_PREFIX_APPROXIMATION in assumptions["approximations"]
    sdk = _mtp_dcp_direct_sdk(target, tp, dcp, k)
    hit = 1024 - span
    prefill = dataclasses.replace(
        sim_req("cached", 33 + span, hit, 1057),
        num_cached_tokens=hit,
    )
    for mixed in (False, True):
        requests = [prefill]
        if mixed:
            requests.append(
                dataclasses.replace(
                    sim_req("decode", k + 1, 1537, 1537),
                    num_spec_tokens=k,
                )
            )
        metrics = {
            "scheduled_requests": {
                "num_prefill_requests": 1,
                "sum_prefill_tokens": 33 + span,
                "var_prefill_length": 0,
                "sum_prefill_kv_tokens": hit,
                "num_decode_requests": int(mixed),
                "sum_decode_kv_tokens": 1537 if mixed else 0,
                "var_decode_kv_tokens": 0,
                "extend_lengths": [33 + span] + ([k + 1] if mixed else []),
                "past_kv_lengths": [hit] + ([1537] if mixed else []),
            }
        }
        expected = sdk.estimate_forward_pass_time_ms(metrics)
        actual = timed.estimate(sim_step(int(mixed), *requests))
        assert math.isfinite(expected) and expected > 0
        assert actual.device_s * 1000 == pytest.approx(expected, rel=1e-9)
        assert actual.breakdown["spec_draft_tokens"] == k * int(mixed)
        assert actual.breakdown["spec_requests_below_width"] == 0


@requires_mtp_dcp
@pytest.mark.parametrize("target", [V3, V32, GLM5])
def test_mtp_prefix_dcp_native_match_unit_config(tmp_path, target):
    from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import dcp_scope_problems

    tp, dcp = {V3: (2, 2), V32: (8, 4), GLM5: (4, 4)}[target]
    span = MTP_DCP_PROFILES[target][3] * dcp
    for name, unit in [("default", None), ("explicit", span)]:
        config = _mtp_dcp_engine_config(
            tmp_path / name,
            target=target,
            tp=tp,
            dcp=dcp,
            enable_prefix_caching=True,
            prefix_match_unit=unit,
        )
        assert config.cache_config.prefix_match_unit == unit
        assert config.num_hash_lookahead_tokens == 1
        assert dcp_scope_problems(config, transfers=False) == []


@requires_mtp_dcp
@pytest.mark.parametrize(
    "policy", ["disable_lookahead_block_hashes", "disable_eagle_block_drop"]
)
def test_mtp_prefix_dcp_preserves_prefix_off_policies(tmp_path, policy):
    from vllm.distributed.kv_transfer.kv_connector.v1.rank_kv import dcp_scope_problems

    config = _mtp_dcp_engine_config(tmp_path, spec={policy: True})
    assert not config.cache_config.enable_prefix_caching
    assert dcp_scope_problems(config, transfers=False) == []
