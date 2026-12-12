# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Native KV cache checkpoint loading and graph replay with per-layer scales."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.python.phi3_test_utils import StateDict
from xllm.python.model_loader import ScopedWeightLoader
from xllm.python.model_loader.quantized_weight_loader import KVCacheScales


def test_scales_follow_backbone_root_and_physical_layer_ids() -> None:
    base = "model.language_model."
    key = f"{base}layers.3.self_attn.k_scale"
    shard = StateDict(
        {
            f"{base}norm.weight": torch.ones(8),
            key: torch.tensor(0.25),
            "model.layers.3.self_attn.v_scale": torch.tensor(42.0),
            f"{base}layers.7.self_attn.k_proj.k_scale": torch.tensor([0.0625]),
        }
    )
    other = StateDict({f"{base}layers.7.self_attn.v_proj.v_scale": torch.tensor(0.75, dtype=torch.float16)})
    weights = ScopedWeightLoader([other, shard], src_prefixes=(base, "model.", ""))
    backbone = weights.bind_source_root("norm.weight")
    scales = KVCacheScales((0.125, 0.5))
    scales.load(backbone, num_layers=8)
    table = scales.bind(8)
    assert table[0] == (0.125, 0.5)
    assert table[3] == (0.25, 0.5)
    assert table[7] == (0.0625, 0.75)
    scales.load(backbone, num_layers=8)
    shard.tensors[key].fill_(1.0)
    with pytest.raises(ValueError, match="reloading"):
        scales.load(backbone, num_layers=8)
    assert scales.bind(8) == table
    assert table[3] == (0.25, 0.5)
    with pytest.raises(ValueError, match="layer layout"):
        scales.bind(7)


@pytest.mark.parametrize(
    "value",
    [
        torch.tensor([]),
        torch.ones(2),
        torch.tensor(1),
        torch.tensor(True),
        torch.tensor(0.0),
        torch.tensor(-1.0),
        torch.tensor(1e-40),
        torch.tensor(float("nan")),
        torch.tensor(float("inf")),
        torch.tensor(1e39, dtype=torch.float64),
    ],
)
def test_invalid_layer_scale_reports_checkpoint_key(value: torch.Tensor) -> None:
    state = StateDict({"layers.2.self_attn.v_scale": value})
    scales = KVCacheScales((1.0, 1.0))
    with pytest.raises(ValueError, match=r"layers\.2\.self_attn\.v_scale"):
        scales.load(ScopedWeightLoader([state]), num_layers=3)


def test_ambiguous_scale_names_are_rejected() -> None:
    state = StateDict(
        {
            "layers.0.self_attn.k_scale": torch.tensor(0.5),
            "layers.0.self_attn.attn.k_scale": torch.tensor(0.75),
        }
    )
    with pytest.raises(ValueError, match="Ambiguous"):
        KVCacheScales((1.0, 1.0)).load(ScopedWeightLoader([state]), num_layers=1)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="requires SM90"
)
@torch.inference_mode()
def test_model_executor_captures_separate_layer_scales(tmp_path: Path) -> None:
    pytest.importorskip("triton")
    pytest.importorskip("flashinfer")
    from xllm.python.attention.backend import LayerCache
    from xllm.python.model_executor.executor import ModelExecutor
    from xllm.python.models.phi3 import Phi3ForCausalLM

    config = {
        "model_type": "phi3",
        "model_path": str(tmp_path),
        "kv_cache_dtype": "fp8_e4m3",
        "enable_graph": True,
        "max_seqs_per_batch": 1,
        "max_position_embeddings": 32,
        "hidden_size": 512,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "intermediate_size": 512,
        "num_hidden_layers": 2,
        "vocab_size": 32,
        "dtype": "bfloat16",
    }
    (tmp_path / "config.json").write_text("{}")
    device = torch.device("cuda", torch.cuda.current_device())
    model = Phi3ForCausalLM(config, {}, device).eval()
    executor = ModelExecutor(model, config, {})
    # Constant embeddings and zero residual updates yield K = V = 1 at position zero.
    weights = {name: torch.zeros_like(param, device="cpu") for name, param in model.named_parameters()}
    weights["model.embed_tokens.weight"].fill_(1)
    scales = ((0.125, 0.5), (0.25, 0.0625))
    caches = []
    for i, (key_scale, value_scale) in enumerate(scales):
        prefix = f"model.layers.{i}."
        weights[prefix + "input_layernorm.weight"].fill_(1)
        weights[prefix + "self_attn.qkv_proj.weight"].fill_(1 / 512)
        weights[prefix + "self_attn.k_scale"] = torch.tensor(key_scale)
        weights[prefix + "self_attn.v_scale"] = torch.tensor(value_scale)
        key = torch.zeros((2, 16, 1, 128), dtype=torch.float8_e4m3fn, device=device)
        caches.append(LayerCache(key, torch.zeros_like(key)))
    model.load_weights([StateDict(weights)])
    executor.bind_kv_caches(caches)

    def device_ids(*ids: int) -> torch.Tensor:
        return torch.tensor(ids, dtype=torch.int32, device=device)

    metadata = SimpleNamespace(
        is_prefill=False,
        is_chunked_prefill=False,
        max_query_len=1,
        slot_mapping=device_ids(16),
        kv_cu_seq_lens=device_ids(0, 1),
        kv_seq_lens_host=torch.tensor([1], dtype=torch.int32),
        paged_kv_indptr=device_ids(0, 1),
        paged_kv_indices=device_ids(1),
        paged_kv_last_page_len=device_ids(1),
    )
    token = device_ids(3)
    assert executor.decode_graph_runner is not None and executor.decode_graph_runner.can_execute(token, metadata)
    executor.execute(token, device_ids(0), metadata)
    # Capture warms slot zero. Only replay can populate page one.
    for cache, (key_scale, value_scale) in zip(caches, scales, strict=True):
        assert cache.key is not None and cache.value is not None
        assert torch.all(cache.key[1, 0].float() == 1 / key_scale)
        assert torch.all(cache.value[1, 0].float() == 1 / value_scale)
