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

"""CUDA graph output contracts and Qwen3 auxiliary-output regressions."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.python.model_config_test_utils import split_parallel_config
from xllm.python.attention.backend import LayerCache
from xllm.python.model_executor.executor import ModelExecutor
from xllm.python.model_executor.runners.base import ModelExecutionOutput
from xllm.python.model_executor.runners.decode_cuda_graph import DecodeCudaGraphRunner
from xllm.python.models.qwen3 import Qwen3ForCausalLM
from xllm.python.platform import current_platform


@pytest.mark.parametrize("kind", ["tensor", "aux", "none_none", "aux_none", "none_topk", "aux_topk"])
def test_cuda_graph_output_snapshots_preserve_structure_and_ownership(kind: str) -> None:
    hidden = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    aux_hidden = hidden + 100
    topk = torch.arange(8, dtype=torch.int64).reshape(4, 1, 2)
    outputs: dict[str, ModelExecutionOutput] = {
        "tensor": hidden,
        "aux": (hidden, aux_hidden),
        "none_none": (hidden, None, None),
        "aux_none": (hidden, aux_hidden, None),
        "none_topk": (hidden, None, topk),
        "aux_topk": (hidden, aux_hidden, topk),
    }
    output = outputs[kind]
    actual = DecodeCudaGraphRunner._slice_output(output, 3)
    assert isinstance(actual, tuple) == isinstance(output, tuple)
    actual_items = actual if isinstance(actual, tuple) else (actual,)
    expected_items = output if isinstance(output, tuple) else (output,)
    assert len(actual_items) == len(expected_items)
    for result, reference in zip(actual_items, expected_items):
        if reference is None:
            assert result is None
            continue
        assert result is not None
        assert result.shape == (3, *reference.shape[1:])
        assert result.dtype == reference.dtype
        assert result.device == reference.device
        expected = reference[:3].clone()
        reference.add_(1000)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("layers_to_capture", [(), (1, 0)])
@pytest.mark.parametrize(
    ("query_width", "cache_dtype"),
    [(1, torch.bfloat16), (4, torch.bfloat16), pytest.param(4, torch.float8_e4m3fn, id="fp8")],
)
@torch.inference_mode()
def test_qwen3_cuda_graph_preserves_outputs_across_replays(
    layers_to_capture: tuple[int, ...], query_width: int, cache_dtype: torch.dtype, tmp_path: Path
) -> None:
    if not current_platform.is_cuda() or not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    pytest.importorskip("flashinfer")
    device = torch.device("cuda", torch.cuda.current_device())
    fp8 = cache_dtype == torch.float8_e4m3fn
    if fp8:
        if torch.cuda.get_device_capability(device) != (9, 0):
            pytest.skip("requires SM90")
        pytest.importorskip("triton")
        (tmp_path / "config.json").write_text('{"quantization_config":{"kv_cache_scales":{"k":0.125,"v":0.5}}}')
    head_dim, kv_heads = (128, 1) if fp8 else (64, 2)
    config = {
        "model_type": "qwen3",
        "model_path": str(tmp_path),
        "kv_cache_dtype": "fp8_e4m3" if fp8 else "auto",
        "hidden_size": 4 * head_dim,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "intermediate_size": 512,
        "vocab_size": 256,
        "max_position_embeddings": 128,
        "layers_to_capture": layers_to_capture,
        "dtype": "bfloat16",
    }
    model = Qwen3ForCausalLM(*split_parallel_config(config), device).eval()
    generator = torch.Generator(device=device).manual_seed(20261020)
    for parameter in model.parameters():
        if parameter.ndim == 1:
            parameter.fill_(1)
        else:
            parameter.normal_(std=0.02, generator=generator)
    executors = []
    for enable_graph in (False, True):
        executor = ModelExecutor(
            model,
            *split_parallel_config(
                {
                    "max_seqs_per_batch": 4,
                    **config,
                    "enable_graph": enable_graph,
                    "num_decode_tokens_per_req": query_width,
                }
            ),
        )
        executor.bind_kv_caches(
            [
                LayerCache(
                    torch.zeros(4, 128, kv_heads, head_dim, dtype=cache_dtype, device=device),
                    torch.zeros(4, 128, kv_heads, head_dim, dtype=cache_dtype, device=device),
                )
                for _ in range(2)
            ]
        )
        executors.append(executor)
    graph_runner = executors[1].decode_graph_runner
    assert isinstance(graph_runner, DecodeCudaGraphRunner)
    lengths = [0, 0, 0]
    retained: list[tuple[torch.Tensor, torch.Tensor]] = []
    for step, requests in enumerate(((0, 1, 2), (0,), (2, 0), (1, 2, 0), (2, 1, 0))):
        batch_size = len(requests)
        offsets = torch.arange(query_width, dtype=torch.int32, device=device)
        tokens = (
            torch.tensor([11 + request + step for request in requests], dtype=torch.int32, device=device)[:, None]
            + offsets
        ).flatten()
        positions = (
            torch.tensor([lengths[request] for request in requests], dtype=torch.int32, device=device)[:, None]
            + offsets
        ).flatten()
        cumulative_lengths = [0]
        per_seq_lengths = []
        for request in requests:
            lengths[request] += query_width
            cumulative_lengths.append(cumulative_lengths[-1] + lengths[request])
            per_seq_lengths.append(lengths[request])
        # Give each request a separate reversed physical page; rows may reorder.
        pages = torch.tensor([3 - request for request in requests], dtype=torch.int32, device=device)
        metadata = SimpleNamespace(
            is_prefill=False,
            is_chunked_prefill=False,
            max_query_len=query_width,
            qo_indptr=torch.arange(0, query_width * batch_size + 1, query_width, dtype=torch.int32, device=device),
            slot_mapping=pages.repeat_interleave(query_width) * 128 + positions,
            kv_cu_seq_lens=torch.tensor(cumulative_lengths, dtype=torch.int32, device=device),
            kv_seq_lens_host=torch.tensor(per_seq_lengths, dtype=torch.int32),
            paged_kv_indptr=torch.arange(batch_size + 1, dtype=torch.int32, device=device),
            paged_kv_indices=pages,
            paged_kv_last_page_len=torch.tensor(per_seq_lengths, dtype=torch.int32, device=device),
        )
        assert graph_runner.can_execute(tokens, metadata)
        expected = executors[0].execute(tokens, positions, metadata)
        actual = executors[1].execute(tokens, positions, metadata)
        if layers_to_capture:
            assert isinstance(expected, tuple) and isinstance(actual, tuple)
            assert len(actual) == 2
            assert actual[1].shape == (batch_size * query_width, config["hidden_size"] * len(layers_to_capture))
            pairs = zip(actual, expected)
        else:
            assert isinstance(expected, torch.Tensor) and isinstance(actual, torch.Tensor)
            pairs = [(actual, expected)]
        for result, reference in pairs:
            assert result.shape[0] == batch_size * query_width
            assert torch.isfinite(result).all()
            torch.testing.assert_close(
                result, reference, rtol=0 if query_width == 1 else 1e-2, atol=0 if query_width == 1 else 1e-3
            )
            retained.append((result, reference.clone()))
    # Reusing the same bucket must not overwrite either previously returned tensor.
    for result, reference in retained:
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


@torch.inference_mode()
def test_fp8_verification_graph_overwrites_rejected_tail_and_skips_padding() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires SM90")
    pytest.importorskip("triton")
    pytest.importorskip("flashinfer")
    from xllm.python.attention.flashinfer_fp8_kv import FlashInferFp8KVBackend

    device = torch.device("cuda")
    width, heads, dim, page = 4, 8, 128, 16
    backend = FlashInferFp8KVBackend(
        heads,
        1,
        dim,
        dim**-0.5,
        0,
        device,
        torch.bfloat16,
        "fp8_e4m3",
        fixed_scales=(0.125, 0.5),
        max_context_tokens=32,
    )
    pages = [torch.zeros(4, page, 1, dim, dtype=torch.float8_e4m3fn, device=device) for _ in range(2)]
    backend.bind_kv_caches([LayerCache(*pages)])
    layer = SimpleNamespace(layer_id=0)
    # A 13-token prefix occupies page 2. Verification crosses into page 1.
    # Uniform zero queries make the expected causal output a running mean.
    q = torch.zeros(2 * width, heads, dim, dtype=torch.bfloat16, device=device)
    k = torch.ones(2 * width, 1, dim, dtype=q.dtype, device=device)
    v = torch.full_like(k, 4)
    indptr = torch.tensor([0, 2, 3], dtype=torch.int32)
    tails = torch.tensor([1, 4], dtype=torch.int32)
    metadata = SimpleNamespace(
        is_prefill=False,
        is_chunked_prefill=False,
        max_query_len=width,
        qo_indptr=torch.tensor([0, 4, 8], dtype=torch.int32, device=device),
        kv_seq_lens_host=torch.tensor([17, 4], dtype=torch.int32),
        paged_kv_indptr_host=indptr,
        paged_kv_last_page_len_host=tails,
        paged_kv_indptr=indptr.cuda(),
        paged_kv_last_page_len=tails.cuda(),
        paged_kv_indices=torch.tensor([2, 1, 3], dtype=torch.int32, device=device),
        slot_mapping=torch.tensor([45, 46, 47, 16, 48, 49, 50, 51], dtype=torch.int32, device=device),
    )
    backend.prepare(metadata, graph_mode=True)
    backend.execute(q, k, v, layer)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = backend.execute(q, k, v, layer)
    graph.replay()
    torch.testing.assert_close(output[width:], torch.full_like(output[width:], 4))

    # Accept only the first input token. Omit the second request from the
    # next step, leaving its old index in the reusable graph buffer.
    indptr[2] = 2
    tails[:] = torch.tensor([2, 1], dtype=torch.int32)
    metadata.kv_seq_lens_host[:] = torch.tensor([18, 0], dtype=torch.int32)
    metadata.slot_mapping.copy_(torch.tensor([46, 47, 16, 17, -1, -1, -1, -1], dtype=torch.int32))
    v.fill_(-2)
    backend.prepare(metadata, graph_mode=True)
    graph.replay()
    expected = torch.tensor([2 / 15, 0, -2 / 17, -4 / 18], dtype=q.dtype, device=device)
    torch.testing.assert_close(output[:width], expected[:, None].expand_as(output[:width]), atol=0.002, rtol=0)
    assert not output[width:].any()
    values = pages[1].float().view(-1, dim)
    assert (values[45] == 8).all()
    assert (values[[46, 47, 16, 17]] == -4).all()
    assert (values[48:52] == 8).all()

    # Roll back across the page boundary. A one-token step now uses XQA
    # and must ignore the rejected tokens still resident in page 1.
    metadata.max_query_len = 1
    metadata.kv_seq_lens_host = torch.tensor([16], dtype=torch.int32)
    metadata.paged_kv_indptr = torch.tensor([0, 1], dtype=torch.int32, device=device)
    metadata.paged_kv_last_page_len = torch.tensor([16], dtype=torch.int32, device=device)
    metadata.paged_kv_indices = metadata.paged_kv_indices[:1]
    metadata.slot_mapping = metadata.slot_mapping[1:2]
    v[0].fill_(2)
    backend.prepare(metadata)
    decoded = backend.execute(q[:1], k[:1], v[:1], layer)
    torch.testing.assert_close(decoded, torch.full_like(decoded, 0.25), atol=0.002, rtol=0)
