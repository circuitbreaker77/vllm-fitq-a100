# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""CPU integration checks against a real vLLM installation.

Run from the repository root with an environment that can import vLLM
(`python -m unittest tests.test_dev909_integration -v`); `tests/run_cpu_tests.py`
includes it. Checked against vLLM `0.36.0rc1.dev909`. These checks use real
vLLM parents, constructors and loaders. Small in-memory checkpoint records
replace model downloads. The replicated-linear check uses the real layer,
AutoWeightsLoader and the FITQ loader with one dummy FITQ method that stubs
its load; the embedding checks exercise the int8row method through the real
loader.

This is not CUDA or multi-rank evidence.
"""
from __future__ import annotations

import contextlib
import unittest
from types import SimpleNamespace as NS
from unittest import mock

import torch
from torch import nn


class MemoryFile:
    """The small FitqFile surface needed by these integration checks."""

    def __init__(self, records, *, version=1, block=0):
        self.tensors = records
        self.version, self.block = version, block
        self.path = "<memory>"
        self.meta = {}
        self.names = {
            "layers": "layers.",
            "head": "output.weight",
            "embedding": "tok_embeddings.weight",
        }

    def halves(self, name):
        return (self.tensors[name],)

    def where(self, name, part):
        return self.path, self.tensors[name]["parts"][part][0]

    @staticmethod
    def _check(value, dtype, shape):
        if value.dtype != dtype or tuple(value.shape) != tuple(shape):
            raise ValueError(f"memory record has {value.dtype} {tuple(value.shape)}, expected {dtype} {tuple(shape)}")
        return value

    def record_part(self, name, rec, part, dtype, shape):
        return self._check(rec["data"][part], dtype, shape)

    def part(self, name, part, dtype, shape):
        return self.record_part(name, self.tensors[name], part, dtype, shape)

    def plain(self, name, device, dtype=None):
        rec = self.tensors[name]
        value = rec.get("decoded", rec["data"].get("data"))
        if value is None:
            raise ValueError(f"{name}: no plain value in the memory record")
        return value.to(device=device, dtype=dtype or value.dtype)

    @contextlib.contextmanager
    def reading(self, names):
        yield


def exact_record(value: torch.Tensor, *, role=None):
    value = value.to(torch.bfloat16)
    record = {
        "kind": "exact",
        "dtype": "BF16",
        "shape": list(value.shape),
        "parts": {"data": (0, value.numel() * value.element_size())},
        "data": {"data": value},
    }
    if role is not None:
        record["role"] = role
    return record


def plain8_record(n=16, k=16):
    return {
        "kind": "plain8",
        "code": "plain8",
        "unit": 1.0,
        "shape": [n, k],
        "rot_in": 1,
        "rot_out": 1,
        "sign_in": "",
        "parts": {"u8": (0, n * k), "s_row": (n * k, n * 2)},
        "data": {
            "u8": torch.full((n, k), 128, dtype=torch.uint8),
            "s_row": torch.ones(n, dtype=torch.float16),
        },
        "decoded": torch.zeros(n, k, dtype=torch.bfloat16),
    }


class TestRealDev909Integration(unittest.TestCase):
    def test_replicated_linear_quant_config_none_loader(self):
        from vllm.model_executor.layers.linear import ReplicatedLinear, UnquantizedLinearMethod
        from vllm.model_executor.models.utils import AutoWeightsLoader
        from vllm_fitq.loader import FitqModelLoader
        from vllm_fitq.quant import FitqConfig, FitqLinearMethod

        value = torch.arange(16, dtype=torch.float32).reshape(4, 4).to(torch.bfloat16)
        file = MemoryFile({
            "replicated.weight": exact_record(value),
            "layers.0.dummy.weight": plain8_record(),
        })

        class Parent(nn.Module):
            def __init__(self):
                super().__init__()
                self.replicated = ReplicatedLinear(
                    4, 4, bias=False, params_dtype=torch.bfloat16,
                    quant_config=None, prefix="replicated", return_bias=False,
                )
                self.dummy = nn.Module()
                # Enter the main loader path; only this dummy method's load is stubbed.
                self.dummy.quant_method = FitqLinearMethod(file, ["layers.0.dummy.weight"])
                self.dummy.quant_method.tp_size = 1
                self.dummy.quant_method.load = lambda module: None

            def load_weights(self, weights):
                return AutoWeightsLoader(self).load_weights(weights)

        config = FitqConfig()
        config.file = file
        with contextlib.ExitStack() as stack:
            for module in ("vllm.model_executor.layers.linear", "vllm.model_executor.parameter"):
                stack.enter_context(mock.patch(f"{module}.get_tensor_model_parallel_rank", return_value=0))
                stack.enter_context(mock.patch(f"{module}.get_tensor_model_parallel_world_size", return_value=1))
            model = Parent()
        self.assertIsNone(model.replicated.quant_config)
        self.assertIsInstance(model.replicated.quant_method, UnquantizedLinearMethod)
        with mock.patch("vllm_fitq.loader.get_current_vllm_config", return_value=NS(quant_config=config)):
            FitqModelLoader(load_config=NS()).load_weights(model, NS(model="<memory>"))
        self.assertTrue(torch.equal(model.replicated.weight, value))


class TestRealDev909WeightMemory(unittest.TestCase):
    def _embedding_file(self):
        rows, dim = 8, 4
        u8 = ((torch.arange(rows * dim, dtype=torch.int64) * 7 + 3) % 256).to(torch.uint8).reshape(rows, dim)
        scales = (torch.arange(rows, dtype=torch.float32) * 0.25 + 0.5).to(torch.float16)
        file = MemoryFile({
            "tok_embeddings.weight": {
                "kind": "int8row",
                "role": "embedding",
                "layer": -1,
                "shape": [rows, dim],
                "parts": {"u8": (0, rows * dim), "scale": (rows * dim, rows * 2)},
                "data": {"u8": u8, "scale": scales},
            },
            "layers.0.dummy.weight": exact_record(torch.zeros(1)),
        })
        return file, u8, scales

    def test_real_vocab_parallel_embedding_keeps_int8row(self):
        from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
        from vllm_fitq.quant import FitqConfig, FitqEmbeddingMethod

        file, u8, scales = self._embedding_file()
        config = FitqConfig()
        config.file = file
        with contextlib.ExitStack() as stack:
            for module in ("vllm.distributed", "vllm.model_executor.layers.vocab_parallel_embedding", "vllm.model_executor.parameter"):
                stack.enter_context(mock.patch(f"{module}.get_tensor_model_parallel_rank", return_value=0))
                stack.enter_context(mock.patch(f"{module}.get_tensor_model_parallel_world_size", return_value=1))
            embed = VocabParallelEmbedding(
                8, 4, params_dtype=torch.bfloat16, quant_config=config, prefix="model.embed_tokens"
            )
        self.assertIsInstance(embed.quant_method, FitqEmbeddingMethod)
        self.assertEqual(embed.weight_u8.dtype, torch.uint8)
        self.assertEqual(embed.weight_u8.shape, (8, 4))
        self.assertEqual(embed.row_scale.dtype, torch.float16)
        embed.quant_method.load(embed)
        ids = torch.tensor([0, 7, 3])
        out = embed(ids)
        expected = ((u8[ids].float() - 128.0) * scales[ids].float().unsqueeze(-1)).to(torch.bfloat16)
        self.assertTrue(torch.equal(out, expected))
        # The loaded parameters alone are half the bytes of a bf16 embedding shard.
        self.assertEqual(embed.weight_u8.numel() + 2 * embed.row_scale.numel(), 8 * 4 + 8 * 2)
        self.assertLess(embed.weight_u8.numel() + 2 * embed.row_scale.numel(), 8 * 4 * 2)

    def test_loader_integrates_int8row_embedding_with_real_vllm(self):
        from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
        from vllm_fitq.loader import FitqModelLoader
        from vllm_fitq.quant import FitqConfig, FitqLinearMethod

        file, u8, scales = self._embedding_file()
        config = FitqConfig()
        config.file = file

        class Parent(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = VocabParallelEmbedding(
                    8, 4, params_dtype=torch.bfloat16, quant_config=config, prefix="model.embed_tokens"
                )
                self.dummy = nn.Module()
                self.dummy.quant_method = FitqLinearMethod(file, ["layers.0.dummy.weight"])
                self.dummy.quant_method.tp_size = 1
                self.dummy.quant_method.load = lambda module: None
                self.plain_seen = []

            def load_weights(self, weights):
                for name, _ in weights:
                    self.plain_seen.append(name)
                return set()

        with contextlib.ExitStack() as stack:
            for module in ("vllm.distributed", "vllm.model_executor.layers.vocab_parallel_embedding", "vllm.model_executor.parameter"):
                stack.enter_context(mock.patch(f"{module}.get_tensor_model_parallel_rank", return_value=0))
                stack.enter_context(mock.patch(f"{module}.get_tensor_model_parallel_world_size", return_value=1))
            model = Parent()
            stack.enter_context(mock.patch("vllm_fitq.loader.get_current_vllm_config",
                                           return_value=NS(quant_config=config)))
            stack.enter_context(mock.patch("vllm_fitq.loader.layers_elsewhere", return_value=set()))
            FitqModelLoader(load_config=NS()).load_weights(model, NS(model="<memory>"))
        self.assertNotIn("tok_embeddings.weight", model.plain_seen)
        self.assertTrue(torch.equal(model.embed_tokens.weight_u8, u8))
        self.assertTrue(torch.equal(model.embed_tokens.row_scale, scales))
        ids = torch.tensor([1, 6])
        expected = ((u8[ids].float() - 128.0) * scales[ids].float().unsqueeze(-1)).to(torch.bfloat16)
        self.assertTrue(torch.equal(model.embed_tokens.quant_method.embedding(model.embed_tokens, ids), expected))


if __name__ == "__main__":
    unittest.main()
