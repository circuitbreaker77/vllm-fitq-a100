# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""CPU integration checks against a real vLLM installation.

Run from the repository root with an environment that can import vLLM
(`python -m unittest tests.test_dev909_integration -v`); `tests/run_cpu_tests.py`
includes it. Checked against vLLM `0.36.0rc1.dev909`. These checks use real
vLLM parents, constructors, sharing helpers and loaders. Small in-memory
checkpoint records replace model downloads. The limits are deliberate:

* Engram uses the real layout, dummy_hashes, parent staging and embed methods;
  only its RAM row reader, gather, WKV and scratch device are replaced.
* The replicated-linear check uses the real layer, AutoWeightsLoader and the
  FITQ loader.  One dummy FITQ method enters that loader path and stubs its load.
* The embedding checks exercise the int8row method and the real loader; the
  vision and DSpark checks use real vLLM linear and config modules.

This is not CUDA or multi-rank evidence.
"""
from __future__ import annotations

import ast
import contextlib
import inspect
import json
import os
import struct
import tempfile
import textwrap
import unittest
from pathlib import Path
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
    def reading(self, names, tell=None, every: float = 10):
        yield  # the real FitqFile prefetches here and reports progress through `tell`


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

    def test_wo_a_stays_explicitly_unpacked_until_grouped_kernel_exists(self):
        from vllm_fitq.deepseek41 import FitqDeepseekV41Config
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod

        file = MemoryFile({"layers.0.dummy.weight": exact_record(torch.zeros(1))})
        config = FitqDeepseekV41Config()
        config.file = file
        self.assertTrue(config.may_unpack("layers.0.attn.wo_a.weight"))
        self.assertIsInstance(
            config.get_quant_method(object(), "model.layers.0.attn.wo_a"),
            UnquantizedLinearMethod,
        )
        try:
            from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.attention import (
                DeepseekV41AmpereAttention,
            )
        except Exception as exc:  # pragma: no cover - optional dev909 module
            self.skipTest(f"SM80 DeepSeek attention not importable: {exc}")
        source = inspect.getsource(DeepseekV41AmpereAttention._o_proj)
        self.assertIn("self.wo_a.weight", source)
        self.assertIn("bfloat16", source)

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
class TestRealDev909DSparkTPContract(unittest.TestCase):
    """Source-level contracts for the native DSpark TP/PP paths.

    These run against the installed real dev909 tree; they are not CUDA or
    multi-rank execution evidence.
    """

    @staticmethod
    def _deepseek_config():
        return NS(
            model_type="deepseek_v41",
            num_hidden_layers=40,
            compress_ratios=(0, 0, *([2] * 18), *([1] * 20), 0, 0, 0),
            kv_source_layer_ids=(2, 8, 14, 20),
            index_source_layer_ids=(2, 8, 14, 20, 24, 28, 32, 36),
            candidate_source_layer_id=20,
            candidate_topk_blocks=2048,
            candidate_block_size=8,
            dspark_target_layer_ids=(37, 38, 39),
            vision_config=None,
        )

    def test_plugin_pp_layout_matches_dev909_pipeline_boundaries(self):
        try:
            from vllm.models.deepseek_v41.nvidia.pipeline import get_pipeline_boundaries
        except Exception as exc:  # pragma: no cover - optional dependency
            self.skipTest(f"dev909 pipeline module not importable: {exc}")
        from vllm_fitq.tp_guards import dspark_pp_layout

        config = self._deepseek_config()
        cases = (
            ("20,20", False),
            ("21,19", True),
            ("24,16", True),
            ("12,12,11,5", True),
            ("13,14,13", True),
            ("20,10,10", True),
        )
        for partition, expected in cases:
            with self.subTest(partition=partition):
                parts = [int(part) for part in partition.split(",")]
                ranges, start = [], 0
                for count in parts:
                    ranges.append((start, start + count))
                    start += count
                boundaries = get_pipeline_boundaries(config, ranges)
                native_relay = any(boundary.needs_relay for boundary in boundaries)
                self.assertEqual(native_relay, expected)
                with mock.patch.dict(
                    os.environ, {"VLLM_PP_LAYER_PARTITION": partition}
                ):
                    relay, plugin_ranges = dspark_pp_layout(
                        NS(hf_config=config),
                        NS(pipeline_parallel_size=len(parts)),
                    )
                self.assertEqual(relay, native_relay)
                self.assertEqual(plugin_ranges, tuple(ranges))

    def test_context_wkv_proj_is_replicated_in_real_model(self):
        try:
            from vllm.models.deepseek_v41.nvidia.dspark import (
                DSparkDeepseekV4ForCausalLM,
                DSparkDeepseekV4Model,
            )
        except Exception as exc:  # pragma: no cover - optional dependency
            self.skipTest(f"dev909 DSpark model not importable: {exc}")

        tree = ast.parse(textwrap.dedent(inspect.getsource(DSparkDeepseekV4Model.__init__)))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "MergedColumnParallelLinear"
        ]
        context_calls = [
            call
            for call in calls
            if any(
                keyword.arg == "prefix"
                and "context_wkv_proj" in ast.unparse(keyword.value)
                for keyword in call.keywords
            )
        ]
        self.assertEqual(len(context_calls), 1)
        disable_tp = [
            keyword.value
            for keyword in context_calls[0].keywords
            if keyword.arg == "disable_tp"
        ]
        self.assertEqual(len(disable_tp), 1)
        self.assertIsInstance(disable_tp[0], ast.Constant)
        self.assertIs(disable_tp[0].value, True)

        self.assertFalse(DSparkDeepseekV4ForCausalLM.has_own_lm_head)
        self.assertFalse(DSparkDeepseekV4ForCausalLM.has_own_embed_tokens)
        self.assertTrue(hasattr(DSparkDeepseekV4ForCausalLM, "compute_draft_logits_local"))
        self.assertTrue(hasattr(DSparkDeepseekV4ForCausalLM, "draft_logits_shard"))

    def test_plugin_disables_real_bounded_replay_at_stage_cut(self):
        try:
            from vllm.models.deepseek_v41.nvidia import model as ds
        except Exception as exc:  # pragma: no cover - optional dependency
            self.skipTest(f"dev909 DeepSeek model not importable: {exc}")
        from vllm_fitq import deepseek41

        original = ds.DeepseekV4Model._decoder_replay_supported
        already_guarded = getattr(original, "_fitq_stage_cut_guard", False)
        try:
            if not already_guarded:
                deepseek41.disable_decoder_replay_at_stage_cut()
            policy = ds.DeepseekV4Model._decoder_replay_supported
            self.assertTrue(getattr(policy, "_fitq_stage_cut_guard"))
            vllm_config = NS(parallel_config=NS(use_ubatching=False), speculative_config=None)
            config = NS(sliding_window=128, num_hidden_layers=40, engram_layer_ids=(1, 14))
            at_cut = NS(start_layer=20, end_layer=40, config=config, use_sequence_parallel=False)
            early = NS(start_layer=10, end_layer=40, config=config, use_sequence_parallel=False)
            late = NS(start_layer=21, end_layer=40, config=config, use_sequence_parallel=False)
            if not already_guarded:
                # Stock dev909 accepts PP1 start_layer=20 (cut=20) and would
                # build decoder_replay_start=20 with an empty pre-replay range.
                self.assertTrue(original(at_cut, vllm_config, 20))
            self.assertFalse(policy(at_cut, vllm_config, 20))
            self.assertTrue(policy(early, vllm_config, 20))
            with mock.patch.object(ds.logger, "warning_once"):
                self.assertFalse(policy(late, vllm_config, 20))
            deepseek41.disable_decoder_replay_at_stage_cut()
            self.assertFalse(policy(at_cut, vllm_config, 20))
        finally:
            ds.DeepseekV4Model._decoder_replay_supported = original

    def test_real_speculator_has_tp_sampling_paths_and_guard_accepts_stage4_partition(self):
        try:
            from vllm.v1.worker.gpu.spec_decode.dspark.config import (
                DSparkSpeculatorConfig,
            )
            from vllm.v1.worker.gpu.spec_decode.dspark.speculator import (
                DSparkSpeculator,
            )
        except Exception as exc:  # pragma: no cover - optional dependency
            self.skipTest(f"dev909 DSpark speculator not importable: {exc}")
        from vllm_fitq.tp_guards import validate_dspark_tp_config

        self.assertTrue(hasattr(DSparkSpeculator, "_sample_sequential_sharded"))
        self.assertTrue(
            hasattr(DSparkSpeculator, "_try_enable_sharded_sequential_sampling")
        )
        self.assertIn(
            "draft_tensor_parallel_size",
            inspect.getsource(DSparkSpeculatorConfig.hash_factors),
        )

        def hf():
            config = self._deepseek_config()
            config.get_text_config = lambda: config
            return config

        parallel = NS(
            tensor_parallel_size=2,
            pipeline_parallel_size=2,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
            use_sequence_parallel_moe=False,
            enable_batch_sharded_sampling=False,
        )
        spec = NS(
            target_model_config=NS(
                hf_config=hf(),
                multimodal_config=None,
                supports_multimodal_inputs=False,
                runner_type="generate",
            ),
            draft_model_config=NS(
                hf_config=hf(),
                multimodal_config=None,
                supports_multimodal_inputs=False,
                runner_type="draft",
            ),
            target_parallel_config=parallel,
            draft_parallel_config=NS(**{**vars(parallel), "pipeline_parallel_size": 1}),
            draft_tensor_parallel_size=None,
            draft_load_config=NS(load_format="safetensors"),
            enable_batch_sharded_sampling=False,
        )
        with mock.patch.dict(os.environ, {"VLLM_PP_LAYER_PARTITION": "20,20"}):
            validate_dspark_tp_config(spec, separate=True)
        with mock.patch.dict(os.environ, {"VLLM_PP_LAYER_PARTITION": "21,19"}):
            with self.assertRaisesRegex(NotImplementedError, "relay with TP"):
                validate_dspark_tp_config(spec, separate=True)
class TestRealDev909VisionTP(unittest.TestCase):
    """CPU contracts for the DeepSeek-V4.1 vision/aligner TP loader.

    Uses real dev909 linear layers (shapes and TP attributes), the FITQ loader
    and synthetic FITQ records; no CUDA or model download.
    """

    H = 4

    @staticmethod
    def _make_records():
        def int8row(u8, scales, role="vision"):
            return {
                "kind": "int8row",
                "shape": list(u8.shape),
                "layer": -1,
                "role": role,
                "parts": {"u8": (0, u8.numel()), "scale": (u8.numel(), scales.numel() * 2)},
                "data": {"u8": u8, "scale": scales.to(torch.float16)},
            }

        h = TestRealDev909VisionTP.H
        gen = torch.Generator().manual_seed(17)
        records = {
            "layers.0.dummy.weight": exact_record(torch.zeros(2, 2), role="exact_misc"),
            "vision.blocks.0.attn.wqkv.weight": int8row(
                torch.randint(0, 256, (3 * h, h), generator=gen, dtype=torch.uint8),
                torch.arange(3 * h, dtype=torch.float16) / 100 + 0.05,
            ),
            "vision.blocks.0.attn.wqkv.bias": exact_record(
                torch.arange(3 * h, dtype=torch.float32) / 10, role="vision"
            ),
            "vision.blocks.0.attn.wo.weight": int8row(
                torch.randint(0, 256, (h, h), generator=gen, dtype=torch.uint8),
                torch.arange(h, dtype=torch.float16) / 100 + 0.05,
            ),
            "vision.blocks.0.attn.wo.bias": exact_record(
                torch.arange(h, dtype=torch.float32) / 3, role="vision"
            ),
            "vision.blocks.0.mlp.w1.weight": int8row(
                torch.randint(0, 256, (2 * h, h), generator=gen, dtype=torch.uint8),
                torch.arange(2 * h, dtype=torch.float16) / 100 + 0.05,
            ),
            "vision.blocks.0.mlp.w2.weight": int8row(
                torch.randint(0, 256, (h, h), generator=gen, dtype=torch.uint8),
                torch.arange(h, dtype=torch.float16) / 100 + 0.05,
            ),
            "vision.blocks.0.norm1.weight": exact_record(
                torch.ones(h, dtype=torch.float32), role="vision"
            ),
            "vision.patch_embed.proj.weight": int8row(
                torch.randint(0, 256, (h, 6), generator=gen, dtype=torch.uint8),
                torch.arange(h, dtype=torch.float16) / 100 + 0.05,
            ),
            "vision.patch_embed.proj.bias": exact_record(
                torch.zeros(h, dtype=torch.float32), role="vision"
            ),
            "aligner.w1.weight": int8row(
                torch.randint(0, 256, (h, 6), generator=gen, dtype=torch.uint8),
                torch.arange(h, dtype=torch.float16) / 100 + 0.05,
            ),
            "aligner.w1.bias": exact_record(
                torch.full((h,), 0.25, dtype=torch.float32), role="vision"
            ),
            "aligner.w2.weight": int8row(
                torch.randint(0, 256, (h, h), generator=gen, dtype=torch.uint8),
                torch.arange(h, dtype=torch.float16) / 100 + 0.05,
            ),
            "aligner.w2.bias": exact_record(
                torch.full((h,), -0.5, dtype=torch.float32), role="vision"
            ),
            "image_start": exact_record(
                torch.arange(h, dtype=torch.float32) / 7, role="vision"
            ),
        }
        return records

    @staticmethod
    def _decoded(record):
        if record["kind"] == "exact":
            return record["data"]["data"]
        from vllm_fitq.engram import decode_int8row_rows

        return decode_int8row_rows(record["data"]["u8"], record["data"]["scale"])

    @staticmethod
    def _rows(tensor, ranges):
        if len(ranges) == 1:
            start, end = ranges[0]
            return tensor[start:end]
        return torch.cat([tensor[start:end] for start, end in ranges], dim=0)

    @staticmethod
    def _tp_context(rank, world=2):
        stack = contextlib.ExitStack()
        for module in (
            "vllm.distributed",
            "vllm.model_executor.layers.linear",
            "vllm.model_executor.parameter",
        ):
            stack.enter_context(
                mock.patch(
                    f"{module}.get_tensor_model_parallel_rank",
                    return_value=rank,
                    create=True,
                )
            )
            stack.enter_context(
                mock.patch(
                    f"{module}.get_tensor_model_parallel_world_size",
                    return_value=world,
                    create=True,
                )
            )
        return stack

    def _build_model(self, rank):
        from vllm.model_executor.layers.linear import (
            ColumnParallelLinear,
            MergedColumnParallelLinear,
            QKVParallelLinear,
            ReplicatedLinear,
            RowParallelLinear,
        )

        h = self.H

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = nn.Module()
                self.attn.wqkv = QKVParallelLinear(
                    hidden_size=h,
                    head_size=1,
                    total_num_heads=h,
                    total_num_kv_heads=h,
                    bias=True,
                    params_dtype=torch.bfloat16,
                    quant_config=None,
                    prefix="vision.blocks.0.attn.wqkv",
                )
                self.attn.wo = RowParallelLinear(
                    input_size=h,
                    output_size=h,
                    bias=True,
                    params_dtype=torch.bfloat16,
                    quant_config=None,
                    prefix="vision.blocks.0.attn.wo",
                )
                self.mlp = nn.Module()
                self.mlp.w1 = MergedColumnParallelLinear(
                    input_size=h,
                    output_sizes=[h, h],
                    bias=False,
                    params_dtype=torch.bfloat16,
                    quant_config=None,
                    prefix="vision.blocks.0.mlp.w1",
                )
                self.mlp.w2 = RowParallelLinear(
                    input_size=h,
                    output_size=h,
                    bias=False,
                    params_dtype=torch.bfloat16,
                    quant_config=None,
                    prefix="vision.blocks.0.mlp.w2",
                )
                self.norm1 = nn.Module()
                self.norm1.weight = nn.Parameter(
                    torch.empty(h, dtype=torch.bfloat16)
                )

        class Vision(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = nn.ModuleList([Block()])
                self.patch_embed = nn.Module()
                self.patch_embed.proj = ReplicatedLinear(
                    6,
                    h,
                    bias=True,
                    params_dtype=torch.bfloat16,
                    quant_config=None,
                    prefix="vision.patch_embed.proj",
                )

        class Aligner(nn.Module):
            def __init__(self):
                super().__init__()
                self.w1 = ColumnParallelLinear(
                    6,
                    h,
                    bias=True,
                    params_dtype=torch.bfloat16,
                    quant_config=None,
                    prefix="aligner.w1",
                )
                self.w2 = RowParallelLinear(
                    h,
                    h,
                    bias=True,
                    params_dtype=torch.bfloat16,
                    quant_config=None,
                    prefix="aligner.w2",
                )

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.vision = Vision()
                self.aligner = Aligner()
                self.image_start = nn.Parameter(torch.empty(h, dtype=torch.float32))
                self.dummy = nn.Module()
                self.dummy.weight = nn.Parameter(
                    torch.empty(2, 2, dtype=torch.bfloat16)
                )
                self.loaded = []

            def load_weights(self, weights):
                for name, _ in weights:
                    self.loaded.append(name)
                return set()

        with self._tp_context(rank):
            return Model()

    @staticmethod
    def _dummy_method(model, file):
        from vllm_fitq.quant import FitqLinearMethod

        method = FitqLinearMethod.__new__(FitqLinearMethod)
        method.file = file
        method.names = ["layers.0.dummy.weight"]
        method.tp_size = 2
        method.load = lambda module: None
        model.dummy.quant_method = method

    @staticmethod
    def _model_config():
        return NS(
            model="<memory>",
            hf_config=NS(
                model_type="deepseek_v41",
                vision_n_layers=2,
                vision_n_heads=4,
                vision_dim=TestRealDev909VisionTP.H,
                image_token_id=129264,
            ),
            multimodal_config=NS(
                language_model_only=False,
                limit_per_prompt={"image": 1},
                enable_mm_embeds=False,
                mm_encoder_tp_mode="weights",
            ),
            supports_multimodal_inputs=True,
            runner_type="generate",
        )

    def _load(self, model, file):
        from vllm_fitq import loader as fitq_loader
        from vllm_fitq.loader import FitqModelLoader

        parallel = NS(tensor_parallel_size=2, pipeline_parallel_size=2)
        vllm_config = NS(
            quant_config=NS(
                may_unpack=lambda name: True, model_layer=int, edit=None
            ),
            parallel_config=parallel,
        )
        loader = FitqModelLoader(load_config=NS(load_format="fitq"))
        with mock.patch.object(
            fitq_loader, "get_current_vllm_config", return_value=vllm_config
        ), mock.patch.object(torch.cuda, "is_available", return_value=False):
            loader.load_weights(model, self._model_config())

    def test_real_vllm_linear_vision_sharding_by_tp_rank(self) -> None:
        records = self._make_records()
        file = MemoryFile(records)
        decoded = {name: self._decoded(rec) for name, rec in records.items()}
        h = self.H
        for rank in (0, 1):
            with self.subTest(rank=rank):
                model = self._build_model(rank)
                self._dummy_method(model, file)
                with mock.patch.object(
                    file, "plain", side_effect=AssertionError("vision plain read")
                ):
                    self._load(model, file)
                self.assertEqual(model.loaded, [])
                params = dict(model.named_parameters())

                # QKV: q/k/v head slices concatenated.
                qkv_ranges = (
                    (rank * 2, rank * 2 + 2),
                    (4 + rank * 2, 4 + rank * 2 + 2),
                    (8 + rank * 2, 8 + rank * 2 + 2),
                )
                for suffix in ("weight", "bias"):
                    name = f"vision.blocks.0.attn.wqkv.{suffix}"
                    want = self._rows(decoded[name], qkv_ranges).to(torch.bfloat16)
                    self.assertTrue(torch.equal(params[name].data, want), name)
                # Merged gate/up: each half's rank slice.
                w1_ranges = (
                    (rank * 2, rank * 2 + 2),
                    (4 + rank * 2, 4 + rank * 2 + 2),
                )
                self.assertTrue(
                    torch.equal(
                        params["vision.blocks.0.mlp.w1.weight"].data,
                        self._rows(decoded["vision.blocks.0.mlp.w1.weight"], w1_ranges),
                    )
                )
                # Row-parallel weights take local input columns; biases are full.
                for name in (
                    "vision.blocks.0.attn.wo.weight",
                    "vision.blocks.0.mlp.w2.weight",
                    "aligner.w2.weight",
                ):
                    want = decoded[name][:, rank * 2 : rank * 2 + 2].to(torch.bfloat16)
                    self.assertTrue(torch.equal(params[name].data, want), name)
                for name in ("vision.blocks.0.attn.wo.bias", "aligner.w2.bias"):
                    want = decoded[name].to(torch.bfloat16)
                    self.assertTrue(torch.equal(params[name].data, want), name)
                # Column-parallel aligner output slice.
                for suffix in ("weight", "bias"):
                    name = f"aligner.w1.{suffix}"
                    want = decoded[name][rank * 2 : rank * 2 + 2].to(torch.bfloat16)
                    self.assertTrue(torch.equal(params[name].data, want), name)
                # Replicated patch/norm.
                for name in (
                    "vision.patch_embed.proj.weight",
                    "vision.patch_embed.proj.bias",
                    "vision.blocks.0.norm1.weight",
                ):
                    want = decoded[name].to(torch.bfloat16)
                    self.assertTrue(torch.equal(params[name].data, want), name)
                # F32 image vector is cast from BF16 records explicitly.
                self.assertEqual(model.image_start.dtype, torch.float32)
                self.assertTrue(
                    torch.equal(
                        model.image_start.data,
                        decoded["image_start"].to(torch.float32),
                    )
                )

    def test_real_stage_missing_tower_skips_vision_records(self) -> None:
        from vllm.model_executor.models.utils import StageMissingLayer

        records = self._make_records()
        file = MemoryFile(records)
        model = nn.Module()
        model.vision = StageMissingLayer("vision_tower")
        model.aligner = StageMissingLayer("image_tower")
        with torch.device("meta"):
            model.image_start = nn.Parameter(torch.empty(self.H, dtype=torch.float32))
        model.dummy = nn.Module()
        model.dummy.weight = nn.Parameter(torch.empty(2, 2, dtype=torch.bfloat16))
        model.loaded = []
        model.load_weights = lambda weights: (
            model.loaded.extend(name for name, _ in weights) or set()
        )
        self._dummy_method(model, file)
        with mock.patch.object(
            file, "plain", side_effect=AssertionError("vision record read on later PP stage")
        ):
            self._load(model, file)
        self.assertEqual(model.loaded, [])
        self.assertTrue(model.image_start.is_meta)

    def test_real_deepseek_v41_config_flattened_vision_guard(self) -> None:
        from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config
        from vllm_fitq.tp_guards import validate_vision_tp, vision_requested

        try:
            cfg = DeepseekV41Config(
                text_config={"hidden_size": 4, "num_hidden_layers": 2},
                vision_config={
                    "num_hidden_layers": 2,
                    "hidden_size": 4,
                    "num_attention_heads": 4,
                    "intermediate_size": 4,
                    "patch_size": 14,
                    "downsample_ratio": 3,
                    "max_image_tokens": 16,
                },
            )
        except Exception as exc:  # pragma: no cover - optional transformers config API
            self.skipTest(f"real DeepseekV41Config not constructible: {exc}")
        self.assertEqual(cfg.vision_n_layers, 2)
        self.assertEqual(cfg.vision_n_heads, 4)
        mc = NS(
            hf_config=cfg,
            multimodal_config=NS(
                language_model_only=False,
                limit_per_prompt={"image": 1},
                enable_mm_embeds=False,
                mm_encoder_tp_mode="weights",
            ),
            supports_multimodal_inputs=True,
        )
        self.assertTrue(vision_requested(mc))
        validate_vision_tp(mc, NS(tensor_parallel_size=2), ())
        mc.multimodal_config.mm_encoder_tp_mode = "data"
        with self.assertRaisesRegex(NotImplementedError, "mm-encoder-tp-mode weights"):
            validate_vision_tp(mc, NS(tensor_parallel_size=2), ())


class TestRealDev909DSparkDraftFitq(unittest.TestCase):
    """Real vLLM draft layers against a synthetic FITQ 1.0 drafter container."""

    @staticmethod
    def _write_container(path: Path, records: dict[str, tuple[dict, dict[str, bytes]]]) -> None:
        tensors, payload = {}, bytearray()
        for name, (meta, parts) in records.items():
            rec = dict(meta)
            rec["parts"] = {}
            for part, data in parts.items():
                while len(payload) % 64:
                    payload.append(0)
                offset = len(payload)
                payload += data
                rec["parts"][part] = [offset, len(data)]
            tensors[name] = rec
        header = {
            "format": "FITQ",
            "version": 1,
            "meta": {
                "signature": "0" * 64,
                "names": {
                    "embedding": "embed.weight",
                    "experts": "ffn.experts",
                    "head": "head.weight",
                    "layers": "layers.",
                },
            },
            "tensors": tensors,
        }
        text = json.dumps(header).encode()
        text += b" " * (-len(text) % 64)
        with open(path, "wb") as fh:
            fh.write(struct.pack("<4sIQ", b"FITQ", 1, len(text)))
            fh.write(text)
            fh.write(payload)

    @staticmethod
    def _packed(name: str, shape: tuple[int, int], sign: str | None) -> tuple[dict, dict[str, bytes]]:
        n, k = shape
        words = 32  # t4
        streams = bytes((n // 16) * (k // 16) * words * 4)
        s_row = torch.ones(n, dtype=torch.float16).numpy().tobytes()
        meta = {
            "kind": "packed",
            "code": "t4",
            "effort": "1x",
            "unit": 0.12019883841276169,
            "centre": 28.5,
            "L": 32,
            "kS": 16,
            "V": 4,
            "shape": [n, k],
            "layer": -1,
            "role": "mtp",
            "rot_in": 128,
            "rot_out": 128,
            "sign_in": sign,
        }
        parts = {
            "streams": streams,
            "s_row": s_row,
            "out_signs": bytes(((n + 31) // 32) * 4),
        }
        return meta, parts

    @staticmethod
    def _signs(key: str, n: int, block: int = 128) -> tuple[dict, dict[str, bytes]]:
        return (
            {
                "kind": "signs",
                "n": n,
                "block": block,
                "shape": [n],
                "layer": -1,
                "role": "signs",
            },
            {"bits": bytes(((n + 31) // 32) * 4)},
        )

    @staticmethod
    def _exact(shape: tuple[int, ...], dtype: str = "BF16") -> tuple[dict, dict[str, bytes]]:
        itemsize = 2 if dtype == "BF16" else 4
        numel = 1
        for size in shape:
            numel *= size
        return (
            {
                "kind": "exact",
                "dtype": dtype,
                "shape": list(shape),
                "layer": -1,
                "role": "mtp",
            },
            {"data": bytes(numel * itemsize)},
        )

    def _draft_file(self, td: str, *, split_shared_signs: bool = False) -> Path:
        path = Path(td) / "model.fitq"
        recs = {}
        recs["mtp.0.main_proj.weight"] = self._packed(
            "mtp.0.main_proj.weight", (128, 384), "MTP.0.in.main_proj"
        )
        recs["MTP.0.in.main_proj"] = self._signs("MTP.0.in.main_proj", 384)
        recs["mtp.0.attn.wq_b.weight"] = self._packed(
            "mtp.0.attn.wq_b.weight", (256, 128), "MTP.0.in.attn.wq_b"
        )
        recs["MTP.0.in.attn.wq_b"] = self._signs("MTP.0.in.attn.wq_b", 128)
        recs["mtp.0.attn.wo_b.weight"] = self._packed(
            "mtp.0.attn.wo_b.weight", (128, 256), "MTP.0.in.attn.wo_b"
        )
        recs["MTP.0.in.attn.wo_b"] = self._signs("MTP.0.in.attn.wo_b", 256)
        recs["mtp.0.attn.wo_a.weight"] = self._packed(
            "mtp.0.attn.wo_a.weight", (256, 128), "MTP.0.in.attn.wo_a"
        )
        recs["MTP.0.in.attn.wo_a"] = self._signs("MTP.0.in.attn.wo_a", 128)
        recs["mtp.0.attn.wq_a.weight"] = self._exact((128, 128))
        recs["mtp.0.attn.wkv.weight"] = self._exact((128, 128))
        recs["mtp.0.main_norm.weight"] = self._exact((128,))
        shared_gu_sign = "MTP.0.in.ffn.shared_experts.gate_up"
        recs["mtp.0.ffn.shared_experts.w1.weight"] = self._packed(
            "mtp.0.ffn.shared_experts.w1.weight", (256, 128), shared_gu_sign
        )
        w3_sign = "MTP.0.in.ffn.shared_experts.w3" if split_shared_signs else shared_gu_sign
        recs["mtp.0.ffn.shared_experts.w3.weight"] = self._packed(
            "mtp.0.ffn.shared_experts.w3.weight", (256, 128), w3_sign
        )
        recs[shared_gu_sign] = self._signs(shared_gu_sign, 128)
        if split_shared_signs:
            recs[w3_sign] = self._signs(w3_sign, 128)
        recs["mtp.0.ffn.shared_experts.w2.weight"] = self._packed(
            "mtp.0.ffn.shared_experts.w2.weight", (128, 256),
            "MTP.0.in.ffn.shared_experts.down_proj",
        )
        recs["MTP.0.in.ffn.shared_experts.down_proj"] = self._signs(
            "MTP.0.in.ffn.shared_experts.down_proj", 256
        )
        for expert in range(2):
            recs[f"mtp.0.ffn.experts.{expert}.gate_up"] = self._packed(
                f"mtp.0.ffn.experts.{expert}.gate_up", (512, 128),
                "MTP.0.in.ffn.experts.gate_up",
            )
            recs[f"mtp.0.ffn.experts.{expert}.down"] = self._packed(
                f"mtp.0.ffn.experts.{expert}.down", (128, 256),
                "MTP.0.in.ffn.experts.down",
            )
        recs["MTP.0.in.ffn.experts.gate_up"] = self._signs(
            "MTP.0.in.ffn.experts.gate_up", 128
        )
        recs["MTP.0.in.ffn.experts.down"] = self._signs(
            "MTP.0.in.ffn.experts.down", 256
        )
        self._write_container(path, recs)
        return path

    @staticmethod
    @contextlib.contextmanager
    def _tp(rank: int, size: int):
        with contextlib.ExitStack() as stack:
            for module in (
                "vllm.distributed",
                "vllm.model_executor.layers.linear",
                "vllm.model_executor.parameter",
            ):
                stack.enter_context(
                    mock.patch(f"{module}.get_tensor_model_parallel_rank", return_value=rank)
                )
                stack.enter_context(
                    mock.patch(f"{module}.get_tensor_model_parallel_world_size", return_value=size)
                )
            yield

    @staticmethod
    def _config(path: Path):
        from vllm_fitq.deepseek41 import FitqDeepseekV41Config
        from vllm_fitq.fitqfile import FitqFile

        config = FitqDeepseekV41Config()
        config.file = FitqFile(str(path))
        config.is_draft_file = True
        config.num_hidden_layers = 40
        return config

    def _routed_experts(self, config, rank: int = 0):
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.config import (
            FusedMoEConfig,
            FusedMoEParallelConfig,
            RoutingMethodType,
        )
        from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
        from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

        parallel = FusedMoEParallelConfig(
            tp_size=2, pcp_size=1, dp_size=1, ep_size=1,
            tp_rank=rank, pcp_rank=0, dp_rank=0, ep_rank=0, sp_size=1,
            use_ep=False, all2all_backend="allgather_reducescatter", enable_eplb=False,
        )
        moe_config = FusedMoEConfig(
            num_experts=2, experts_per_token=2, hidden_dim=128,
            intermediate_size=256, num_local_experts=2, num_logical_experts=2,
            activation=MoEActivation.SILU, device=torch.device("cpu"),
            routing_method=RoutingMethodType.DeepseekV4,
            moe_parallel_config=parallel, in_dtype=torch.bfloat16,
            intermediate_size_per_partition=128,
            intermediate_size_per_partition_unpadded=128,
            hidden_dim_unpadded=128,
        )
        manager = ExpertMapManager(
            max_num_batched_tokens=8, top_k=2, global_num_experts=2,
            num_redundant_experts=0, num_expert_group=None,
            moe_parallel_config=parallel, placement_strategy="linear", enable_eplb=False,
        )
        with self._tp(rank, 2):
            return RoutedExperts(
                "model.layers.40.ffn.experts", torch.bfloat16, moe_config, config, manager,
                ckpt_gate_proj_name="w1", ckpt_down_proj_name="w2", ckpt_up_proj_name="w3",
            )

    def test_real_draft_layers_map_and_moe_at_tp2(self):
        from vllm.model_executor.layers.linear import (
            ColumnParallelLinear,
            MergedColumnParallelLinear,
            ReplicatedLinear,
            RowParallelLinear,
            UnquantizedLinearMethod,
        )
        from vllm_fitq.quant import FitqLinearMethod, FitqMoEMethod

        with tempfile.TemporaryDirectory() as td:
            path = self._draft_file(td)
            config = self._config(path)
            with self._tp(0, 1):
                main = ReplicatedLinear(
                    384, 128, bias=False, return_bias=False, params_dtype=torch.bfloat16,
                    quant_config=config, prefix="model.main_proj",
                )
            self.assertIsInstance(main.quant_method, FitqLinearMethod)
            self.assertEqual(main.quant_method.names, ["mtp.0.main_proj.weight"])
            self.assertEqual(main.quant_method.mode, "single")
            main.quant_method.load(main)
            self.assertEqual(tuple(main.fitq[0].weight_q.shape), (8, 6, 32, 4))

            with self._tp(0, 2):
                shared = MergedColumnParallelLinear(
                    128, [256, 256], bias=False, params_dtype=torch.bfloat16,
                    quant_config=config,
                    prefix="model.layers.40.ffn.shared_experts.gate_up_proj",
                )
                wq_b = ColumnParallelLinear(
                    128, 256, bias=False, return_bias=False, params_dtype=torch.bfloat16,
                    quant_config=config, prefix="model.layers.40.attn.wq_b",
                )
                wo_b = RowParallelLinear(
                    256, 128, bias=False, return_bias=False, params_dtype=torch.bfloat16,
                    quant_config=config, prefix="model.layers.40.attn.wo_b",
                )
                wo_a = ColumnParallelLinear(
                    128, 256, bias=False, return_bias=False, params_dtype=torch.bfloat16,
                    quant_config=config, prefix="model.layers.40.attn.wo_a",
                )
                fused = MergedColumnParallelLinear(
                    128, [128, 128], bias=False, return_bias=False, params_dtype=torch.bfloat16,
                    quant_config=config, prefix="model.layers.40.attn.fused_wqa_wkv",
                    disable_tp=True,
                )
                context_wkv = MergedColumnParallelLinear(
                    128, [128] * 3, bias=False, return_bias=False, params_dtype=torch.bfloat16,
                    quant_config=config, prefix="model.context_wkv_proj", disable_tp=True,
                )
            self.assertIsInstance(shared.quant_method, FitqLinearMethod)
            self.assertEqual(shared.quant_method.names, [
                "mtp.0.ffn.shared_experts.w1.weight",
                "mtp.0.ffn.shared_experts.w3.weight",
            ])
            self.assertEqual(shared.quant_method.mode, "column")
            self.assertEqual(shared.quant_method.args[5], 256)
            shared.quant_method.load(shared)
            self.assertEqual(tuple(shared.fitq[0].weight_q.shape), (8, 2, 32, 4))
            self.assertIsInstance(wq_b.quant_method, FitqLinearMethod)
            self.assertEqual(wq_b.quant_method.mode, "column")
            self.assertIsInstance(wo_b.quant_method, FitqLinearMethod)
            self.assertEqual(wo_b.quant_method.mode, "row")
            self.assertIsInstance(wo_a.quant_method, UnquantizedLinearMethod)
            self.assertIsInstance(fused.quant_method, UnquantizedLinearMethod)
            self.assertIsInstance(context_wkv.quant_method, UnquantizedLinearMethod)
            self.assertEqual(config._records("model.context_wkv_proj"), [])

            experts = self._routed_experts(config, 0)
            self.assertIsInstance(experts.quant_method, FitqMoEMethod)
            self.assertEqual(experts.quant_method.base, "mtp.0.ffn.experts")
            self.assertEqual(experts.quant_method.local_widths, [128, 128])
            experts.quant_method.load(experts)
            # gate_up sign_in copies are deduplicated (see _sign_plan), pool is 1536 bytes
            # smaller than the pre-dedupe layout
            self.assertEqual(tuple(experts.fitq_pool.shape), (53760,))
            self.assertEqual(tuple(experts.fitq_table.shape), (2, 2, 6))

        with tempfile.TemporaryDirectory() as td:
            path = self._draft_file(td, split_shared_signs=True)
            config = self._config(path)
            with self._tp(0, 2), self.assertRaisesRegex(
                NotImplementedError, "fused matrices must share one input rotation"
            ):
                MergedColumnParallelLinear(
                    128, [256, 256], bias=False, params_dtype=torch.bfloat16,
                    quant_config=config,
                    prefix="model.layers.40.ffn.shared_experts.gate_up_proj",
                )

    def test_real_loader_context_wkv_duplication_and_wo_a_unpack(self):
        from vllm.model_executor.layers.linear import (
            ColumnParallelLinear,
            MergedColumnParallelLinear,
            ReplicatedLinear,
            RowParallelLinear,
            UnquantizedLinearMethod,
        )
        from vllm.models.deepseek_v4.common.spec_decode import duplicate_context_wkv_weights
        from vllm_fitq.loader import FitqModelLoader

        with tempfile.TemporaryDirectory() as td:
            path = self._draft_file(td)
            config = self._config(path)

            make_experts = self._routed_experts

            class Parent(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.model = nn.Module()
                    self.model.main_proj = ReplicatedLinear(
                        384, 128, bias=False, return_bias=False, params_dtype=torch.bfloat16,
                        quant_config=config, prefix="model.main_proj",
                    )
                    self.model.main_norm = nn.Module()
                    self.model.main_norm.weight = nn.Parameter(
                        torch.empty(128, dtype=torch.bfloat16)
                    )
                    self.model.layers = nn.ModuleList([nn.Module()])
                    layer = self.model.layers[0]
                    layer.attn = nn.Module()
                    layer.attn.fused_wqa_wkv = MergedColumnParallelLinear(
                        128, [128, 128], bias=False, return_bias=False,
                        params_dtype=torch.bfloat16, quant_config=config,
                        prefix="model.layers.40.attn.fused_wqa_wkv", disable_tp=True,
                    )
                    layer.attn.wq_b = ColumnParallelLinear(
                        128, 256, bias=False, return_bias=False, params_dtype=torch.bfloat16,
                        quant_config=config, prefix="model.layers.40.attn.wq_b",
                    )
                    layer.attn.wo_a = ColumnParallelLinear(
                        128, 256, bias=False, return_bias=False, params_dtype=torch.bfloat16,
                        quant_config=config, prefix="model.layers.40.attn.wo_a",
                    )
                    layer.attn.wo_b = RowParallelLinear(
                        256, 128, bias=False, return_bias=False, params_dtype=torch.bfloat16,
                        quant_config=config, prefix="model.layers.40.attn.wo_b",
                    )
                    layer.ffn = nn.Module()
                    layer.ffn.shared_experts = nn.Module()
                    layer.ffn.shared_experts.gate_up_proj = MergedColumnParallelLinear(
                        128, [256, 256], bias=False, return_bias=False,
                        params_dtype=torch.bfloat16, quant_config=config,
                        prefix="model.layers.40.ffn.shared_experts.gate_up_proj",
                    )
                    layer.ffn.shared_experts.down_proj = RowParallelLinear(
                        256, 128, bias=False, return_bias=False, params_dtype=torch.bfloat16,
                        quant_config=config,
                        prefix="model.layers.40.ffn.shared_experts.down_proj",
                    )
                    layer.ffn.experts = make_experts(config, 0)
                    self.plain = []

                def load_weights(self, weights):
                    params = dict(self.named_parameters())
                    loaded = set()
                    for name, tensor in weights:
                        self.plain.append((name, tuple(tensor.shape), tensor.dtype))
                        if name.endswith(".attn.wq_a.weight"):
                            param = params["model.layers.0.attn.fused_wqa_wkv.weight"]
                            param.weight_loader(param, tensor, 0)
                            loaded.add("model.layers.0.attn.fused_wqa_wkv.weight")
                        elif name.endswith(".attn.wkv.weight"):
                            param = params["model.layers.0.attn.fused_wqa_wkv.weight"]
                            param.weight_loader(param, tensor, 1)
                            loaded.add("model.layers.0.attn.fused_wqa_wkv.weight")
                        elif name.endswith(".attn.wo_a.weight"):
                            param = params["model.layers.0.attn.wo_a.weight"]
                            param.weight_loader(param, tensor)
                            loaded.add("model.layers.0.attn.wo_a.weight")
                        elif name == "mtp.0.main_norm.weight":
                            params["model.main_norm.weight"].data.copy_(tensor)
                            loaded.add("model.main_norm.weight")
                    return loaded

            with self._tp(0, 2):
                model = Parent()
                vllm_config = NS(
                    quant_config=config,
                    parallel_config=NS(tensor_parallel_size=2),
                )
                with mock.patch(
                    "vllm_fitq.loader.get_current_vllm_config", return_value=vllm_config
                ), mock.patch("vllm_fitq.loader.layers_elsewhere", return_value=set()):
                    FitqModelLoader(load_config=NS()).load_weights(
                        model, NS(model=str(path))
                    )
            plain = {name: (shape, dtype) for name, shape, dtype in model.plain}
            self.assertIn("mtp.0.attn.wq_a.weight", plain)
            self.assertIn("mtp.0.attn.wkv.weight", plain)
            self.assertIn("mtp.0.main_norm.weight", plain)
            self.assertEqual(plain["mtp.0.attn.wo_a.weight"], ((256, 128), torch.bfloat16))
            self.assertTrue(model.model.layers[0].attn.wo_a.weight.isfinite().all())
            self.assertEqual(
                tuple(model.model.layers[0].attn.wo_a.weight.shape), (128, 128)
            )

            with self._tp(0, 2):
                context = MergedColumnParallelLinear(
                    128, [128] * 3, bias=False, return_bias=False, params_dtype=torch.bfloat16,
                    quant_config=config, prefix="model.context_wkv_proj", disable_tp=True,
                )
            self.assertIsInstance(context.quant_method, UnquantizedLinearMethod)
            values = [
                torch.full((128, 128), float(i + 1), dtype=torch.bfloat16)
                for i in range(3)
            ]
            duplicated = list(
                duplicate_context_wkv_weights(
                    [(f"mtp.{i}.attn.wkv.weight", values[i]) for i in range(3)], 3
                )
            )
            context_weights = [
                tensor for name, tensor in duplicated
                if name.startswith("context_wkv_proj.")
            ]
            self.assertEqual([int(t.shard_id) for t in context_weights], [0, 1, 2])
            for tensor in context_weights:
                context.weight.weight_loader(context.weight, tensor, tensor.shard_id)
            for i in range(3):
                self.assertTrue(
                    torch.equal(
                        context.weight[i * 128 : (i + 1) * 128], values[i]
                    )
                )


if __name__ == "__main__":
    unittest.main()
