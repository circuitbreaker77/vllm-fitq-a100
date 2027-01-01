# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""CPU integration checks against a real dev909 vLLM installation.

Run with an existing environment that can import vLLM and this branch.  These
checks use real vLLM parents, constructors and loaders.  Small in-memory
checkpoint records replace model downloads.  The replicated-linear check uses
the real layer, AutoWeightsLoader and the FITQ loader with one dummy FITQ
method that stubs its load; the embedding checks exercise the int8row method
through the real loader.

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


if __name__ == "__main__":
    unittest.main()
