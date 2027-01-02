# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""CPU contract tests for DSpark/vision/draft TP guards."""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_deepseek import _distributed, _tp_config, _tp_layout, _write_container  # noqa: E402
from vllm_fitq import loader as fitq_loader  # noqa: E402
from vllm_fitq.fitqfile import FitqFile  # noqa: E402
from vllm_fitq.quant import FitqConfig, FitqLinearMethod  # noqa: E402
from vllm_fitq.tp_guards import (  # noqa: E402
    validate_draft_loader_tp,
    validate_dspark_tp_config,
    validate_vision_tp,
)


class _HF(SimpleNamespace):
    def get_text_config(self):
        return self


def _parallel(tp=1, pp=1, dp=1, **kwargs):
    values = dict(
        tensor_parallel_size=tp,
        pipeline_parallel_size=pp,
        data_parallel_size=dp,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_expert_parallel=False,
        use_sequence_parallel_moe=False,
        enable_batch_sharded_sampling=False,
    )
    values.update(kwargs)
    return SimpleNamespace(**values)


def _deepseek_layout(hf):
    hf.num_hidden_layers = 40
    hf.compress_ratios = (0, 0, *([2] * 18), *([1] * 20), 0, 0, 0)
    hf.kv_source_layer_ids = (2, 8, 14, 20)
    hf.index_source_layer_ids = (2, 8, 14, 20, 24, 28, 32, 36)
    hf.candidate_source_layer_id = 20
    hf.candidate_topk_blocks = 2048
    hf.candidate_block_size = 8
    hf.dspark_target_layer_ids = (37, 38, 39)
    return hf


def _model_config(
    path, *, vision=False, mm=None, supports_mm=False, runner_type="generate", layout=False
):
    hf = _HF(model_type="deepseek_v41", vision_config={"hidden": 8} if vision else None)
    if layout:
        _deepseek_layout(hf)
    return SimpleNamespace(
        model=str(path),
        hf_config=hf,
        multimodal_config=mm,
        supports_multimodal_inputs=supports_mm,
        runner_type=runner_type,
    )


def _ds_model_config(
    path,
    *,
    mm=None,
    supports_mm=True,
    runner_type="generate",
    layout=False,
    vision_layers=32,
    vision_heads=16,
    model_type="deepseek_v41",
):
    hf = _HF(
        model_type=model_type,
        image_token_id=129264,
        vision_n_layers=vision_layers,
        vision_n_heads=vision_heads,
        vision_dim=1024,
    )
    if layout:
        _deepseek_layout(hf)
    return SimpleNamespace(
        model=str(path),
        hf_config=hf,
        multimodal_config=mm,
        supports_multimodal_inputs=supports_mm,
        runner_type=runner_type,
    )


def _spec(
    *,
    separate=True,
    tp=2,
    pp=1,
    draft_tp=None,
    draft_pp=1,
    load_format="safetensors",
    vision=False,
    batch=False,
    dp=1,
    ep=False,
    dcp=1,
    layout=False,
):
    target = _model_config("/target", vision=vision, supports_mm=vision, layout=layout)
    draft = _model_config(
        "/draft" if separate else "/target", runner_type="draft", layout=layout
    )
    return SimpleNamespace(
        target_model_config=target,
        draft_model_config=draft,
        target_parallel_config=_parallel(
            tp,
            pp,
            dp,
            enable_expert_parallel=ep,
            decode_context_parallel_size=dcp,
            enable_batch_sharded_sampling=batch,
        ),
        draft_parallel_config=_parallel(draft_tp or tp, draft_pp),
        draft_tensor_parallel_size=None,
        draft_load_config=SimpleNamespace(load_format=load_format) if load_format else None,
        enable_batch_sharded_sampling=batch,
    )


class TestVisionTPGuards(unittest.TestCase):
    def test_active_vision_tp_is_rejected(self) -> None:
        config = _model_config("/model", vision=True, supports_mm=True)
        records = (("aligner.w1.weight", {"role": "exact_misc"}),)
        with self.assertRaisesRegex(NotImplementedError, "active vision/aligner"):
            validate_vision_tp(config, _parallel(tp=2), records)

    def test_deepseek_v41_flattened_active_vision_tp_is_allowed(self) -> None:
        records = (("vision.blocks.0.attn.wqkv.weight", {"role": "vision"}),)
        config = _ds_model_config("/model")
        for tp in (2, 4):
            with self.subTest(tp=tp):
                validate_vision_tp(config, _parallel(tp=tp), records)
        # The flattened config itself (vision_n_layers, no vision_config attr)
        # marks active vision for config-time DSpark checks without records.
        validate_vision_tp(config, _parallel(tp=2))

    def test_deepseek_v41_vision_tp_unsupported_layouts_stay_rejected(self) -> None:
        records = (("vision.blocks.0.attn.wqkv.weight", {"role": "vision"}),)
        data_mode = SimpleNamespace(
            language_model_only=False,
            limit_per_prompt={"image": 1},
            enable_mm_embeds=False,
            mm_encoder_tp_mode="data",
        )
        with self.assertRaisesRegex(NotImplementedError, "mm-encoder-tp-mode weights"):
            validate_vision_tp(_ds_model_config("/model", mm=data_mode), _parallel(tp=2), records)
        bad_heads = _ds_model_config("/model", vision_heads=15)
        with self.assertRaisesRegex(NotImplementedError, "not divisible"):
            validate_vision_tp(bad_heads, _parallel(tp=2), records)
        with self.assertRaisesRegex(NotImplementedError, "TP=3"):
            validate_vision_tp(
                _ds_model_config("/model", vision_heads=15), _parallel(tp=3), records
            )
        other_model = _ds_model_config("/model", model_type="other_vl")
        with self.assertRaisesRegex(NotImplementedError, "no adapted TP loader"):
            validate_vision_tp(other_model, _parallel(tp=2), records)

    def test_deepseek_v41_vision_requested_uses_flattened_fields(self) -> None:
        from vllm_fitq.tp_guards import vision_requested

        config = _ds_model_config("/model")
        self.assertFalse(hasattr(config.hf_config, "vision_config"))
        self.assertTrue(vision_requested(config))
        self.assertTrue(vision_requested(config, (("vision.blocks.0.norm1.weight", {"role": "vision"}),)))
        language_only = _ds_model_config(
            "/model",
            mm=SimpleNamespace(language_model_only=True, limit_per_prompt={"image": 4}),
        )
        self.assertFalse(vision_requested(language_only))
        zero_limits = _ds_model_config(
            "/model",
            mm=SimpleNamespace(
                language_model_only=False,
                limit_per_prompt={"image": SimpleNamespace(count=0)},
            ),
        )
        self.assertFalse(vision_requested(zero_limits))
        token_only = SimpleNamespace(
            hf_config=_HF(model_type="deepseek_v41", image_token_id=129264),
            multimodal_config=None,
            supports_multimodal_inputs=False,
        )
        self.assertTrue(vision_requested(token_only))

    def test_text_only_model_ignores_vision_records_on_disk(self) -> None:
        from vllm_fitq.tp_guards import vision_requested

        config = SimpleNamespace(
            hf_config=_HF(model_type="text_only"),
            multimodal_config=None,
            supports_multimodal_inputs=False,
        )
        records = (("vision_encoder.weight", {"role": "vision"}),)
        self.assertFalse(vision_requested(config, records))
        validate_vision_tp(config, _parallel(tp=2), records)

    def test_text_only_modes_allow_vision_records(self) -> None:
        records = (("vision_encoder.weight", {"role": "vision"}),)
        language_only = _model_config(
            "/model",
            vision=True,
            mm=SimpleNamespace(language_model_only=True, limit_per_prompt={"image": 1}),
            supports_mm=True,
        )
        validate_vision_tp(language_only, _parallel(tp=2), records)
        zero_limits = _model_config(
            "/model",
            vision=True,
            mm=SimpleNamespace(language_model_only=False, limit_per_prompt={"image": 0, "video": 0}),
            supports_mm=True,
        )
        validate_vision_tp(zero_limits, _parallel(tp=2), records)

    def test_zero_count_options_and_mm_embeds(self) -> None:
        records = (("vision_encoder.weight", {"role": "vision"}),)
        zero_options = _model_config(
            "/model",
            vision=True,
            mm=SimpleNamespace(
                language_model_only=False,
                limit_per_prompt={
                    "image": SimpleNamespace(count=0),
                    "video": {"count": 0},
                },
                enable_mm_embeds=False,
            ),
            supports_mm=True,
        )
        validate_vision_tp(zero_options, _parallel(tp=2), records)

        for mm in (
            SimpleNamespace(
                language_model_only=True,
                limit_per_prompt={"image": 1},
                enable_mm_embeds=True,
            ),
            SimpleNamespace(
                language_model_only=False,
                limit_per_prompt={"image": SimpleNamespace(count=0)},
                enable_mm_embeds=True,
            ),
        ):
            with self.subTest(mm=mm), self.assertRaisesRegex(NotImplementedError, "active vision/aligner"):
                config = _model_config(
                    "/model", vision=True, mm=mm, supports_mm=True
                )
                validate_vision_tp(config, _parallel(tp=2), records)

    def test_wrapper_vision_config_is_detected(self) -> None:
        wrapper = _HF(model_type="multimodal_wrapper", vision_config={"hidden": 8})
        wrapper.get_text_config = lambda: _HF(
            model_type="deepseek_v41", vision_config=None
        )
        config = SimpleNamespace(
            hf_config=wrapper,
            multimodal_config=None,
            supports_multimodal_inputs=False,
        )
        with self.assertRaisesRegex(NotImplementedError, "active vision/aligner"):
            validate_vision_tp(config, _parallel(tp=2))

    def test_vision_tp1_is_unchanged(self) -> None:
        config = _model_config("/model", vision=True, supports_mm=True)
        validate_vision_tp(config, _parallel(tp=1), (("aligner.weight", {"role": "vision"}),))


class TestDSparkTPGuards(unittest.TestCase):
    def test_native_separate_draft_contract_is_allowed(self) -> None:
        for draft_tp in (1, 2):
            with self.subTest(draft_tp=draft_tp):
                validate_dspark_tp_config(_spec(draft_tp=draft_tp), separate=True)

    def test_adapt_time_draft_tp_fallback_matches_vllm_ordering(self) -> None:
        spec = _spec()
        spec.draft_parallel_config = None
        spec.draft_tensor_parallel_size = None
        validate_dspark_tp_config(spec, separate=True)  # unset inherits target TP=2
        spec.draft_tensor_parallel_size = 1
        validate_dspark_tp_config(spec, separate=True)
        spec.draft_tensor_parallel_size = 4
        with self.assertRaisesRegex(ValueError, "must be 1 or target"):
            validate_dspark_tp_config(spec, separate=True)

    def test_tp1_preserves_in_checkpoint_and_vision_behavior(self) -> None:
        validate_dspark_tp_config(_spec(separate=False, tp=1, vision=True), separate=False)

    def test_in_checkpoint_draft_tp_is_rejected(self) -> None:
        with self.assertRaisesRegex(NotImplementedError, "in-checkpoint DSpark"):
            validate_dspark_tp_config(_spec(separate=False), separate=False)

    def test_relay_tp_is_rejected_without_layout_metadata(self) -> None:
        with self.assertRaisesRegex(NotImplementedError, "relay with TP"):
            validate_dspark_tp_config(_spec(pp=2), separate=True)

    def test_no_relay_pp_partition_with_tp_is_allowed(self) -> None:
        # DeepSeek-V4.1 layer 20 starts the last stage and owns both the last
        # shared KV source and the candidate source: no cross-stage relay.
        with mock.patch.dict(os.environ, {"VLLM_PP_LAYER_PARTITION": "20,20"}):
            spec = _spec(pp=2, layout=True)
            validate_dspark_tp_config(spec, separate=True)
            validate_dspark_tp_config(_spec(pp=2, draft_tp=1, layout=True), separate=True)

    def test_default_even_pp_partition_needs_no_relay(self) -> None:
        env = {k: v for k, v in os.environ.items() if k != "VLLM_PP_LAYER_PARTITION"}
        with mock.patch.dict(os.environ, env, clear=True):
            validate_dspark_tp_config(_spec(pp=2, layout=True), separate=True)

    def test_relay_crossing_pp_partition_with_tp_is_rejected(self) -> None:
        for pp, partition in (
            (2, "21,19"),
            (2, "24,16"),
            (4, "12,12,11,5"),
            (3, "13,14,13"),
        ):
            with self.subTest(pp=pp, partition=partition), mock.patch.dict(
                os.environ, {"VLLM_PP_LAYER_PARTITION": partition}
            ):
                with self.assertRaisesRegex(NotImplementedError, "relay with TP"):
                    validate_dspark_tp_config(_spec(pp=pp, layout=True), separate=True)

    def test_invalid_or_short_pp_partition_is_reported(self) -> None:
        with mock.patch.dict(os.environ, {"VLLM_PP_LAYER_PARTITION": "19,19"}):
            with self.assertRaisesRegex(ValueError, "does not match num_layers"):
                validate_dspark_tp_config(_spec(pp=2, layout=True), separate=True)
        with mock.patch.dict(os.environ, {"VLLM_PP_LAYER_PARTITION": "20,19,1"}):
            with self.assertRaisesRegex(ValueError, "does not match pp_size"):
                validate_dspark_tp_config(_spec(pp=2, layout=True), separate=True)

    def test_last_pp_stage_must_hold_all_dspark_aux_layers(self) -> None:
        spec = _spec(pp=2, layout=True)
        spec.target_model_config.hf_config.dspark_target_layer_ids = (20, 38, 39)
        spec.draft_model_config.hf_config.dspark_target_layer_ids = (20, 38, 39)
        with mock.patch.dict(os.environ, {"VLLM_PP_LAYER_PARTITION": "20,20"}):
            with self.assertRaisesRegex(ValueError, "before layer 20"):
                validate_dspark_tp_config(spec, separate=True)

    def test_pp_tp_allows_draft_tp_mismatch_guards_to_still_apply(self) -> None:
        with mock.patch.dict(os.environ, {"VLLM_PP_LAYER_PARTITION": "20,20"}):
            with self.assertRaisesRegex(ValueError, "must be 1 or target"):
                validate_dspark_tp_config(_spec(pp=2, draft_tp=4, layout=True), separate=True)
            with self.assertRaisesRegex(ValueError, "one pipeline stage"):
                validate_dspark_tp_config(_spec(pp=2, draft_pp=2, layout=True), separate=True)
            with self.assertRaisesRegex(NotImplementedError, "native safetensors loader"):
                validate_dspark_tp_config(_spec(pp=2, load_format="fitq", layout=True), separate=True)

    def test_dspark_pp_layout_matches_v41_sources(self) -> None:
        from vllm_fitq.tp_guards import dspark_pp_layout

        spec = _spec(pp=2, layout=True)
        with mock.patch.dict(os.environ, {"VLLM_PP_LAYER_PARTITION": "20,20"}):
            relay, ranges = dspark_pp_layout(
                spec.target_model_config, spec.target_parallel_config
            )
            self.assertFalse(relay)
            self.assertEqual(ranges, ((0, 20), (20, 40)))
        with mock.patch.dict(os.environ, {"VLLM_PP_LAYER_PARTITION": "12,12,11,5"}):
            spec4 = _spec(pp=4, layout=True)
            relay, ranges = dspark_pp_layout(
                spec4.target_model_config, spec4.target_parallel_config
            )
            self.assertTrue(relay)
            self.assertEqual(ranges, ((0, 12), (12, 24), (24, 35), (35, 40)))
        self.assertIsNone(dspark_pp_layout(_model_config("/x"), _parallel(pp=2)))

    def test_batch_sharded_sampling_tp_is_rejected(self) -> None:
        with self.assertRaisesRegex(NotImplementedError, "batch-sharded sampling"):
            validate_dspark_tp_config(_spec(batch=True), separate=True)
        with mock.patch.dict(os.environ, {"VLLM_PP_LAYER_PARTITION": "20,20"}):
            with self.assertRaisesRegex(NotImplementedError, "batch-sharded sampling"):
                validate_dspark_tp_config(_spec(pp=2, batch=True, layout=True), separate=True)

    def test_draft_tp_mismatch_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be 1 or target"):
            validate_dspark_tp_config(_spec(draft_tp=4, tp=2), separate=True)

    def test_draft_pp_mismatch_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "one pipeline stage"):
            validate_dspark_tp_config(_spec(draft_pp=2), separate=True)

    def test_parallel_modes_are_rejected(self) -> None:
        for kwargs, message in (
            ({"dp": 2}, "data_parallel_size"),
            ({"ep": True}, "expert or sequence parallelism"),
            ({"dcp": 2}, "decode_context_parallel_size"),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(NotImplementedError, message):
                validate_dspark_tp_config(_spec(**kwargs), separate=True)

    def test_separate_fitq_draft_loader_is_allowed(self) -> None:
        validate_dspark_tp_config(_spec(load_format="fitq"), separate=True, fitq_draft=True)
        for quantization in (None, "fitq"):
            with self.subTest(quantization=quantization):
                spec = _spec(load_format=None)
                spec.draft_model_config.quantization = quantization
                validate_dspark_tp_config(spec, separate=True, fitq_draft=True)

    def test_separate_fitq_draft_tp4_is_rejected(self) -> None:
        with self.assertRaisesRegex(NotImplementedError, "FITQ DSpark drafts at TP=4"):
            validate_dspark_tp_config(
                _spec(tp=4, draft_tp=4, load_format="fitq"), separate=True, fitq_draft=True
            )
        validate_dspark_tp_config(
            _spec(tp=4, draft_tp=1, load_format="fitq"), separate=True, fitq_draft=True
        )

    def test_non_fitq_draft_loader_rejects_fitq(self) -> None:
        with self.assertRaisesRegex(NotImplementedError, "native safetensors loader"):
            validate_dspark_tp_config(_spec(load_format="fitq"), separate=True)
        spec = _spec(load_format=None)
        spec.draft_model_config.quantization = "fitq"
        with self.assertRaisesRegex(NotImplementedError, "native safetensors loader"):
            validate_dspark_tp_config(spec, separate=True, fitq_draft=False)

    def test_active_vision_dspark_tp_is_rejected(self) -> None:
        with self.assertRaisesRegex(NotImplementedError, "active vision/aligner"):
            validate_dspark_tp_config(_spec(vision=True), separate=True)

    def test_deepseek_v41_active_vision_dspark_tp_is_allowed_on_relay_free_pp(self) -> None:
        spec = _spec(vision=False, pp=2, layout=True)
        spec.target_model_config = _ds_model_config(
            "/target", supports_mm=True, layout=True
        )
        with mock.patch.dict(os.environ, {"VLLM_PP_LAYER_PARTITION": "20,20"}):
            validate_dspark_tp_config(spec, separate=True)
        # Relay-crossing partitions stay guarded with active vision too.
        with mock.patch.dict(os.environ, {"VLLM_PP_LAYER_PARTITION": "21,19"}):
            with self.assertRaisesRegex(NotImplementedError, "relay with TP"):
                validate_dspark_tp_config(spec, separate=True)

    def test_deepseek_v41_active_vision_dspark_rejects_data_encoder_mode(self) -> None:
        spec = _spec(vision=False, layout=True)
        mm = SimpleNamespace(
            language_model_only=False,
            limit_per_prompt={"image": 1},
            enable_mm_embeds=False,
            mm_encoder_tp_mode="data",
        )
        spec.target_model_config = _ds_model_config(
            "/target", mm=mm, supports_mm=True, layout=True
        )
        with self.assertRaisesRegex(NotImplementedError, "active vision/aligner"):
            validate_dspark_tp_config(spec, separate=True)


class TestDSparkShimTPGuards(unittest.TestCase):
    def test_adapt_restores_native_config_before_actual_guard(self) -> None:
        from vllm_fitq import dspark

        module = types.ModuleType("vllm.v1.worker.gpu.spec_decode.dspark.config")

        class FakeDSparkSpeculatorConfig:
            @classmethod
            def adapt_draft_model_config(cls, spec):
                draft = spec.draft_model_config
                target = spec.target_model_config
                draft.hf_config.architectures = ["DSparkV41DraftModel"]
                draft.quantization = target.quantization
                draft.quantization_config = target.quantization_config
                spec.update_arch_()

            @classmethod
            def default_model(cls, spec):
                return spec.target_model_config.model

        module.DSparkSpeculatorConfig = FakeDSparkSpeculatorConfig
        spec = _spec(pp=2)
        spec.draft_load_config = None
        spec.update_arch_ = lambda: None
        spec.target_model_config.quantization = "fitq"
        spec.target_model_config.quantization_config = object()
        native_quant_config = object()
        spec.draft_model_config.quantization = "fp8"
        spec.draft_model_config.quantization_config = native_quant_config
        spec.draft_model_config.speculator_config_class = None
        observed = []
        real_validate = dspark.validate_dspark_tp_config

        def checking_validate(config, *, separate, fitq_draft):
            observed.append((
                config.draft_model_config.quantization,
                config.draft_model_config.quantization_config,
                config.draft_load_config.load_format,
                separate,
                fitq_draft,
            ))
            return real_validate(config, separate=separate, fitq_draft=fitq_draft)

        with mock.patch.dict(sys.modules, {module.__name__: module}), mock.patch.object(
            dspark, "_install_draft_weight_filter"
        ), mock.patch.object(
            dspark, "looks_like_fitq_model", return_value=False
        ), mock.patch.object(
            dspark, "validate_dspark_tp_config", side_effect=checking_validate
        ):
            dspark.install_dspark_shim()
            with self.assertRaisesRegex(NotImplementedError, "relay with TP"):
                FakeDSparkSpeculatorConfig.adapt_draft_model_config(spec)

        self.assertEqual(len(observed), 1)
        quantization, quantization_config, load_format, separate, fitq_draft = observed[0]
        self.assertEqual(quantization, "fp8")
        self.assertIs(quantization_config, native_quant_config)
        self.assertEqual(load_format, "safetensors")
        self.assertTrue(separate)
        self.assertFalse(fitq_draft)
        self.assertEqual(spec.draft_model_config.quantization, "fp8")
        self.assertIs(spec.draft_model_config.quantization_config, native_quant_config)
        self.assertEqual(spec.draft_load_config.load_format, "safetensors")


class TestDecoderReplayGuard(unittest.TestCase):
    def test_install_table_installs_stage_cut_guard(self) -> None:
        from vllm.models.deepseek_v41.common import engram as stock_engram
        from vllm_fitq import deepseek41

        config = deepseek41.FitqDeepseekV41Config()
        config.file = SimpleNamespace(tensors={}, names={"layers": "layers."})
        with mock.patch.object(
            stock_engram.Engram, "_fitq", True, create=True
        ), mock.patch.object(deepseek41, "disable_decoder_replay_at_stage_cut") as guard, \
             mock.patch("vllm_fitq.dspark.install_dspark_shim"), \
             mock.patch("vllm_fitq.ds_kv.install_ds_kv_shim"):
            config._install_table()
        guard.assert_called_once_with()

    def test_install_table_propagates_kv_shim_install_error(self) -> None:
        from vllm.models.deepseek_v41.common import engram as stock_engram
        from vllm_fitq import deepseek41

        config = deepseek41.FitqDeepseekV41Config()
        config.file = SimpleNamespace(tensors={}, names={"layers": "layers."})
        failure = RuntimeError(
            "DeepSeek-V4.1 FP8 KV shim cannot install on Ampere: upstream interface changed"
        )
        with mock.patch.object(
            stock_engram.Engram, "_fitq", True, create=True
        ), mock.patch.object(deepseek41, "disable_decoder_replay_at_stage_cut"), \
             mock.patch("vllm_fitq.dspark.install_dspark_shim"), \
             mock.patch("vllm_fitq.ds_kv.install_ds_kv_shim", side_effect=failure):
            with self.assertRaisesRegex(RuntimeError, "cannot install on Ampere"):
                config._install_table()

    def test_stage_at_or_after_cut_disables_decoder_replay(self) -> None:
        from vllm_fitq import deepseek41

        calls = []

        class FakeModel:
            def _decoder_replay_supported(self, vllm_config, cut):
                calls.append((self.start_layer, cut))
                return True

        module = types.ModuleType("vllm.models.deepseek_v41.nvidia.model")
        module.DeepseekV4Model = FakeModel
        module.logger = mock.Mock()
        nvidia_pkg = importlib.import_module("vllm.models.deepseek_v41.nvidia")
        with mock.patch.dict(sys.modules, {module.__name__: module}), mock.patch.object(
            nvidia_pkg, "model", module, create=True
        ):
            deepseek41.disable_decoder_replay_at_stage_cut()
            deepseek41.disable_decoder_replay_at_stage_cut()
            policy = FakeModel._decoder_replay_supported
            self.assertTrue(getattr(policy, "_fitq_stage_cut_guard"))
            self.assertTrue(policy(SimpleNamespace(start_layer=19), None, 20))
            self.assertEqual(calls, [(19, 20)])
            self.assertFalse(policy(SimpleNamespace(start_layer=20), None, 20))
            self.assertFalse(policy(SimpleNamespace(start_layer=21), None, 20))
            self.assertEqual(calls, [(19, 20)])
            self.assertEqual(module.logger.warning_once.call_count, 2)

    def test_guard_is_noop_without_vllm_method(self) -> None:
        from vllm_fitq import deepseek41

        module = types.ModuleType("vllm.models.deepseek_v41.nvidia.model")
        module.DeepseekV4Model = types.SimpleNamespace()
        nvidia_pkg = importlib.import_module("vllm.models.deepseek_v41.nvidia")
        with mock.patch.dict(sys.modules, {module.__name__: module}), mock.patch.object(
            nvidia_pkg, "model", module, create=True
        ):
            deepseek41.disable_decoder_replay_at_stage_cut()
        self.assertFalse(hasattr(module.DeepseekV4Model, "_decoder_replay_supported"))


class _DraftModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty((1, 1), dtype=torch.bfloat16))
        self.has_own_lm_head = False

    def load_weights(self, weights):
        for _, tensor in weights:
            self.weight.data.copy_(tensor.reshape(1, 1))
        return {"weight"}


class _FakeQuantModel(nn.Module):
    def __init__(self, file: FitqFile, used_name: str) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty((1, 1), dtype=torch.bfloat16))
        self.dummy = nn.Module()
        method = FitqLinearMethod.__new__(FitqLinearMethod)
        method.file = file
        method.names = [used_name]
        method.tp_size = 2
        method.load = lambda module: None
        self.dummy.quant_method = method

    def load_weights(self, weights):
        params = dict(self.named_parameters())
        loaded = set()
        for name, tensor in weights:
            params[name].data.copy_(tensor)
            loaded.add(name)
        return loaded


class TestDraftLoaderTPGuards(unittest.TestCase):
    def test_tp_draft_loader_skips_vision_guard_but_target_still_rejects(self) -> None:
        def exact_record(role: str) -> dict:
            return {"kind": "exact", "dtype": "BF16", "shape": [1, 1], "role": role}

        with tempfile.TemporaryDirectory() as td:
            draft_path = Path(td) / "draft.fitq"
            _write_container(draft_path, {
                "mtp.0.weight": (exact_record("mtp"), {"data": bytes(2)}),
                "weight": (exact_record("mtp"), {"data": bytes(2)}),
                "vision_encoder.proj.weight": (exact_record("vision"), {"data": bytes(2)}),
            })
            draft_config = _model_config(draft_path, vision=True, supports_mm=True, runner_type="draft")
            draft_config.hf_config.model_type = "mistral5"
            draft_file = FitqFile(str(draft_path))
            config = SimpleNamespace(
                quant_config=SimpleNamespace(may_unpack=lambda name: True, model_layer=int, edit=None),
                parallel_config=_parallel(tp=2),
            )
            loader = fitq_loader.FitqModelLoader(SimpleNamespace(load_format="fitq"))
            draft = _FakeQuantModel(draft_file, "mtp.0.weight")
            with mock.patch.object(fitq_loader, "get_current_vllm_config", return_value=config), \
                 mock.patch.object(torch.cuda, "is_available", return_value=False):
                loader.load_weights(draft, draft_config)
            self.assertTrue(torch.equal(draft.weight, torch.zeros(1, 1, dtype=torch.bfloat16)))

            target_path = Path(td) / "target.fitq"
            _write_container(target_path, {
                "layers.0.weight": (exact_record("exact_misc"), {"data": bytes(2)}),
                "vision_encoder.proj.weight": (exact_record("vision"), {"data": bytes(2)}),
            })
            target_config = _model_config(target_path, vision=True, supports_mm=True)
            target = _FakeQuantModel(FitqFile(str(target_path)), "layers.0.weight")
            with mock.patch.object(fitq_loader, "get_current_vllm_config", return_value=config), \
                 mock.patch.object(torch.cuda, "is_available", return_value=False):
                with self.assertRaisesRegex(NotImplementedError, "active vision/aligner"):
                    loader.load_weights(target, target_config)

    def test_unpacked_draft_guard_and_tp1_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            record = {"kind": "exact", "dtype": "BF16", "shape": [1, 1], "role": "mtp"}
            _write_container(path, {"mtp.0.weight": (record, {"data": bytes(2)})})
            model_config = _model_config(path, runner_type="draft")
            loader = fitq_loader.FitqModelLoader(SimpleNamespace(load_format="fitq"))
            for tp in (2, 1):
                with self.subTest(tp=tp), mock.patch.object(
                    fitq_loader,
                    "get_current_vllm_config",
                    return_value=SimpleNamespace(quant_config=FitqConfig(), parallel_config=_parallel(tp=tp)),
                ), mock.patch.object(torch.cuda, "is_available", return_value=False):
                    model = _DraftModel()
                    if tp > 1:
                        with self.assertRaisesRegex(NotImplementedError, "unpacked FITQ drafter loading supports TP=1 only"):
                            loader.load_unpacked(model, model_config, 0.0)
                    else:
                        loader.load_unpacked(model, model_config, 0.0)
                        self.assertFalse(model.weight.data.isnan().any())

    def test_unpacked_target_tp_is_not_draft_guarded(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            record = {"kind": "exact", "dtype": "BF16", "shape": [1, 1], "role": "mtp"}
            _write_container(path, {"mtp.0.weight": (record, {"data": bytes(2)})})
            model_config = _model_config(path, runner_type="generate")
            loader = fitq_loader.FitqModelLoader(SimpleNamespace(load_format="fitq"))
            with mock.patch.object(
                fitq_loader,
                "get_current_vllm_config",
                return_value=SimpleNamespace(quant_config=FitqConfig(), parallel_config=_parallel(tp=2)),
            ), mock.patch.object(torch.cuda, "is_available", return_value=False):
                model = _DraftModel()
                loader.load_unpacked(model, model_config, 0.0)
                self.assertFalse(model.weight.data.isnan().any())

    def test_deepseek_draft_loader_guard_is_scoped(self) -> None:
        config = _model_config("/model")
        with self.assertRaisesRegex(NotImplementedError, "in-checkpoint DeepSeek V4.1"):
            validate_draft_loader_tp(config, _parallel(tp=2), drafter=True, unpacked=False)
        validate_draft_loader_tp(config, _parallel(tp=2), drafter=True, unpacked=False, separate_fitq_draft=True)
        validate_draft_loader_tp(config, _parallel(tp=2), drafter=False, unpacked=False)
        validate_draft_loader_tp(config, _parallel(tp=1), drafter=True, unpacked=False)
        with self.assertRaisesRegex(NotImplementedError, "unpacked FITQ drafter loading supports TP=1 only"):
            validate_draft_loader_tp(config, _parallel(tp=2), drafter=True, unpacked=True, separate_fitq_draft=True)


def _load_vllm_spec_decode():
    """The real `duplicate_context_wkv_weights`: from the installed vLLM, or from a
    source tree named by VLLM_SRC on a host without vLLM; otherwise skip."""
    try:
        from vllm.models.deepseek_v4.common import spec_decode as installed

        return installed
    except Exception:
        pass
    root = os.environ.get("VLLM_SRC")
    if not root:
        raise unittest.SkipTest("needs vLLM installed or VLLM_SRC pointing at a source tree")
    path = Path(root) / "vllm/models/deepseek_v4/common/spec_decode.py"
    spec = importlib.util.spec_from_file_location("_vLLM_spec_decode", path)
    module = importlib.util.module_from_spec(spec)
    config = types.ModuleType("vllm.config")
    config.SpeculativeConfig = object
    quantization = types.ModuleType("vllm.model_executor.layers.quantization")
    quantization.QuantizationConfig = object
    quant_utils = types.ModuleType("vllm.model_executor.layers.quantization.utils.quant_utils")
    quant_utils.is_layer_skipped = lambda **kwargs: False
    with mock.patch.dict(
        sys.modules,
        {
            "vllm.config": config,
            "vllm.model_executor.layers.quantization": quantization,
            "vllm.model_executor.layers.quantization.utils.quant_utils": quant_utils,
        },
    ):
        spec.loader.exec_module(module)
    return module


class TestDev909ContextWKVContract(unittest.TestCase):
    def test_duplicate_context_wkv_preserves_shard_ids_and_storage(self) -> None:
        module = _load_vllm_spec_decode()
        w0, s0, w1, w2, other = (torch.tensor([float(i)]) for i in range(5))
        weights = [
            ("mtp.0.attn.wkv.weight", w0),
            ("mtp.0.attn.wkv.scale", s0),
            ("mtp.1.attn.wkv.weight", w1),
            ("mtp.2.attn.wkv.weight", w2),
            ("layers.0.weight", other),
        ]
        result = list(module.duplicate_context_wkv_weights(weights, 2))
        context = [(name, tensor) for name, tensor in result if name.startswith("context_wkv_proj.")]
        self.assertEqual(
            [name for name, _ in context],
            ["context_wkv_proj.weight", "context_wkv_proj.scale", "context_wkv_proj.weight"],
        )
        self.assertEqual([tensor.shard_id for _, tensor in context], [0, 0, 1])
        self.assertEqual(
            [tensor.data_ptr() for _, tensor in context],
            [w0.data_ptr(), s0.data_ptr(), w1.data_ptr()],
        )
        self.assertEqual(len(result), len(weights) + len(context))


class TestQ6KGuardContract(unittest.TestCase):
    def test_q6k_tp_guard_remains_explicit(self) -> None:
        from vllm_fitq import deepseek41

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.fitq"
            _write_container(path, {})
            file = FitqFile(str(path))
            with mock.patch.dict(
                sys.modules, {"vllm.distributed": _distributed(0)}
            ), mock.patch.object(
                deepseek41, "get_current_vllm_config", return_value=_tp_config(tp=2)
            ), mock.patch.dict(os.environ, {"FITQ_ENGRAM_TABLE": "unused.gguf"}):
                with self.assertRaisesRegex(NotImplementedError, "Q6_K.*tensor parallelism"):
                    deepseek41.EngramOnDisk(_tp_layout(), 0, file=file)


if __name__ == "__main__":
    unittest.main()
