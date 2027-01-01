# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""CPU tests for the DSpark separate-draft config shim."""
from __future__ import annotations

import glob
import inspect
import json
import sys
import tempfile
import unittest
from bisect import bisect_right
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vllm_fitq.dspark import (  # noqa: E402
    install_dspark_shim,
    looks_like_fitq_model,
    partial_draft_weight_patterns,
    same_checkpoint,
    validate_dspark_last_stage,
)


def _spec(draft_model: str, target_model: str, *, draft_quant: str | None, target_quant: str = "fitq"):
    target = SimpleNamespace(
        model=target_model,
        quantization=target_quant,
        hf_config=SimpleNamespace(model_type="deepseek_v41"),
        hf_text_config=SimpleNamespace(model_type="deepseek_v41"),
    )
    draft = SimpleNamespace(
        model=draft_model,
        model_weights=None,
        speculator_config_class=None,
        quantization=draft_quant,
        quantization_config=None,
        hf_config=SimpleNamespace(model_type="deepseek_v41", architectures=["DeepseekV41ForCausalLM"]),
        architectures=["DeepseekV41ForCausalLM"],
    )
    calls: list[str] = []

    def update_arch_():
        calls.append("update_arch_")

    spec = SimpleNamespace(
        model=draft_model,
        target_model_config=target,
        draft_model_config=draft,
        draft_load_config=None,
        quantization=None,
        update_arch_=update_arch_,
        calls=calls,
    )
    return spec, target, draft


class TestDSparkPartition(unittest.TestCase):
    def test_last_stage_starts_before_first_target_layer(self) -> None:
        validate_dspark_last_stage(31, (37, 38, 39))
        for start in (37, 38):
            with self.subTest(start=start), self.assertRaisesRegex(ValueError, "before layer 37"):
                validate_dspark_last_stage(start, (37, 38, 39))

    def test_start_at_first_target_layer_has_duplicate_aux_owner(self) -> None:
        # dev909 interfaces.py: previous stage end=37 owns bisect_right slot 0
        # and DeepSeek nvidia/model.py also captures end_layer=37. The last
        # stage's custom capture loop includes start_layer=37 as well.
        aux = (37, 38, 39)
        previous_end = last_start = 37
        previous_slots = set(range(bisect_right(aux, previous_end)))
        previous_captured = {previous_end}
        last_captured = {layer for layer in range(last_start, 40) if layer in aux}
        self.assertEqual(previous_slots, {0})
        self.assertEqual(previous_captured & last_captured, {37})
        with self.assertRaisesRegex(ValueError, "before layer 37"):
            validate_dspark_last_stage(last_start, aux)


class TestDSparkWeightPatterns(unittest.TestCase):
    def _index(self, root: Path, weight_map: dict[str, str], present: tuple[str, ...]) -> None:
        (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
        for name in present:
            (root / name).write_bytes(b"")

    def test_complete_index_preserves_stock_loader(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mapping = {
                "layers.0.weight": "model-00001-of-00002.safetensors",
                "mtp.0.attn.wkv.weight": "model-00002-of-00002.safetensors",
            }
            self._index(root, mapping, tuple(mapping.values()))
            self.assertIsNone(partial_draft_weight_patterns(root))

    def test_partial_index_selects_only_present_draft_shards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mapping = {
                "layers.0.weight": "model-00001-of-00004.safetensors",
                "mtp.0.attn.wkv.weight": "model-00002-of-00004.safetensors",
                "mtp.1.attn.wkv.weight": "model-00003-of-00004.safetensors",
                "context_wkv_proj.weight": "model-00004-of-00004.safetensors",
            }
            present = tuple(name for name in mapping.values() if not name.startswith("model-00001"))
            self._index(root, mapping, present)
            patterns = partial_draft_weight_patterns(root)
            self.assertEqual(patterns, ["model-0000[234]-of-00004.safetensors"])
            matched = {Path(name).name for name in glob.glob(str(root / patterns[0]))}
            self.assertEqual(matched, set(present))

    def test_single_draft_shard_uses_exact_name(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mapping = {
                "layers.0.weight": "missing.safetensors",
                "mtp.0.weight": "draft.safetensors",
            }
            self._index(root, mapping, ("draft.safetensors", "extra.safetensors"))
            patterns = partial_draft_weight_patterns(root)
            self.assertEqual(patterns, ["draft.safetensors"])
            matched = {Path(name).name for name in glob.glob(str(root / patterns[0]))}
            self.assertEqual(matched, {"draft.safetensors"})

    def test_unindexed_shards_are_not_read(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mapping = {
                "layers.0.weight": "model-00001-of-00003.safetensors",
                "mtp.0.weight": "model-00002-of-00003.safetensors",
                "mtp.1.weight": "model-00003-of-00003.safetensors",
            }
            present = (
                "model-00002-of-00003.safetensors",
                "model-00003-of-00003.safetensors",
                "model-00009-of-00003.safetensors",
                "extra.safetensors",
            )
            self._index(root, mapping, present)
            patterns = partial_draft_weight_patterns(root)
            self.assertEqual(patterns, ["model-0000[23]-of-00003.safetensors"])
            matched = {Path(name).name for name in glob.glob(str(root / patterns[0]))}
            self.assertEqual(
                matched,
                {"model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors"},
            )

    def test_unrepresentable_shard_set_preserves_stock_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mapping = {
                "layers.0.weight": "missing.safetensors",
                "mtp.0.weight": "a.safetensors",
                "mtp.1.weight": "long-name.safetensors",
            }
            self._index(root, mapping, ("a.safetensors", "long-name.safetensors"))
            self.assertIsNone(partial_draft_weight_patterns(root))

    def test_missing_required_draft_shard_preserves_stock_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mapping = {
                "layers.0.weight": "model-00001-of-00003.safetensors",
                "mtp.0.attn.wkv.weight": "model-00002-of-00003.safetensors",
                "mtp.1.attn.wkv.weight": "model-00003-of-00003.safetensors",
            }
            self._index(root, mapping, ("model-00002-of-00003.safetensors",))
            self.assertIsNone(partial_draft_weight_patterns(root))

    def test_index_without_draft_weights_preserves_stock_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._index(root, {"layers.0.weight": "missing.safetensors"}, ())
            self.assertIsNone(partial_draft_weight_patterns(root))

    def test_malformed_index_value_preserves_stock_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"mtp.0.weight": ["bad.safetensors"]}})
            )
            self.assertIsNone(partial_draft_weight_patterns(root))

    def test_index_path_escape_preserves_stock_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._index(root, {"mtp.0.weight": "../outside.safetensors"}, ())
            self.assertIsNone(partial_draft_weight_patterns(root))

    def test_default_loader_accepts_selected_shards_but_stock_rejects_index(self) -> None:
        try:
            import torch
            from safetensors.torch import save_file
            from vllm.config.load import LoadConfig
            from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
            from vllm.model_executor.model_loader.weight_utils import (
                filter_safetensors_files_by_weight_name,
            )
            from vllm.models.deepseek_v41.nvidia.dspark import DSparkDeepseekV4ForCausalLM
        except Exception as exc:
            self.skipTest(f"vLLM loader not importable: {exc}")
        if "fitq-tp-stubs" in inspect.getfile(DefaultModelLoader):
            self.skipTest("import stubs do not implement dev909 loader pattern semantics")
        install_dspark_shim()
        from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spec, _, _ = _spec(str(root), "/models/target", draft_quant="deepseek_v4_fp8")
            DSparkSpeculatorConfig.adapt_draft_model_config(spec)
            mapping = {
                "layers.0.weight": "model-00001-of-00004.safetensors",
                "layers.1.weight": "model-00002-of-00004.safetensors",
                "mtp.0.weight": "model-00003-of-00004.safetensors",
                "mtp.1.weight": "model-00004-of-00004.safetensors",
            }
            present = tuple(name for name in mapping.values() if not name.startswith("model-00001"))
            self._index(root, mapping, present)
            for name, key in zip(present, ("layers.1.weight", "mtp.0.weight", "mtp.1.weight")):
                save_file({key: torch.zeros(1)}, root / name)
            loader = DefaultModelLoader(LoadConfig(load_format="safetensors"))
            with self.assertRaises(FileNotFoundError):
                loader._prepare_weights(str(root), None, None, False, None)
            save_file({"mtp.99.weight": torch.zeros(1)}, root / "model-00009-of-00004.safetensors")
            patterns = partial_draft_weight_patterns(root)
            self.assertEqual(patterns, ["model-0000[34]-of-00004.safetensors"])
            _, files, use_safetensors, _ = loader._prepare_weights(
                str(root), None, None, False, patterns
            )
            self.assertTrue(use_safetensors)
            self.assertEqual(
                {Path(name).name for name in files},
                {"model-00003-of-00004.safetensors", "model-00004-of-00004.safetensors"},
            )

            draft = SimpleNamespace(
                model=str(root), hf_config=SimpleNamespace(_fitq_dspark_separate=True)
            )
            model = SimpleNamespace(draft_model_config=draft)
            unused = lambda name: DSparkDeepseekV4ForCausalLM.is_unused_checkpoint_weight(model, name)
            kept = filter_safetensors_files_by_weight_name(files, unused)
            self.assertEqual(
                {Path(name).name for name in kept},
                {"model-00003-of-00004.safetensors", "model-00004-of-00004.safetensors"},
            )
            self.assertTrue(unused("layers.1.weight"))
            self.assertFalse(unused("mtp.0.weight"))


class TestDSparkShim(unittest.TestCase):
    def setUp(self) -> None:
        install_dspark_shim()
        try:
            from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
        except Exception as exc:
            self.skipTest(f"DSpark config not importable: {exc}")
        self.cfg = DSparkSpeculatorConfig

    def test_separate_draft_keeps_own_quant_and_loader(self) -> None:
        spec, target, draft = _spec("/models/dspark", "/models/target", draft_quant="deepseek_v4_fp8")
        self.cfg.adapt_draft_model_config(spec)
        self.assertEqual(draft.quantization, "deepseek_v4_fp8")
        self.assertTrue(draft.hf_config._fitq_dspark_separate)
        self.assertEqual(draft.hf_config.architectures, ["DSparkV41DraftModel"])
        self.assertEqual(draft.hf_config.model_type, "deepseek_v41")
        self.assertEqual(spec.calls, ["update_arch_"])
        self.assertEqual(spec.draft_load_config.load_format, "safetensors")

    def test_install_dspark_shim_installs_weight_filter_in_every_process(self) -> None:
        from vllm_fitq import dspark

        with mock.patch.object(self.cfg, dspark._SHIM_MARK, False), \
             mock.patch.object(dspark, "_install_draft_weight_filter") as installer:
            dspark.install_dspark_shim()
            installer.assert_called_once_with()

    def test_separate_fitq_draft_keeps_fitq_and_fitq_loader(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "model.fitq").write_bytes(b"")
            spec, target, draft = _spec(str(root), "/models/target", draft_quant="fp8")
            draft.hf_config.quantization_config = {"quant_method": "fp8"}
            self.cfg.adapt_draft_model_config(spec)
            self.assertEqual(draft.quantization, "fitq")
            self.assertIsNone(draft.quantization_config)
            self.assertTrue(draft.hf_config._fitq_dspark_separate)
            self.assertEqual(draft.hf_config.architectures, ["DSparkV41DraftModel"])
            self.assertEqual(spec.draft_load_config.load_format, "fitq")
            self.assertEqual(spec.calls, ["update_arch_"])

    def test_separate_fitq_draft_respects_explicit_fitq_load_config(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "model.fitq").write_bytes(b"")
            spec, _, draft = _spec(str(root), "/models/target", draft_quant=None)
            explicit = SimpleNamespace(load_format="fitq")
            spec.draft_load_config = explicit
            self.cfg.adapt_draft_model_config(spec)
            self.assertIs(spec.draft_load_config, explicit)
            self.assertEqual(draft.quantization, "fitq")

    def test_separate_deepseek_fp8_draft_re_resolves_quant_method(self) -> None:
        spec, _, draft = _spec("/models/dspark", "/models/target", draft_quant="fp8")
        draft.hf_config.quantization_config = {"quant_method": "fp8"}
        self.cfg.adapt_draft_model_config(spec)
        self.assertEqual(draft.quantization, "deepseek_v4_fp8")
        self.assertEqual(draft.hf_config.model_type, "deepseek_v41")

        missing = _spec("/models/dspark", "/models/target", draft_quant=None)
        missing[2].hf_config.quantization_config = {"quant_method": "fp8"}
        self.cfg.adapt_draft_model_config(missing[0])
        self.assertEqual(missing[2].quantization, "deepseek_v4_fp8")

        spec2, _, draft2 = _spec("/models/dspark", "/models/target", draft_quant="fp8")
        draft2.speculator_config_class = object
        draft2.hf_config.model_type = "qwen3"
        draft2.hf_config.quantization_config = {"quant_method": "fp8"}
        self.cfg.adapt_draft_model_config(spec2)
        self.assertEqual(draft2.quantization, "fp8")

    def test_separate_draft_respects_explicit_draft_load_config(self) -> None:
        spec, _, draft = _spec("/models/dspark", "/models/target", draft_quant="deepseek_v4_fp8")
        explicit = SimpleNamespace(load_format="fitq")
        spec.draft_load_config = explicit
        self.cfg.adapt_draft_model_config(spec)
        self.assertIs(spec.draft_load_config, explicit)
        self.assertEqual(draft.quantization, "deepseek_v4_fp8")

    def test_in_checkpoint_draft_keeps_target_quant(self) -> None:
        spec, target, draft = _spec("/models/target", "/models/target", draft_quant=None)
        self.cfg.adapt_draft_model_config(spec)
        self.assertEqual(draft.quantization, "fitq")
        self.assertFalse(draft.hf_config._fitq_dspark_separate)
        self.assertIsNone(spec.draft_load_config)
        self.assertEqual(draft.hf_config.architectures, ["DSparkV41DraftModel"])

    def test_default_model_never_overrides_explicit_draft(self) -> None:
        spec, target, draft = _spec("/models/dspark", "/models/target", draft_quant="deepseek_v4_fp8")
        self.assertEqual(self.cfg.default_model(spec), "/models/dspark")
        self.assertIsNone(spec.quantization)

    def test_weight_filter_property_is_scoped_to_separate_drafts(self) -> None:
        from vllm.models.deepseek_v41.nvidia.dspark import DSparkDeepseekV4ForCausalLM

        spec, _, _ = _spec("/models/dspark", "/models/target", draft_quant="deepseek_v4_fp8")
        self.cfg.adapt_draft_model_config(spec)
        prop = DSparkDeepseekV4ForCausalLM.allow_patterns_overrides
        self.assertIsInstance(prop, property)
        separate = SimpleNamespace(
            draft_model_config=SimpleNamespace(
                model="/models/dspark",
                hf_config=SimpleNamespace(_fitq_dspark_separate=True),
            )
        )
        with mock.patch(
            "vllm_fitq.dspark.partial_draft_weight_patterns", return_value=["*.safetensors"]
        ) as helper:
            self.assertEqual(prop.fget(separate), ["*.safetensors"])
            helper.assert_called_once_with("/models/dspark")
        in_checkpoint = SimpleNamespace(
            draft_model_config=SimpleNamespace(
                model="/models/target",
                hf_config=SimpleNamespace(_fitq_dspark_separate=False),
            )
        )
        with mock.patch("vllm_fitq.dspark.partial_draft_weight_patterns") as helper:
            self.assertIsNone(prop.fget(in_checkpoint))
            helper.assert_not_called()

        unused = DSparkDeepseekV4ForCausalLM.is_unused_checkpoint_weight
        with mock.patch("vllm_fitq.dspark._partial_draft_patterns", return_value=["*.safetensors"]):
            self.assertTrue(unused(separate, "layers.0.weight"))
            self.assertFalse(unused(separate, "mtp.0.weight"))
            self.assertFalse(unused(separate, "context_wkv_proj.weight"))
        with mock.patch("vllm_fitq.dspark._partial_draft_patterns", return_value=None):
            self.assertFalse(unused(in_checkpoint, "layers.0.weight"))

    def test_weight_filter_uses_model_weights_snapshot_path(self) -> None:
        from vllm.models.deepseek_v41.nvidia.dspark import DSparkDeepseekV4ForCausalLM

        spec, _, _ = _spec("/models/dspark", "/models/target", draft_quant="deepseek_v4_fp8")
        self.cfg.adapt_draft_model_config(spec)
        prop = DSparkDeepseekV4ForCausalLM.allow_patterns_overrides
        model = SimpleNamespace(
            draft_model_config=SimpleNamespace(
                model="/hub/original",
                model_weights="/snapshots/cache",
                hf_config=SimpleNamespace(_fitq_dspark_separate=True),
            )
        )
        with mock.patch(
            "vllm_fitq.dspark.partial_draft_weight_patterns", return_value=["model-0000[34].safetensors"]
        ) as helper:
            self.assertEqual(prop.fget(model), ["model-0000[34].safetensors"])
            helper.assert_called_once_with("/snapshots/cache")

    def test_fitq_detection_and_same_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertFalse(looks_like_fitq_model(root))
            (root / "fitq_manifest.json").write_text("{}")
            self.assertTrue(looks_like_fitq_model(root))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model = root / "model.fitq"
            model.write_bytes(b"")
            self.assertTrue(looks_like_fitq_model(model))
        self.assertTrue(same_checkpoint(SimpleNamespace(model="/a/"), SimpleNamespace(model_weights="/a")))
        self.assertFalse(same_checkpoint(SimpleNamespace(model="/a"), SimpleNamespace(model="/b")))


if __name__ == "__main__":
    unittest.main()
