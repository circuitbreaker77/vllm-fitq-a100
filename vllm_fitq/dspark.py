# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""Compatibility shim for DSpark speculative decoding with a separate draft directory.

Upstream's ``DSparkSpeculatorConfig.adapt_draft_model_config`` assumes the
drafter is stored inside the target checkpoint and copies the target's
quantization method onto the draft model.  When the target uses FITQ and the
draft is a separate safetensors directory, the draft must keep its own
quantization config and must not inherit the target's FITQ loader.

The shim only changes behavior when the draft checkpoint path differs from the
target model path.  In-checkpoint drafts keep the stock behavior.  If a separate
draft's index names missing non-draft shards, a lazy model-loader hook reads an
exact glob of the required indexed draft shards when one can be constructed.
Complete indexes, missing draft shards and unrepresentable shard sets keep stock
validation.

Compatibility shim for upstream vLLM's DSpark speculator
(``DSparkSpeculatorConfig`` and ``vllm/models/deepseek_v41/nvidia/dspark.py``,
Apache-2.0, Copyright contributors to the vLLM project); no upstream code is
copied.
"""
from __future__ import annotations

import glob
import json
import os
from typing import Any

from .tp_guards import validate_dspark_tp_config

_SHIM_MARK = "_fitq_dspark_shim"


def _model_path(config: Any) -> str | None:
    for attr in ("model_weights", "model"):
        value = getattr(config, attr, None)
        if value:
            return str(value)
    return None


def same_checkpoint(a: Any, b: Any) -> bool:
    """Whether two model configs point at the same local checkpoint."""
    pa, pb = _model_path(a), _model_path(b)
    if not pa or not pb:
        return pa == pb
    try:
        ra = os.path.realpath(os.path.expanduser(pa))
        rb = os.path.realpath(os.path.expanduser(pb))
    except OSError:
        ra, rb = os.path.abspath(pa), os.path.abspath(pb)
    return ra == rb


def looks_like_fitq_model(path: str | os.PathLike[str] | None) -> bool:
    """Whether a checkpoint path is one of the FITQ layouts this plugin reads."""
    if not path:
        return False
    path = os.fspath(path)
    if os.path.isdir(path):
        if os.path.isfile(os.path.join(path, "fitq_manifest.json")):
            return True
        fitq_dir = os.path.join(path, "fitq_t3")
        if os.path.isfile(os.path.join(fitq_dir, "manifest.json")):
            return True
        try:
            return any(name.endswith(".fitq") for name in os.listdir(path))
        except OSError:
            return False
    return path.endswith(".fitq") or os.path.basename(path) == "fitq_manifest.json"


_DRAFT_WEIGHT_PREFIXES = ("mtp.", "context_wkv_proj.")


def validate_dspark_last_stage(start_layer: int, target_layer_ids: tuple[int, ...] | list[int]) -> None:
    """Start the last PP stage strictly before the first DSpark input layer.

    vLLM assigns an ``end_layer`` aux slot to the previous stage, while
    DeepSeek's capture loop can capture the same layer on the last stage.
    """
    first = min(target_layer_ids)
    if start_layer >= first:
        raise ValueError(
            f"DeepSeek V4.1 drafter: the last card must start before layer {first}, "
            f"not at {start_layer} (VLLM_PP_LAYER_PARTITION)"
        )


def _draft_shard_pattern(names: list[str]) -> str | None:
    """One exact glob for *names*, or None when that cannot be represented safely."""
    if len(names) == 1:
        return glob.escape(names[0])
    prefix = os.path.commonprefix(names)
    suffix = os.path.commonprefix([name[::-1] for name in names])[::-1]
    middles = []
    for name in names:
        if len(prefix) + len(suffix) >= len(name):
            return None
        middle = name[len(prefix):len(name) - len(suffix) if suffix else len(name)]
        if len(middle) != 1 or not (middle.isascii() and middle.isalnum()):
            return None
        middles.append(middle)
    # Multiple allow-patterns are alternatives in vLLM, not a cumulative list.
    # A single character class avoids both that limitation and unindexed files.
    chars = sorted(set(middles))
    return f"{glob.escape(prefix)}[{''.join(glob.escape(char) for char in chars)}]{glob.escape(suffix)}"


def partial_draft_weight_patterns(path: str | os.PathLike[str] | None) -> list[str] | None:
    """Shards needed by a separate DSpark draft when non-draft shards are absent.

    vLLM's default safetensors loader rejects every missing file named by an index,
    even when the model will skip those tensors.  Return one exact glob for the
    required indexed draft shards only when the index is incomplete, every draft
    shard is present, all paths are safe, and the set has a safe representation.
    ``None`` preserves the stock loader and its validation/errors.
    """
    if not path:
        return None
    root = os.path.abspath(os.path.expanduser(os.fspath(path)))
    index_path = os.path.join(root, "model.safetensors.index.json")
    if not os.path.isfile(index_path):
        return None
    try:
        with open(index_path, encoding="utf-8") as fh:
            weight_map = json.load(fh).get("weight_map")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(weight_map, dict) or not weight_map:
        return None

    def full_path(name: Any) -> str | None:
        if not isinstance(name, str) or not name:
            return None
        full = os.path.abspath(os.path.join(root, name))
        try:
            if os.path.commonpath((root, full)) != root:
                return None
        except ValueError:
            return None
        return full

    values = list(weight_map.values())
    if any(not isinstance(name, str) or not name for name in values):
        return None
    referenced = set(values)
    paths = {name: full_path(name) for name in referenced}
    if any(full is None for full in paths.values()):
        return None
    if all(os.path.isfile(full) for full in paths.values() if full is not None):
        return None  # complete index: keep the stock path unchanged

    required = sorted(
        {
            name
            for key, name in weight_map.items()
            if isinstance(key, str) and key.startswith(_DRAFT_WEIGHT_PREFIXES)
        }
    )
    if not required or any(
        paths.get(name) is None or not os.path.isfile(paths[name])
        for name in required
    ):
        return None  # a required draft shard is absent: keep the stock error
    pattern = _draft_shard_pattern(required)
    return [pattern] if pattern is not None else None


def _partial_draft_patterns(self) -> list[str] | None:
    cached = getattr(self, "_fitq_partial_draft_patterns", None)
    if cached is not None:
        return cached or None
    draft = getattr(self, "draft_model_config", None)
    hf_config = getattr(draft, "hf_config", None)
    patterns = None
    if getattr(hf_config, "_fitq_dspark_separate", False):
        patterns = partial_draft_weight_patterns(_model_path(draft))
    self._fitq_partial_draft_patterns = patterns or False
    return patterns


def _separate_draft_weight_patterns(self) -> list[str] | None:
    return _partial_draft_patterns(self)


def _install_draft_weight_filter() -> None:
    try:
        from vllm.models.deepseek_v41.nvidia.dspark import DSparkDeepseekV4ForCausalLM
    except ImportError:
        return
    except Exception as exc:
        raise RuntimeError(
            "DSpark shim: cannot import DSparkDeepseekV4ForCausalLM from the "
            f"installed vLLM ({type(exc).__name__}: {exc})"
        ) from exc
    if getattr(DSparkDeepseekV4ForCausalLM, "_fitq_dspark_weight_shim", False):
        return
    stock_unused_weight = getattr(
        DSparkDeepseekV4ForCausalLM, "is_unused_checkpoint_weight", None
    )

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        if _partial_draft_patterns(self) is None:
            return stock_unused_weight(self, name) if stock_unused_weight else False
        return not name.startswith(_DRAFT_WEIGHT_PREFIXES)

    DSparkDeepseekV4ForCausalLM.allow_patterns_overrides = property(
        _separate_draft_weight_patterns
    )
    DSparkDeepseekV4ForCausalLM.is_unused_checkpoint_weight = is_unused_checkpoint_weight
    DSparkDeepseekV4ForCausalLM._fitq_dspark_weight_shim = True


def install_dspark_shim() -> None:
    """Patch DSpark's speculator config so a separate draft keeps its own config.

    Idempotent.  Safe on vLLM builds without the DSpark speculator module.
    """
    try:
        from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
    except ImportError:
        return
    except Exception as exc:
        raise RuntimeError(
            "DSpark shim: cannot import DSparkSpeculatorConfig from the installed "
            f"vLLM ({type(exc).__name__}: {exc})"
        ) from exc
    if getattr(DSparkSpeculatorConfig, _SHIM_MARK, False):
        return

    adapt = getattr(DSparkSpeculatorConfig, "adapt_draft_model_config", None)
    default_model = getattr(DSparkSpeculatorConfig, "default_model", None)
    if not callable(adapt) or not callable(default_model) or not hasattr(adapt, "__func__") or not hasattr(default_model, "__func__"):
        missing = [name for name, value in (
            ("adapt_draft_model_config", adapt),
            ("default_model", default_model),
        ) if not callable(value)]
        raise RuntimeError(
            "DSpark shim: upstream DSparkSpeculatorConfig interface changed "
            f"(missing or non-callable: {', '.join(missing) or 'classmethod wrappers'})"
        )
    original_adapt = adapt.__func__
    original_default_model = default_model.__func__

    @classmethod
    def adapt_draft_model_config(cls, spec):
        _install_draft_weight_filter()
        draft = getattr(spec, "draft_model_config", None)
        target = getattr(spec, "target_model_config", None)
        separate = draft is not None and target is not None and not same_checkpoint(draft, target)
        saved_quant = getattr(draft, "quantization", None) if separate else None
        saved_quant_config = getattr(draft, "quantization_config", None) if separate else None
        original_adapt(cls, spec)
        draft.hf_config._fitq_dspark_separate = separate
        fitq_draft = bool(separate and looks_like_fitq_model(_model_path(draft)))
        if separate:
            # Keep the draft's own quantization; stock code copies the target's
            # method (FITQ) onto a separate safetensors directory.
            draft.quantization = saved_quant
            draft.quantization_config = saved_quant_config
            if fitq_draft:
                # A separate FITQ drafter keeps the FITQ quantization and loader.
                draft.quantization = "fitq"
                draft.quantization_config = None
                if getattr(spec, "draft_load_config", None) is None:
                    from vllm.config.load import LoadConfig

                    spec.draft_load_config = LoadConfig(load_format="fitq")
            else:
                # The draft ModelConfig was parsed before adapt restored model_type;
                # re-resolve DeepSeek-V4(.1) FP8 checkpoints to their dedicated config
                # (it supplies the A100 MXFP8/MXFP4 methods).
                hf_config = draft.hf_config
                hf_quant = getattr(hf_config, "quantization_config", None)
                if (
                    draft.quantization in (None, "fp8")
                    and getattr(hf_config, "model_type", None) in ("deepseek_v4", "deepseek_v41")
                    and isinstance(hf_quant, dict)
                    and hf_quant.get("quant_method") in ("fp8", "deepseek_v4_fp8")
                ):
                    draft.quantization = "deepseek_v4_fp8"
                # The target's --load-format is inherited by get_draft_load_config()
                # unless draft_load_config is set explicitly.  A separate safetensors
                # checkpoint must not be opened with the target's FITQ loader.
                if getattr(spec, "draft_load_config", None) is None:
                    from vllm.config.load import LoadConfig

                    spec.draft_load_config = LoadConfig(load_format="safetensors")
        validate_dspark_tp_config(spec, separate=separate, fitq_draft=fitq_draft)

    @classmethod
    def default_model(cls, spec):
        # Never infer the target checkpoint as a separate draft's model and
        # never copy target quantization onto an explicitly separate draft.
        if getattr(spec, "model", None):
            return spec.model
        return original_default_model(cls, spec)

    DSparkSpeculatorConfig.adapt_draft_model_config = adapt_draft_model_config
    DSparkSpeculatorConfig.default_model = default_model
    # Workers receive the already-built config and never run adapt; install the
    # draft weight-pattern hooks here so every process has them for model load.
    _install_draft_weight_filter()
    setattr(DSparkSpeculatorConfig, _SHIM_MARK, True)


__all__ = [
    "install_dspark_shim",
    "looks_like_fitq_model",
    "partial_draft_weight_patterns",
    "same_checkpoint",
    "validate_dspark_last_stage",
]
