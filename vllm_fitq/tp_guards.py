# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""Explicit guards for TP paths that do not have an adapter yet.

These checks fail before unsupported full weight payloads are read.  They are
not a claim that the corresponding native dev909 path is unsupported in general.
"""
from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from typing import Any

_VISION_PREFIXES = (
    "vision_",
    "visual.",
    "audio.",
    "patch_merger",
    "pre_mm_projector",
    "mm_embeddings.",
    "aligner.",
)


def _tp_size(parallel_config: Any) -> int:
    return int(getattr(parallel_config, "tensor_parallel_size", 1) or 1)


def _text_config(model_config: Any) -> Any:
    hf_config = getattr(model_config, "hf_config", None)
    get_text = getattr(hf_config, "get_text_config", None)
    return get_text() if callable(get_text) else hf_config


def _limit_count(value: Any) -> Any:
    if hasattr(value, "count"):
        return value.count
    if isinstance(value, Mapping):
        return value.get("count")
    return value


def _pp_stage_ranges(num_layers: int, pp_size: int) -> list[tuple[int, int]]:
    """Pipeline stage ranges matching dev909's `get_pp_indices`."""
    raw = os.environ.get("VLLM_PP_LAYER_PARTITION")
    if raw is not None:
        try:
            partitions = [int(layer) for layer in raw.split(",")]
        except ValueError as exc:
            raise ValueError(f"Invalid partition string: {raw}") from exc
        if len(partitions) != pp_size:
            raise ValueError(
                f"len(partitions)={len(partitions)} does not match pp_size={pp_size}."
            )
        if sum(partitions) != num_layers:
            raise ValueError(
                f"sum(partitions)={sum(partitions)} does not match "
                f"num_layers={num_layers}."
            )
        if any(part < 0 for part in partitions):
            raise ValueError(f"Negative layer count in {raw!r}.")
    else:
        partitions = [num_layers // pp_size] * pp_size
        for i in range(2, num_layers % pp_size + 2):
            partitions[-i] += 1
    ranges: list[tuple[int, int]] = []
    start = 0
    for count in partitions:
        ranges.append((start, start + count))
        start += count
    return ranges


def dspark_pp_layout(
    target_model_config: Any, parallel_config: Any
) -> tuple[bool, tuple[tuple[int, int], ...]] | None:
    """Return whether target PP needs cache relay and the stage layer ranges.

    Mirrors dev909's DeepSeek-V4.1 `get_pipeline_boundaries` using the
    configured `VLLM_PP_LAYER_PARTITION` (or its even default).  Returns
    ``None`` when the target config does not expose the DeepSeek-V4.1 source
    layout, in which case callers keep the conservative relay+TP guard.
    """
    config = _text_config(target_model_config)
    if config is None:
        return None
    if not all(
        hasattr(config, name)
        for name in (
            "num_hidden_layers",
            "compress_ratios",
            "kv_source_layer_ids",
            "index_source_layer_ids",
        )
    ):
        return None
    num_layers = int(config.num_hidden_layers)
    pp_size = int(getattr(parallel_config, "pipeline_parallel_size", 1) or 1)
    ranges = _pp_stage_ranges(num_layers, pp_size)
    ratios = list(config.compress_ratios)
    if len(ratios) < num_layers or any(r not in (0, 1, 2) for r in ratios):
        raise ValueError("Invalid DeepSeek-V4.1 compress_ratios")
    sources: dict[str, tuple[int, ...]] = {}
    for kind, field in (
        ("kv", "kv_source_layer_ids"),
        ("index", "index_source_layer_ids"),
    ):
        values = tuple(getattr(config, field, ()) or ())
        if (
            values != tuple(sorted(set(values)))
            or any(type(s) is not int or not 0 <= s < num_layers for s in values)
            or any(ratios[s] == 0 for s in values)
        ):
            raise ValueError(f"Invalid DeepSeek-V4.1 {field}")
        sources[kind] = values
    if not set(sources["kv"]).issubset(sources["index"]):
        raise ValueError("KV sources must also publish index keys")
    dependencies: dict[str, list[tuple[int, int]]] = {"kv": [], "index": []}
    for layer in range(num_layers):
        if ratios[layer] == 0:
            continue
        for kind, values in sources.items():
            preceding = [s for s in values if s <= layer]
            if not preceding:
                raise ValueError(f"Layer {layer} has no preceding {kind} source")
            source = preceding[-1]
            if ratios[source] != ratios[layer]:
                raise ValueError(
                    f"Layer {layer} and its {kind} source disagree on ratio"
                )
            dependencies[kind].append((source, layer))
    kv_source_of = {layer: source for source, layer in dependencies["kv"]}
    dependencies["indexer_k"] = [
        (kv_source_of[layer], layer)
        for layer in sources["index"]
        if layer not in sources["kv"]
    ]
    candidate = getattr(config, "candidate_source_layer_id", -1)
    if candidate is None:
        candidate = -1
    candidate_enabled = (
        candidate >= 0 and getattr(config, "candidate_topk_blocks", 0) > 0
    )
    if candidate_enabled and candidate not in sources["index"]:
        raise ValueError("Candidate source must be an index source")
    relay_needed = False
    for _, cut in ranges[:-1]:
        if any(
            source < cut <= consumer
            for edges in dependencies.values()
            for source, consumer in edges
        ):
            relay_needed = True
        if (
            candidate_enabled
            and candidate < cut
            and any(source >= cut for source in sources["index"])
        ):
            relay_needed = True
        if relay_needed:
            break
    return relay_needed, tuple(ranges)


def _dspark_target_layer_ids(spec: Any) -> tuple[int, ...]:
    for attr in ("target_model_config", "draft_model_config"):
        config = _text_config(getattr(spec, attr, None))
        ids = getattr(config, "dspark_target_layer_ids", None)
        if ids:
            return tuple(int(layer) for layer in ids)
    return ()


def vision_requested(
    model_config: Any, records: Iterable[tuple[str, Mapping[str, Any]]] = ()
) -> bool:
    """Whether multimodal input is active, rather than merely present on disk."""
    mm_config = getattr(model_config, "multimodal_config", None)
    if mm_config is not None:
        mm_embeds = bool(getattr(mm_config, "enable_mm_embeds", False))
        if bool(getattr(mm_config, "language_model_only", False)) and not mm_embeds:
            return False
        limits = getattr(mm_config, "limit_per_prompt", None)
        if (
            isinstance(limits, Mapping)
            and limits
            and not mm_embeds
            and all(_limit_count(value) == 0 for value in limits.values())
        ):
            return False

    for name, record in records:
        if record.get("role") in ("vision", "audio") or name.startswith(_VISION_PREFIXES):
            return True

    hf_config = getattr(model_config, "hf_config", None)
    for config in (hf_config, _text_config(model_config)):
        if any(
            getattr(config, attr, None) is not None
            for attr in ("vision_config", "vision_encoder", "audio_config")
        ):
            return True
        multimodal = getattr(config, "multimodal", None)
        if isinstance(multimodal, Mapping) and any(
            key in multimodal for key in ("vision_encoder_args", "whisper_model_args")
        ):
            return True
    return bool(getattr(model_config, "supports_multimodal_inputs", False))


def validate_vision_tp(
    model_config: Any,
    parallel_config: Any = None,
    records: Iterable[tuple[str, Mapping[str, Any]]] = (),
) -> None:
    """Reject active vision/aligner processing under TP until adapted."""
    if _tp_size(parallel_config) == 1 or not vision_requested(model_config, records):
        return
    raise NotImplementedError(
        "active vision/aligner processing with tensor parallelism is not supported yet; "
        "use text-only input limits with MM embeddings disabled or tensor_parallel_size=1"
    )


def validate_draft_loader_tp(
    model_config: Any,
    parallel_config: Any = None,
    *,
    drafter: bool,
    unpacked: bool,
    separate_fitq_draft: bool = False,
) -> None:
    """Guard FITQ draft-loading paths that read full records on every rank."""
    if not drafter or _tp_size(parallel_config) == 1:
        return
    if unpacked:
        raise NotImplementedError("unpacked FITQ drafter loading supports TP=1 only")
    model_type = getattr(_text_config(model_config), "model_type", "")
    if str(model_type).startswith("deepseek_v41") and not separate_fitq_draft:
        raise NotImplementedError(
            "in-checkpoint DeepSeek V4.1 FITQ draft loading does not support TP; "
            "use a separate native safetensors DSpark draft"
        )


def validate_dspark_tp_config(spec: Any, *, separate: bool, fitq_draft: bool = False) -> None:
    """Validate the CPU-testable part of the native separate-DSpark TP contract."""
    target_parallel = getattr(spec, "target_parallel_config", None)
    target_tp = _tp_size(target_parallel)
    if target_tp == 1:
        return

    for name in (
        "data_parallel_size",
        "prefill_context_parallel_size",
        "decode_context_parallel_size",
    ):
        if int(getattr(target_parallel, name, 1) or 1) != 1:
            raise NotImplementedError(f"DSpark TP does not support {name} > 1")
    if bool(getattr(target_parallel, "enable_expert_parallel", False)) or bool(
        getattr(target_parallel, "use_sequence_parallel_moe", False)
    ):
        raise NotImplementedError("DSpark TP with expert or sequence parallelism is not supported")

    # dev909 adapts the draft config before verifying draft TP and creating
    # draft_parallel_config.  At that point an unset draft TP inherits target TP.
    draft_parallel = getattr(spec, "draft_parallel_config", None)
    draft_tp = _tp_size(draft_parallel) if draft_parallel is not None else int(
        getattr(spec, "draft_tensor_parallel_size", target_tp) or target_tp
    )
    if draft_tp not in (1, target_tp):
        raise ValueError(
            f"draft_tensor_parallel_size={draft_tp} must be 1 or target tensor_parallel_size={target_tp}"
        )
    if draft_parallel is not None and int(getattr(draft_parallel, "pipeline_parallel_size", 1)) != 1:
        raise ValueError("a DSpark draft must run whole on one pipeline stage")

    if not separate:
        raise NotImplementedError(
            "in-checkpoint DSpark draft loading with TP > 1 is not supported; "
            "use a separate native safetensors draft"
        )
    if vision_requested(getattr(spec, "target_model_config", None)):
        raise NotImplementedError(
            "active vision/aligner input with DSpark TP > 1 is not supported; "
            "use text-only input limits with MM embeddings disabled"
        )
    if int(getattr(target_parallel, "pipeline_parallel_size", 1)) > 1:
        layout = dspark_pp_layout(getattr(spec, "target_model_config", None), target_parallel)
        if layout is None:
            raise NotImplementedError(
                "DSpark relay with TP > 1 is not supported yet; use PP=1 or TP=1 "
                "until the relay adapter is validated"
            )
        relay_needed, ranges = layout
        if relay_needed:
            raise NotImplementedError(
                "DSpark relay with TP > 1 is not supported for this target PP "
                "partition yet; use a partition with no cross-stage cache-relay "
                "boundary (for DeepSeek-V4.1 e.g. VLLM_PP_LAYER_PARTITION=20,20) "
                "or use TP=1"
            )
        target_ids = _dspark_target_layer_ids(spec)
        start = ranges[-1][0]
        if target_ids and start >= min(target_ids):
            raise ValueError(
                f"DeepSeek V4.1 drafter: the last card must start before layer "
                f"{min(target_ids)}, not at {start} (VLLM_PP_LAYER_PARTITION)"
            )
    if bool(getattr(spec, "enable_batch_sharded_sampling", False)) or bool(
        getattr(target_parallel, "enable_batch_sharded_sampling", False)
    ):
        raise NotImplementedError("batch-sharded sampling with DSpark TP > 1 is not supported yet")

    load_format = getattr(getattr(spec, "draft_load_config", None), "load_format", None)
    draft = getattr(spec, "draft_model_config", None)
    if load_format is None and (
        fitq_draft or getattr(draft, "quantization", None) == "fitq"
    ):
        load_format = "fitq"  # an unset draft load config inherits the target's
    if load_format is not None and load_format != "safetensors":
        if separate and fitq_draft and load_format == "fitq":
            return
        raise NotImplementedError(
            f"separate DSpark draft TP requires the native safetensors loader, not {load_format!r}"
        )


__all__ = [
    "validate_draft_loader_tp",
    "validate_dspark_tp_config",
    "dspark_pp_layout",
    "validate_vision_tp",
    "vision_requested",
]
