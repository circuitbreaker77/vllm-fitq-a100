# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""Explicit guards for TP paths that do not have an adapter yet.

These checks fail before unsupported full weight payloads are read.  They are
not a claim that the corresponding native vLLM path is unsupported in general.

Portions adapted from vLLM (Apache-2.0, Copyright contributors to the vLLM
project): ``_pp_stage_ranges`` follows ``get_pp_indices`` in
``vllm/distributed/utils.py``; ``dspark_pp_layout`` follows
``get_pipeline_boundaries`` in ``vllm/models/deepseek_v41/nvidia/pipeline.py``.
These return the relay flag and stage ranges without building relay objects.
"""
from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from typing import Any

_VISION_PREFIXES = (
    "vision_",
    "vision.",
    "visual.",
    "audio.",
    "patch_merger",
    "pre_mm_projector",
    "mm_embeddings.",
    "aligner.",
    "image_",
)


def is_vision_record(name: str, record: Mapping[str, Any]) -> bool:
    """Whether one FITQ record belongs to a multimodal tower or connector."""
    return record.get("role") in ("vision", "audio") or name.startswith(
        _VISION_PREFIXES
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
    """Pipeline stage ranges matching vLLM's `get_pp_indices`."""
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

    Mirrors vLLM's DeepSeek-V4.1 `get_pipeline_boundaries` using the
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

    config_requested = False
    for config in _vision_configs(model_config):
        if any(
            getattr(config, attr, None) is not None
            for attr in ("vision_config", "vision_encoder", "audio_config")
        ):
            config_requested = True
            break
        multimodal = getattr(config, "multimodal", None)
        if isinstance(multimodal, Mapping) and any(
            key in multimodal for key in ("vision_encoder_args", "whisper_model_args")
        ):
            config_requested = True
            break
        # DeepSeek-V4.1's config flattens vision_config into vision_* fields
        # (including vision_n_layers) and keeps the placeholder token id.
        if int(getattr(config, "vision_n_layers", 0) or 0) > 0:
            config_requested = True
            break
        if getattr(config, "image_token_id", None) is not None:
            config_requested = True
            break
    if config_requested:
        return True
    supports = getattr(model_config, "supports_multimodal_inputs", None)
    if supports is True:
        return True
    if supports is False:
        # A text-only model may still ship vision records in its checkpoint;
        # presence on disk alone does not make multimodal input active.
        return False
    return any(is_vision_record(name, record) for name, record in records)


def _vision_configs(model_config: Any) -> tuple[Any, ...]:
    """Distinct HF/text config objects that may describe the vision tower."""
    configs: list[Any] = []
    for config in (
        getattr(model_config, "hf_config", None),
        _text_config(model_config),
    ):
        if config is not None and all(config is not seen for seen in configs):
            configs.append(config)
    return tuple(configs)


def _vision_tp_error(model_config: Any, parallel_config: Any) -> str | None:
    """Return why active-vision TP is unsupported, or None for the adapted layout.

    The adapted path is DeepSeek-V4.1 vision on unmodified vLLM's
    TP-sharded ViT/aligner linears in the default ``weights`` encoder mode
    with a head count divisible by TP.  Other models and the data-parallel
    encoder mode (which replicates the full tower on every rank) stay guarded
    until validated.
    """
    tp_size = _tp_size(parallel_config)
    if tp_size == 1:
        return None
    vision_config = None
    for config in _vision_configs(model_config):
        if int(getattr(config, "vision_n_layers", 0) or 0) > 0:
            vision_config = config
            break
    if vision_config is None:
        return "no adapted vision tower configuration was found"
    model_type = str(getattr(vision_config, "model_type", "") or "")
    if not model_type.startswith("deepseek_v41"):
        return f"vision model type {model_type!r} has no adapted TP loader"
    mm_config = getattr(model_config, "multimodal_config", None)
    encoder_mode = (
        getattr(mm_config, "mm_encoder_tp_mode", "weights")
        if mm_config is not None
        else "weights"
    )
    if encoder_mode != "weights":
        return (
            "only --mm-encoder-tp-mode weights is adapted; "
            f"got {encoder_mode!r}"
        )
    heads = int(getattr(vision_config, "vision_n_heads", 0) or 0)
    if heads <= 0 or heads % tp_size:
        return (
            f"vision_n_heads={heads} is not divisible by tensor_parallel_size={tp_size}"
        )
    if tp_size not in (2, 4):
        return f"active vision TP={tp_size} is not supported; use TP=2 or 4"
    return None


def validate_vision_tp(
    model_config: Any,
    parallel_config: Any = None,
    records: Iterable[tuple[str, Mapping[str, Any]]] = (),
) -> None:
    """Reject unsupported active vision/aligner processing under TP."""
    if _tp_size(parallel_config) == 1 or not vision_requested(model_config, records):
        return
    reason = _vision_tp_error(model_config, parallel_config)
    if reason is None:
        return
    raise NotImplementedError(
        "active vision/aligner processing with tensor parallelism is not supported yet: "
        f"{reason}; use text-only input limits with MM embeddings disabled or "
        "tensor_parallel_size=1"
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

    # vLLM adapts the draft config before verifying draft TP and creating
    # draft_parallel_config.  At that point an unset draft TP inherits target TP.
    draft_parallel = getattr(spec, "draft_parallel_config", None)
    draft_tp = _tp_size(draft_parallel) if draft_parallel is not None else int(
        getattr(spec, "draft_tensor_parallel_size", target_tp) or target_tp
    )
    if draft_tp not in (1, target_tp):
        raise ValueError(
            f"draft_tensor_parallel_size={draft_tp} must be 1 or target tensor_parallel_size={target_tp}"
        )
    if fitq_draft and draft_tp == 4:
        raise NotImplementedError(
            "separate FITQ DSpark drafts at TP=4 are not supported yet: packed "
            "shared-expert output shards can cross 128-wide tile/rotation boundaries; "
            "set draft_tensor_parallel_size=1 or use TP=2"
        )
    if draft_parallel is not None and int(getattr(draft_parallel, "pipeline_parallel_size", 1)) != 1:
        raise ValueError("a DSpark draft must run whole on one pipeline stage")

    if not separate:
        raise NotImplementedError(
            "in-checkpoint DSpark draft loading with TP > 1 is not supported; "
            "use a separate native safetensors draft"
        )
    target_model_config = getattr(spec, "target_model_config", None)
    if vision_requested(target_model_config):
        reason = _vision_tp_error(target_model_config, target_parallel)
        if reason is not None:
            raise NotImplementedError(
                "active vision/aligner input with DSpark TP > 1 is not supported: "
                f"{reason}; use text-only input limits with MM embeddings disabled"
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
    "is_vision_record",
    "validate_vision_tp",
    "vision_requested",
]
