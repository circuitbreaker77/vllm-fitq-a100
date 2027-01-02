# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""DeepSeek-V4.1 vision/aligner loading for the FITQ loader.

The vision tower and aligner are ordinary unquantized vLLM linears
(``quant_config=None``); the FITQ file stores their weights as ``int8row`` or
``exact`` records.  This module plans and applies per-rank local slices before
decoding, so a TP rank reads and materializes only the part vLLM's own weight
loader would keep, and skips the tower entirely on pipeline stages that do not
hold it.  Unknown modules or shapes return no plan and stay on the model's
``load_weights`` path.  Module and sharding conventions follow vLLM's
DeepSeek-V4 vision tower (``vllm/models/deepseek_v4/common/vision.py``,
Apache-2.0, Copyright contributors to the vLLM project); the shard planner
here is independent.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .fitqfile import DTYPES, FitqFile
from .tp_guards import is_vision_record

DEFAULT_DECODE_ROWS = 4096


@dataclass(frozen=True)
class VisionShard:
    """Local source slice of one full tensor.

    ``row_ranges`` is a tuple of half-open row ranges concatenated in order
    (QKV q/k/v and merged gate/up layouts are not contiguous). ``col_range``
    is a half-open column range for row-parallel weights.  Both None means
    the record is used at full size.
    """

    row_ranges: tuple[tuple[int, int], ...] | None = None
    col_range: tuple[int, int] | None = None


def _tp_rank_size(module) -> tuple[int, int]:
    tp_size = int(getattr(module, "tp_size", 1) or 1)
    tp_rank = int(getattr(module, "tp_rank", 0) or 0)
    return tp_size, tp_rank


def _is_qkv(module) -> bool:
    return tuple(getattr(module, "shard_ids", ()) or ()) == ("q", "k", "v") or (
        type(module).__name__ == "QKVParallelLinear"
    )


def _is_merged_column(module) -> bool:
    shard_ids = getattr(module, "shard_ids", None)
    return (
        type(module).__name__ == "MergedColumnParallelLinear"
        or (
            isinstance(shard_ids, tuple)
            and bool(shard_ids)
            and all(isinstance(value, int) for value in shard_ids)
            and hasattr(module, "output_sizes")
        )
    )


def _is_column(module) -> bool:
    if _is_qkv(module) or _is_merged_column(module):
        return False
    return type(module).__name__ == "ColumnParallelLinear" or (
        hasattr(module, "gather_output") and not hasattr(module, "input_is_parallel")
    )


def _is_row(module) -> bool:
    return type(module).__name__ == "RowParallelLinear" or (
        hasattr(module, "input_is_parallel")
        and hasattr(module, "input_size_per_partition")
    )


def plan_vision_shard(
    module, param_name: str, record_shape, param_shape
) -> VisionShard | None:
    """Plan how to slice one record into the local parameter.

    Returns ``None`` when the module/shape is not a handled case; callers then
    leave the record for vLLM's normal weight loader.
    """
    record_shape = tuple(int(value) for value in record_shape)
    param_shape = tuple(int(value) for value in param_shape)
    if not record_shape or len(param_shape) not in (1, 2):
        return None
    tp_size, tp_rank = _tp_rank_size(module)
    if tp_size < 1 or not 0 <= tp_rank < tp_size:
        return None
    if tp_size == 1 and record_shape == param_shape:
        return VisionShard()

    if _is_qkv(module):
        total_heads = int(getattr(module, "total_num_heads", 0) or 0)
        total_kv = int(
            getattr(module, "total_num_kv_heads", None) or total_heads
        )
        head_size = int(getattr(module, "head_size", 0) or 0)
        v_head_size = int(getattr(module, "v_head_size", None) or head_size)
        replicas = int(getattr(module, "num_kv_head_replicas", 1) or 1)
        if (
            total_heads <= 0
            or total_kv <= 0
            or head_size <= 0
            or v_head_size <= 0
            or replicas != 1
            or total_heads % tp_size
            or total_kv % tp_size
        ):
            return None
        q_full = total_heads * head_size
        k_full = total_kv * head_size
        v_full = total_kv * v_head_size
        full_rows = q_full + k_full + v_full
        if record_shape[0] != full_rows:
            return None
        if len(param_shape) == 2:
            if record_shape[1] != param_shape[1]:
                return None
        elif len(param_shape) != 1:
            return None
        local_q = (total_heads // tp_size) * head_size
        local_k = (total_kv // tp_size) * head_size
        local_v = (total_kv // tp_size) * v_head_size
        local_rows = local_q + local_k + local_v
        if param_shape[0] != local_rows:
            return None
        ranges = (
            (tp_rank * local_q, (tp_rank + 1) * local_q),
            (q_full + tp_rank * local_k, q_full + (tp_rank + 1) * local_k),
            (
                q_full + k_full + tp_rank * local_v,
                q_full + k_full + (tp_rank + 1) * local_v,
            ),
        )
        return VisionShard(row_ranges=ranges)

    if _is_merged_column(module):
        if int(getattr(module, "padding_size", 0) or 0):
            return None
        output_sizes = list(getattr(module, "output_sizes", ()) or ())
        if not output_sizes or any(
            not isinstance(size, int) or size <= 0 for size in output_sizes
        ):
            return None
        if len(getattr(module, "shard_ids", ()) or ()) != len(output_sizes):
            return None
        if any(size % tp_size for size in output_sizes):
            return None
        full_rows = sum(output_sizes)
        if record_shape[0] != full_rows:
            return None
        if len(param_shape) == 2:
            if record_shape[1] != param_shape[1]:
                return None
        elif len(param_shape) != 1:
            return None
        local_rows = sum(size // tp_size for size in output_sizes)
        if param_shape[0] != local_rows:
            return None
        ranges: list[tuple[int, int]] = []
        offset = 0
        for size in output_sizes:
            local = size // tp_size
            start = offset + tp_rank * local
            ranges.append((start, start + local))
            offset += size
        return VisionShard(row_ranges=tuple(ranges))

    if _is_column(module):
        if len(param_shape) == 2 and record_shape[1] != param_shape[1]:
            return None
        if param_shape[0] * tp_size != record_shape[0]:
            return None
        local_rows = int(
            getattr(module, "output_size_per_partition", param_shape[0]) or param_shape[0]
        )
        if local_rows != param_shape[0]:
            return None
        start = tp_rank * local_rows
        return VisionShard(row_ranges=((start, start + local_rows),))

    if _is_row(module):
        if len(param_shape) == 1:
            # Row-parallel biases are replicated, not sharded.
            return VisionShard() if record_shape == param_shape else None
        if len(param_shape) != 2 or record_shape[0] != param_shape[0]:
            return None
        if param_shape[1] * tp_size != record_shape[1]:
            return None
        local_cols = int(
            getattr(module, "input_size_per_partition", param_shape[1])
            or param_shape[1]
        )
        if local_cols != param_shape[1]:
            return None
        start = tp_rank * local_cols
        return VisionShard(col_range=(start, start + local_cols))

    if record_shape == param_shape:
        return VisionShard()
    return None


def _apply_plan(tensor: torch.Tensor, plan: VisionShard) -> torch.Tensor:
    if plan.row_ranges is not None:
        if len(plan.row_ranges) == 1:
            start, end = plan.row_ranges[0]
            tensor = tensor[start:end]
        else:
            tensor = torch.cat(
                [tensor[start:end] for start, end in plan.row_ranges], dim=0
            )
    if plan.col_range is not None:
        if tensor.ndim != 2:
            raise ValueError("column sharding needs a 2-D record")
        start, end = plan.col_range
        tensor = tensor[:, start:end]
    return tensor


def _decode_int8row(
    data: torch.Tensor,
    scales: torch.Tensor,
    *,
    chunk_rows: int = DEFAULT_DECODE_ROWS,
) -> torch.Tensor:
    """Decode int8 rows in bounded chunks, matching FitqFile.plain bit-for-bit."""
    rows, cols = data.shape
    out = torch.empty((rows, cols), dtype=torch.bfloat16)
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        values = (
            (data[start:end].to(torch.float32) - 128.0)
            * scales[start:end].to(torch.float32).unsqueeze(-1)
        )
        out[start:end] = values.to(torch.bfloat16)
    return out


def _read_vision_tensor(
    file: FitqFile, name: str, record: dict, plan: VisionShard
) -> torch.Tensor:
    shape = tuple(int(value) for value in record["shape"])
    kind = record.get("kind")
    if kind == "int8row":
        if len(shape) != 2:
            raise ValueError(f"{name}: int8row vision weight must be 2-D, got {shape}")
        data = file.record_part(name, record, "u8", torch.uint8, shape)
        scales = file.part(name, "scale", torch.float16, (shape[0],))
        if plan.row_ranges is not None:
            if len(plan.row_ranges) == 1:
                start, end = plan.row_ranges[0]
                data = data[start:end]
                scales = scales[start:end]
            else:
                data = torch.cat(
                    [data[start:end] for start, end in plan.row_ranges], dim=0
                )
                scales = torch.cat(
                    [scales[start:end] for start, end in plan.row_ranges], dim=0
                )
        if plan.col_range is not None:
            start, end = plan.col_range
            data = data[:, start:end]
        return _decode_int8row(data, scales)
    if kind == "exact":
        dtype = DTYPES.get(str(record.get("dtype")))
        if dtype is None:
            raise ValueError(f"{name}: unknown exact dtype {record.get('dtype')!r}")
        tensor = file.part(name, "data", dtype, shape)
        return _apply_plan(tensor, plan)
    raise ValueError(f"{name}: unsupported vision weight kind {kind!r}")


def load_vision_parameter(
    file: FitqFile, name: str, record: dict, param: torch.Tensor, plan: VisionShard
) -> None:
    """Decode only the local shard and copy it into ``param`` with its dtype."""
    tensor = _read_vision_tensor(file, name, record, plan)
    if tuple(tensor.shape) != tuple(param.shape):
        raise ValueError(
            f"{name}: local vision tensor {tuple(tensor.shape)} does not match "
            f"parameter {tuple(param.shape)}"
        )
    with torch.no_grad():
        param.data.copy_(tensor.to(device=param.device, dtype=param.dtype))


def load_vision_records(file: FitqFile, direct: list[tuple[str, dict, torch.Tensor, VisionShard]]) -> set[str]:
    loaded: set[str] = set()
    for name, record, param, plan in direct:
        load_vision_parameter(file, name, record, param, plan)
        loaded.add(name)
    return loaded


def is_deepseek_v41_vision_model(model_config) -> bool:
    """Whether this model has DS V4.1's flattened vision tower config."""
    hf_config = getattr(model_config, "hf_config", None)
    configs = [hf_config]
    get_text = getattr(hf_config, "get_text_config", None)
    if callable(get_text):
        text = get_text()
        if text is not None and all(text is not seen for seen in configs):
            configs.append(text)
    for config in configs:
        if config is None:
            continue
        model_type = str(getattr(config, "model_type", "") or "")
        if model_type.startswith("deepseek_v41") and int(
            getattr(config, "vision_n_layers", 0) or 0
        ) > 0:
            return True
    return False


def plan_vision_records(
    model, model_config, records: dict[str, dict]
) -> tuple[list[tuple[str, dict, torch.Tensor, VisionShard]], set[str]]:
    """Split DS V4.1 vision records into direct local loads and absent skips.

    Returns ``(direct, skipped)``.  ``direct`` entries carry the full record,
    live parameter and shard plan.  ``skipped`` records have no live target on
    this card (a later PP stage or a text-only/stubbed tower).  Records whose
    module/shape cannot be planned are left in ``records`` for vLLM's normal
    loader path.
    """
    if not is_deepseek_v41_vision_model(model_config):
        return [], set()
    vision_names = {name for name, record in records.items() if is_vision_record(name, record)}
    if not vision_names:
        return [], set()
    params = dict(model.named_parameters())
    live = {name for name, param in params.items() if not param.is_meta}
    tower_live = any(
        name.startswith(("vision.", "aligner.")) for name in live
    )
    modules = dict(model.named_modules())
    direct: list[tuple[str, dict, torch.Tensor, VisionShard]] = []
    skipped: set[str] = set()
    for name in sorted(vision_names):
        record = records[name]
        param = params.get(name)
        if param is None or param.is_meta:
            if not tower_live:
                skipped.add(name)
            continue
        parent = name.rpartition(".")[0]
        module = model if not parent else modules.get(parent)
        if module is None:
            if not tower_live:
                skipped.add(name)
            continue
        plan = plan_vision_shard(module, name, record["shape"], param.shape)
        if plan is None:
            if not tower_live:
                skipped.add(name)
            continue
        direct.append((name, record, param, plan))
    return direct, skipped
