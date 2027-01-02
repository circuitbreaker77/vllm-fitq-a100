# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""Model loader: FITQ matrices go straight into their layers, everything else through the model's own mapper."""
import re
import time

import torch
from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from vllm.model_executor.models.utils import PPMissingLayer

from .drafter_copy import DrafterCopy, drafter_records, of_drafter
from .fitqfile import FitqFile
from .quant import MATRIX, FitqConfig, FitqEmbeddingMethod, FitqLinearMethod, FitqMoEMethod
from .tp_guards import validate_draft_loader_tp, validate_vision_tp
from .vision import (
    is_deepseek_v41_vision_model,
    load_vision_records,
    plan_vision_records,
)

logger = init_logger("vllm.fitq")


def layers_elsewhere(model) -> set[int]:
    """Decoder layers that vLLM placed on another card (--pipeline-parallel-size): here they are empty placeholders."""
    found = set()
    for name, module in model.named_modules():
        m = re.search(r"(?:^|\.)layers\.(\d+)$", name)
        if m and isinstance(module, PPMissingLayer) and not re.search("vision|visual|audio", name):
            found.add(int(m[1]))
    return found


class FitqModelLoader(BaseModelLoader):
    def download_model(self, model_config):
        FitqFile(model_config.model)  # local folders only; raises if there is no usable .fitq file

    def load_unpacked(self, model, model_config, t0):
        """A separate drafter: small, and vLLM reads its matrices directly, so all of it becomes ordinary bf16 weights."""
        file = FitqFile(model_config.model)
        parallel = getattr(get_current_vllm_config(), "parallel_config", None)
        runner_type = getattr(model_config, "runner_type", None) or getattr(model_config, "runner", None)
        if runner_type != "draft":  # drafters are text-only; the target guard covers active vision
            validate_vision_tp(model_config, parallel, file.tensors.items())
        validate_draft_loader_tp(model_config, parallel, drafter=runner_type == "draft", unpacked=True)
        records = {n: r for n, r in file.tensors.items() if r["kind"] != "signs"}
        if any(r.get("role") != "drafter" for r in records.values()):  # not a drafter's own file, but an unquantized drafter in its model's file (DeepSeek V4.1, some of Qwen4)
            records = {n: r for n, r in records.items() if of_drafter(r)}
            active = isinstance(get_current_vllm_config().quant_config, FitqConfig)  # else it is the model itself, started without the option
            if not records or getattr(model, "has_own_lm_head", True) and not active:
                raise ValueError("no layer uses FITQ weights; start vLLM with --quantization fitq")
            if any(r["kind"] in MATRIX for r in records.values()):
                raise NotImplementedError("drafting layers stored as FITQ matrices need FITQ layers in vLLM's drafter")
        # vLLM does not report which parameters it filled, so mark them all and look for the mark afterwards.
        params = {n: p for n, p in model.named_parameters() if p.is_floating_point()}
        for p in params.values():
            p.data.fill_(float("nan"))
        device = next(iter(params.values())).device
        copy = DrafterCopy.find(file) if drafter_records(file) else None
        if copy is not None:
            model.load_weights(copy.read(device))
        else:
            with file.reading(records):
                model.load_weights((n, file.plain(n, device)) for n in records)
        # The head and embedding are the main model's; the mask token has its own embedding only if the drafter ships one.
        optional = ("embed_tokens", "lm_head", "mask_embedding")
        absent = [n for n, p in params.items() if not any(o in n for o in optional) and p.data.isnan().any()]
        if absent:
            raise ValueError(f"{len(absent)} drafter parameters were not in the file, e.g. {absent[:6]}")
        for n, p in params.items():
            if "mask_embedding" in n and p.data.isnan().any():
                p.data.zero_()  # not shipped: vLLM's own initial value
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        logger.info("FITQ: drafter, %d tensors %s in %.1f s", len(records), f"read from {copy.path}" if copy else "unpacked", time.perf_counter() - t0)

    def load_weights(self, model, model_config):
        t0, used, file, own, layers = time.perf_counter(), set(), None, set(), []
        for prefix, module in model.named_modules():
            method = getattr(module, "quant_method", None)
            if isinstance(method, (FitqLinearMethod, FitqMoEMethod, FitqEmbeddingMethod)) or type(method).__name__ == "FitqRowTable":
                layers.append((method, module))
                file = method.file
                used.update(method.names)
                own.update(f"{prefix}.{n}" for n, _ in module.named_parameters())
        if file is None:
            return self.load_unpacked(model, model_config, t0)
        vllm_config = get_current_vllm_config()
        parallel = getattr(vllm_config, "parallel_config", None)
        config = getattr(vllm_config, "quant_config", None)
        # One file can hold the model and its drafting layers; each is loaded by its own vLLM model.
        # A drafter may also build an output head and embedding; vLLM replaces them with the model's own afterwards.
        shared = {file.names["head"], file.names["embedding"]}
        roles = {of_drafter(file.tensors[n]) for n in used - shared}
        if len(roles) != 1:
            raise ValueError("one vLLM model claims both decoder and drafting matrices")
        drafter = roles.pop()
        if not drafter:  # drafters are text-only; the target guard covers active vision
            validate_vision_tp(model_config, parallel, file.tensors.items())
        # A separate FITQ draft file has no decoder-layer records; an
        # in-checkpoint draft shares the target file that does.  Do not rely on
        # the current vllm config here: draft weight loading runs outside the
        # draft model's set_current_vllm_config scope.
        layers_prefix = file.names.get("layers", "layers.")
        has_layers = any(
            n.startswith(layers_prefix) and r.get("kind") != "signs"
            for n, r in file.tensors.items()
        )
        validate_draft_loader_tp(
            model_config, parallel, drafter=drafter, unpacked=False,
            separate_fitq_draft=bool(drafter and not has_layers),
        )
        mine = {n: r for n, r in file.tensors.items() if of_drafter(r) == drafter and r["kind"] != "signs"}
        table = file.names["embedding"]
        if drafter and getattr(model, "has_own_embed_tokens", False) and table not in mine:  # the model's own table is on another card
            mine[table] = file.tensors[table]
        away, start = layers_elsewhere(model), file.names["layers"]
        numbers = {n: int(n[len(start):].split(".")[0]) for n in file.tensors if n.startswith(start)}
        to_model = getattr(config, "model_layer", int)  # a file may number its layers in another way than vLLM
        away_in_file = {n for n in numbers.values() if to_model(n) in away}
        skipped = {n for n in mine if numbers.get(n) in away_in_file}
        if skipped & used:
            raise ValueError(f"matrices of another card's layers were loaded here, e.g. {sorted(skipped & used)[:4]}")
        if away:  # the embedding is on the first card, the head on the last
            kinds = {type(m) for m in model.modules()}
            skipped |= {file.names["head"]} if not any(issubclass(t, ParallelLMHead) for t in kinds) else set()
            only_embedding = lambda t: issubclass(t, VocabParallelEmbedding) and not issubclass(t, ParallelLMHead)
            skipped |= {file.names["embedding"]} if not any(map(only_embedding, kinds)) else set()
        # Engram tables are served by the Engram lookup adapter; they are not model parameters.
        tables = {
            n for n, r in mine.items()
            if r.get("role") == "table" or (".engram." in n and r.get("kind") in ("int8row", "packedrow"))
        }
        if tables & used:
            raise ValueError(f"Engram table records were attached to a quant method: {sorted(tables & used)[:4]}")
        skipped |= tables
        mine = {n: r for n, r in mine.items() if n not in skipped}
        # DeepSeek-V4.1 vision/aligner: load only the local TP slice on the PP
        # stage that actually built the tower; skip the records elsewhere.
        direct_vision = []
        if not drafter and is_deepseek_v41_vision_model(model_config):
            direct_vision, skipped_vision = plan_vision_records(model, model_config, mine)
            if skipped_vision:
                mine = {n: r for n, r in mine.items() if n not in skipped_vision}
                logger.info(
                    "FITQ: skipped %d vision/aligner records with no live tower on this card",
                    len(skipped_vision),
                )
            if direct_vision:
                direct_names = {name for name, _, _, _ in direct_vision}
                mine = {n: r for n, r in mine.items() if n not in direct_names}
        # Some layers are unquantized in vLLM whatever the config says: unpack those, and the head if it is one of them.
        unpacked = [n for n, r in mine.items() if r["kind"] in MATRIX and n not in used and not (drafter and n in shared)]
        wrong = [n for n in unpacked if n not in shared and not config.may_unpack(n)]
        if wrong:
            raise ValueError(f"{len(wrong)} FITQ matrices have no layer in this model, e.g. {wrong[:4]}")
        # Parts that vLLM placed on another card or switched off are empty placeholders ("meta"): nothing to load there.
        stubs = {n for n, p in model.named_parameters() if p.is_meta}
        device = next(p.device for p in model.parameters() if not p.is_meta)
        plain = [n for n, r in mine.items() if r["kind"] not in MATRIX and n not in used] + unpacked
        # All names are settled: only now read the weights, which can take minutes.
        # Most models report what they loaded. Mark the parameters for those that don't (vLLM's Pixtral-style image models).
        marked = {n: p for n, p in model.named_parameters() if n not in own | stubs and p.is_floating_point()}
        for p in marked.values():
            p.data.fill_(float("nan"))
        # TP methods read only their local tiles; prefetching whole records here would read every rank's full model.
        order = [n for method, module in layers if not hasattr(module, "bind") and getattr(method, "tp_size", 1) == 1
                 and not isinstance(method, FitqEmbeddingMethod)
                 for n in method.names]  # `bind`: a table that stays on the SSD
        logger.info("FITQ: loading the weights")
        with file.reading(order + plain, lambda done, total: logger.info("FITQ: %.0f of %.0f GiB loaded", done / 2**30, total / 2**30)):
            for method, module in layers:
                method.load(module)
            loaded = model.load_weights((n, file.plain(n, device)) for n in plain)
            loaded_vision = load_vision_records(file, direct_vision)
        if loaded is None:
            loaded = {n for n, p in marked.items() if not p.data.isnan().any()}
        loaded = set(loaded) | loaded_vision
        absent = {n for n, _ in model.named_parameters()} - own - set(loaded) - stubs
        if drafter:
            absent = {n for n in absent if ("embed_tokens" not in n or table in mine) and "lm_head" not in n}
        if absent:
            raise ValueError(f"{len(absent)} parameters were not in the file, e.g. {sorted(absent)[:6]}")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if away:
            logger.info("FITQ: layers %d-%d are on another card, %d tensors left to it", min(away), max(away), len(skipped))
        if config.edit is not None and not drafter:
            logger.info("FITQ: %d matrices edited with %s", config.edit.install(model, config, away_in_file), config.edit.path)
        if direct_vision:
            logger.info("FITQ: %d vision/aligner tensors loaded as local TP shards", len(direct_vision))
        logger.info("FITQ: %d matrices and %d plain tensors (%d unpacked) loaded in %.1f s", len(used), len(plain), len(unpacked), time.perf_counter() - t0)
