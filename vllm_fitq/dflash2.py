"""DFlash2 drafters: what their authors' reference code does and vLLM's generic model does not.

- `selector_softcap_mode: after_correction` in the drafter's config: the soft cap goes on the sum of a candidate's logit and the
  selector's correction, not on the logit alone.
- An Inkling 2 target: the drafter's `target_layer_ids` already count layer visits the way vLLM's Inkling does (state before that
  visit, the last one being the final norm's output), so vLLM's usual +1 must not be applied.
- A Mistral 5 target: see expose_states() and drafter_layers() in mistral5.py.

Reference: sglang_inkling_dflash2.py in incoai/Inkling-2-Mini-DFlash2. Other DFlash2 drafters behave exactly as in vLLM.
"""
import os

import torch
from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM, DFlash2Qwen3Model
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator


def for_inkling(spec) -> bool:
    return getattr(spec.target_model_config.hf_config, "model_type", "").startswith("inkling2")


class FitqDFlash2Config(DFlash2SpeculatorConfig):
    speculator_class = "vllm_fitq.dflash2.FitqDFlash2Speculator"

    @classmethod
    def adapt_draft_model_config(cls, spec):
        draft = spec.draft_model_config.hf_config
        if for_inkling(spec):
            draft.eagle_aux_hidden_state_layer_ids = list(draft.dflash_config["target_layer_ids"])
        text = spec.target_model_config.hf_text_config
        if getattr(text, "model_type", "") == "mistral5":
            from .mistral5 import drafter_layers

            draft.eagle_aux_hidden_state_layer_ids = drafter_layers(draft.dflash_config, text.hybrid_layer_pattern)
        super().adapt_draft_model_config(spec)


class FitqDFlash2Speculator(DFlash2Speculator):
    def load_draft_model(self, target_model, target_attn_layer_names):
        model = super().load_draft_model(target_model, target_attn_layer_names)
        if for_inkling(self.vllm_config.speculative_config) and os.environ.get("FITQ_DRAFT_EMBED") != "raw":
            model.model.embed_norm = target_model.model.embed_norm
        return model

    def _score_candidates(self, candidate_ids, unary_logits, hidden_states):
        scores = super()._score_candidates(candidate_ids, unary_logits, hidden_states)
        cap = self.model.late_cap
        return cap * torch.tanh(scores / cap) if cap else scores


class FitqDFlash2Model(DFlash2Qwen3Model):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.embed_norm = None  # Inkling normalizes its token embeddings; set by the speculator

    def embed_input_ids(self, input_ids):
        x = super().embed_input_ids(input_ids)
        return x if self.embed_norm is None else self.embed_norm(x)


class FitqDFlash2ForCausalLM(DFlash2Qwen3ForCausalLM):
    speculator_config_class = FitqDFlash2Config
    model_cls = FitqDFlash2Model

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        mode = self.config.dflash_config.get("selector_softcap_mode", "before_correction")
        if mode not in ("before_correction", "after_correction"):
            raise ValueError(f"unknown selector_softcap_mode {mode!r}")
        self.late_cap = None
        if mode == "after_correction":
            self.late_cap, self.candidate_logits_processor.soft_cap = self.candidate_logits_processor.soft_cap, None
