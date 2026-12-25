"""Hy4 Flash's built-in drafter, DFly: five small unquantized layers that read the model's own cache and write a block of guesses at once.

vLLM's code for it is used as it is, except:
- vLLM knows which quantized targets it accepts, and FITQ is not among them. The drafter itself is unquantized.
- Its attention is FlashMLA with a sink, which has no A100 kernels. SinkAttention (hy4flash.py) takes over.
- vLLM looks at the output head's weight to learn its type. A FITQ head has none under that name.

Each drafting layer shares the cache of a sparse layer of the model (25, 29, 33, 37 and 41), so these must be on the last card:
VLLM_PP_LAYER_PARTITION=11,10,4,17.
"""
import torch
from vllm.models.hy_v4.nvidia import attention
from vllm.models.hy_v4.nvidia.dfly_speculator import HYV4DFlySpeculator
from vllm.models.hy_v4_flash.dfly_config import HYV4FlashDFlySpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.eagle.utils import get_target_lm_head

from .hy4flash import SinkAttention, SinkAttentionBackend
from .sparse_mla import no_dense_workspace


class DraftAttention(SinkAttention):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # A drafting token's list: up to 2,048 rows of the model's choice, then the block's own tokens. On a short text there is a gap between the
        # two, so the list cannot be cut to the length of the text.
        self.windowed = True


class DraftAttentionBackend(SinkAttentionBackend):
    @staticmethod
    def get_name():
        return "FITQ_MLA_SPARSE_SINK_DRAFT_A100"

    @staticmethod
    def get_impl_cls():
        return DraftAttention


class FitqHy4DFlyConfig(HYV4FlashDFlySpeculatorConfig):
    """__init__.py puts it in the place of vLLM's class."""

    speculator_class = "vllm_fitq.hy4dfly.FitqHy4DFlySpeculator"

    @classmethod
    def adapt_draft_model_config(cls, spec):
        target, draft = spec.target_model_config, spec.draft_model_config
        if target.quantization != "fitq":
            return super().adapt_draft_model_config(spec)
        target.quantization = draft.quantization = None  # the drafter's stays so: its layers are ordinary bf16 ones
        try:
            super().adapt_draft_model_config(spec)
        finally:
            target.quantization = "fitq"


class FitqHy4DFlySpeculator(HYV4DFlySpeculator):
    def load_draft_model(self, target_model, target_attn_layer_names):
        language_model = target_model.get_language_model() if hasattr(target_model, "get_language_model") else target_model
        head = get_target_lm_head(target_model, language_model)
        bare = head is not None and not hasattr(head, "weight")
        stock = attention.get_attn_backend
        attention.get_attn_backend = lambda *args, **kwargs: DraftAttentionBackend  # only this drafter's layers ask here
        if bare:
            head.weight = torch.empty(0, dtype=self.dtype)
        try:
            draft = super().load_draft_model(target_model, target_attn_layer_names)
        finally:
            attention.get_attn_backend = stock
            if bare:
                del head.weight
        no_dense_workspace(draft)
        return draft
