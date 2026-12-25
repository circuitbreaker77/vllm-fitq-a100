"""Inkling 2. vLLM's model brings its own expert layer and accepts only its own quantization config, so both are replaced here.

Only the experts run on FITQ kernels. The attention matrices are small and are unpacked: vLLM multiplies parts of them directly.
"""
from types import SimpleNamespace

import torch
from torch import nn
from vllm.config import get_current_vllm_config
from vllm.models.inkling2.nvidia import model as inkling_model
from vllm.models.inkling2.nvidia import moe as inkling_moe
from vllm.models.inkling2.quant_config import Inkling2QuantConfig

from .quant import FitqConfig, FitqMoEMethod


class FitqInklingConfig(FitqConfig, Inkling2QuantConfig):
    """FitqConfig.maybe_update_config() turns itself into this class for Inkling models."""

    def is_mxfp8_layer(self, layer_id: int) -> bool:
        return False

    def may_unpack(self, name: str) -> bool:
        return ".attn." in name or super().may_unpack(name)

    def _install_table(self):
        inkling_model.Inkling2MoE = FitqInklingMoE


class FitqInklingExperts(nn.Module):
    supports_lora = False
    sm100 = sm120 = False  # take the path that hands over plain expert ids and weights

    def __init__(self, config, file, base: str):
        super().__init__()
        self.topk, self.apply_router_weight_on_input = config.num_experts_per_tok, False
        moe = SimpleNamespace(moe_parallel_config=SimpleNamespace(tp_size=1, ep_size=1), has_bias=False, swiglu_limit=None,
                              activation=SimpleNamespace(value="silu"), num_experts=config.n_routed_experts)
        if inkling_moe.get_tensor_model_parallel_world_size() != 1:
            raise NotImplementedError("vllm-fitq does not support --tensor-parallel-size")
        self.quant_method = FitqMoEMethod(file, base, moe)
        caps = float(config.mlp_gate_softcap), float(config.mlp_up_softcap)
        if min(caps) > 0:
            self.quant_method.act = ("silu_softcap", *caps)
        elif max(caps) > 0:
            raise NotImplementedError(f"{base}: only one of the gate and up soft caps is set")
        self.quant_method.create_weights(self, config.n_routed_experts, config.hidden_size, config.intermediate_size, torch.bfloat16)
        self.register_buffer("expert_bounds", torch.tensor([0, config.n_routed_experts], dtype=torch.int32), persistent=False)

    def forward(self, x, routing, quantized, plan, reduce=True, push=None):
        if push is not None:
            raise NotImplementedError("FITQ Inkling experts do not support sequence parallelism")
        ids, weights, _ = routing
        out = self.quant_method.apply(self, x, weights.view_as(ids), ids, None, None)
        if reduce:
            return out
        # The caller sums the rows listed per token: ours are summed already, so list one each.
        rows = torch.full_like(ids, -1)
        rows[:, 0] = torch.arange(x.shape[0], dtype=ids.dtype, device=ids.device)
        return out, rows.flatten()


class FitqInklingMoE(inkling_moe.Inkling2MoE):
    def __init__(self, config, quant_format, visit_ids=(0,), *prefix):  # older vLLM versions pass no prefix
        quant = get_current_vllm_config().quant_config
        if not isinstance(quant, FitqInklingConfig):
            super().__init__(config, quant_format, visit_ids, *prefix)
            return
        nn.Module.__init__(self)
        self.use_sequence_parallel = False  # vLLM's warmup looks at it
        layer = next(i for i in range(config.num_hidden_layers) if config.layer_visit_ids(i) == list(visit_ids))
        names = quant.file.names
        self.gate = inkling_moe.Inkling2Gate(config)
        self.experts = FitqInklingExperts(config, quant.file, f"{names['layers']}{layer}.{names['experts']}")
        self.routing_captures = nn.ModuleList(inkling_moe.Inkling2RoutingCapture(v) for v in visit_ids)
        self.register_buffer("all_experts", torch.tensor([0, config.n_routed_experts], dtype=torch.int32), persistent=False)
