# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""FITQ 1.0 and 2.0 weights for stock vLLM. Entry point `vllm.general_plugins: fitq`."""
import os

_done = False


def register() -> None:
    """Register `--quantization fitq` and `--load-format fitq` (idempotent)."""
    global _done
    if _done:
        return
    try:
        from vllm.model_executor.layers.quantization import register_quantization_config
        from vllm.model_executor.model_loader import register_model_loader
        from vllm.model_executor.models import ModelRegistry
        from vllm.transformers_utils.config import HFConfigParser, MistralConfigParser, register_config_parser

        from .loader import FitqModelLoader
        from .quant import FitqConfig

        class AnyConfigParser(HFConfigParser):
            """--config-format fitq: Mistral's params.json if the folder has one, else config.json. With --config-format mistral, a drafter
            would need a params.json too, because it inherits the option."""

            def parse(self, model, *args, **kwargs):
                native = os.path.exists(os.path.join(str(model), "params.json"))
                if not native:
                    return super().parse(model, *args, **kwargs)
                raw, config = MistralConfigParser().parse(model, *args, **kwargs)
                # "float32" is only allowed for an unquantized output head. Ours sums in fp32 and stores bf16.
                for part in (config, config.get_text_config()):
                    part.head_dtype = "model"
                return raw, config

        register_config_parser("fitq")(AnyConfigParser)
        register_quantization_config("fitq")(FitqConfig)
        register_model_loader("fitq")(FitqModelLoader)
        # Same behaviour as vLLM's class except where dflash2.py says so. Given as a string, so nothing is imported until it is used.
        ModelRegistry.register_model("DFlash2DraftModel", "vllm_fitq.dflash2:FitqDFlash2ForCausalLM")
        # The same, except that they can be split over cards (glm5next.py).
        for name in ("Glm5NextForCausalLM", "Glm5NextForConditionalGeneration"):
            ModelRegistry.register_model(name, f"vllm_fitq.glm5next:Fitq{name}")
        # The same, with what an A100 needs (hy4flash.py).
        for name in ("HYV4FlashForCausalLM", "HYV4FlashVLForConditionalGeneration"):
            ModelRegistry.register_model(name, f"vllm_fitq.hy4flash:Fitq{name}")
        from vllm.v1.worker.gpu.spec_decode import speculator_config

        speculator_config._CONFIG_BY_TARGET_MODEL_TYPE["dfly"]["hy_v4_flash"] = "vllm_fitq.hy4dfly.FitqHy4DFlyConfig"
        ModelRegistry.register_model("Mistral5MTP", "vllm_fitq.mistral5:FitqMistral5MTP")  # the same, except where mistral5.py says so
        # DeepSeek-V4.1 DSpark separate-draft compatibility (no-op for other models).
        from .dspark import install_dspark_shim

        install_dspark_shim()
    except Exception:
        # Leave the hook retryable after a partial or failed registration.
        _done = False
        raise
    _done = True
