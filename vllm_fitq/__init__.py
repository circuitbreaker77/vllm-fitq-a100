"""FITQ 1.0 weights for stock vLLM. Entry point `vllm.general_plugins: fitq`."""
_done = False


def register() -> None:
    """Register `--quantization fitq` and `--load-format fitq` (idempotent)."""
    global _done
    if _done:
        return
    _done = True
    from vllm.model_executor.layers.quantization import register_quantization_config
    from vllm.model_executor.model_loader import register_model_loader
    from vllm.model_executor.models import ModelRegistry

    from .loader import FitqModelLoader
    from .quant import FitqConfig

    register_quantization_config("fitq")(FitqConfig)
    register_model_loader("fitq")(FitqModelLoader)
    # Same behaviour as vLLM's class except where dflash2.py says so. Given as a string, so nothing is imported until it is used.
    ModelRegistry.register_model("DFlash2DraftModel", "vllm_fitq.dflash2:FitqDFlash2ForCausalLM")
