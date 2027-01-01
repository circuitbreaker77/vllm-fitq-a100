# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""Default-off optimized unpack for the DeepSeek-V4.1 584-byte V4 KV record.

Upstream SM80 sparse-MLA (``ampere/codecs.py`` + ``ampere/sparse_mla.py``)
decodes each E4M3 pair with one PRMT, five integer bit ops, and two
``fma.rn.bf16x2`` scales (2^120 then the UE8M0 block scale).  This module
installs an equivalent codec with:

* high-byte PRMT placement (``0x1404`` / ``0x3424``) followed by ``>> 4``,
  mask and OR (four integer ops after PRMT instead of five); and
* one combined BF16x2 scale per key (``fma(ue8m0(code), 2^120, -0)``) and a
  single ``fma.rn.bf16x2`` per code pair.

The single combined scale is bit-exact for every E4M3 code and scale code
0..134 (the combined factor ``2**(code - 7)`` stays finite in BF16).  For
scale code >= 135 the combined factor overflows, so the patched codec tags
the raw scale code in the high-half-zero word and falls back to the original
two-FMA sequence; the result is bit-exact for all 256 E4M3 codes x all 256
UE8M0 scale codes (CPU proof in ``tests/test_ds_indexer_fp8_prod.py``).

The patch is installed only when ``VLLM_FITQ_DS_V4_UNPACK`` is truthy
(default off); production behaviour is unchanged otherwise.  It patches the
module globals of upstream ``sparse_mla`` (not any file on disk) and clears
its compiled-kernel cache so a fresh process/compile picks it up.
"""
from __future__ import annotations

import math
import os
import struct

_MARK = "_fitq_ds_v4_unpack_opt"
_ENV = "VLLM_FITQ_DS_V4_UNPACK"
_TRUTHY = ("1", "true", "yes", "on")


def ds_v4_unpack_enabled() -> bool:
    """Whether the optimized DS V4 CuTe unpack patch is enabled."""
    value = os.environ.get(_ENV)
    if value is None:
        return False
    return value.strip().lower() in _TRUTHY


# ---------------------------------------------------------------------------
# CPU bit-exact model (used by tests and the GPU validation script)
# ---------------------------------------------------------------------------

E4M3_SCALE_BF16 = 0x7B80  # BF16 bits of 2^120
E4M3_SCALE_BF16X2 = 0x7B807B80
NEGATIVE_ZERO_BF16X2 = 0x80008000


def bf16_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def f32_to_bf16_bits(x: float) -> int:
    if math.isnan(x):
        return 0x7FC0
    if math.isinf(x) or abs(x) > 3.4e38:
        return 0x7F80 if x > 0 else 0xFF80
    b = struct.unpack("<I", struct.pack("<f", x))[0]
    sign = b & 0x80000000
    ax = b & 0x7FFFFFFF
    if ax > 0x7F800000:
        return 0x7FC0
    lsb = (ax >> 16) & 1
    out = ((ax + 0x7FFF + lsb) >> 16) & 0xFFFF
    if out >= 0x7F80:
        out = 0x7F80
    return (sign >> 16) | out


def bf16_fma_neg0(a_bits: int, b_bits: int) -> int:
    va, vb = bf16_to_f32(a_bits), bf16_to_f32(b_bits)
    v = va * vb
    if v == 0.0:
        neg = ((a_bits >> 15) & 1) ^ ((b_bits >> 15) & 1) == 1
        return 0x8000 if neg else 0x0000
    return f32_to_bf16_bits(v)


def e4m3_value(code: int) -> float:
    exp = (code >> 3) & 0xF
    man = code & 0x7
    mag = math.ldexp(man, -9) if exp == 0 else math.ldexp(1.0 + man / 8.0, exp - 7)
    return -mag if code & 0x80 else mag


def placed_old(code: int) -> int:
    return ((code & 0x80) << 8) | ((code & 0x7F) << 4)


def placed_new(code: int) -> int:
    """High-byte PRMT placement, then shr 4 / magnitude mask / sign OR."""
    x = (code << 8) & 0xFFFF
    return ((x >> 4) & 0x07F0) | (x & 0x8000)


def ue8m0_bf16(code: int) -> int:
    return (code * 0x0080) & 0xFFFF


def ue8m0_bf16x2(code: int) -> int:
    return ue8m0_bf16(code) * 0x00010001


def combined_scale_bf16x2(code: int) -> int:
    """``fma.rn.bf16x2(ue8m0(code), 2^120, -0)`` in both halves."""
    half = bf16_fma_neg0(ue8m0_bf16(code), E4M3_SCALE_BF16)
    return (half << 16) | half


def new_scale_word(code: int) -> int:
    """Scale word passed from patched ``ue8m0_bf16x2`` to the codec.

    Codes 0..134 carry the combined BF16x2 factor; codes >=135 are tagged as
    ``0x00010000 | code`` so the codec can use the two-FMA fallback.
    """
    if code <= 134:
        return combined_scale_bf16x2(code)
    return 0x00010000 | (code & 0xFF)


def _old_half(code: int, scale_code: int) -> int:
    v1 = bf16_fma_neg0(placed_old(code), E4M3_SCALE_BF16)
    return bf16_fma_neg0(v1, ue8m0_bf16(scale_code))


def _new_half(code: int, scale_word: int) -> int:
    x = placed_new(code)
    if (scale_word >> 16) == 1:
        scale_code = scale_word & 0xFF
        v1 = bf16_fma_neg0(x, E4M3_SCALE_BF16)
        return bf16_fma_neg0(v1, ue8m0_bf16(scale_code))
    return bf16_fma_neg0(x, scale_word & 0xFFFF)


def unpack_pair_old(word: int, pair: int, scale_code: int) -> int:
    c0 = (word >> (8 * (2 * pair))) & 0xFF
    c1 = (word >> (8 * (2 * pair + 1))) & 0xFF
    return _old_half(c0, scale_code) | (_old_half(c1, scale_code) << 16)


def unpack_pair_new(word: int, pair: int, scale_code: int) -> int:
    """Model patched ``e4m3x2_bf16(word, pair, ue8m0_scale_for_v4(code))``."""
    c0 = (word >> (8 * (2 * pair))) & 0xFF
    c1 = (word >> (8 * (2 * pair + 1))) & 0xFF
    scale_word = new_scale_word(scale_code)
    return _new_half(c0, scale_word) | (_new_half(c1, scale_word) << 16)


# ---------------------------------------------------------------------------
# CuTe DSL patch
# ---------------------------------------------------------------------------


def build_cute_functions(codecs):
    """Build ``(scale_fn, unpack_fn)`` CuTe DSL functions from upstream codecs."""
    import cutlass.cute as cute
    from cutlass import Constexpr, Uint32

    @cute.jit
    def scale_for_v4(code: Uint32) -> Uint32:
        """Combined E4M3 normalisation and UE8M0 scale, or tagged raw code."""
        result = Uint32(0x00010000) | code
        if code <= Uint32(134):
            result = codecs.fma_bf16x2(
                codecs.ue8m0_bf16x2(code),
                Uint32(E4M3_SCALE_BF16X2),
                Uint32(NEGATIVE_ZERO_BF16X2),
            )
        return result

    @cute.jit
    def unpack_e4m3x2_bf16(
        word: Uint32, pair: Constexpr[int], scale: Uint32
    ) -> Uint32:
        """High-byte PRMT E4M3x2 -> BF16x2, one FMA (two-FMA fallback >=135)."""
        x = codecs.byte_perm(word, Uint32(0), 0x1404 + 0x2020 * pair)
        x = ((x >> 4) & 0x07F007F0) | (x & 0x80008000)
        result = codecs.fma_bf16x2(x, scale, Uint32(NEGATIVE_ZERO_BF16X2))
        if (scale >> 16) == Uint32(1):
            old_scale = codecs.ue8m0_bf16x2(scale & Uint32(0xFF))
            y = codecs.fma_bf16x2(
                x, Uint32(E4M3_SCALE_BF16X2), Uint32(NEGATIVE_ZERO_BF16X2)
            )
            result = codecs.fma_bf16x2(
                y, old_scale, Uint32(NEGATIVE_ZERO_BF16X2)
            )
        return result

    return scale_for_v4, unpack_e4m3x2_bf16


def _clear_kernel_cache(module) -> None:
    kernel = getattr(module, "_kernel", None)
    clear = getattr(kernel, "cache_clear", None)
    if callable(clear):
        clear()


def _install_on_module(module, scale_fn, unpack_fn) -> bool:
    """Patch ``module`` globals; rollback and raise on any failed check."""
    if getattr(module, _MARK, False):
        return True
    if not callable(getattr(module, "ue8m0_bf16x2", None)):
        raise RuntimeError(
            "DS V4 unpack patch: upstream sparse_mla.ue8m0_bf16x2 missing or not callable"
        )
    if not callable(getattr(module, "e4m3x2_bf16", None)):
        raise RuntimeError(
            "DS V4 unpack patch: upstream sparse_mla.e4m3x2_bf16 missing or not callable"
        )
    prev_scale = module.ue8m0_bf16x2
    prev_unpack = module.e4m3x2_bf16
    had_marker = hasattr(module, _MARK)
    prev_marker = getattr(module, _MARK, None)
    try:
        module.ue8m0_bf16x2 = scale_fn
        module.e4m3x2_bf16 = unpack_fn
        _clear_kernel_cache(module)
        if getattr(module, "ue8m0_bf16x2", None) is not scale_fn:
            raise RuntimeError("DS V4 unpack patch: scale function was not installed")
        if getattr(module, "e4m3x2_bf16", None) is not unpack_fn:
            raise RuntimeError("DS V4 unpack patch: unpack function was not installed")
        setattr(module, _MARK, True)
        return True
    except Exception as exc:
        try:
            module.ue8m0_bf16x2 = prev_scale
            module.e4m3x2_bf16 = prev_unpack
            _clear_kernel_cache(module)
            if had_marker:
                setattr(module, _MARK, prev_marker)
            elif hasattr(module, _MARK):
                delattr(module, _MARK)
        except Exception:
            pass
        if isinstance(exc, RuntimeError) and str(exc).startswith("DS V4 unpack patch"):
            raise
        raise RuntimeError(f"DS V4 unpack patch failed: {type(exc).__name__}: {exc}") from exc


def install_ds_v4_unpack(*, force: bool = False, module=None, functions=None) -> bool:
    """Install the optimized DS V4 unpack patch when the env gate is on.

    Returns True when installed (or already installed), False when the gate is
    off.  Raises on a changed upstream interface when the gate is on.
    """
    if not force and not ds_v4_unpack_enabled():
        return False
    if module is None:
        try:
            from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import (
                sparse_mla as module,
            )
        except Exception as exc:
            raise RuntimeError(
                "DS V4 unpack patch cannot install: upstream DeepSeek-V4.1 "
                f"Ampere sparse_mla module import failed ({type(exc).__name__}: {exc})"
            ) from exc
    if getattr(module, _MARK, False):
        return True
    if functions is None:
        if not hasattr(module, "codecs"):
            try:
                from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import (
                    codecs,
                )
            except Exception as exc:
                raise RuntimeError(
                    "DS V4 unpack patch cannot install: upstream Ampere codecs "
                    f"import failed ({type(exc).__name__}: {exc})"
                ) from exc
        else:
            codecs = module.codecs
        functions = build_cute_functions(codecs)
    scale_fn, unpack_fn = functions
    return _install_on_module(module, scale_fn, unpack_fn)


__all__ = [
    "build_cute_functions",
    "ds_v4_unpack_enabled",
    "install_ds_v4_unpack",
]
