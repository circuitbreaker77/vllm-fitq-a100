# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ value decoding from FORMAT.md alone: canonical JSON (§3.2), codes (§6), rows (§5), rotation (§7)."""
from __future__ import annotations

import math
import re
from decimal import Decimal

import numpy as np

U32 = np.uint32
U64 = np.uint64
F32 = np.float32
F64 = np.float64


# ---- §3.2 canonical JSON, encoded from the spec's wording (not via json.dumps) ----

def _enc_str(s: str) -> str:
    out = ['"']
    for ch in s:
        o = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif o in (0x08, 0x09, 0x0A, 0x0C, 0x0D):
            out.append({0x08: "\\b", 0x09: "\\t", 0x0A: "\\n", 0x0C: "\\f", 0x0D: "\\r"}[o])
        elif 0x20 <= o <= 0x7E:
            out.append(ch)
        elif o > 0xFFFF:
            o -= 0x10000
            out.append("\\u%04x\\u%04x" % (0xD800 | (o >> 10), 0xDC00 | (o & 0x3FF)))
        else:
            out.append("\\u%04x" % o)
    out.append('"')
    return "".join(out)


def _enc_real(x: float) -> str:
    if math.isnan(x) or math.isinf(x):
        raise ValueError("NaN / infinity")
    if x == 0.0:
        return "-0.0" if math.copysign(1.0, x) < 0 else "0.0"
    sign = "-" if x < 0 else ""
    _, digits, exp = Decimal(repr(abs(x))).as_tuple()
    ds = "".join(map(str, digits)).rstrip("0") or "0"
    xe = exp + len(digits)
    n = len(ds)
    if -4 < xe <= 16:
        if xe <= 0:
            body = "0." + "0" * (-xe) + ds
        elif xe >= n:
            body = ds + "0" * (xe - n) + ".0"
        else:
            body = ds[:xe] + "." + ds[xe:]
    else:
        e = xe - 1
        body = ds[0] + ("." + ds[1:] if n > 1 else "") + f"e{'-' if e < 0 else '+'}{abs(e):02d}"
    return sign + body


def canon(v) -> str:
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if type(v) is int:
        return str(v)
    if type(v) is float:
        return _enc_real(v)
    if type(v) is str:
        return _enc_str(v)
    if type(v) is list:
        return "[" + ",".join(canon(x) for x in v) + "]"
    if type(v) is dict:
        return "{" + ",".join(_enc_str(k) + ":" + canon(v[k]) for k in sorted(v)) + "}"
    raise ValueError(f"not a JSON value: {type(v)}")


# ---- §6 code types ----

class CodeType:
    def __init__(self, name, bits, V, L, kS, W, c256, *, kS_c=0, f_bits=0, is_q2=False, sc=0, delta=0):
        self.name, self.bits, self.V, self.L, self.kS, self.W, self.c256 = name, bits, V, L, kS, W, c256
        self.centre = c256 / 256.0
        self.kS_c, self.f_bits, self.is_q2, self.sc, self.delta = kS_c, f_bits, is_q2, sc, delta
        self.is_split = f_bits > 0


CODE_TYPES = {
    # §6.2: unified low-bit SyAv family (t2, t2p5, t3)
    "t2": CodeType("t2", 2, 4, 32, 8, 16, 32347),
    "t2p5": CodeType("t2p5", 2.5, 4, 32, 10, 20, 32347),
    "t3": CodeType("t3", 3, 4, 32, 12, 24, 32347),
    # §6.3: unified V=4 split-trellis family (t3p5, t4, t5, t6)
    "t3p5": CodeType("t3p5", 3.5, 4, 24, 14, 28, 5376, kS_c=6, f_bits=2, is_q2=True, sc=1, delta=4),
    "t4": CodeType("t4", 4, 4, 32, 16, 32, 7296, kS_c=8, f_bits=2, is_q2=False, sc=1, delta=4),
    "t5": CodeType("t5", 5, 4, 32, 20, 40, 29312, kS_c=8, f_bits=3, is_q2=False, sc=4, delta=7),
    "t6": CodeType("t6", 6, 4, 32, 24, 48, 28800, kS_c=8, f_bits=4, is_q2=False, sc=4, delta=3),
}


def code_type_for_record(rec: dict) -> CodeType:
    return CODE_TYPES[rec["code"]]


_SYA_K = np.array([0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED], dtype=U32)
_FITQ_K0 = np.array([0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423], dtype=U32)
_FITQ_K1 = np.array([0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37], dtype=U32)


def _word_syav(x, t):
    r1 = x * _SYA_K[t % 4]
    return (r1 & U32(0x87878787)) * U32(0x11) + r1


def _extract_windows(words: np.ndarray, ns: int, kS: int, L: int) -> np.ndarray:
    """Extract L-bit MSB-first tail-biting windows for steps 0..ns-1 from words [n, nw] (B = ns * kS bits)."""
    n, nw = words.shape
    B = ns * kS
    t = np.arange(ns, dtype=np.int64)
    if B == 32 * nw:
        s0 = ((t + 1) * kS - L) % B
        j, off = s0 // 32, s0 % 32
        w64 = words.astype(U64)
        wext = np.concatenate([w64, w64[:, :1]], axis=1)
        comb = (wext[:, j] << U64(32)) | wext[:, j + 1]
        return ((comb >> (64 - off - L).astype(U64)) & U64((1 << L) - 1)).astype(U32)
    bits = np.unpackbits(words.astype(">u4").view(np.uint8).reshape(n, 4 * nw), axis=1)[:, :B]
    pos = ((t[:, None] + 1) * kS - L + np.arange(L)[None, :]) % B
    weights = (U64(1) << np.arange(L - 1, -1, -1, dtype=U64))
    return (bits[:, pos].astype(U64) * weights).sum(axis=-1, dtype=U64).astype(U32)


def _extract_fine_words(wf: np.ndarray, ns: int, f_bits: int) -> np.ndarray:
    """§6.3: extract 4-lane planar fine words [n, ns] u32 from wf [n, W_f] u32."""
    t = np.arange(ns, dtype=np.int64)
    if f_bits == 2:
        return (wf[:, t >> 2] >> U32(2 * (t & 3))) & U32(0x03030303)
    if f_bits == 4:
        return (wf[:, t >> 1] >> U32(4 * (t & 1))) & U32(0x0F0F0F0F)
    if f_bits == 3:
        out = np.empty((wf.shape[0], ns), dtype=U32)
        for ti in range(ns):
            g, s = ti >> 3, ti & 7
            if s == 0:
                out[:, ti] = wf[:, 3 * g] & U32(0x07070707)
            elif s == 1:
                out[:, ti] = (wf[:, 3 * g] >> U32(3)) & U32(0x07070707)
            elif s == 2:
                out[:, ti] = wf[:, 3 * g + 1] & U32(0x07070707)
            elif s == 3:
                out[:, ti] = (wf[:, 3 * g + 1] >> U32(3)) & U32(0x07070707)
            elif s == 4:
                out[:, ti] = wf[:, 3 * g + 2] & U32(0x07070707)
            elif s == 5:
                out[:, ti] = (wf[:, 3 * g + 2] >> U32(3)) & U32(0x07070707)
            elif s == 6:
                out[:, ti] = ((wf[:, 3 * g] >> U32(6)) & U32(0x03030303)) | ((wf[:, 3 * g + 1] >> U32(4)) & U32(0x04040404))
            else:
                out[:, ti] = ((wf[:, 3 * g + 1] >> U32(7)) & U32(0x01010101)) | ((wf[:, 3 * g + 2] >> U32(5)) & U32(0x06060606))
        return out
    raise ValueError(f"unsupported f_bits={f_bits}")


def check_ring_pad_bits(words: np.ndarray, nvals: int, ct: CodeType) -> bool:
    """§5.6 / §6.3: True iff nvals is a positive multiple of 32 and every pad bit in words [..., nw] u32 is zero."""
    if nvals <= 0 or (nvals & 31):
        return False
    words = np.ascontiguousarray(words, dtype=U32)
    ns = nvals // ct.V
    if ct.is_split:
        B_c = ns * ct.kS_c
        W_c = -(-B_c // 32)
        cpad = 32 * W_c - B_c
        if cpad and np.any(words[..., W_c - 1] & U32((1 << cpad) - 1)):
            return False
        return True
    pad = -(ns * ct.kS) % 32
    if pad and np.any(words[..., -1] & U32((1 << pad) - 1)):
        return False
    return True


def decode_rings(words: np.ndarray, nvals: int, ct: CodeType) -> np.ndarray:
    """§6.1–§6.3: n circular / split-trellis rings of nvals values each -> q [n, nvals] u8 in ring order."""
    words = np.ascontiguousarray(words, dtype=U32)
    n, nw = words.shape
    ns = nvals // ct.V
    B = ns * ct.kS
    if nw != -(-B // 32):
        raise ValueError(f"{ct.name}: a ring of {nvals} values is {B} bits, not held in {nw} words")
    t = np.arange(ns, dtype=np.int64)
    if ct.is_split:
        B_c = ns * ct.kS_c
        W_c = -(-B_c // 32)
        W_f = ns // 4 if ct.f_bits == 2 else (3 * ns // 8 if ct.f_bits == 3 else ns // 2)
        if W_c + W_f != nw:
            raise ValueError(f"{ct.name}: split ring {nvals} expects {W_c}+{W_f} words, got {nw}")
        state = _extract_windows(words[:, :W_c], ns, ct.kS_c, ct.L)
        f = _extract_fine_words(words[:, W_c:], ns, ct.f_bits)
        with np.errstate(over="ignore"):
            A = state * _FITQ_K0[t & 3]
            c = (A & U32(0x0F0F0F0F)) + ((A >> U32(4)) & U32(0x0F0F0F0F))
            if not ct.is_q2:
                B_ = state * _FITQ_K1[t & 3]
                c = c + (B_ & U32(0x0F0F0F0F))
            r = U32(ct.sc) * c + U32(ct.delta) * f
    else:
        state = _extract_windows(words, ns, ct.kS, ct.L)
        with np.errstate(over="ignore"):
            r = _word_syav(state, t)
    q = np.empty((n, ns, ct.V), dtype=np.uint8)
    for v in range(ct.V):
        q[:, :, v] = (r >> U32(8 * v)) & U32(255)
    return q.reshape(n, ns * ct.V)


def q_to_weight(q: np.ndarray, ct: CodeType, unit: float, srow: np.ndarray) -> np.ndarray:
    """§6.7: q [rows, cols] -> rotated weight fp32, srow = fp32 row scales [rows]."""
    v = (q.astype(F32) - F32(ct.centre)) * F32(unit)
    return v * srow[:, None]


def tiles_to_matrix(q: np.ndarray, rows: int, K: int) -> np.ndarray:
    """§5.1 / §6.1: q of row-major tiles [(rows/16)*(K/16), 256] -> matrix [rows, K]."""
    return q.reshape(rows // 16, K // 16, 16, 16).transpose(0, 2, 1, 3).reshape(rows, K)


def row_words(d: int, ct: CodeType) -> int:
    """§5.6: words per table row: floor(d / 256) full pieces of W words, then ceil(tail bits / 32)."""
    nfull, r = divmod(d, 256)
    return nfull * ct.W + -(-(r // ct.V * ct.kS) // 32)


def packed_rows_q(w: np.ndarray, d: int, ct: CodeType) -> np.ndarray:
    """§5.6: row words [rows, row_words] -> q [rows, d]: full 256-value pieces of W words, then the tail piece."""
    rows = w.shape[0]
    nfull, r = divmod(d, 256)
    pieces = []
    if nfull:
        pieces.append(decode_rings(w[:, :ct.W * nfull].reshape(-1, ct.W), 256, ct).reshape(rows, 256 * nfull))
    if r:
        pieces.append(decode_rings(w[:, ct.W * nfull:], r, ct))
    return np.concatenate(pieces, axis=1) if len(pieces) > 1 else pieces[0]


def f16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(bits, dtype="<u2").view("<f2").astype(F32)


def sign_bits(raw: np.ndarray, n: int) -> np.ndarray:
    """§5.5: little-endian words -> sign bits [n] u8 (1 = multiply by -1)."""
    w = np.ascontiguousarray(raw).view("<u4")
    i = np.arange(n)
    return ((w[i // 32] >> (i % 32).astype(U32)) & U32(1)).astype(np.uint8)


# ---- §7 rotation ----

def _fwht(x: np.ndarray, b: int) -> np.ndarray:
    """had_b of §7.1 along the last axis of x [m, n] (fp64): Sylvester butterflies, then 1/sqrt(b)."""
    m, n = x.shape
    y = x.reshape(m, n // b, b)
    h = 1
    while h < b:
        y = y.reshape(m, n // b, b // (2 * h), 2, h)
        a, c = y[:, :, :, 0, :], y[:, :, :, 1, :]
        y = np.stack((a + c, a - c), axis=3)
        h *= 2
    return y.reshape(m, n) / math.sqrt(b)


def unrotate(wt: np.ndarray, sig_in, b_in: int, sig_out, b_out: int) -> np.ndarray:
    """§7.2 / §7.4: W = diag(s_out) had_out W~ had_in diag(s_in) in fp64, rounded once to fp32; rows b_out-aligned."""
    x = wt.astype(F64)
    if b_in > 1:
        x = _fwht(x, b_in)
        x *= np.where(sig_in, -1.0, 1.0)[None, :]
    if b_out > 1:
        x = np.ascontiguousarray(_fwht(np.ascontiguousarray(x.T), b_out).T)
        x *= np.where(sig_out, -1.0, 1.0)[:, None]
    return x.astype(F32)


# ---- §5.4 exact dtypes ----

def _f8_table(ebits, mbits, bias, e4m3):
    out = np.empty(256, dtype=F32)
    for v in range(256):
        s = -1.0 if v & 0x80 else 1.0
        e = (v >> mbits) & ((1 << ebits) - 1)
        m = v & ((1 << mbits) - 1)
        if e4m3 and e == 15 and m == 7:
            out[v] = np.nan
        elif not e4m3 and e == 31:
            out[v] = s * np.inf if m == 0 else np.nan
        elif e == 0:
            out[v] = s * m * 2.0 ** (1 - bias - mbits)
        else:
            out[v] = s * (1 + m / (1 << mbits)) * 2.0 ** (e - bias)
    return out


F8_E4M3 = _f8_table(4, 3, 7, True)
F8_E5M2 = _f8_table(5, 2, 15, False)

DTYPES = {
    "BOOL": (1, "u1"), "U8": (1, "u1"), "I8": (1, "i1"), "U16": (2, "<u2"), "I16": (2, "<i2"),
    "U32": (4, "<u4"), "I32": (4, "<i4"), "U64": (8, "<u8"), "I64": (8, "<i8"), "F16": (2, "<f2"),
    "BF16": (2, "<u2"), "F32": (4, "<f4"), "F64": (8, "<f8"), "F8_E4M3": (1, "u1"), "F8_E5M2": (1, "u1"),
}


def exact_to_f32(dtype: str, a: np.ndarray) -> np.ndarray:
    if dtype == "BF16":
        return (a.astype(np.uint32) << 16).view(F32)
    if dtype == "F8_E4M3":
        return F8_E4M3[a]
    if dtype == "F8_E5M2":
        return F8_E5M2[a]
    return a.astype(F32)


# ---- §6.8 test vectors ----

def parse_vectors(spec_text: str) -> list:
    m = re.search(r"<!-- vectors:begin -->\s*```[a-z]*\n(.*?)```\s*<!-- vectors:end -->", spec_text, re.S)
    if not m:
        raise SystemExit("no vectors block in FORMAT.md")
    items, cur = [], None
    for line in m.group(1).splitlines():
        if not line.strip():
            continue
        key, _, rest = line.partition(" ")
        if key == "code":
            bits = rest.split()
            cur = {
                "name": line.strip(),
                "code": bits[0],
                "nvals": int(bits[2]) if len(bits) > 2 and bits[1] == "ring" else 256,
                "words": [],
                "q": [],
            }
            items.append(cur)
        elif key == "unit":
            cur["unit"] = rest.strip()
        elif key == "srow":
            cur["srow"] = int(rest, 16)
        elif key == "words":
            cur["words"] += [int(x, 16) for x in rest.split()]
        elif key in ("q[0:64]", "q[0:32]"):
            cur["q"] += [int(x) for x in rest.split()]
        elif key == "sum":
            cur["sum"] = int(rest)
        elif key == "check":
            cur["check"] = int(rest, 16)
        elif key == "w[0:8]":
            cur["w"] = [int(x, 16) for x in rest.split()]
    return items


def run_vectors(spec_path: str) -> int:
    with open(spec_path, encoding="utf-8") as f:
        items = parse_vectors(f.read())
    fails = 0
    for it in items:
        words = np.array(it["words"], dtype=U32)
        ct = CODE_TYPES[it["code"]]
        q = decode_rings(words[None, :], it["nvals"], ct)[0]
        qsum = int(q.astype(np.int64).sum())
        chk = int((np.arange(1, q.size + 1, dtype=np.int64) * q).sum()) % (1 << 32)
        nq = min(64, int(q.size))
        res = {f"q[0:{nq}]": q[:nq].tolist() == it["q"], "sum": qsum == it["sum"], "check": chk == it["check"]}
        if not check_ring_pad_bits(words[None, :], it["nvals"], ct):
            res["pad"] = False
        print(f"{it['name']:<22} words={len(it['words'])} nvals={it['nvals']}")
        print(f"  q[0:16]  spec {it['q'][:16]}\n           ours {q[:16].tolist()}")
        print(f"  sum      spec {it['sum']}  ours {qsum}")
        print(f"  check    spec {it['check']:08X}  ours {chk:08X}")
        if "w" in it:
            kindu, hexu = it["unit"].split(":")
            if kindu != "f32":
                raise ValueError(f"{it['name']}: unit {it['unit']!r}: every code type has an fp32 unit (§6.7)")
            unit = float(np.array([int(hexu, 16)], dtype=U32).view(F32)[0])
            srow = f16_bits_to_f32(np.array([it["srow"]], dtype=np.uint16))
            wb = q_to_weight(q[None, :8], ct, unit, srow)[0].view("<u4").tolist()
            res["w[0:8]"] = wb == it["w"]
            print(f"  w[0:8]   spec {' '.join(f'{x:08X}' for x in it['w'])}")
            print(f"           ours {' '.join(f'{x:08X}' for x in wb)}")
        fails += sum(not v for v in res.values())
        print("  " + "  ".join(f"{k}:{'MATCH' if v else 'DIFF'}" for k, v in res.items()))
    print(f"vectors: {len(items)} items, {fails} differences")
    return 1 if fails else 0
