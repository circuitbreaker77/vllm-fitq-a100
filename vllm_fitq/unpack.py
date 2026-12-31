"""FITQ matrices back to ordinary weights, in PyTorch (FORMAT.md 1.0: 6.2, 6.3, 7; 2.0: 2, 3). Only used while loading."""
import torch

# code -> (values per step V, coarse bits per step, coarse words, fine bits, scale, delta, state bits, 256 * centre, how a state becomes values)
SPEC = {"t2": (4, 8, 16, 0, 1, 0, 32, 32347, "syav"), "t2p5": (4, 10, 20, 0, 1, 0, 32, 32347, "syav"), "t3": (4, 12, 24, 0, 1, 0, 32, 32347, "syav"),
        "t3p5": (4, 6, 12, 2, 1, 4, 24, 5376, "q2"), "t4": (4, 8, 16, 2, 1, 4, 32, 7296, "q3"), "t5": (4, 8, 16, 3, 4, 7, 32, 29312, "q3"),
        "t6": (4, 8, 16, 4, 4, 3, 32, 28800, "q3"),
        "fq0p5": (16, 8, 4, 0, 1, 0, 32, 384, "linear"), "fq0p75": (16, 12, 6, 0, 1, 0, 32, 256, "ternary"), "fq1": (8, 8, 8, 0, 1, 0, 32, 1920, "u4"),
        "fq1p25": (8, 10, 10, 0, 1, 0, 32, 3840, "q2"), "fq1p5": (8, 12, 12, 0, 1, 0, 32, 3840, "q2"), "fq1p75": (4, 7, 14, 0, 1, 0, 32, 3840, "q2"),
        "fq2": (4, 8, 16, 0, 1, 0, 32, 5760, "q3"), "fq2p5": (4, 10, 20, 0, 1, 0, 32, 5760, "q3"), "fq3": (4, 8, 16, 1, 1, 8, 32, 4864, "q2"),
        "fq4p5": (4, 10, 20, 2, 1, 4, 32, 7296, "q3"), "fq5p5": (4, 6, 12, 4, 3, 4, 24, 24960, "q3"), "fq6": (4, 8, 16, 4, 3, 4, 32, 30720, "q4")}
SPEC.update(fq3p5=SPEC["t3p5"], fq4=SPEC["t4"], fq5=SPEC["t5"])  # the same codes under new names
SYAV = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
U32 = 0xFFFFFFFF


def decode_tiles(words: torch.Tensor, code: str) -> torch.Tensor:
    """[tiles, words] int32 -> [tiles, 16, 16] stored values 0..255 (float32, not yet centred)."""
    return decode_rings(words, code, 256).view(-1, 16, 16)


def ring_words(count: int, code: str) -> tuple[int, int]:
    """Coarse and fine words of a ring of `count` values: 256, or fewer at the end of a table row."""
    V, ks, _, fine, *_ = SPEC[code]
    steps = count // V
    return -(-steps * ks // 32), -(-steps * fine // 8)


def decode_rings(words: torch.Tensor, code: str, count: int) -> torch.Tensor:
    """[rings, words] int32 -> [rings, count] stored values."""
    V, ks, _, fine, scale, delta, state, _, family = SPEC[code]
    coarse, bits = ring_words(count, code)[0], count // V * ks  # the stream closes after `bits`; what is left of its last word is unused
    w = words.to(torch.int64) & U32
    quad = torch.arange(count // 4, device=w.device)  # four values each
    t, part = quad // (V // 4), quad % (V // 4)
    phase = lambda table: torch.tensor(table, device=w.device)[t & 3]
    end = (t + 1) * ks  # a state is the 32 bits before this one
    stream = torch.cat((w[:, :coarse], w[:, :1] * 0), 1)
    window = lambda at: ((stream[:, at >> 5] << 32 | stream[:, (at >> 5) + 1]) >> (32 - (at & 31))) & U32
    around = (window(torch.full_like(end, bits - 32)) << end.clamp(max=31) | stream[:, :1] >> (32 - end.clamp(max=31))) & U32  # begins at the end of the ring
    x = torch.where(end < 32, around, window((end - 32).clamp(min=0)))
    if state == 24:
        x = x & 0xFFFFFF
    mul = lambda table: _mul32(x, phase(table))
    nibbles = lambda a: (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)
    if family == "syav":
        a = mul(SYAV)
        r = ((a & 0x87878787) * 0x11 + a) & U32
    elif family == "linear":
        r = (mul(K0) >> (2 * part)) & 0x03030303
    elif family == "ternary":
        a = mul(K0)
        r = (((a - ((a >> 1) & 0x55555555)) & U32) >> (2 * part)) & 0x03030303
    elif family == "u4":
        r = (mul(K0) >> (4 * part)) & 0x0F0F0F0F
    elif V == 8:
        r = nibbles(torch.where(part == 0, mul(K0), mul(K1)))
    else:
        r = nibbles(mul(K0))
        if family == "q3":
            r = r + (mul(K1) & 0x0F0F0F0F)
        if family == "q4":
            r = r + nibbles(mul(K1))
    if fine:
        f = w[:, coarse:]
        if fine == 1:
            low = (f[:, t >> 3] >> (t & 7)) & 0x01010101
        elif fine == 2:
            low = (f[:, t >> 2] >> (2 * (t & 3))) & 0x03030303
        elif fine == 4:
            low = (f[:, t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0F
        else:
            u, s = torch.nn.functional.pad(f, (0, -f.shape[1] % 3)).view(len(f), -1, 3), []  # half a group at the end has two words
            for i in range(6):
                s.append((u[..., i >> 1] >> (3 * (i & 1))) & 0x07070707)
            s.append((u[..., 0] >> 6) & 0x03030303 | (u[..., 1] >> 4) & 0x04040404)
            s.append((u[..., 1] >> 7) & 0x01010101 | (u[..., 2] >> 5) & 0x06060606)
            low = torch.stack(s, -1).flatten(1)[:, : len(t)]
        r = scale * r + delta * low
    return torch.stack([(r >> (8 * v)) & 255 for v in range(4)], -1).flatten(1).float()


def unpack_rows(file, name: str, device, dtype) -> torch.Tensor:
    """A `packedrow` table (FORMAT.md 1.0: 5.6, 2.0: 3): every row is packed on its own, in rings of 256 values and one shorter ring."""
    rec = file.tensors[name]
    (rows, dim), code = rec["shape"], rec["code"]
    whole, rest = dim // 256, dim % 256
    size, tail = sum(ring_words(256, code)), sum(ring_words(rest, code))
    words = file.part(name, "streams", torch.int32, (rows, whole * size + tail))
    scales = file.part(name, "scale", torch.float16, (rows,)).to(device).float()
    out = torch.empty((rows, dim), dtype=dtype, device=device)
    for i in range(0, rows, 16384):
        w = words[i : i + 16384].to(device, copy=True)
        q = [decode_rings(w[:, : whole * size].reshape(-1, size), code, 256).view(len(w), -1)] if whole else []
        q += [decode_rings(w[:, whole * size :], code, rest)] if rest else []
        out[i : i + 16384] = (torch.cat(q, 1) - SPEC[code][7] / 256) * float(rec["unit"]) * scales[i : i + 16384, None]
    return out


def _mul32(a, b):  # low 32 bits; the full product does not fit in int64
    return ((a & 0xFFFF) * b + ((((a >> 16) * b) & 0xFFFF) << 16)) & U32


def hadamard(x: torch.Tensor, block: int) -> torch.Tensor:
    """Orthonormal Sylvester-Hadamard transform of consecutive blocks of the last axis."""
    shape, h = x.shape, 1
    while h < block:
        x = x.reshape(-1, 2, h)
        x = torch.stack((x[:, 0] + x[:, 1], x[:, 0] - x[:, 1]), 1)
        h *= 2
    return x.reshape(shape) / block**0.5


def signs(bits: torch.Tensor, n: int) -> torch.Tensor:
    i = torch.arange(n, device=bits.device)
    return 1.0 - 2.0 * ((bits.to(torch.int64)[i >> 5] >> (i & 31)) & 1).float()


def unpack(file, name: str, device, dtype) -> torch.Tensor:
    """The matrix in its original basis."""
    rec = file.tensors[name]
    n, k = rec["shape"]
    words = lambda count: (count + 31) // 32
    bits = lambda record, part, count: signs(file.part(record, part, torch.int32, (words(count),)).to(device, copy=True), count)
    s_row = file.s_row(name).to(device).float()
    out_signs = bits(name, "out_signs", n) if rec["rot_out"] > 1 else None
    in_signs = bits(rec["sign_in"], "bits", k) if rec["rot_in"] > 1 else None
    packed = rec["kind"] == "packed"
    if packed:
        words_all = file.streams(name, "cpu")
    else:
        bytes_all = file.part(name, "u8", torch.uint8, (n, k))
    out = torch.empty((n, k), dtype=dtype, device=device)
    step = 1024  # rows at a time, to need little memory: a whole number of tiles and of output rotation blocks (at most 128 rows)
    half, up = n // 2, rec.get("up_rot_out", rec["rot_out"])  # see fitqfile.CURIOSITIES
    parts = [(0, n, rec["rot_out"])] if up == rec["rot_out"] else [(0, half, rec["rot_out"]), (half, n, up)]
    for i, end, rot_out in [(i, min(i + step, end), rot) for start, end, rot in parts for i in range(start, end, step)]:
        rows = slice(i, end)
        if packed:
            tiles = words_all[i // 16 : rows.stop // 16].contiguous().to(device)
            q = decode_tiles(tiles.flatten(0, 1), rec["code"]).view(len(tiles), k // 16, 16, 16)
            x = (q.transpose(1, 2).reshape(-1, k) - SPEC[rec["code"]][7] / 256) * float(rec["unit"])
        else:
            x = bytes_all[rows].to(device, copy=True).float() - 128.0
        x = x * s_row[rows, None]
        if out_signs is not None:
            x = hadamard(x.T, rot_out).T * out_signs[rows, None]
        if in_signs is not None:
            x = hadamard(x, rec["rot_in"]) * in_signs
        out[rows] = x
    if "mask" in rec["parts"]:
        out[(file.part(name, "mask", torch.uint8, (n,)) == 0).to(device)] = 0
    return out
