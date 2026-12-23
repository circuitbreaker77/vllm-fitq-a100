"""FITQ matrices back to ordinary weights, in PyTorch (FORMAT.md 6.2, 6.3, 7). Only used while loading."""
import torch

# code -> (coarse bits per step, coarse words, fine bits, scale, delta, state bits, 256 * centre)
SPEC = {"t2": (8, 16, 0, 1, 0, 32, 32347), "t2p5": (10, 20, 0, 1, 0, 32, 32347), "t3": (12, 24, 0, 1, 0, 32, 32347),
        "t3p5": (6, 12, 2, 1, 4, 24, 5376), "t4": (8, 16, 2, 1, 4, 32, 7296), "t5": (8, 16, 3, 4, 7, 32, 29312),
        "t6": (8, 16, 4, 4, 3, 32, 28800)}
SYAV = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
U32 = 0xFFFFFFFF


def decode_tiles(words: torch.Tensor, code: str) -> torch.Tensor:
    """[tiles, words] int32 -> [tiles, 16, 16] stored values 0..255 (float32, not yet centred)."""
    ks, coarse, fine, scale, delta, state, _ = SPEC[code]
    w = words.to(torch.int64) & U32
    t = torch.arange(64, device=w.device)
    phase = lambda table: torch.tensor(table, device=w.device)[t & 3]
    end = ((t + 1) * ks - 32) % (32 * coarse)  # first bit of the 32 that end with this step
    at, shift = end >> 5, end & 31
    x = (((w[:, at] << 32 | w[:, (at + 1) % coarse]) >> (32 - shift)) & U32) >> 0
    if state == 24:
        x = x & 0xFFFFFF
    mul = lambda table: _mul32(x, phase(table))
    if not fine:
        a = mul(SYAV)
        r = ((a & 0x87878787) * 0x11 + a) & U32
    else:
        a = mul(K0)
        r = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)
        if code != "t3p5":
            r = r + (mul(K1) & 0x0F0F0F0F)
        f = w[:, coarse:]
        if fine == 2:
            bits = (f[:, t >> 2] >> (2 * (t & 3))) & 0x03030303
        elif fine == 4:
            bits = (f[:, t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0F
        else:
            u, s = f.view(len(f), 8, 3), []
            for i in range(6):
                s.append((u[..., i >> 1] >> (3 * (i & 1))) & 0x07070707)
            s.append((u[..., 0] >> 6) & 0x03030303 | (u[..., 1] >> 4) & 0x04040404)
            s.append((u[..., 1] >> 7) & 0x01010101 | (u[..., 2] >> 5) & 0x06060606)
            bits = torch.stack(s, -1).view(len(f), 64)
        r = scale * r + delta * bits
    values = torch.stack([(r >> (8 * v)) & 255 for v in range(4)], -1)
    return values.view(-1, 16, 16).float()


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
    s_row = file.part(name, "s_row", torch.float16, (n,)).to(device).float()
    out_signs = bits(name, "out_signs", n) if rec["rot_out"] > 1 else None
    in_signs = bits(rec["sign_in"], "bits", k) if rec["rot_in"] > 1 else None
    packed = rec["kind"] == "packed"
    if packed:
        words_all = file.part(name, "streams", torch.int32, (n // 16, k // 16, rec["parts"]["streams"][1] * 64 // (n * k)))
    else:
        bytes_all = file.part(name, "u8", torch.uint8, (n, k))
    out = torch.empty((n, k), dtype=dtype, device=device)
    step = 1024  # rows at a time, to need little memory: a whole number of tiles and of output rotation blocks (at most 128 rows)
    half, up = n // 2, rec.get("up_rot_out", rec["rot_out"])  # see fitqfile.CURIOSITIES
    parts = [(0, n, rec["rot_out"])] if up == rec["rot_out"] else [(0, half, rec["rot_out"]), (half, n, up)]
    for i, end, rot_out in [(i, min(i + step, end), rot) for start, end, rot in parts for i in range(start, end, step)]:
        rows = slice(i, end)
        if packed:
            tiles = words_all[i // 16 : rows.stop // 16].to(device, copy=True)
            q = decode_tiles(tiles.flatten(0, 1), rec["code"]).view(len(tiles), k // 16, 16, 16)
            x = (q.transpose(1, 2).reshape(-1, k) - SPEC[rec["code"]][6] / 256) * float(rec["unit"])
        else:
            x = bytes_all[rows].to(device, copy=True).float() - 128.0
        x = x * s_row[rows, None]
        if out_signs is not None:
            x = hadamard(x.T, rot_out).T * out_signs[rows, None]
        if in_signs is not None:
            x = hadamard(x, rec["rot_in"]) * in_signs
        out[rows] = x
    return out
