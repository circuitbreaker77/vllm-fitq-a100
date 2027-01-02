#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""HTTP validation client for DeepSeek-V4.1 vision prompts.

Generates synthetic PNG charts in memory, sends OpenAI-compatible chat
completion requests with `image_url` data URLs, and checks health, single
image, multi-image, different-image and repeated-image (cache) responses.
It is a client only: no GPU, model weights or server process is touched.
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + kind
        + data
        + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    )


def make_png(width: int, height: int, pixel) -> bytes:
    """Create an RGB PNG from pixel(x, y) -> (r, g, b)."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            raw.extend(pixel(x, y))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + _png_chunk(b"IEND", b"")
    )


def chart_png(width: int = 512, height: int = 256) -> bytes:
    """Three vertical bars red/green/blue plus a yellow circle."""
    radius = min(width, height) // 8
    cx, cy = width - radius * 2, radius * 2

    def pixel(x, y):
        if (x - cx) ** 2 + (y - cy) ** 2 <= radius**2:
            return 255, 255, 0
        if x < width // 3:
            return 255, 0, 0
        if x < 2 * width // 3:
            return 0, 255, 0
        return 0, 0, 255

    return make_png(width, height, pixel)


def solid_png(color, width: int = 256, height: int = 256) -> bytes:
    return make_png(width, height, lambda x, y: color)


def _data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def request_json(url: str, payload: dict | None = None, timeout: float = 300.0):
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {exc.code} {url}: {body[:2000]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"cannot reach {url}: {exc}") from exc


def wait_health(base: str, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        try:
            req = urllib.request.Request(base + "/health")
            with urllib.request.urlopen(req, timeout=10.0) as response:
                if response.status == 200:
                    return
                last = f"status {response.status}"
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code}"
        except Exception as exc:  # noqa: BLE001
            last = str(exc)
        time.sleep(2.0)
    raise RuntimeError(f"/health not ready within {timeout:.0f}s: {last}")


def chat(base: str, model: str, content, *, max_tokens: int = 128, timeout: float = 300.0):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    started = time.perf_counter()
    status, body = request_json(base + "/v1/chat/completions", payload, timeout=timeout)
    elapsed = time.perf_counter() - started
    if status != 200:
        raise RuntimeError(f"chat HTTP {status}: {body}")
    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError(f"empty choices: {body}")
    message = choices[0].get("message") or {}
    text = message.get("content") or ""
    if not text:
        text = message.get("reasoning_content") or message.get("reasoning") or ""
    usage = body.get("usage") or {}
    return {
        "text": text,
        "finish_reason": choices[0].get("finish_reason"),
        "usage": usage,
        "elapsed_s": round(elapsed, 3),
        "id": body.get("id"),
    }


def image_content(text: str, images: list[bytes]):
    parts = [{"type": "text", "text": text}]
    for png in images:
        parts.append(
            {"type": "image_url", "image_url": {"url": _data_url(png)}}
        )
    return parts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True, help="the --served-model-name of the server")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--health-timeout", type=float, default=900.0)
    parser.add_argument(
        "--expect-regex",
        default=r"(?i)(three|3).*(red|green|blue)|(red|green|blue).*(three|3)",
        help="regex the chart answer must match; pass '' to disable",
    )
    parser.add_argument("--skip-health-wait", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()
    base = args.url.rstrip("/")
    results = []

    if not args.skip_health_wait:
        wait_health(base, args.health_timeout)

    # Text baseline (no image).
    text = chat(
        base,
        args.model,
        "Reply with exactly the word OK.",
        max_tokens=16,
    )
    results.append({"case": "text_baseline", **text})
    if not text["text"].strip():
        raise AssertionError("empty text baseline response")

    chart = chart_png()
    blue = solid_png((0, 0, 255))
    green = solid_png((0, 255, 0))

    # Single image correctness.
    single = chat(
        base,
        args.model,
        image_content(
            "How many vertical colored bars are in the image, and what color is the circle? Answer briefly.",
            [chart],
        ),
        max_tokens=args.max_tokens,
    )
    results.append({"case": "single_image_chart", **single})
    if not single["text"].strip():
        raise AssertionError("empty single-image response")
    if args.expect_regex and not re.search(args.expect_regex, single["text"]):
        results.append({"case": "error", "detail": "chart answer did not match expect-regex"})
        _write_out(args.out, results)
        raise AssertionError(
            f"chart answer did not match {args.expect_regex!r}: {single['text']!r}"
        )

    # Two images in one request: exercises packed multi-image ViT path.
    multi = chat(
        base,
        args.model,
        image_content(
            "There are two images. Name the dominant color of each image, in order, briefly.",
            [chart, blue],
        ),
        max_tokens=args.max_tokens,
    )
    results.append({"case": "multi_image_chart_blue", **multi})
    if not multi["text"].strip():
        raise AssertionError("empty multi-image response")
    single_prompt = int(single["usage"].get("prompt_tokens") or 0)
    multi_prompt = int(multi["usage"].get("prompt_tokens") or 0)
    if single_prompt and multi_prompt and multi_prompt <= single_prompt:
        raise AssertionError(
            f"multi-image prompt_tokens {multi_prompt} <= single {single_prompt}"
        )

    # Different image: answer/content should not be identical to the chart.
    solid = chat(
        base,
        args.model,
        image_content(
            "How many vertical colored bars are in the image? Answer briefly.",
            [green],
        ),
        max_tokens=args.max_tokens,
    )
    results.append({"case": "single_image_solid_green", **solid})
    if not solid["text"].strip():
        raise AssertionError("empty solid-image response")

    # Repeated chart image: processor/encoder cache path; must stay correct.
    repeat = chat(
        base,
        args.model,
        image_content(
            "How many vertical colored bars are in the image, and what color is the circle? Answer briefly.",
            [chart],
        ),
        max_tokens=args.max_tokens,
    )
    results.append({"case": "repeat_image_chart", **repeat})
    if args.expect_regex and not re.search(args.expect_regex, repeat["text"]):
        _write_out(args.out, results)
        raise AssertionError(
            f"repeat chart answer did not match {args.expect_regex!r}: {repeat['text']!r}"
        )

    _write_out(args.out, results)
    print(json.dumps({"cases": results}, ensure_ascii=False, indent=2))
    return 0


def _write_out(path: Path | None, results) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"cases": results}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1)
