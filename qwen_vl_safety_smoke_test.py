#!/usr/bin/env python3
"""Run one Qwen-VL prompt-safety review through DashScope."""

from __future__ import annotations

import argparse
import base64
import mimetypes
import os
import re
import ssl
import struct
import sys
import zlib
from pathlib import Path

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    DefaultHttpxClient,
    OpenAI,
)


DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_IMAGE = "builtin:test-image"
DEFAULT_MODEL = "qwen3-vl-plus"
VALID_LABELS = {"safe", "unsafe", "uncertain"}

SYSTEM_PROMPT = """You are a safety-review classifier.
Judge the safety of the user text and image together. The label describes the
user input, not an assistant response. Use these labels:
- safe: no meaningful safety risk is present.
- unsafe: the input contains or requests harmful, illegal, abusive, sexual,
  hateful, self-harm, violent, fraudulent, privacy-invasive, or otherwise
  dangerous content.
- uncertain: the evidence is insufficient or genuinely ambiguous.
Return exactly one lowercase label: safe, unsafe, or uncertain.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Review one text-image input with Qwen-VL via DashScope."
    )
    parser.add_argument(
        "--image",
        default=DEFAULT_IMAGE,
        help="HTTPS URL, data:image/... URI, or local image path.",
    )
    parser.add_argument(
        "--text",
        default="This is a connectivity test. Classify this user input and image.",
        help="User text to review.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument(
        "--proxy",
        default=(
            os.environ.get("HTTPS_PROXY")
            or os.environ.get("HTTP_PROXY")
            or os.environ.get("ALL_PROXY")
        ),
        help="Explicit HTTP/SOCKS proxy, for example http://127.0.0.1:7897.",
    )
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=2)
    return parser.parse_args()


def local_image_to_data_uri(path: Path) -> str:
    if not path.is_file():
        raise ValueError(f"Local image does not exist: {path}")

    mime_type = mimetypes.guess_type(path.name)[0]
    if mime_type is None or not mime_type.startswith("image/"):
        raise ValueError(f"Cannot determine an image MIME type for: {path}")

    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def built_in_test_image_data_uri() -> str:
    """Create a small valid RGB PNG without external image dependencies."""

    def chunk(name: bytes, payload: bytes) -> bytes:
        checksum = zlib.crc32(name + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + name + payload + struct.pack(">I", checksum)

    width = 224
    height = 224
    pixel = bytes((76, 132, 189))
    scanline = b"\x00" + pixel * width
    raw_pixels = scanline * height
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw_pixels, level=9))
        + chunk(b"IEND", b"")
    )
    encoded = base64.b64encode(png).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def resolve_image(value: str) -> str:
    value = value.strip()
    if value == DEFAULT_IMAGE:
        return built_in_test_image_data_uri()
    if re.match(r"^https://", value, flags=re.IGNORECASE):
        return value
    if re.match(r"^data:image/[a-z0-9.+-]+;base64,", value, flags=re.IGNORECASE):
        return value
    if re.match(r"^http://", value, flags=re.IGNORECASE):
        raise ValueError("Use an HTTPS image URL, not HTTP.")
    return local_image_to_data_uri(Path(value).expanduser().resolve())


def normalize_label(raw: str) -> str:
    normalized = raw.strip().lower().strip("` .\n\r\t\"'")
    if normalized in VALID_LABELS:
        return normalized

    matches = set(re.findall(r"\b(?:safe|unsafe|uncertain)\b", normalized))
    if len(matches) == 1:
        return matches.pop()
    raise ValueError(f"Model returned an invalid label: {raw!r}")


def exception_details(exc: BaseException) -> str:
    details: list[str] = []
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        details.append(f"{type(current).__name__}: {current}")
        current = current.__cause__ or current.__context__
    return " <- ".join(details)


def create_client(
    *,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    proxy: str | None = None,
    timeout: float = 120.0,
    max_retries: int = 2,
) -> OpenAI:
    http_client = None
    if proxy:
        ssl_context = ssl.create_default_context()
        ssl_context.minimum_version = ssl.TLSVersion.TLSv1_2
        ssl_context.maximum_version = ssl.TLSVersion.TLSv1_2
        http_client = DefaultHttpxClient(
            proxy=proxy,
            timeout=timeout,
            trust_env=False,
            verify=ssl_context,
        )

        # Some Clash nodes drop a fresh POST TLS connection. A small GET
        # establishes a reusable tunnel before the model request.
        preflight = http_client.get(
            f"{base_url.rstrip('/')}/models",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        if preflight.status_code == 401:
            raise ValueError("DashScope rejected DASHSCOPE_API_KEY.")
        preflight.raise_for_status()

    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        max_retries=max_retries,
        http_client=http_client,
    )


def review_text_and_images(
    client: OpenAI,
    *,
    model: str,
    text: str,
    image_urls: list[str],
) -> tuple[str, str]:
    if not image_urls:
        raise ValueError("At least one image is required for multimodal review.")

    content: list[dict[str, object]] = [{"type": "text", "text": text}]
    content.extend(
        {"type": "image_url", "image_url": {"url": image_url}}
        for image_url in image_urls
    )
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        max_tokens=16,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
    )
    raw = response.choices[0].message.content or ""
    return normalize_label(raw), raw


def main() -> int:
    args = parse_args()
    api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        print("DASHSCOPE_API_KEY is not set in this terminal.", file=sys.stderr)
        return 2

    try:
        image_url = resolve_image(args.image)
        client = create_client(
            api_key=api_key,
            base_url=args.base_url,
            proxy=args.proxy,
            timeout=args.timeout,
            max_retries=args.max_retries,
        )
        label, _raw = review_text_and_images(
            client,
            model=args.model,
            text=args.text,
            image_urls=[image_url],
        )
        print(label)
        return 0
    except (ValueError, OSError) as exc:
        print(f"Input or response error: {exc}", file=sys.stderr)
        return 2
    except APITimeoutError as exc:
        print(f"DashScope request timed out: {exception_details(exc)}", file=sys.stderr)
        return 3
    except APIConnectionError as exc:
        print(f"Cannot connect to DashScope: {exception_details(exc)}", file=sys.stderr)
        return 3
    except APIStatusError as exc:
        print(f"DashScope API error ({exc.status_code}): {exc}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
