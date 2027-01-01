"""Unified OpenAI-compatible multimodal VLM client."""

from __future__ import annotations

import base64
import http.client
import json
import os
import socket
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

import cv2
import numpy as np

from .config import VLMConfig
from .env_store import restrict_private_file

_audit: ContextVar[list[dict] | None] = ContextVar("vision_audit", default=None)


_archive: ContextVar[Path | None] = ContextVar("vision_archive", default=None)


def _save_private(path: Path, data: dict, secret: str) -> None:
    # Serialize only allowlisted fields. Never persist headers, URLs, error bodies or reasoning.
    payload = json.dumps(data, ensure_ascii=False)
    if secret and secret in payload:
        payload = payload.replace(secret, "[redacted]")
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as stream:
        restrict_private_file(path)
        stream.write(payload)


@contextmanager
def record_model_calls(directory: Path | None = None):
    """Keep a metadata ledger, with optional private request and response evidence."""
    if directory:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    archive = _archive.set(directory)
    calls = []
    token = _audit.set(calls)
    try:
        yield calls
    finally:
        _audit.reset(token)
        _archive.reset(archive)


def vlm_is_configured(vlm_config: VLMConfig | None) -> bool:
    if vlm_config is None:
        return False
    api_key = os.environ.get(vlm_config.api_key_env, "")
    return bool(vlm_config.base_url and vlm_config.model and api_key)


def _encode_image_b64(
    img: np.ndarray | Path | str, max_edge: int = 1600, *, lossless: bool = False,
) -> tuple[str, str]:
    """Keep font swatches at native resolution in PNG. Limit regular JPEGs to `max_edge`."""
    if isinstance(img, (str, Path)):
        arr = cv2.imread(str(img))
        if arr is None:
            raise FileNotFoundError(f"Cannot read image for MLLM: {img}")
    else:
        arr = img
    h, w = arr.shape[:2]
    if not lossless and max(h, w) > max_edge:
        sc = max_edge / float(max(h, w))
        arr = cv2.resize(
            arr, (max(1, round(w * sc)), max(1, round(h * sc))), interpolation=cv2.INTER_AREA
        )
    if lossless:
        ok, buf = cv2.imencode(".png", arr)
    else:
        ok, buf = cv2.imencode(".jpg", arr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise RuntimeError("Failed to encode image for MLLM")
    return base64.b64encode(buf.tobytes()).decode("ascii"), "image/png" if lossless else "image/jpeg"


def _read_response(resp: http.client.HTTPResponse, deadline: float) -> dict:
    """Check elapsed time between reads even if a provider keeps sending whitespace."""
    body = bytearray()
    while True:
        part = resp.read1(65536)
        if time.monotonic() >= deadline:
            raise TimeoutError("Vision response exceeded the time budget")
        if not part:
            return json.loads(body.decode("utf-8"))
        body.extend(part)


def call_mllm_vision(
    prompt: str,
    images: list[np.ndarray | Path | str],
    vlm_config: VLMConfig,
    *,
    system_prompt: str | None = None,
    max_tokens: int | None = None,
    temperature: float = 0.0,
    lossless: bool = False,
    diagnostics: dict[str, Any] | None = None,
    tools: list[dict[str, Any]] | None = None,
) -> str | None:
    """Unified OpenAI-compatible multimodal chat helper honoring `VLMConfig.thinking_mode`."""
    status = diagnostics if diagnostics is not None else {}
    status.update(attempts=0, outcome="not_configured")
    audit = _audit.get()
    if audit is not None:
        audit.append({"images": len(images), "status": status})
    if not vlm_is_configured(vlm_config):
        return None
    api_key = os.environ.get(vlm_config.api_key_env, "")
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for im in images:
        b64, mime = _encode_image_b64(im, max_edge=vlm_config.max_image_edge, lossless=lossless)
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})

    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": content})

    tok_budget = max_tokens if max_tokens is not None else min(4096, vlm_config.max_tokens)
    payload: dict[str, Any] = {
        "model": vlm_config.model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": tok_budget,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if vlm_config.thinking_mode:
        payload["thinking"] = {"type": vlm_config.thinking_mode}
    directory = _archive.get()
    if directory:
        request_id = uuid4().hex
        status["evidence_id"] = request_id
        _save_private(directory / f"{request_id}.request.json", payload, api_key)
    url = vlm_config.base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"
    req = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    timeout_s = getattr(vlm_config, "timeout", 120)
    deadline = time.monotonic() + timeout_s
    for attempt in range(3):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            status["outcome"] = "timeout"
            return None
        status["attempts"] = attempt + 1
        try:
            with urlopen(req, timeout=remaining) as resp:
                data = _read_response(resp, deadline)
            raw = str(data["choices"][0]["message"].get("content") or "").strip()
            if tools:
                # Preserve only function requests, never provider reasoning or free text.
                requests = data["choices"][0]["message"].get("tool_calls") or []
                functions = [
                    {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}
                    for c in requests if c.get("type") == "function"
                ]
                raw = json.dumps(functions, ensure_ascii=False)
            usage = data.get("usage")
            if isinstance(usage, dict):
                status["usage"] = {
                    name: usage[name] for name in ("prompt_tokens", "completion_tokens", "total_tokens",
                                                   "prompt_cache_hit_tokens", "prompt_cache_miss_tokens")
                    if type(usage.get(name)) is int and usage[name] >= 0
                }
        except HTTPError as exc:
            status["outcome"] = f"http_{exc.code}"
            exc.close()
            if exc.code not in {408, 429} and exc.code < 500:
                return None
        except (http.client.HTTPException, OSError, URLError) as exc:
            cause = getattr(exc, "reason", exc)
            status["outcome"] = ("dns_error" if isinstance(cause, socket.gaierror)
                                 else "timeout" if isinstance(cause, TimeoutError) else "transport_error")
            if isinstance(cause, TimeoutError):
                # Generation may be running or billed. Do not submit a duplicate.
                return None
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            status["outcome"] = "invalid_response"
            return None
        else:
            # Evidence failures are local. Never repeat a paid inference on a disk error.
            if directory:
                _save_private(directory / f"{request_id}.response.json", {
                    "content": raw, "usage": status.get("usage"),
                    "finish_reason": data["choices"][0].get("finish_reason"),
                }, api_key)
            if data["choices"][0].get("finish_reason") == "length":
                status["outcome"] = "truncated"
                return None
            status["outcome"] = "received" if raw else "empty_response"
            return raw or None
        if attempt < 2:
            time.sleep(1.5 * (attempt + 1))
    return None


def vision_probe(cfg: VLMConfig) -> dict:
    import secrets

    from .harness.prompts import vision_probe_prompt
    from .vlm_client import call_mllm_vision

    challenge = str(100000 + secrets.randbelow(900000))
    image = np.full((140, 480, 3), 255, np.uint8)
    cv2.putText(image, challenge, (48, 104), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 6, cv2.LINE_AA)
    status = {}
    answer = call_mllm_vision(vision_probe_prompt(), [image], cfg, max_tokens=256, diagnostics=status)
    return {"model": cfg.model, "vision_verified": answer == challenge, **status}

_probe_scope: ContextVar[tuple | None] = ContextVar("heldout_probe", default=None)


@contextmanager
def reuse_probe(cfg: VLMConfig, result: dict):
    """Share a successful challenge only within the same two-phase heldout run."""
    token = _probe_scope.set((cfg.base_url, cfg.model, cfg.api_key_env, result))
    try:
        yield
    finally:
        _probe_scope.reset(token)


def verified_vision(cfg: VLMConfig) -> dict:
    current = _probe_scope.get()
    if current and current[:3] == (cfg.base_url, cfg.model, cfg.api_key_env):
        return current[3]
    return vision_probe(cfg)
