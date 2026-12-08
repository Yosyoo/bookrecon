"""Unified OpenAI-compatible multimodal VLM client."""

from __future__ import annotations

import base64
import http.client
import json
import os
import time
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from .config import VLMConfig


def vlm_is_configured(vlm_config: VLMConfig | None) -> bool:
    if vlm_config is None:
        return False
    api_key = os.environ.get(vlm_config.api_key_env, "")
    return bool(vlm_config.base_url and vlm_config.model and api_key)


def _encode_image_b64(img: np.ndarray | Path | str, max_edge: int = 1600) -> tuple[str, str]:
    """Encode a grayscale/BGR array or image file to compact JPEG base64 within `max_edge`."""
    if isinstance(img, (str, Path)):
        arr = cv2.imread(str(img))
        if arr is None:
            raise FileNotFoundError(f"Cannot read image for MLLM: {img}")
    else:
        arr = img
    h, w = arr.shape[:2]
    if max(h, w) > max_edge:
        sc = max_edge / float(max(h, w))
        arr = cv2.resize(
            arr, (max(1, round(w * sc)), max(1, round(h * sc))), interpolation=cv2.INTER_AREA
        )
    ok, buf = cv2.imencode(".jpg", arr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise RuntimeError("Failed to encode image for MLLM")
    return base64.b64encode(buf.tobytes()).decode("ascii"), "image/jpeg"


def call_mllm_vision(
    prompt: str,
    images: list[np.ndarray | Path | str],
    vlm_config: VLMConfig,
    *,
    system_prompt: str | None = None,
    max_tokens: int | None = None,
    temperature: float = 0.0,
) -> str | None:
    """Unified OpenAI-compatible multimodal chat helper honoring `VLMConfig.thinking_mode`."""
    if not vlm_is_configured(vlm_config):
        return None
    api_key = os.environ.get(vlm_config.api_key_env, "")
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for im in images:
        b64, mime = _encode_image_b64(im, max_edge=vlm_config.max_image_edge)
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})

    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": content})

    t_mode = vlm_config.thinking_mode if vlm_config.thinking_mode is not None else "disabled"
    tok_budget = max_tokens if max_tokens is not None else min(4096, vlm_config.max_tokens)
    payload: dict[str, Any] = {
        "model": vlm_config.model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": tok_budget,
        "thinking": {"type": t_mode},
    }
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
    for attempt in range(3):
        try:
            with urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw = str(data["choices"][0]["message"].get("content") or "").strip()
            return raw or None
        except (http.client.HTTPException, OSError, URLError, TimeoutError):
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            return None
        except (ValueError, KeyError, IndexError):
            return None
    return None
