"""Local PaddleOCR-VL element recognition. Inputs and outputs refer to measured crops."""

import hashlib
import json
import os
import re
from importlib.metadata import version
from pathlib import Path

from PIL import Image

from .util import file_hash, stable_hash, write_json


def default_vl_model_dir() -> Path:
    """Auto-discover the newest local `models/PaddleOCR-VL-*` checkpoint (or honor `BOOKRECON_VL_MODEL_DIR`)."""
    env_dir = os.environ.get("BOOKRECON_VL_MODEL_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    models_root = Path("models")
    if models_root.is_dir():
        cands: list[tuple[tuple[int, ...], Path]] = []
        for d in models_root.iterdir():
            if d.is_dir() and d.name.startswith("PaddleOCR-VL") and (d / "model.safetensors").is_file():
                nums = tuple(int(x) for x in re.findall(r"\d+", d.name)) or (0,)
                cands.append((nums, d))
        if cands:
            cands.sort(key=lambda item: item[0], reverse=True)
            return cands[0][1]
    return Path("models/PaddleOCR-VL-1.8")


class LocalVL:
    def __init__(self, model_dir, cache):
        self.directory = Path(model_dir)
        if not (self.directory / "model.safetensors").is_file():
            raise ValueError(f"Expected local PaddleOCR-VL model.safetensors in {self.directory}")
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise ValueError("Install the local-vl extra to run PaddleOCR-VL") from exc
        self.identity = {
            "files": {
                p.name: file_hash(p)
                for p in sorted(self.directory.iterdir())
                if p.suffix in {".json", ".safetensors", ".model", ".jinja"}
            },
            "torch": version("torch"),
            "transformers": version("transformers"),
            "implementation": file_hash(__file__),
        }
        self.cache = Path(cache)
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(self.directory, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.directory, dtype=torch.float32, local_files_only=True
        ).eval()
        self.min_pixels = json.loads((self.directory / "preprocessor_config.json").read_text())[
            "min_pixels"
        ]

    def read(self, crop, prompt, *, max_new_tokens: int = 180):
        image = crop.convert("RGB")
        key_parts = [self.identity, prompt, image.size, hashlib.sha256(image.tobytes()).hexdigest()]
        if max_new_tokens != 180:
            key_parts.append(max_new_tokens)
        key = stable_hash(key_parts)
        path = self.cache / f"{key}.json"
        if path.is_file():
            return json.loads(path.read_text())
        spotting = prompt == "Spotting:"
        if spotting and max(image.size) < 1500:
            image = image.resize((image.width * 2, image.height * 2), Image.Resampling.LANCZOS)
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={
                "images_kwargs": {
                    "size": {
                        "shortest_edge": self.min_pixels,
                        "longest_edge": (2048 if spotting else 1280) * 28 * 28,
                    }
                }
            },
        )
        with self.torch.inference_mode():
            ids = self.model.generate(
                **inputs, do_sample=False, use_cache=True, max_new_tokens=max_new_tokens
            )
        tokens = ids[0, inputs["input_ids"].shape[-1] :]
        complete = int(tokens[-1]) == self.processor.tokenizer.eos_token_id
        response = {
            "raw": self.processor.decode(tokens, skip_special_tokens=False),
            "text": self.processor.decode(
                tokens[:-1] if complete else tokens, skip_special_tokens=False
            ),
            "complete": complete,
            "tokens": len(tokens),
            "key": key,
        }
        write_json(path, response)
        return response
