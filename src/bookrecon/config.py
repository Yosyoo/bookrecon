from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field

from .env_store import read_env_file
from .models import Model

DEFAULT_RUN_DIR = Path("results/runs")


class VLMConfig(Model):
    base_url: str = ""
    model: str = ""
    api_key_env: str = "BOOKRECON_VLM_API_KEY"
    timeout: float = 180
    max_tokens: int = 8192
    thinking_mode: Literal["enabled", "disabled"] | None = None
    max_image_edge: int = 1600
    input_price_per_million: float | None = Field(default=None, ge=0)
    output_price_per_million: float | None = Field(default=None, ge=0)


class ReconstructionConfig(Model):
    vlm: VLMConfig = Field(default_factory=VLMConfig)

    @classmethod
    def load(cls, path: str | Path | None = None) -> ReconstructionConfig:
        data = yaml.safe_load(Path(path).read_text()) if path else {}
        config = cls.model_validate(data or {})
        env_values = read_env_file()
        for key in (config.vlm.api_key_env, "OPENAI_API_KEY"):
            if key and not os.environ.get(key) and env_values.get(key):
                os.environ[key] = env_values[key]
        config.vlm.base_url = (
            os.environ.get("BOOKRECON_VLM_BASE_URL")
            or env_values.get("BOOKRECON_VLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or env_values.get("OPENAI_BASE_URL")
            or config.vlm.base_url
        )
        config.vlm.model = (
            os.environ.get("BOOKRECON_VLM_MODEL")
            or env_values.get("BOOKRECON_VLM_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or env_values.get("OPENAI_MODEL")
            or config.vlm.model
        )
        if not os.environ.get(config.vlm.api_key_env) and os.environ.get("OPENAI_API_KEY"):
            config.vlm.api_key_env = "OPENAI_API_KEY"
        return config

    def missing_credentials(self) -> list[str]:
        missing = []
        if not self.vlm.base_url:
            missing.append("BOOKRECON_VLM_BASE_URL (or vlm.base_url)")
        if not self.vlm.model:
            missing.append("BOOKRECON_VLM_MODEL (or vlm.model)")
        if not os.environ.get(self.vlm.api_key_env):
            missing.append(self.vlm.api_key_env)
        return missing
