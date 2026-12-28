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
    structured_output: bool = False
    max_tokens: int = 8192
    thinking_mode: Literal["enabled", "disabled"] | None = None
    contract_attempts: int = Field(default=2, ge=1, le=2)
    max_image_edge: int = 1600
    input_price_per_million: float | None = Field(default=None, ge=0)
    output_price_per_million: float | None = Field(default=None, ge=0)


class OCRConfig(Model):
    provider: Literal["paddle", "paddle_local"] = "paddle_local"
    endpoint: str = "https://paddleocr.aistudio-app.com/api/v2/ocr/jobs"
    token_env: str = "PADDLEOCR_ACCESS_TOKEN"
    timeout: float = 180
    poll_interval: float = 2
    max_poll_seconds: float = 600
    price_per_page: float | None = Field(default=None, ge=0)
    transport: Literal["official", "self_hosted"] = "official"
    local_vl_model: str | None = None
    rapidocr_threads: int = Field(default=2, ge=1, le=32)
    upright_scan_refinement: bool = True


class BudgetConfig(Model):
    amount: float | None = Field(default=None, gt=0)
    currency: str = "CNY"
    max_vlm_calls: int = Field(default=6, ge=0)
    max_ocr_calls: int = Field(default=4, ge=0)
    allow_unknown_cost: bool = False


class ReconstructionConfig(Model):
    work_dir: str = "work"
    output_dir: str = str(DEFAULT_RUN_DIR)
    dpi: int = Field(default=300, ge=100, le=600)
    infer_book_layout: bool = True
    fit_book_frame: bool = True
    frame_sample_pages: list[int] | None = None
    render_dpi: int = Field(default=150, ge=72, le=600)
    renderer_backend: Literal["native", "legacy-xelatex"] = "native"
    max_rounds: int = Field(default=3, ge=0, le=10)
    no_improvement_limit: int = 2
    candidate_limit: int = Field(default=4, ge=1, le=8)
    max_render_calls: int = Field(default=16, ge=1, le=5000)
    geometry_tolerance_bp: float = 1
    minimum_text_fraction: float = 0.95
    shared_styles: bool = True
    visual_feedback: bool = True
    uvdoc_repo: str | None = None
    uvdoc_checkpoint: str | None = None
    vlm: VLMConfig = Field(default_factory=VLMConfig)
    ocr: OCRConfig = Field(default_factory=OCRConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)

    @classmethod
    def load(cls, path: str | Path | None = None) -> ReconstructionConfig:
        data = yaml.safe_load(Path(path).read_text()) if path else {}
        config = cls.model_validate(data or {})
        env_values = read_env_file()
        for key in (config.vlm.api_key_env, "OPENAI_API_KEY", config.ocr.token_env):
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

    def missing_credentials(self, *, include_vlm=True, include_ocr=True) -> list[str]:
        missing = []
        names = []
        if include_vlm:
            if not self.vlm.base_url:
                missing.append("BOOKRECON_VLM_BASE_URL (or vlm.base_url)")
            if not self.vlm.model:
                missing.append("BOOKRECON_VLM_MODEL (or vlm.model)")
            names.append(self.vlm.api_key_env)
        if include_ocr and self.ocr.provider == "paddle":
            names.append(self.ocr.token_env)
        for name in names:
            if not os.environ.get(name) and name not in missing:
                missing.append(name)
        return missing
