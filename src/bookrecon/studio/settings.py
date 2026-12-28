"""Local and session VLM settings shared by the workbench and its CLI jobs."""

import os
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import yaml

from ..config import ReconstructionConfig
from ..content.formula_onnx import _find_formula_model_dir
from ..env_store import read_env_file, resolve_env_file, update_env_file
from ..glyphs.font_detector_onnx import _find_model_dir
from ..local_vl import default_vl_model_dir
from ..measure.dewarp import _find_uvdoc_model_path

CONFIG = Path("configs/vision-probe.yaml")


def origin(url: str) -> tuple[str, str, int | None]:
    parsed = httpx.URL(url)
    return parsed.scheme, parsed.host, parsed.port


@dataclass(frozen=True)
class ModelSettings:
    base_url: str
    model: str
    api_key: str = field(default="", repr=False)
    source: str = ""

    @classmethod
    def from_environment(cls):
        original = original_config().vlm
        env_file = read_env_file()
        base_url = (
            os.environ.get("BOOKRECON_VLM_BASE_URL")
            or env_file.get("BOOKRECON_VLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or env_file.get("OPENAI_BASE_URL")
            or original.base_url
        ).strip()
        model = (
            os.environ.get("BOOKRECON_VLM_MODEL")
            or env_file.get("BOOKRECON_VLM_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or env_file.get("OPENAI_MODEL")
            or original.model
        ).strip()
        key_var = original.api_key_env
        shell_key = os.environ.get(key_var, "").strip()
        file_key = env_file.get(key_var, "").strip()
        if not shell_key and not file_key:
            shell_key = os.environ.get("OPENAI_API_KEY", "").strip()
            file_key = env_file.get("OPENAI_API_KEY", "").strip()
        if shell_key:
            return cls(base_url, model, shell_key, "environment")
        if file_key:
            return cls(base_url, model, file_key, "file")
        return cls(base_url, model, "", "")

    def save(self, path: str | Path | None = None) -> "ModelSettings":
        key_var = original_config().vlm.api_key_env
        update_env_file(
            {
                "BOOKRECON_VLM_BASE_URL": self.base_url,
                "BOOKRECON_VLM_MODEL": self.model,
                key_var: self.api_key or None,
            },
            path=path,
        )
        return ModelSettings(
            self.base_url,
            self.model,
            self.api_key,
            "file" if self.api_key else "",
        )

    @property
    def ready(self):
        return bool(self.base_url and self.model and self.api_key)

    def public(self):
        return {
            "base_url": self.base_url,
            "model": self.model,
            "ready": self.ready,
            "key_source": self.source,
        }

    def update(self, data):
        base_url = data["base_url"].strip().rstrip("/")
        model = data["model"].strip()
        key = data["api_key"].strip()
        try:
            parsed = httpx.URL(base_url)
        except httpx.InvalidURL:
            raise ValueError("请输入有效的 API 地址") from None
        if (
            not parsed.host
            or parsed.userinfo
            or parsed.query
            or parsed.fragment
            or not (
                parsed.scheme == "https"
                or parsed.scheme == "http"
                and parsed.host in {"127.0.0.1", "localhost", "::1"}
            )
        ):
            raise ValueError("请使用 HTTPS 地址，本机服务可使用 HTTP。地址中请勿填写凭据。")
        if not model or len(model) > 200:
            raise ValueError("请输入有效的模型名称")
        if key and (not key.isascii() or not key.isprintable() or any(c.isspace() for c in key)):
            raise ValueError("API Key 不能包含空格或换行")
        if key:
            return ModelSettings(base_url, model, key, "session")
        if origin(base_url) == origin(self.base_url):
            return ModelSettings(base_url, model, self.api_key, self.source)
        return ModelSettings(base_url, model)

    def check_connection(self):
        if not self.ready:
            raise ValueError("先填写该服务的 API Key")
        endpoint = self.base_url.rstrip("/").removesuffix("/chat/completions") + "/models"
        try:
            with httpx.stream(
                "GET", endpoint, headers={"Authorization": f"Bearer {self.api_key}"}, timeout=10
            ) as reply:
                status = reply.status_code
        except httpx.HTTPError:
            raise ValueError("无法连接模型服务，请检查地址和网络") from None
        if status in (401, 403):
            raise ValueError("服务拒绝认证，请检查该地址对应的 API Key")
        if status == 404:
            raise ValueError("服务没有在此地址提供模型列表，请检查 API 路径")
        if status != 200:
            raise ValueError(f"模型服务返回 HTTP {status}")
        return {"message": "已连接模型列表接口。图片输入能力需通过重建验证。"}

    def prepare_job(self, folder: Path, env: dict[str, str]) -> Path:
        config = original_config()
        if origin(self.base_url) != origin(config.vlm.base_url):
            config.vlm.thinking_mode = None
            config.vlm.input_price_per_million = None
            config.vlm.output_price_per_million = None
        config.vlm.base_url = self.base_url
        config.vlm.model = self.model
        env.update(
            BOOKRECON_VLM_BASE_URL=self.base_url,
            BOOKRECON_VLM_MODEL=self.model,
        )
        env[config.vlm.api_key_env] = self.api_key
        path = folder / "runtime-config.json"
        path.write_text(config.model_dump_json(indent=2), encoding="utf-8")
        return path


def original_config():
    return ReconstructionConfig.model_validate(yaml.safe_load(CONFIG.read_text()))


def settings_info(settings: ModelSettings):
    original = original_config().vlm
    paddle = default_vl_model_dir()
    env_path = resolve_env_file(for_write=True)
    return {
        "active": settings.public(),
        "original": {"base_url": original.base_url, "model": original.model},
        "env_file": str(env_path) if env_path is not None else None,
        "local_models": {
            paddle.name: (paddle / "model.safetensors").is_file(),
            "YuzuMarker 字体识别": _find_model_dir() is not None,
            "PP-FormulaNet 公式识别": _find_formula_model_dir() is not None,
            "UVDoc 弯曲校正": _find_uvdoc_model_path() is not None,
        },
    }
