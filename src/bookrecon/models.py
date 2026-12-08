"""Core Pydantic data contracts for fonts and styles."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Box = tuple[float, float, float, float]
Point = tuple[float, float]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True, allow_inf_nan=False)


class FontSpec(Model):
    id: str
    path: str
    sha256: str = ""
    face_index: int = 0
    family: str = ""
    role: Literal["cjk", "latin", "math"] = "cjk"


class StyleSpec(Model):
    id: str
    cjk_font: str
    latin_font: str
    math_font: str
    size: float = Field(default=10, ge=3, le=72)
    cjk_tracking: float = Field(default=0, ge=-0.08, le=0.15)
    latin_tracking: float = Field(default=0, ge=-3, le=5)
    word_space: float = Field(default=1, ge=0.7, le=1.3)
    cjk_latin_space: float = Field(default=0.15, ge=0, le=0.5)
    punct_style: Literal["plain", "quanjiao", "banjiao", "kaiming"] = "plain"
    color: str = "000000"
    role: str = "body"
