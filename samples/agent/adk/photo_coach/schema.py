# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class NormalizedLine(BaseModel):
    """A line in normalized coordinates (0..1)."""

    model_config = ConfigDict(extra="forbid")

    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)


class CropRect(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    # NOTE: We intentionally avoid `gt=0` because Pydantic encodes it as
    # `exclusiveMinimum`, which is rejected by `google.genai.types.Schema`.
    w: float = Field(ge=0.000001, le=1.0)
    h: float = Field(ge=0.000001, le=1.0)
    reason: str


class Overlays(BaseModel):
    model_config = ConfigDict(extra="forbid")

    horizon_line: NormalizedLine | None = None
    thirds_grid: bool = True
    crop_rects: list[CropRect] = Field(default_factory=list)


class CVEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tilt_degrees: float | None = None
    highlight_clip_ratio: float = Field(ge=0.0, le=1.0)
    shadow_clip_ratio: float = Field(ge=0.0, le=1.0)
    laplacian_var: float = Field(ge=0.0)
    edge_density: float = Field(ge=0.0, le=1.0)
    wb_bias_hint: str = ""


class DimensionScores(BaseModel):
    model_config = ConfigDict(extra="forbid")

    composition: int = Field(ge=0, le=100)
    light: int = Field(ge=0, le=100)
    color: int = Field(ge=0, le=100)
    sharpness: int = Field(ge=0, le=100)
    depth: int = Field(ge=0, le=100)
    mood: int = Field(ge=0, le=100)


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["issue", "strength"]
    title: str
    evidence: str
    severity: int = Field(ge=1, le=5)


class EditRecipe(BaseModel):
    """A compact, tool-agnostic "slider" recipe (Lightroom / mobile editors)."""

    model_config = ConfigDict(extra="forbid")

    exposure: int = Field(ge=-100, le=100, default=0)
    contrast: int = Field(ge=-100, le=100, default=0)
    highlights: int = Field(ge=-100, le=100, default=0)
    shadows: int = Field(ge=-100, le=100, default=0)
    whites: int = Field(ge=-100, le=100, default=0)
    blacks: int = Field(ge=-100, le=100, default=0)
    temp: int = Field(ge=-100, le=100, default=0)
    vibrance: int = Field(ge=-100, le=100, default=0)
    saturation: int = Field(ge=-100, le=100, default=0)
    dehaze: int = Field(ge=-100, le=100, default=0)
    clarity: int = Field(ge=-100, le=100, default=0)


class ReshootPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vantage_point: str
    focal_length_hint: str
    time_weather_hint: str
    checklist: list[str] = Field(default_factory=list)


class PhotoCoachAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    overall_score: int = Field(ge=0, le=100)
    dimension_scores: DimensionScores
    scene_tags: list[str] = Field(default_factory=list)
    cv_evidence: CVEvidence
    overlays: Overlays = Field(default_factory=Overlays)
    key_findings: list[Finding] = Field(default_factory=list)
    edit_recipe: EditRecipe
    reshoot_plan: ReshootPlan
    confidence: float = Field(ge=0.0, le=1.0)


class PhotoCoachRequest(BaseModel):
    """Incoming client payload (sent as a DataPart)."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["single", "compare"] = "single"
    imageBase64: str
    mimeType: str = "image/jpeg"
    imageBase64B: str | None = None
    mimeTypeB: str = "image/jpeg"
    styleGoal: str = "清透"
    notes: str = ""

    @model_validator(mode="after")
    def _validate_mode(self) -> "PhotoCoachRequest":
        if self.mode == "compare" and not self.imageBase64B:
            raise ValueError("imageBase64B is required when mode='compare'")
        return self


class CompareDeltas(BaseModel):
    model_config = ConfigDict(extra="forbid")

    overall: int = Field(ge=-100, le=100)
    composition: int = Field(ge=-100, le=100)
    light: int = Field(ge=-100, le=100)
    color: int = Field(ge=-100, le=100)
    sharpness: int = Field(ge=-100, le=100)
    depth: int = Field(ge=-100, le=100)
    mood: int = Field(ge=-100, le=100)


class PhotoCoachCompareResult(BaseModel):
    """Week 2: deterministic compare result for two photos."""

    model_config = ConfigDict(extra="forbid")

    better: Literal["A", "B", "tie"]
    summary: str
    deltas: CompareDeltas
    a: PhotoCoachAnalysis
    b: PhotoCoachAnalysis
    confidence: float = Field(ge=0.0, le=1.0)
