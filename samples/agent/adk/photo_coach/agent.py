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

import asyncio
import base64
import hashlib
import io
import json
import logging
import os
from dataclasses import dataclass
from collections.abc import AsyncIterable
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from cache_store import FileJsonCache
from cv_healthcheck import compute_cv_evidence, resize_long_edge
from overlay_renderer import render_overlay_jpeg
from providers.gemini import GeminiVisionProvider
from schema import (
    CompareDeltas,
    CropRect,
    CVEvidence,
    DimensionScores,
    EditRecipe,
    Finding,
    Overlays,
    PhotoCoachAnalysis,
    PhotoCoachCompareResult,
    PhotoCoachRequest,
    ReshootPlan,
)
from ui_builder import build_compare_surface, build_error_surface, build_result_surface

logger = logging.getLogger(__name__)

SYSTEM_INSTRUCTION = (
    "你是专业的风光摄影教练。\n"
    "你会收到一张照片(图片) + CV体检证据(JSON) + 目标风格。\n"
    "你必须输出严格符合给定Schema的JSON(只输出JSON，不要输出多余文本)。\n"
    "要求:\n"
    "- 建议必须可执行(站位/焦段/时间/后期滑杆)。\n"
    "- 必须至少两次引用cv_evidence中的数值作为依据。\n"
    "- 不要编造不存在的EXIF信息。\n"
)


def _decode_base64(data: str) -> bytes:
    # Allow optional data URL prefix: data:image/jpeg;base64,xxxx
    if data.startswith("data:"):
        data = data.split(",", 1)[-1]
    return base64.b64decode(data)


def _safe_mime(mime_type: str) -> str:
    if mime_type.startswith("image/"):
        return mime_type
    return "image/jpeg"


def _hash_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def _clamp_score(v: int) -> int:
    return max(0, min(100, v))


def _fallback_analysis(*, evidence: CVEvidence, style_goal: str) -> PhotoCoachAnalysis:
    """Heuristic fallback when the vision model is unavailable/invalid (Week 1)."""

    base = 75
    composition = base
    light = base
    color = base
    sharpness = base
    depth = base
    mood = base

    if evidence.tilt_degrees is not None and abs(evidence.tilt_degrees) > 1.0:
        composition -= 10

    light -= int(min(30, evidence.highlight_clip_ratio * 500))
    light -= int(min(30, evidence.shadow_clip_ratio * 500))

    if evidence.laplacian_var < 0.0005:
        sharpness -= 20

    dimension_scores = DimensionScores(
        composition=_clamp_score(composition),
        light=_clamp_score(light),
        color=_clamp_score(color),
        sharpness=_clamp_score(sharpness),
        depth=_clamp_score(depth),
        mood=_clamp_score(mood),
    )
    overall = int(
        round(
            (
                dimension_scores.composition
                + dimension_scores.light
                + dimension_scores.color
                + dimension_scores.sharpness
                + dimension_scores.depth
                + dimension_scores.mood
            )
            / 6.0
        )
    )

    findings: list[Finding] = []
    if evidence.tilt_degrees is not None and abs(evidence.tilt_degrees) > 1.0:
        findings.append(
            Finding(
                type="issue",
                title="地平线/画面倾斜",
                evidence=f"检测到倾斜角约 {evidence.tilt_degrees:.2f} deg",
                severity=3,
            )
        )
    if evidence.highlight_clip_ratio > 0.01:
        findings.append(
            Finding(
                type="issue",
                title="高光可能过曝",
                evidence=f"高光剪切比例 {evidence.highlight_clip_ratio:.3f}",
                severity=3,
            )
        )
    if evidence.shadow_clip_ratio > 0.01:
        findings.append(
            Finding(
                type="issue",
                title="暗部可能死黑",
                evidence=f"暗部剪切比例 {evidence.shadow_clip_ratio:.3f}",
                severity=2,
            )
        )
    if not findings:
        findings.append(
            Finding(
                type="strength",
                title="曝光与清晰度基础正常",
                evidence="CV体检未发现明显剪切或模糊信号",
                severity=2,
            )
        )

    edit_recipe = EditRecipe(
        highlights=-40 if evidence.highlight_clip_ratio > 0.01 else 0,
        shadows=40 if evidence.shadow_clip_ratio > 0.01 else 0,
        dehaze=10 if style_goal in ("史诗对比", "冷峻") else 0,
        clarity=10,
        vibrance=10 if style_goal in ("清透", "暖霞") else 0,
        temp=10 if style_goal == "暖霞" else 0,
    )

    reshoot_plan = ReshootPlan(
        vantage_point="尝试降低机位并加入清晰前景(石头/草/水纹)以增强空间层次。",
        focal_length_hint="优先 24-70mm：24-35mm 用于大场景；50-70mm 用于压缩层次。",
        time_weather_hint="优先日出/日落或阴天柔光；有云层/薄雾更利于层次与氛围。",
        checklist=[
            "打开网格线并先校准地平线",
            "确认高光不过曝(必要时-0.3~-1EV)",
            "使用三脚架/更快快门避免抖动",
        ],
    )

    return PhotoCoachAnalysis(
        overall_score=_clamp_score(overall),
        dimension_scores=dimension_scores,
        scene_tags=["landscape"],
        cv_evidence=evidence,
        overlays=Overlays(),
        key_findings=findings,
        edit_recipe=edit_recipe,
        reshoot_plan=reshoot_plan,
        confidence=0.2,
    )


@dataclass(frozen=True)
class _AnalyzedImage:
    original_url: str
    overlay_url: str
    analysis: PhotoCoachAnalysis


class PhotoCoachAgent:
    SUPPORTED_CONTENT_TYPES = ["text", "text/plain", "application/json+a2ui"]

    def __init__(self, base_url: str, use_ui: bool = True):
        self.base_url = base_url.rstrip("/")
        self.use_ui = use_ui
        provider = os.getenv("VISION_PROVIDER", "gemini").lower().strip()
        if provider != "gemini":
            raise ValueError(
                f"Unsupported VISION_PROVIDER={provider!r}. This sample currently supports only 'gemini'."
            )
        self._provider: GeminiVisionProvider | None = None

        self._uploads_dir = Path(__file__).parent / "images" / "uploads"
        self._uploads_dir.mkdir(parents=True, exist_ok=True)

        self._overlays_dir = Path(__file__).parent / "images" / "overlays"
        self._overlays_dir.mkdir(parents=True, exist_ok=True)

        self._cache = FileJsonCache(Path(__file__).parent / "cache")

    def get_processing_message(self) -> str:
        return "Analyzing your photo..."

    async def stream(
        self, request: PhotoCoachRequest, session_id: str
    ) -> AsyncIterable[dict[str, Any]]:
        del session_id  # Week 2: stateless

        try:
            if request.mode == "compare":
                yield {
                    "is_task_complete": False,
                    "updates": "Analyzing Photo A...",
                }
                a = await self._analyze_one(
                    image_base64=request.imageBase64,
                    mime_type=request.mimeType,
                    style_goal=request.styleGoal,
                    notes=request.notes,
                )

                yield {
                    "is_task_complete": False,
                    "updates": "Analyzing Photo B...",
                }
                assert request.imageBase64B is not None  # validated by schema
                b = await self._analyze_one(
                    image_base64=request.imageBase64B,
                    mime_type=request.mimeTypeB,
                    style_goal=request.styleGoal,
                    notes=request.notes,
                )

                yield {
                    "is_task_complete": False,
                    "updates": "Building comparison...",
                }
                compare = self._compare_analyses(a.analysis, b.analysis)

                if self.use_ui:
                    ui_messages = build_compare_surface(
                        original_url_a=a.original_url,
                        overlay_url_a=a.overlay_url,
                        analysis_a=a.analysis,
                        original_url_b=b.original_url,
                        overlay_url_b=b.overlay_url,
                        analysis_b=b.analysis,
                        compare=compare,
                    )
                    content = (
                        "---a2ui_JSON---\n```json\n"
                        + json.dumps(ui_messages, ensure_ascii=False)
                        + "\n```"
                    )
                    yield {"is_task_complete": True, "content": content}
                    return

                yield {
                    "is_task_complete": True,
                    "content": json.dumps(
                        compare.model_dump(), ensure_ascii=False, indent=2
                    ),
                }
                return

            # Single photo
            yield {"is_task_complete": False, "updates": "Analyzing photo..."}
            one = await self._analyze_one(
                image_base64=request.imageBase64,
                mime_type=request.mimeType,
                style_goal=request.styleGoal,
                notes=request.notes,
            )

            if self.use_ui:
                ui_messages = build_result_surface(
                    original_url=one.original_url,
                    overlay_url=one.overlay_url,
                    analysis=one.analysis,
                )
                content = (
                    "---a2ui_JSON---\n```json\n"
                    + json.dumps(ui_messages, ensure_ascii=False)
                    + "\n```"
                )
                yield {"is_task_complete": True, "content": content}
                return

            yield {
                "is_task_complete": True,
                "content": json.dumps(
                    one.analysis.model_dump(), ensure_ascii=False, indent=2
                ),
            }
        except Exception as e:
            logger.exception("PhotoCoachAgent failed: %s", e)
            msg = (
                "Failed to analyze the image(s). "
                "Please verify your API key and try smaller images."
            )
            if self.use_ui:
                ui_messages = build_error_surface(msg)
                content = (
                    "---a2ui_JSON---\n```json\n"
                    + json.dumps(ui_messages, ensure_ascii=False)
                    + "\n```"
                )
                yield {"is_task_complete": True, "content": content}
                return
            yield {"is_task_complete": True, "content": f"Error: {msg}"}

    def _build_prompt(
        self, *, style_goal: str, notes: str, cv_evidence: dict[str, Any]
    ) -> str:
        schema = PhotoCoachAnalysis.model_json_schema()
        return (
            "目标风格: "
            + (style_goal or "清透")
            + "\n"
            + "用户备注: "
            + (notes or "")
            + "\n\n"
            + "cv_evidence(JSON):\n"
            + json.dumps(cv_evidence, ensure_ascii=False)
            + "\n\n"
            + "如果你有裁切建议，请填写 overlays.crop_rects（坐标归一化到 0..1，字段为 x,y,w,h，并写 reason）。\n"
            + "你必须输出严格匹配下面JSON Schema的JSON对象:\n"
            + json.dumps(schema, ensure_ascii=False)
        )

    def _decode_and_preprocess(
        self, *, image_base64: str, mime_type: str
    ) -> tuple[Image.Image, bytes, str]:
        del mime_type  # PIL sniffs the content; output is always JPEG

        raw_bytes = _decode_base64(image_base64)
        img = Image.open(io.BytesIO(raw_bytes))
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")

        max_side = int(os.getenv("PHOTO_COACH_MAX_SIDE", "1536"))
        img = resize_long_edge(img, max_side=max_side)

        out_bytes_io = io.BytesIO()
        img.save(out_bytes_io, format="JPEG", quality=85, optimize=True)
        image_bytes = out_bytes_io.getvalue()

        image_id = _hash_bytes(image_bytes)
        image_path = self._uploads_dir / f"{image_id}.jpg"
        if not image_path.exists():
            image_path.write_bytes(image_bytes)

        image_url = f"{self.base_url}/static/uploads/{image_path.name}"
        return img, image_bytes, image_url

    def _build_cache_key(self, *, image_id: str, style_goal: str, notes: str, source: str) -> str:
        payload = {
            "v": 2,
            "image": image_id,
            "style": style_goal,
            "notes": notes,
            "source": source,
        }
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:24]

    def _build_overlay_key(self, *, image_id: str, overlays: Overlays, tilt_degrees: float | None) -> str:
        payload = {
            "v": 1,
            "image": image_id,
            "tilt": tilt_degrees,
            "overlays": overlays.model_dump(),
        }
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:24]

    def _add_horizon_crop_suggestions(self, overlays: Overlays) -> Overlays:
        """If the horizon is detected and the model didn't propose crops, propose two simple crops.

        - Horizon at 1/3: emphasize foreground
        - Horizon at 2/3: emphasize sky
        """

        if overlays.horizon_line is None:
            return overlays
        if overlays.crop_rects:
            return overlays

        horizon_y = float((overlays.horizon_line.y1 + overlays.horizon_line.y2) / 2.0)

        rects: list[CropRect] = []
        for target_y, reason in (
            (1.0 / 3.0, "Crop: foreground (horizon ~ 1/3)"),
            (2.0 / 3.0, "Crop: sky (horizon ~ 2/3)"),
        ):
            top_crop = 0.0
            bottom_crop = 0.0
            if horizon_y > target_y:
                # Move horizon up by cropping top.
                top_crop = (horizon_y - target_y) / (1.0 - target_y)
            elif horizon_y < target_y and target_y > 0:
                # Move horizon down by cropping bottom.
                bottom_crop = 1.0 - (horizon_y / target_y)

            max_crop = 0.35
            top_crop = max(0.0, min(max_crop, top_crop))
            bottom_crop = max(0.0, min(max_crop, bottom_crop))
            crop_h = 1.0 - top_crop - bottom_crop
            if crop_h < 0.6:
                continue

            rects.append(
                CropRect(x=0.0, y=top_crop, w=1.0, h=crop_h, reason=reason)
            )

        if not rects:
            return overlays
        return overlays.model_copy(update={"crop_rects": rects})

    async def _analyze_one(
        self,
        *,
        image_base64: str,
        mime_type: str,
        style_goal: str,
        notes: str,
    ) -> _AnalyzedImage:
        img, image_bytes, image_url = await asyncio.to_thread(
            self._decode_and_preprocess,
            image_base64=image_base64,
            mime_type=mime_type,
        )

        evidence, horizon = await asyncio.to_thread(compute_cv_evidence, img)

        disable_model = os.getenv("PHOTO_COACH_DISABLE_MODEL", "").upper() in (
            "1",
            "TRUE",
            "YES",
        )
        disable_cache = os.getenv("PHOTO_COACH_DISABLE_CACHE", "").upper() in (
            "1",
            "TRUE",
            "YES",
        )

        if not disable_model and self._provider is None:
            try:
                self._provider = GeminiVisionProvider()
            except Exception as e:
                logger.warning(
                    "Gemini provider unavailable; using fallback analysis. Error=%s",
                    e,
                )
                disable_model = True

        model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        source = "fallback" if disable_model else f"gemini:{model_name}"

        image_id = _hash_bytes(image_bytes)
        cache_key = self._build_cache_key(
            image_id=image_id, style_goal=style_goal, notes=notes, source=source
        )

        analysis: PhotoCoachAnalysis | None = None
        if not disable_cache:
            cached = self._cache.get(cache_key)
            if cached is not None:
                try:
                    analysis = PhotoCoachAnalysis.model_validate(cached)
                except Exception:
                    analysis = None

        if analysis is None:
            model_failed = False
            model_error: Exception | None = None
            if disable_model:
                analysis = _fallback_analysis(evidence=evidence, style_goal=style_goal)
            else:
                assert self._provider is not None
                try:
                    prompt = self._build_prompt(
                        style_goal=style_goal,
                        notes=notes,
                        cv_evidence=evidence.model_dump(),
                    )
                    response_schema = PhotoCoachAnalysis.model_json_schema()

                    analysis_tmp = None
                    max_retries = 1
                    attempt = 0
                    last_error: Exception | None = None
                    while attempt <= max_retries:
                        attempt += 1
                        try:
                            model_output = await asyncio.to_thread(
                                self._provider.analyze,
                                system_instruction=SYSTEM_INSTRUCTION,
                                prompt=prompt,
                                image_bytes=image_bytes,
                                mime_type="image/jpeg",
                                response_schema=response_schema,
                            )
                            analysis_tmp = PhotoCoachAnalysis.model_validate(model_output)
                            break
                        except Exception as e:
                            last_error = e
                            if attempt > max_retries:
                                raise
                            prompt = (
                                prompt
                                + "\n\n"
                                + "你的上一次输出无效。"
                                + "你必须只输出一个JSON对象，且严格符合Schema。"
                                + f"错误信息: {e}"
                            )

                    if analysis_tmp is None:
                        raise RuntimeError(
                            f"Failed to produce a valid analysis: {last_error}"
                        )
                    analysis = analysis_tmp
                except Exception as e:
                    model_failed = True
                    model_error = e
                    logger.warning(
                        "Vision model call failed; returning fallback analysis. Error=%s",
                        e,
                    )
                    analysis = _fallback_analysis(
                        evidence=evidence, style_goal=style_goal
                    )

                # Cache only when the source matches the actual computation.
                # If the model fails, do NOT cache the fallback under the gemini cache key.
                if (not disable_cache) and (disable_model or not model_failed):
                    self._cache.set(cache_key, analysis.model_dump())

            if model_failed and model_error is not None:
                err = f"{type(model_error).__name__}: {model_error}"
                err = (err[:200] + "...") if len(err) > 200 else err
                analysis = analysis.model_copy(
                    update={
                        "key_findings": [
                            Finding(
                                type="issue",
                                title="Gemini调用失败，已回退到CV分析",
                                evidence=err,
                                severity=2,
                            ),
                            *analysis.key_findings,
                        ]
                    }
                )

        # Overwrite evidence / horizon with computed values (avoid model drift).
        overlays = analysis.overlays
        if horizon is not None:
            overlays = overlays.model_copy(update={"horizon_line": horizon.line})
        overlays = overlays.model_copy(update={"thirds_grid": True})
        overlays = self._add_horizon_crop_suggestions(overlays)
        analysis = analysis.model_copy(
            update={
                "cv_evidence": evidence,
                "overlays": overlays,
            }
        )

        overlay_key = self._build_overlay_key(
            image_id=image_id, overlays=analysis.overlays, tilt_degrees=evidence.tilt_degrees
        )
        overlay_path = self._overlays_dir / f"{overlay_key}.jpg"
        if not overlay_path.exists():
            await asyncio.to_thread(
                render_overlay_jpeg,
                image=img,
                overlays=analysis.overlays,
                tilt_degrees=evidence.tilt_degrees,
                out_path=overlay_path,
            )

        overlay_url = f"{self.base_url}/static/overlays/{overlay_path.name}"
        return _AnalyzedImage(
            original_url=image_url,
            overlay_url=overlay_url,
            analysis=analysis,
        )

    def _compare_analyses(
        self, a: PhotoCoachAnalysis, b: PhotoCoachAnalysis
    ) -> PhotoCoachCompareResult:
        deltas = CompareDeltas(
            overall=b.overall_score - a.overall_score,
            composition=b.dimension_scores.composition - a.dimension_scores.composition,
            light=b.dimension_scores.light - a.dimension_scores.light,
            color=b.dimension_scores.color - a.dimension_scores.color,
            sharpness=b.dimension_scores.sharpness - a.dimension_scores.sharpness,
            depth=b.dimension_scores.depth - a.dimension_scores.depth,
            mood=b.dimension_scores.mood - a.dimension_scores.mood,
        )

        diff = deltas.overall
        if abs(diff) <= 3:
            better: str = "tie"
        else:
            better = "B" if diff > 0 else "A"

        # Build a short, actionable summary from numeric deltas + CV evidence.
        dims = [
            ("构图", deltas.composition),
            ("光线", deltas.light),
            ("色彩", deltas.color),
            ("清晰", deltas.sharpness),
            ("层次", deltas.depth),
            ("氛围", deltas.mood),
        ]
        dims.sort(key=lambda x: abs(x[1]), reverse=True)
        top = ", ".join([f"{name} {d:+d}" for name, d in dims[:3]])

        ev_a = a.cv_evidence
        ev_b = b.cv_evidence
        extra = (
            f"CV对比: 高光剪切 {ev_a.highlight_clip_ratio:.3f}->{ev_b.highlight_clip_ratio:.3f}, "
            f"暗部剪切 {ev_a.shadow_clip_ratio:.3f}->{ev_b.shadow_clip_ratio:.3f}, "
            f"清晰度(lap var) {ev_a.laplacian_var:.4f}->{ev_b.laplacian_var:.4f}."
        )

        if better == "tie":
            summary = (
                "两张整体接近。"
                f" 主要差异: {top}。\n"
                + extra
                + "\n建议: 结合你的创作目标(更强调前景/云层/色彩氛围)选择，并再微调曝光与裁切。"
            )
        else:
            win = "B" if better == "B" else "A"
            lose = "A" if win == "B" else "B"
            summary = (
                f"更推荐 {win}。"
                f" 主要差异(以B-A计): {top}。\n"
                + extra
                + f"\n建议: 选 {win} 作为发布/后期基底；若想提升 {lose}，优先把差距最大的两个维度补齐。"
            )

        confidence = min(0.9, 0.35 + (abs(diff) / 100.0))
        return PhotoCoachCompareResult(
            better=better,  # type: ignore[arg-type]
            summary=summary,
            deltas=deltas,
            a=a,
            b=b,
            confidence=confidence,
        )
