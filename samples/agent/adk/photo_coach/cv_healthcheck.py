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

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image

from schema import CVEvidence, NormalizedLine


@dataclass(frozen=True)
class HorizonResult:
    tilt_degrees: float
    line: NormalizedLine


def resize_long_edge(image: Image.Image, max_side: int) -> Image.Image:
    w, h = image.size
    long_edge = max(w, h)
    if long_edge <= max_side:
        return image
    scale = max_side / long_edge
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return image.resize((new_w, new_h), Image.Resampling.LANCZOS)


def compute_cv_evidence(
    image: Image.Image,
) -> tuple[CVEvidence, HorizonResult | None]:
    """Compute a small set of numeric CV evidence for photo critique.

    Note: This is intentionally lightweight (Week 1). Values are "signals", not ground truth.
    """

    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    h, w, _ = rgb.shape

    # Luma (Rec. 709) in [0, 1].
    y = (
        0.2126 * rgb[..., 0].astype(np.float32)
        + 0.7152 * rgb[..., 1].astype(np.float32)
        + 0.0722 * rgb[..., 2].astype(np.float32)
    ) / 255.0

    highlight_clip_ratio = float(np.mean(y >= (250.0 / 255.0)))
    shadow_clip_ratio = float(np.mean(y <= (5.0 / 255.0)))

    # Sharpness proxy: variance of a simple Laplacian.
    gray = y
    lap = (
        -4.0 * gray
        + np.roll(gray, 1, axis=0)
        + np.roll(gray, -1, axis=0)
        + np.roll(gray, 1, axis=1)
        + np.roll(gray, -1, axis=1)
    )
    laplacian_var = float(np.var(lap))

    # Edge density proxy: simple gradient magnitude threshold.
    gx = np.abs(gray[:, 1:] - gray[:, :-1])
    gy = np.abs(gray[1:, :] - gray[:-1, :])
    # Pad back to original shape.
    gx = np.pad(gx, ((0, 0), (0, 1)), mode="edge")
    gy = np.pad(gy, ((0, 1), (0, 0)), mode="edge")
    grad = gx + gy
    edge_density = float(np.mean(grad >= 0.08))

    # White balance hint: compare mean channels (very rough).
    mean_r = float(np.mean(rgb[..., 0]))
    mean_g = float(np.mean(rgb[..., 1]))
    mean_b = float(np.mean(rgb[..., 2]))
    wb_hint = "neutral"
    if mean_r > mean_b + 8:
        wb_hint = "warm"
    elif mean_b > mean_r + 8:
        wb_hint = "cool"
    if mean_g > max(mean_r, mean_b) + 8:
        wb_hint = "greenish"
    elif mean_g < min(mean_r, mean_b) - 8:
        wb_hint = "magenta"

    horizon = _detect_horizon(rgb)

    evidence = CVEvidence(
        tilt_degrees=(horizon.tilt_degrees if horizon else None),
        highlight_clip_ratio=highlight_clip_ratio,
        shadow_clip_ratio=shadow_clip_ratio,
        laplacian_var=laplacian_var,
        edge_density=edge_density,
        wb_bias_hint=wb_hint,
    )
    return evidence, horizon


def _detect_horizon(rgb: np.ndarray) -> HorizonResult | None:
    """Best-effort horizon/tilt detection using Hough lines (OpenCV).

    Returns None if OpenCV is unavailable or no reliable candidate is found.
    """

    try:
        import cv2  # type: ignore
    except Exception:
        return None

    h, w, _ = rgb.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)

    min_len = int(max(w, h) * 0.35)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=80,
        minLineLength=min_len,
        maxLineGap=20,
    )
    if lines is None or len(lines) == 0:
        return None

    best = None
    best_score = -1.0
    for (x1, y1, x2, y2) in lines.reshape(-1, 4):
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        length = math.hypot(dx, dy)
        if length < 1:
            continue

        angle = math.degrees(math.atan2(dy, dx))
        # Normalize to [-90, 90]
        while angle <= -90:
            angle += 180
        while angle > 90:
            angle -= 180

        abs_angle = abs(angle)
        if abs_angle > 25:
            continue

        # Prefer long, near-horizontal lines.
        score = length * (1.0 - (abs_angle / 25.0))
        if score > best_score:
            best_score = score
            best = (x1, y1, x2, y2, angle)

    if best is None:
        return None

    x1, y1, x2, y2, angle = best
    line = NormalizedLine(
        x1=float(x1) / float(w),
        y1=float(y1) / float(h),
        x2=float(x2) / float(w),
        y2=float(y2) / float(h),
    )
    return HorizonResult(tilt_degrees=float(angle), line=line)

