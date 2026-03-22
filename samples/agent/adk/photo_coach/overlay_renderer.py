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

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from schema import Overlays


def render_overlay_jpeg(
    *,
    image: Image.Image,
    overlays: Overlays,
    tilt_degrees: float | None,
    out_path: Path,
) -> None:
    """Render simple overlays onto the image (Week 2).

    The output is a standalone JPEG so it can be shown with the built-in A2UI Image component.
    """

    img = image.convert("RGB").copy()
    w, h = img.size

    draw = ImageDraw.Draw(img, "RGBA")
    font = ImageFont.load_default()

    # Thirds grid (semi-transparent white).
    if overlays.thirds_grid:
        grid = (255, 255, 255, 140)
        for x in (w / 3.0, 2.0 * w / 3.0):
            draw.line([(x, 0), (x, h)], fill=grid, width=max(1, w // 600))
        for y in (h / 3.0, 2.0 * h / 3.0):
            draw.line([(0, y), (w, y)], fill=grid, width=max(1, h // 600))

    # Horizon line (yellow) if available.
    if overlays.horizon_line is not None:
        line = overlays.horizon_line
        x1 = line.x1 * w
        y1 = line.y1 * h
        x2 = line.x2 * w
        y2 = line.y2 * h
        draw.line([(x1, y1), (x2, y2)], fill=(255, 215, 0, 220), width=max(2, w // 300))

    # Crop rectangles (green).
    for rect in overlays.crop_rects[:5]:
        x1 = rect.x * w
        y1 = rect.y * h
        x2 = (rect.x + rect.w) * w
        y2 = (rect.y + rect.h) * h
        draw.rectangle(
            [(x1, y1), (x2, y2)],
            outline=(0, 255, 120, 220),
            width=max(2, w // 300),
        )
        label = rect.reason[:40]
        draw.text((x1 + 6, y1 + 6), label, fill=(0, 0, 0, 200), font=font)
        draw.text((x1 + 5, y1 + 5), label, fill=(0, 255, 120, 255), font=font)

    # Title text.
    title = "overlay"
    if tilt_degrees is not None:
        title += f"  tilt={tilt_degrees:+.2f}deg"
    draw.rectangle([(0, 0), (w, 24)], fill=(0, 0, 0, 120))
    draw.text((8, 6), title, fill=(255, 255, 255, 230), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="JPEG", quality=85, optimize=True)

