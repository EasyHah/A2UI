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

import json
import logging
import os
from typing import Any

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)


def _build_client() -> genai.Client:
    if os.getenv("GOOGLE_GENAI_USE_VERTEXAI") == "TRUE":
        return genai.Client(vertexai=True)
    return genai.Client(api_key=os.environ.get("GEMINI_API_KEY", ""))


def _strip_code_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[-1]
    if s.endswith("```"):
        s = s.rsplit("```", 1)[0]
    return s.strip()


class GeminiVisionProvider:
    def __init__(self, model: str | None = None):
        self._model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self._client = _build_client()

    def analyze(
        self,
        *,
        system_instruction: str,
        prompt: str,
        image_bytes: bytes,
        mime_type: str,
        response_schema: type | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        base_config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
            response_mime_type="application/json",
        )

        contents = types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=prompt),
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            ],
        )

        logger.info("Calling Gemini model=%s", self._model)
        try:
            config = (
                base_config
                if response_schema is None
                else base_config.model_copy(update={"response_schema": response_schema})
            )
            resp = self._client.models.generate_content(
                model=self._model,
                contents=contents,
                config=config,
            )
        except Exception as e:
            # Some schema variants are not accepted by every backend/version.
            if response_schema is None:
                raise
            logger.warning(
                "Gemini call failed with response_schema set; retrying without schema. Error=%s",
                e,
            )
            resp = self._client.models.generate_content(
                model=self._model,
                contents=contents,
                config=base_config,
            )

        raw = (resp.text or "").strip()
        if not raw:
            raise ValueError("Empty response from Gemini.")

        raw = _strip_code_fences(raw)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # Last resort: attempt to extract a JSON object/array from surrounding text.
            candidates = [i for i in (raw.find("{"), raw.find("[")) if i != -1]
            start = min(candidates, default=-1)
            end = max(raw.rfind("}"), raw.rfind("]"))
            if start == -1 or end == -1 or end <= start:
                raise
            return json.loads(raw[start : end + 1])
