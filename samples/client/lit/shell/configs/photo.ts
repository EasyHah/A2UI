/*
 Copyright 2025 Google LLC

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

      https://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 */

import { AppConfig } from "./types.js";

export const config: AppConfig = {
  key: "photo",
  title: "Photo Coach (Landscape)",
  background: `radial-gradient(
    at 0% 0%,
    light-dark(rgba(34, 197, 94, 0.18), rgba(34, 197, 94, 0.10)) 0px,
    transparent 50%
  ),
  radial-gradient(
    at 100% 0%,
    light-dark(rgba(59, 130, 246, 0.18), rgba(59, 130, 246, 0.10)) 0px,
    transparent 50%
  ),
  linear-gradient(
    120deg,
    light-dark(#f0fdf4, #0b1220) 0%,
    light-dark(#ecfeff, #0f172a) 100%
  )`,
  placeholder: "Upload Photo A (required), Photo B (optional).",
  loadingText: ["Analyzing...", "Running CV checks...", "Asking Gemini..."],
  serverUrl: "http://localhost:10004",
};
