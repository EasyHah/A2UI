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

import logging
import os

import click
from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentSkill
from a2ui.extension.a2ui_extension import get_a2ui_agent_extension
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from starlette.staticfiles import StaticFiles

from agent import PhotoCoachAgent
from agent_executor import PhotoCoachAgentExecutor

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MissingAPIKeyError(Exception):
    """Exception for missing API key."""


@click.command()
@click.option("--host", default="localhost")
@click.option("--port", default=10004)
def main(host: str, port: int) -> None:
    try:
        # Check for API key only if Vertex AI is not configured.
        disable_model = os.getenv("PHOTO_COACH_DISABLE_MODEL", "").upper() in (
            "1",
            "TRUE",
            "YES",
        )
        if (not disable_model) and (not os.getenv("GOOGLE_GENAI_USE_VERTEXAI") == "TRUE"):
            if not os.getenv("GEMINI_API_KEY"):
                raise MissingAPIKeyError(
                    "GEMINI_API_KEY environment variable not set and GOOGLE_GENAI_USE_VERTEXAI is not TRUE."
                )

        capabilities = AgentCapabilities(
            streaming=True,
            extensions=[get_a2ui_agent_extension()],
        )
        skill = AgentSkill(
            id="analyze_landscape_photo",
            name="Analyze Landscape Photo",
            description="Analyzes one (or two) landscape photos and returns an aesthetic critique plus CV healthcheck evidence.",
            tags=["photo", "landscape", "critique"],
            examples=[
                "Upload one landscape photo and ask for composition + edit recipe.",
                "Upload two landscape photos to compare and pick the better one.",
            ],
        )

        base_url = f"http://{host}:{port}"

        agent_card = AgentCard(
            name="Photo Coach Agent",
            description="Landscape photo coach with CV evidence (Week 2).",
            url=base_url,
            version="0.1.0",
            default_input_modes=PhotoCoachAgent.SUPPORTED_CONTENT_TYPES,
            default_output_modes=PhotoCoachAgent.SUPPORTED_CONTENT_TYPES,
            capabilities=capabilities,
            skills=[skill],
        )

        agent_executor = PhotoCoachAgentExecutor(base_url=base_url)
        request_handler = DefaultRequestHandler(
            agent_executor=agent_executor,
            task_store=InMemoryTaskStore(),
        )
        server = A2AStarletteApplication(
            agent_card=agent_card, http_handler=request_handler
        )

        import uvicorn

        app = server.build()

        app.add_middleware(
            CORSMiddleware,
            allow_origin_regex=r"http://localhost:\d+",
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        # Serve uploaded images.
        app.mount(
            "/static",
            StaticFiles(directory=os.path.join(os.path.dirname(__file__), "images")),
            name="static",
        )

        uvicorn.run(app, host=host, port=port)
    except MissingAPIKeyError as e:
        logger.error("Error: %s", e)
        raise SystemExit(1)
    except Exception as e:
        logger.error("An error occurred during server startup: %s", e)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
