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

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import (
    DataPart,
    Part,
    Task,
    TaskState,
    TextPart,
    UnsupportedOperationError,
)
from a2a.utils import new_agent_parts_message, new_agent_text_message, new_task
from a2a.utils.errors import ServerError
from a2ui.extension.a2ui_extension import create_a2ui_part, try_activate_a2ui_extension

from agent import PhotoCoachAgent
from schema import PhotoCoachRequest

logger = logging.getLogger(__name__)


class PhotoCoachAgentExecutor(AgentExecutor):
    def __init__(self, base_url: str):
        self.ui_agent = PhotoCoachAgent(base_url=base_url, use_ui=True)
        self.text_agent = PhotoCoachAgent(base_url=base_url, use_ui=False)

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        use_ui = try_activate_a2ui_extension(context)
        agent = self.ui_agent if use_ui else self.text_agent

        payload: PhotoCoachRequest | None = None
        if context.message and context.message.parts:
            for part in context.message.parts:
                if isinstance(part.root, DataPart):
                    data = part.root.data or {}
                    if isinstance(data, dict) and "photoCoach" in data:
                        try:
                            payload = PhotoCoachRequest.model_validate(data["photoCoach"])
                            break
                        except Exception as e:
                            logger.warning("Invalid photoCoach payload: %s", e)
                elif isinstance(part.root, TextPart):
                    text = (part.root.text or "").strip()
                    if text.startswith("{") and "photoCoach" in text:
                        try:
                            obj = json.loads(text)
                            payload = PhotoCoachRequest.model_validate(obj["photoCoach"])
                            break
                        except Exception:
                            pass

        if payload is None:
            msg = (
                "This agent expects an upload payload (DataPart with key 'photoCoach'). "
                "Open the Lit shell with '?app=photo' and upload one (or two) images."
            )
            task = context.current_task or new_task(context.message)
            if not context.current_task:
                await event_queue.enqueue_event(task)
            updater = TaskUpdater(event_queue, task.id, task.context_id)
            await updater.update_status(
                TaskState.input_required,
                new_agent_text_message(msg, task.context_id, task.id),
            )
            return

        task = context.current_task
        if not task:
            task = new_task(context.message)
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task.id, task.context_id)

        async for item in agent.stream(payload, task.context_id):
            if not item["is_task_complete"]:
                await updater.update_status(
                    TaskState.working,
                    new_agent_text_message(item["updates"], task.context_id, task.id),
                )
                continue

            content = item["content"]
            final_parts: list[Part] = []

            if "---a2ui_JSON---" in content:
                _, json_string = content.split("---a2ui_JSON---", 1)
                json_string_cleaned = (
                    json_string.strip().lstrip("```json").rstrip("```").strip()
                )
                ui_messages = json.loads(json_string_cleaned)
                if isinstance(ui_messages, list):
                    for msg in ui_messages:
                        final_parts.append(create_a2ui_part(msg))
                else:
                    final_parts.append(create_a2ui_part(ui_messages))
            else:
                final_parts.append(Part(root=TextPart(text=content.strip())))

            await updater.update_status(
                TaskState.input_required,
                new_agent_parts_message(final_parts, task.context_id, task.id),
                final=False,
            )
            break

    async def cancel(
        self, request: RequestContext, event_queue: EventQueue
    ) -> Task | None:
        raise ServerError(error=UnsupportedOperationError())
