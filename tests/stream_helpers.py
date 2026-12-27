"""Drain a StreamContext and return the decoded UI message chunks."""

import json

from ai_sdk_stream_python import StreamContext


async def collect(ctx: StreamContext) -> list[dict]:
    events = []
    async for raw in ctx.stream():
        body = raw.strip().removeprefix("data: ")
        if body == "[DONE]":
            break
        events.append(json.loads(body))
    return events
