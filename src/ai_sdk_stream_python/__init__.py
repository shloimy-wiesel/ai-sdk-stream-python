"""
ai-sdk-stream-python
====================

A Python library for building Vercel AI SDK v6 UIMessageStream-compatible
streaming backends.

Core idea (inspired by llama-index-workflows):
  - ``StreamContext`` holds shared **state** (``ctx.store.get/set``) and
    emits **typed stream events** (``ctx.write_text``, ``ctx.write_reasoning``,
    ``ctx.begin_tool_call``, …).
  - The context tracks the stream lifecycle so you never have to manually emit
    ``start``, ``start-step``, ``text-start`` etc. — they are auto-emitted.
  - All wire-protocol events are **Pydantic models** (``TextDeltaEvent``, …).

Quickstart::

    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse
    from ai_sdk_stream_python import StreamContext

    app = FastAPI()


    @app.post("/chat")
    async def chat():
        ctx = StreamContext()

        async def _work(c: StreamContext) -> None:
            await c.write_text("Hello ")
            await c.write_text("world!")

        await ctx.run(_work)
        return StreamingResponse(
            ctx.stream(),
            media_type="text/event-stream",
            headers=ctx.response_headers,
        )
"""

from .collect import DataPartRecord as DataPartRecord
from .collect import FileRecord as FileRecord
from .collect import PartRecord as PartRecord
from .collect import ReasoningPartRecord as ReasoningPartRecord
from .collect import SourceRecord as SourceRecord
from .collect import StepStartRecord as StepStartRecord
from .collect import StreamRecord as StreamRecord
from .collect import TextPartRecord as TextPartRecord
from .collect import ToolCallRecord as ToolCallRecord
from .context import OnFinishCallback, StreamContext, ToolCallHandle
from .events import (
    AbortEvent,
    BaseEvent,
    DataEvent,
    ErrorEvent,
    FileEvent,
    FinishEvent,
    FinishStepEvent,
    ReasoningDeltaEvent,
    ReasoningEndEvent,
    ReasoningStartEvent,
    SourceUrlEvent,
    StartEvent,
    StartStepEvent,
    TextDeltaEvent,
    TextEndEvent,
    TextStartEvent,
    ToolInputAvailableEvent,
    ToolInputDeltaEvent,
    ToolInputStartEvent,
    ToolOutputAvailableEvent,
    ToolOutputErrorEvent,
    UIMessageStreamEvent,
)
from .state import StateStore
from .types import (
    ChatRequest,
    DataUIPart,
    FileUIPart,
    MessagePart,
    ReasoningUIPart,
    SourceDocumentUIPart,
    SourceUrlUIPart,
    StepStartUIPart,
    TextUIPart,
    ToolUIPart,
    UIMessage,
)

__all__ = [
    # Core
    "StreamContext",
    "ToolCallHandle",
    "OnFinishCallback",
    "StateStore",
    # Collection
    "StreamRecord",
    "ToolCallRecord",
    "SourceRecord",
    "FileRecord",
    "DataPartRecord",
    "TextPartRecord",
    "ReasoningPartRecord",
    "StepStartRecord",
    "PartRecord",
    # Base / union
    "BaseEvent",
    "UIMessageStreamEvent",
    # Lifecycle
    "StartEvent",
    "StartStepEvent",
    "FinishStepEvent",
    "FinishEvent",
    # Reasoning
    "ReasoningStartEvent",
    "ReasoningDeltaEvent",
    "ReasoningEndEvent",
    # Text
    "TextStartEvent",
    "TextDeltaEvent",
    "TextEndEvent",
    # Tools
    "ToolInputStartEvent",
    "ToolInputDeltaEvent",
    "ToolInputAvailableEvent",
    "ToolOutputAvailableEvent",
    "ToolOutputErrorEvent",
    # Sources
    "SourceUrlEvent",
    # Files
    "FileEvent",
    # Custom data parts
    "DataEvent",
    # Error / Abort
    "ErrorEvent",
    "AbortEvent",
    # Incoming request types
    "ChatRequest",
    "UIMessage",
    "MessagePart",
    "TextUIPart",
    "ReasoningUIPart",
    "FileUIPart",
    "SourceUrlUIPart",
    "SourceDocumentUIPart",
    "StepStartUIPart",
    "DataUIPart",
    "ToolUIPart",
]
