"""
StreamContext — the main API for building Vercel AI SDK v6 compatible streams.

Inspired by llama-index-workflows ``Context``:
  - ``ctx.store`` for typed, async state (read/write via dot-paths)
  - ``ctx.write_event_to_stream(ev)`` to push a protocol event (sync)
  - High-level helpers (``write_text``, ``write_reasoning``, ``begin_tool_call``…)
    that automatically emit the correct lifecycle events in the right order

Lifecycle state machine
-----------------------
The stream protocol requires events in a strict ordering::

    start
      start-step
        [reasoning-start … reasoning-delta* … reasoning-end]
        [tool-input-start … tool-input-available … tool-output-available]
        [text-start … text-delta* … text-end]
        [source-url*]
      finish-step
    finish
    [DONE]

The context tracks which lifecycle events have already been emitted and
auto-emits any missing prefix events before writing content.

Usage example (FastAPI)::

    from fastapi.responses import StreamingResponse
    from ai_sdk_stream_python import StreamContext


    @app.post("/chat")
    async def chat(request: ChatRequest):
        ctx = StreamContext()

        async def _work(c: StreamContext) -> None:
            await c.store.set("query", request.message)
            async for chunk in my_llm.stream(request.message):
                await c.write_text(chunk)

        await ctx.run(_work)
        return StreamingResponse(
            ctx.stream(),
            media_type="text/event-stream",
            headers=ctx.response_headers,
        )
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import logging
import weakref
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar

from pydantic import BaseModel
from pydantic_core import to_jsonable_python
from starlette.responses import StreamingResponse
from starlette.types import Send

from ._ids import _make_id
from .collect import (
    DataPartRecord,
    FileRecord,
    ReasoningPartRecord,
    SourceRecord,
    StepStartRecord,
    StreamRecord,
    TextPartRecord,
    ToolCallRecord,
)
from .events import (
    AbortEvent,
    BaseEvent,
    DataEvent,
    ErrorEvent,
    FileEvent,
    FinishEvent,
    FinishReason,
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
)
from .state import StateStore

if TYPE_CHECKING:
    from typing_extensions import Unpack

    from .testing import TestStreamOptions

logger = logging.getLogger(__name__)

_InfoT = TypeVar("_InfoT", bound=BaseModel)
_PartT = TypeVar("_PartT", ToolCallRecord, SourceRecord, FileRecord, DataPartRecord)

#: Type alias for the ``on_finish`` callback.
#: May be a plain synchronous callable or an async callable.
OnFinishCallback = Callable[["StreamRecord"], Any]


def _wire_finish_reason(reason: str) -> FinishReason:
    match reason:
        case "tool_calls" | "function_call" | "tool-calls":
            return "tool-calls"
        case "content_filter" | "content-filter":
            return "content-filter"
        case "stop" | "length" | "error":
            return reason
        case _:
            return "other"


@dataclass
class ToolCallHandle:
    """Returned by ``begin_tool_call`` so the caller has the generated IDs."""

    toolCallId: str
    toolName: str


@dataclass
class _OpenPart:
    """The open text / reasoning part, recorded once a delta is collected.

    ``index`` is its place in ``StreamRecord.parts`` when the client opened it.
    """

    index: int
    part: TextPartRecord | ReasoningPartRecord
    recorded: bool = False

    def add_delta(self, record: StreamRecord, delta: str) -> None:
        if not self.recorded:
            record.parts.insert(self.index, self.part)
            self.recorded = True
        self.part.text += delta


@dataclass(eq=False)
class _Producer:
    """A task that must stop when the stream ends without it."""

    task: asyncio.Task[Any]
    before_stop: Callable[[], None] | None
    on_finish: Callable[[], None] | None


class _EventStream(AsyncGenerator[str, None]):
    """Forward generator operations, including close before the first read."""

    def __init__(
        self, events: AsyncGenerator[str, None], disconnect: Callable[[], None]
    ) -> None:
        self._events = events
        self._disconnect = disconnect
        # A plain StreamingResponse can discard the iterator before its first
        # read if sending headers fails. Notify the owning loop on collection.
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._abandoned = None
        else:
            self._abandoned = weakref.finalize(
                self, _notify_disconnect, loop, disconnect
            )

    async def asend(self, value: None) -> str:
        if self._abandoned is not None:
            self._abandoned.detach()
        return await self._events.asend(value)

    async def athrow(self, *args: Any) -> str:
        return await self._events.athrow(*args)

    async def aclose(self) -> None:
        # An unstarted async generator skips its finally block on aclose().
        if self._abandoned is not None:
            self._abandoned.detach()
        self._disconnect()
        await self._events.aclose()


def _notify_disconnect(
    loop: asyncio.AbstractEventLoop, disconnect: Callable[[], None]
) -> None:
    if not loop.is_closed():
        loop.call_soon_threadsafe(disconnect)


class _StreamResponse(StreamingResponse):
    """Own iterator cleanup even if ASGI cannot send the response headers."""

    def __init__(
        self, stream: AsyncGenerator[str, None], headers: dict[str, str]
    ) -> None:
        super().__init__(stream, media_type="text/event-stream", headers=headers)
        self._stream = stream

    async def stream_response(self, send: Send) -> None:
        try:
            await super().stream_response(send)
        finally:
            await self._stream.aclose()


class StreamContext(Generic[_InfoT]):
    """
    A stateful context for producing a Vercel AI SDK v6 UIMessageStream.

    One ``StreamContext`` maps to one assistant message.  Create it at the
    start of a request, use ``ctx.run()`` to schedule the background work,
    and pass ``ctx.stream()`` to ``StreamingResponse``.

    Attributes
    ----------
    store : StateStore
        Async key-value store shared across the background task and any caller.
    info : _InfoT | None
        Static, read-only metadata supplied at construction time (e.g. user_id,
        rate_limit).  Pass any Pydantic ``BaseModel`` instance as
        ``custom_information=`` — it is available unchanged for the entire
        lifetime of the context.  Defaults to ``None`` when not provided.
    """

    response_headers: ClassVar[dict[str, str]] = {
        "x-vercel-ai-ui-message-stream": "v1",
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }

    def __init__(
        self,
        message_id: str | None = None,
        *,
        collect: bool = False,
        count_func: Callable[[str], int] | None = None,
        custom_information: _InfoT | None = None,
        on_finish: OnFinishCallback | None = None,
        start_metadata: dict[str, Any] | None = None,
        stream_exclude: list[str] | None = None,
        store_exclude: list[str] | None = None,
        tool_calls_in_reasoning: bool = False,
    ) -> None:
        self._message_id: str = message_id or _make_id()
        self._queue: asyncio.Queue[BaseEvent | None] = asyncio.Queue()
        self.store: StateStore = StateStore()
        self._info: _InfoT | None = custom_information
        self._on_finish: OnFinishCallback | None = on_finish
        self._start_metadata: dict[str, Any] | None = start_metadata
        self._stream_exclude: tuple[str, ...] = (
            tuple(stream_exclude) if stream_exclude else ()
        )
        self._store_exclude: tuple[str, ...] = (
            tuple(store_exclude) if store_exclude else ()
        )

        # Behavior flags
        self._tool_calls_in_reasoning: bool = tool_calls_in_reasoning

        # Lifecycle state
        self._started: bool = False
        self._step_open: bool = False
        self._text_id: str | None = None
        self._reasoning_id: str | None = None
        self._finished: bool = False
        # Tool calls whose part exists and has no final output / error yet.
        self._open_tool_calls: dict[str, ToolCallRecord | None] = {}
        self._tool_ids: dict[str, str] = {}
        self._producers: list[_Producer] = []
        # Request-local state of contrib adapters, kept out of the user's store.
        self._adapter_state: dict[str, Any] = {}
        self._disconnected = False

        # Collection — auto-enabled when on_finish is provided
        self._collect: bool = collect or on_finish is not None
        self._record: StreamRecord | None = (
            StreamRecord(message_id=self._message_id)
            if (collect or on_finish is not None)
            else None
        )
        self._text_part: _OpenPart | None = None
        self._reasoning_part: _OpenPart | None = None
        self._count: Callable[[str], int] = (
            count_func if count_func is not None else len
        )

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def message_id(self) -> str:
        return self._message_id

    @property
    def current_text_id(self) -> str | None:
        """ID of the currently open text part, or ``None``."""
        return self._text_id

    @property
    def current_reasoning_id(self) -> str | None:
        """ID of the currently open reasoning part, or ``None``."""
        return self._reasoning_id

    @property
    def is_finished(self) -> bool:
        return self._finished

    @property
    def is_disconnected(self) -> bool:
        """Whether the SSE consumer left before the producer finished."""
        return self._disconnected

    def has_open_tool_call(self, tool_call_id: str) -> bool:
        """Whether this stream already has an unresolved input for this call."""
        return tool_call_id in self._open_tool_calls

    def current_tool_call_id(self, provider_id: str) -> str:
        """Resolve the latest UI card for a provider ID, including on resume."""
        return self._tool_ids.get(provider_id, provider_id)

    def _next_tool_id(self, provider_id: str | None) -> str:
        # AI SDK updates cards in place by wire ID for the entire message.
        # Preserve provider IDs on first use and disambiguate later calls.
        if provider_id and self.has_open_tool_call(
            self.current_tool_call_id(provider_id)
        ):
            raise RuntimeError(f"Tool call {provider_id!r} is already open")
        return (
            provider_id
            if provider_id and provider_id not in self._tool_ids
            else _make_id()
        )

    def _require_open_tool_call(self, tool_call_id: str) -> None:
        if self._finished:
            raise RuntimeError("Cannot write to a finished StreamContext")
        if not self.has_open_tool_call(tool_call_id):
            raise RuntimeError(f"No open tool call {tool_call_id!r}")

    @property
    def tool_calls_in_reasoning(self) -> bool:
        """Whether tool calls are emitted without closing the reasoning block.

        When ``True``, :meth:`begin_tool_call` and :meth:`start_tool_input`
        skip the automatic ``_ensure_reasoning_closed()`` call, so tool events
        can be interleaved inside an open reasoning block.

        Note: :meth:`new_step` and :meth:`finish` still force-close any open
        reasoning block regardless of this flag.
        """
        return self._tool_calls_in_reasoning

    @property
    def info(self) -> _InfoT | None:
        """
        Static, read-only metadata supplied at construction time.

        Returns the ``custom_information`` value passed to ``__init__``, or
        ``None`` if none was provided.  Useful for carrying request-scoped
        data (e.g. ``user_id``, ``rate_limit``) through service layers without
        threading extra function arguments.
        """
        return self._info

    @property
    def record(self) -> StreamRecord | None:
        """
        The accumulated stream record, or ``None`` if ``collect=False``.

        Populated incrementally during the stream; fully available after
        ``finish()`` has been called.
        """
        return self._record

    def _should_collect(self, collect: bool | None) -> bool:
        """Resolve per-call *collect* against context-level collection.

        - ``None`` (default) → collect if context-level collection is enabled.
        - ``True`` → require collection; raise if context has no record.
        - ``False`` → skip collection even if context-level is enabled.
        """
        if collect is True and self._record is None:
            raise RuntimeError(
                "collect=True was passed but the StreamContext was created "
                "with collect=False. Either enable collection on the context "
                "(StreamContext(collect=True)) or omit the per-call collect "
                "parameter."
            )
        if collect is False:
            return False
        # collect is None → follow context-level collect flag
        return self._collect and self._record is not None

    def _open_part(self, part: TextPartRecord | ReasoningPartRecord) -> _OpenPart:
        index = len(self._record.parts) if self._record is not None else 0
        return _OpenPart(index, part)

    def _add_part_delta(self, open_part: _OpenPart | None, stream_delta: str) -> None:
        """Record what the client was sent, minus what must not be stored."""
        for s in self._store_exclude:
            stream_delta = stream_delta.replace(s, "")
        if stream_delta and open_part is not None and self._record is not None:
            open_part.add_delta(self._record, stream_delta)

    def _record_part(self, same_kind: list[_PartT], part: _PartT) -> None:
        """Add *part* to its own list and to the ordered ``parts``."""
        if self._record is not None:
            same_kind.append(part)
            self._record.parts.append(part)

    # ── Low-level sync emit ────────────────────────────────────────────────────

    def write_event_to_stream(self, ev: BaseEvent) -> None:
        """
        Push a pre-constructed event onto the internal queue (sync).

        This is the lowest-level emission method, matching the LlamaIndex
        ``Context.write_event_to_stream`` API.  Prefer the async helpers
        (``write_text``, ``write_reasoning``, etc.) which auto-handle lifecycle
        ordering.

        Raises ``RuntimeError`` if the stream has already been finished.
        """
        if self._finished:
            raise RuntimeError("Cannot write to a finished StreamContext")
        self._queue.put_nowait(ev)
        # Low-level typed input events can be followed by high-level writes.
        if isinstance(ev, (ToolInputStartEvent, ToolInputAvailableEvent)):
            self._tool_ids.setdefault(ev.toolCallId, ev.toolCallId)
            self._open_tool_calls.setdefault(ev.toolCallId, None)
        elif isinstance(ev, ToolOutputErrorEvent) or (
            isinstance(ev, ToolOutputAvailableEvent) and not ev.preliminary
        ):
            self._open_tool_calls.pop(ev.toolCallId, None)

    # ── Lifecycle ensure-helpers (async) ──────────────────────────────────────

    async def _ensure_started(self) -> None:
        if self._finished:
            raise RuntimeError("Cannot write to a finished StreamContext")
        if not self._started:
            self._started = True
            self._queue.put_nowait(
                StartEvent(
                    messageId=self._message_id, messageMetadata=self._start_metadata
                )
            )

    async def _ensure_step_open(self) -> None:
        await self._ensure_started()
        if not self._step_open:
            self._step_open = True
            if self._record is not None:
                self._record.step_count += 1
                self._record.parts.append(StepStartRecord())
            self._queue.put_nowait(StartStepEvent())

    async def _ensure_text_closed(self) -> None:
        if self._text_id is not None:
            self._queue.put_nowait(TextEndEvent(id=self._text_id))
            self._text_id = None
            self._text_part = None

    async def _ensure_reasoning_closed(self) -> None:
        if self._reasoning_id is not None:
            self._queue.put_nowait(ReasoningEndEvent(id=self._reasoning_id))
            self._reasoning_id = None
            self._reasoning_part = None

    async def _ensure_step_closed(self) -> None:
        await self._ensure_text_closed()
        await self._ensure_reasoning_closed()
        if self._step_open:
            self._queue.put_nowait(FinishStepEvent())
            self._step_open = False

    # ── High-level async write helpers ────────────────────────────────────────

    async def write_text(self, delta: str, *, collect: bool | None = None) -> None:
        """
        Stream a text delta.

        Auto-emits ``start``, ``start-step``, and ``text-start`` if not yet
        open.  Also closes any open reasoning part first.

        Pass ``collect=False`` to stream the delta to the frontend without
        recording it in ``ctx.record``.  Passing ``collect=True`` when the
        context was created with ``collect=False`` raises ``RuntimeError``.
        """
        stream_delta = delta
        for s in self._stream_exclude:
            stream_delta = stream_delta.replace(s, "")

        store_delta = delta
        for s in self._store_exclude:
            store_delta = store_delta.replace(s, "")

        if stream_delta:
            await self._ensure_step_open()
            await self._ensure_reasoning_closed()
            if self._text_id is None:
                self._text_id = _make_id()
                self._text_part = self._open_part(TextPartRecord())
                self._queue.put_nowait(TextStartEvent(id=self._text_id))
            self._queue.put_nowait(TextDeltaEvent(id=self._text_id, delta=stream_delta))

        if self._should_collect(collect) and self._record is not None and store_delta:
            self._record.text += store_delta
            self._record.answer_tokens += self._count(store_delta)
            self._add_part_delta(self._text_part, stream_delta)

    async def write_reasoning(self, delta: str, *, collect: bool | None = None) -> None:
        """
        Stream a reasoning / chain-of-thought delta.

        Auto-emits ``start``, ``start-step``, and ``reasoning-start`` if not
        yet open.  Also closes any open text part first.

        Pass ``collect=False`` to stream the delta to the frontend without
        recording it in ``ctx.record``.  Passing ``collect=True`` when the
        context was created with ``collect=False`` raises ``RuntimeError``.
        """
        stream_delta = delta
        for s in self._stream_exclude:
            stream_delta = stream_delta.replace(s, "")

        store_delta = delta
        for s in self._store_exclude:
            store_delta = store_delta.replace(s, "")

        if stream_delta:
            await self._ensure_step_open()
            await self._ensure_text_closed()
            if self._reasoning_id is None:
                self._reasoning_id = _make_id()
                self._reasoning_part = self._open_part(ReasoningPartRecord())
                self._queue.put_nowait(ReasoningStartEvent(id=self._reasoning_id))
            self._queue.put_nowait(
                ReasoningDeltaEvent(id=self._reasoning_id, delta=stream_delta)
            )

        if self._should_collect(collect) and self._record is not None and store_delta:
            self._record.reasoning += store_delta
            self._record.reasoning_tokens += self._count(store_delta)
            self._add_part_delta(self._reasoning_part, stream_delta)

    async def new_step(self) -> None:
        """
        Close any open text/reasoning/step and open a new step.

        Use this when the assistant moves from one logical phase to another
        (e.g. from reasoning to tool use, or from tool use to final answer).
        """
        await self._ensure_step_closed()
        await self._ensure_step_open()

    async def begin_tool_call(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        *,
        tool_call_id: str | None = None,
        collect: bool | None = None,
    ) -> ToolCallHandle:
        """
        Emit ``tool-input-start`` + ``tool-input-available`` and return a
        handle containing the generated ``toolCallId``.

        Call ``complete_tool_call`` (or ``fail_tool_call``) with the returned
        handle once the tool has executed.

        Pass ``collect=False`` to stream the tool call to the frontend without
        recording it in ``ctx.record``.  Subsequent ``complete_tool_call`` /
        ``fail_tool_call`` calls will naturally skip the update since no
        matching record exists.  Passing ``collect=True`` when the context
        was created with ``collect=False`` raises ``RuntimeError``.
        """
        tcid = self._next_tool_id(tool_call_id)
        available = ToolInputAvailableEvent(
            toolCallId=tcid, toolName=tool_name, input=tool_input
        )
        return await self._open_tool_input(
            tcid, tool_name, tool_call_id, collect, available
        )

    async def start_tool_input(
        self,
        tool_name: str,
        *,
        tool_call_id: str | None = None,
        collect: bool | None = None,
    ) -> ToolCallHandle:
        """
        Emit ``tool-input-start`` and return a handle for streaming deltas.

        Use this when tool arguments arrive incrementally (e.g. from an LLM
        stream).  Follow with :meth:`stream_tool_input_delta` calls and
        finish with :meth:`finish_tool_input`.

        Pass ``collect=False`` to stream the tool call to the frontend without
        recording it in ``ctx.record``.  Passing ``collect=True`` when the
        context was created with ``collect=False`` raises ``RuntimeError``.
        """
        return await self._open_tool_input(
            self._next_tool_id(tool_call_id), tool_name, tool_call_id, collect
        )

    async def _open_tool_input(
        self,
        tcid: str,
        tool_name: str,
        provider_id: str | None,
        collect: bool | None,
        available: ToolInputAvailableEvent | None = None,
    ) -> ToolCallHandle:
        # Validate before closing text or reserving the provider's ID.
        started = ToolInputStartEvent(toolCallId=tcid, toolName=tool_name)
        should_collect = self._should_collect(collect)
        await self._ensure_step_open()
        await self._ensure_text_closed()
        if not self._tool_calls_in_reasoning:
            await self._ensure_reasoning_closed()
        self._tool_ids[tcid] = tcid
        if provider_id:
            self._tool_ids[provider_id] = tcid
        self._queue.put_nowait(started)
        if available is not None:
            self._queue.put_nowait(available)
        record = None
        if should_collect and self._record is not None:
            record = ToolCallRecord(
                tool_call_id=tcid,
                tool_name=tool_name,
                input=available.input if available is not None else {},
                state="input-available" if available is not None else "input-streaming",
            )
            self._record_part(self._record.tool_calls, record)
        self._open_tool_calls[tcid] = record
        return ToolCallHandle(toolCallId=tcid, toolName=tool_name)

    async def stream_tool_input_delta(
        self, tool_call_id: str, input_text_delta: str
    ) -> None:
        """Emit a ``tool-input-delta`` for an in-progress tool call."""
        self._require_open_tool_call(tool_call_id)
        self.write_event_to_stream(
            ToolInputDeltaEvent(
                toolCallId=tool_call_id, inputTextDelta=input_text_delta
            )
        )

    async def finish_tool_input(
        self,
        tool_call_id: str,
        tool_name: str,
        input: dict[str, Any],
    ) -> None:
        """
        Emit ``tool-input-available`` to close a streaming tool call.

        Updates the collected :class:`~collect.ToolCallRecord` with the
        final *input* if collection is enabled.
        """
        self._require_open_tool_call(tool_call_id)
        self.write_event_to_stream(
            ToolInputAvailableEvent(
                toolCallId=tool_call_id, toolName=tool_name, input=input
            )
        )
        tc = self._open_tool_calls[tool_call_id]
        if tc is not None:
            tc.input = input
            tc.state = "input-available"

    async def complete_tool_call(self, tool_call_id: str, output: Any) -> None:
        """
        Emit the final ``tool-output-available`` with the tool result.

        When collecting, any earlier preliminary snapshot is dropped from the
        record: the final output supersedes it.
        """
        self.publish_tool_snapshot(tool_call_id, self._snapshot(output), final=True)

    @staticmethod
    def _snapshot(output: Any) -> Any:
        try:
            return copy.deepcopy(output)
        except (TypeError, ValueError):
            # A serializable model may have non-copyable private attributes
            # (for example a lock). Only its wire representation is needed.
            return to_jsonable_python(output)

    async def write_preliminary_tool_output(
        self, tool_call_id: str, output: Any
    ) -> None:
        """
        Emit an intermediate ``tool-output-available`` (``preliminary: true``).

        Use this to stream progress of a long-running tool — e.g. a
        sub-agent's transcript — into its tool part.  The AI SDK *replaces*
        the part's ``output`` with each chunk, so every call must pass the
        complete, accumulated snapshot rather than a delta.  The part stays
        "running" until :meth:`complete_tool_call` (or :meth:`fail_tool_call`)
        sends the final result.

        The tool part must already exist (``begin_tool_call`` /
        ``start_tool_input``) and must not be resolved yet: calling this
        before the part is started or after ``complete_tool_call`` /
        ``fail_tool_call`` raises ``RuntimeError`` (the AI SDK client would
        otherwise throw, or overwrite the final result).  When collecting, the
        snapshot is deep-copied into ``ToolCallRecord.preliminary_output``;
        ``output`` and ``state`` are left untouched so a partial result is
        never recorded as a success.

        The snapshot is copied before queuing so the caller may keep updating it.
        """
        self.publish_tool_snapshot(tool_call_id, self._snapshot(output))

    def publish_tool_snapshot(
        self, tool_call_id: str, output: Any, *, final: bool = False
    ) -> None:
        """Publish a private snapshot from a synchronous callback.

        Ownership transfers to the context. For mutable buffers use
        ``await write_preliminary_tool_output(...)``, which takes a copy.
        """
        self._require_open_tool_call(tool_call_id)
        tc = self._open_tool_calls[tool_call_id]
        self.write_event_to_stream(
            ToolOutputAvailableEvent(
                toolCallId=tool_call_id,
                output=output,
                preliminary=None if final else True,
            )
        )
        if final:
            if tc is not None:
                tc.output = output
                tc.state = "output-available"
                tc.preliminary_output = None
        elif tc is not None:
            tc.preliminary_output = output

    async def fail_tool_call(self, tool_call_id: str, error: str) -> None:
        """Emit ``tool-output-error`` when a tool call fails."""
        self.fail_tool_call_nowait(tool_call_id, error)

    def fail_tool_call_nowait(
        self,
        tool_call_id: str,
        error: str,
        *,
        partial: Any = None,
        data_part: DataPartRecord | None = None,
    ) -> None:
        """Fail an open call during synchronous cleanup, optionally retaining progress.

        The client clears previous outputs on failure. Supply a persistent data
        part to keep a snapshot visible and ``partial`` for the tool record.
        """
        self._require_open_tool_call(tool_call_id)
        tc = self._open_tool_calls[tool_call_id]
        if data_part is not None:
            self._emit_data(
                data_part,
                transient=False,
                collect=tc is not None,
            )
        self.write_event_to_stream(
            ToolOutputErrorEvent(toolCallId=tool_call_id, errorText=error)
        )
        if tc is not None:
            tc.error = error
            tc.state = "output-error"
            if partial is not None:
                tc.preliminary_output = partial

    async def write_data(
        self,
        name: str,
        data: Any,
        *,
        id: str | None = None,
        transient: bool = False,
        collect: bool | None = None,
    ) -> None:
        """
        Emit a custom data part (``data-{name}`` type).

        *name* is validated: it must be non-empty and contain only
        alphanumeric characters, hyphens, or underscores.
        Non-transient parts are collected in ``ctx.record.data_parts``.
        Transient parts are only available through the ``onData`` callback
        on the frontend; they are not stored in message history.

        Pass ``collect=False`` to stream the data part to the frontend without
        recording it in ``ctx.record``.  Passing ``collect=True`` when the
        context was created with ``collect=False`` raises ``RuntimeError``.
        """
        if not name or not all(c.isalnum() or c in "-_" for c in name):
            raise ValueError(
                f"Invalid data part name {name!r}. "
                "Use only alphanumeric characters, hyphens, or underscores."
            )
        await self._ensure_started()
        self._emit_data(
            DataPartRecord(name, data, id), transient=transient, collect=collect
        )

    def _emit_data(
        self, part: DataPartRecord, *, transient: bool, collect: bool | None
    ) -> None:
        record = self._should_collect(collect)
        self.write_event_to_stream(
            DataEvent(
                type=f"data-{part.name}",
                data=part.data,
                id=part.id,
                transient=transient or None,
            )
        )
        if record and self._record is not None and not transient:
            self._record_part(self._record.data_parts, part)

    async def write_file(
        self, url: str, media_type: str, *, collect: bool | None = None
    ) -> None:
        """
        Emit a ``file`` event (image, PDF, or other file content).

        Auto-emits ``start`` and ``start-step`` if not yet open, and closes any
        open text / reasoning part first.  Closing is required: the frontend
        appends deltas to the part their ``id`` refers to, so text streamed
        after a file would otherwise be merged back into the text block
        *preceding* the file instead of rendering after it.
        On the frontend this produces a ``FileUIPart`` in ``message.parts``.

        Pass ``collect=False`` to stream the file to the frontend without
        recording it in ``ctx.record``.  Passing ``collect=True`` when the
        context was created with ``collect=False`` raises ``RuntimeError``.
        """
        await self._ensure_step_open()
        await self._ensure_text_closed()
        await self._ensure_reasoning_closed()
        should_collect = self._should_collect(collect)
        self.write_event_to_stream(FileEvent(url=url, mediaType=media_type))
        if should_collect and self._record is not None:
            self._record_part(
                self._record.files, FileRecord(url=url, media_type=media_type)
            )

    async def write_source(
        self,
        source_id: str,
        url: str,
        title: str | None = None,
        *,
        collect: bool | None = None,
    ) -> None:
        """
        Emit a ``source-url`` event (document / citation reference).

        Pass ``collect=False`` to stream the source to the frontend without
        recording it in ``ctx.record``.  Passing ``collect=True`` when the
        context was created with ``collect=False`` raises ``RuntimeError``.
        """
        await self._ensure_started()
        should_collect = self._should_collect(collect)
        self.write_event_to_stream(
            SourceUrlEvent(sourceId=source_id, url=url, title=title)
        )
        if should_collect and self._record is not None:
            self._record_part(
                self._record.sources,
                SourceRecord(source_id=source_id, url=url, title=title),
            )

    async def set_usage(
        self,
        *,
        prompt_tokens: int | None = None,
        reasoning_tokens: int | None = None,
        answer_tokens: int | None = None,
    ) -> None:
        """
        Override auto-counted token values with exact LLM-reported counts.

        Use this to replace character-count approximations with exact values
        when the LLM provides them (e.g. OpenAI's ``stream_options={"include_usage": True}``
        in the final chunk, or Anthropic's ``usage`` block).

        Only fields that are explicitly passed are updated; omitted fields
        retain their current values.  Has no effect when ``collect=False``.
        """
        if self._record is not None:
            if prompt_tokens is not None:
                self._record.prompt_tokens = prompt_tokens
            if reasoning_tokens is not None:
                self._record.reasoning_tokens = reasoning_tokens
            if answer_tokens is not None:
                self._record.answer_tokens = answer_tokens

    async def write(self, event: BaseEvent) -> None:
        """
        Low-level: push any pre-constructed ``BaseEvent`` directly.

        Only auto-emits ``start`` if not yet started.  All other ordering
        is the caller's responsibility.
        """
        await self._ensure_started()
        self.write_event_to_stream(event)

    async def finish(
        self,
        finish_reason: str = "stop",
        message_metadata: dict[str, Any] | None = None,
        *,
        on_finish: OnFinishCallback | None = None,
    ) -> None:
        """
        Close all open parts/steps, emit ``finish``, and terminate the stream.

        The stream record keeps the original ``finish_reason``. The wire event
        maps OpenAI reasons to AI SDK v6 values and unknown reasons to ``other``.

        If an ``on_finish`` callback is provided (either here or at construction
        time), it is invoked with the fully populated :class:`~collect.StreamRecord`
        after the finish event is queued.  Both sync and async callables are
        accepted.  Any exception raised by the callback is logged and swallowed
        so that stream termination is never blocked.

        The ``on_finish`` parameter passed here takes priority over the one
        supplied at construction time.  Providing a callback here also
        auto-enables collection for this call (the record will be non-``None``).

        Safe to call multiple times; subsequent calls are no-ops.
        """
        if self._finished:
            return
        # If a per-call on_finish is given, ensure we have a record to pass it.
        effective_callback = on_finish if on_finish is not None else self._on_finish
        if effective_callback is not None and self._record is None:
            self._record = StreamRecord(message_id=self._message_id)
        await self._ensure_started()
        # A producer may still be paused for approval when its owner exits.
        self._stop_producers(finishing=True)
        await self._ensure_step_closed()
        self._finished = True
        if self._record is not None:
            self._record.finish_reason = finish_reason
            self._record.finished_at = datetime.now(timezone.utc)
        self._queue.put_nowait(
            FinishEvent(
                finishReason=_wire_finish_reason(finish_reason),
                messageMetadata=message_metadata,
            )
        )
        # Invoke the callback before the sentinel so the record is fully
        # populated.  Exceptions are caught and logged to avoid blocking
        # stream termination.
        if effective_callback is not None and self._record is not None:
            try:
                if inspect.iscoroutinefunction(effective_callback):
                    await effective_callback(self._record)
                else:
                    result = effective_callback(self._record)
                    if inspect.isawaitable(result):
                        await result
            except Exception:
                logger.exception("on_finish callback raised an exception")
        self._queue.put_nowait(None)  # sentinel → stream() yields [DONE]

    async def abort(self, reason: str | None = None) -> None:
        """
        Emit an ``abort`` event and terminate the stream.

        Use in error-handling paths where the normal ``finish()`` flow
        cannot be reached.  The optional *reason* string is forwarded to
        the frontend so ``useChat`` can surface why the stream stopped.
        Safe to call multiple times; subsequent calls are no-ops.
        """
        if self._finished:
            return
        self._stop_producers()
        self._fail_open_tool_calls()
        self._finished = True
        self._queue.put_nowait(AbortEvent(reason=reason))
        self._queue.put_nowait(None)

    def cancel_on_disconnect(
        self,
        before_stop: Callable[[], None] | None = None,
        *,
        on_finish: Callable[[], None] | None = None,
    ) -> Callable[[], None]:
        """Register the producer and its synchronous stream termination cleanup.

        Call the returned unregister function in the producer's finally block.
        A producer that is idle but resumable can pass *on_finish*: a normal
        ``finish()`` then calls it instead of cancelling the producer.
        Producers that do not register keep running after a disconnect.
        """
        task = asyncio.current_task()
        if task is None:
            raise RuntimeError("cancel_on_disconnect requires an asyncio task")
        producer = _Producer(task, before_stop, on_finish)
        self._producers.append(producer)

        def unregister() -> None:
            if producer in self._producers:
                self._producers.remove(producer)

        return unregister

    def _stop_producers(self, *, finishing: bool = False) -> None:
        # A terminal event makes further writes illegal. Give adapters a
        # chance to retain their last buffered snapshot before closing cards.
        producers = tuple(self._producers)
        for producer in producers:
            if finishing and producer.on_finish is not None:
                continue
            # An adapter may be blocked waiting for the next provider event.
            if producer.task is not asyncio.current_task():
                producer.task.cancel()
        for producer in producers:
            cleanup = producer.before_stop
            if finishing and producer.on_finish is not None:
                cleanup = producer.on_finish
            if cleanup is not None:
                try:
                    cleanup()
                except Exception:
                    logger.exception("Producer cleanup failed")

    def _fail_open_tool_calls(self) -> None:
        for call_id in list(self._open_tool_calls):
            self.fail_tool_call_nowait(call_id, "Tool run did not complete")

    async def error(self, error_text: str) -> None:
        """
        Emit an ``error`` event and terminate the stream.

        The AI SDK v6 ``useChat`` hook surfaces this via its ``error`` object.
        Safe to call multiple times; subsequent calls are no-ops.
        """
        if self._finished:
            return
        await self._ensure_started()
        self._stop_producers()
        self._fail_open_tool_calls()
        self._finished = True
        self._queue.put_nowait(ErrorEvent(errorText=error_text))
        self._queue.put_nowait(None)

    async def test_stream(
        self,
        *,
        finish: bool = True,
        **options: Unpack[TestStreamOptions],
    ) -> None:
        """
        Stream a fake, ready-made assistant response — no LLM needed.

        Handy for trying out a frontend.  Streams canned text, plus canned
        reasoning (``reasoning=True``) and tool calls (``tool_calls=True``).
        See :func:`ai_sdk_stream_python.testing.test_stream` for all options.

        Example::

            await ctx.run(lambda c: c.test_stream(reasoning=True, tool_calls=True))
        """
        from .testing import test_stream

        await test_stream(self, finish=finish, **options)

    async def run(
        self, coro: Callable[[StreamContext[_InfoT]], Awaitable[None]]
    ) -> asyncio.Task[None]:
        """
        Run *coro* as a background task with automatic error/finish handling.

        This is the **recommended way** to wire up a streaming endpoint.
        It provides three safety guarantees:

        1. **Auto-finish** — ``finish()`` is called in a ``finally`` block so
           the stream is always closed, even if *coro* returns early.
        2. **Auto-error** — unhandled exceptions are caught and emitted as an
           ``error`` event so the frontend receives a proper error response
           instead of hanging indefinitely.
        3. **Task GC prevention** — the background task is stored on the
           context so Python's garbage collector cannot silently discard it.

        Recommended FastAPI pattern::

            @router.post("/chat")
            async def chat(request: ChatRequest) -> StreamingResponse:
                ctx = StreamContext()
                await ctx.run(lambda ctx: my_service.chat(request, ctx=ctx))
                return StreamingResponse(
                    ctx.stream(),
                    media_type="text/event-stream",
                    headers=ctx.response_headers,
                )
        """

        async def _safe() -> None:
            try:
                await coro(self)
            except asyncio.CancelledError:
                # Unlike a normal return, this abandons a paused approval.
                if not self.is_finished:
                    self._stop_producers()
                raise
            except Exception as exc:
                if not self.is_finished:
                    await self.error(str(exc))
            finally:
                if not self.is_finished:
                    await self.finish()

        task: asyncio.Task[None] = asyncio.create_task(_safe())
        self._task = task  # prevent GC
        return task

    # ── SSE async generator ───────────────────────────────────────────────────

    def response(self) -> StreamingResponse:
        """Return a FastAPI/Starlette SSE response that closes on ASGI send failure."""
        return _StreamResponse(self.stream(), self.response_headers)

    def stream(self) -> AsyncGenerator[str, None]:
        """
        Async generator of SSE-encoded strings.

        Pass this directly to ``fastapi.responses.StreamingResponse``::

            StreamingResponse(
                ctx.stream(),
                media_type="text/event-stream",
                headers=ctx.response_headers,
            )

        The generator runs until ``finish()`` (or ``abort()``) is called by
        the background task.
        """
        return _EventStream(self._stream_events(), self._disconnect)

    def _disconnect(self) -> None:
        if not self._finished and not self._disconnected:
            self._disconnected = True
            self._stop_producers()

    async def _stream_events(self) -> AsyncGenerator[str, None]:
        try:
            while True:
                ev = await self._queue.get()
                if ev is None:
                    yield "data: [DONE]\n\n"
                    return
                yield ev.encode()
        finally:
            self._disconnect()


__all__ = ["StreamContext", "ToolCallHandle", "OnFinishCallback"]
