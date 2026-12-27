"""
contrib.openai_agents — OpenAI Agents SDK (``openai-agents``) adapter.

Maps the high-level event stream of ``Runner.run_streamed()`` onto
``StreamContext`` writes so an Agents SDK backend can serve the Vercel AI SDK
v6 UIMessageStream without writing its own encoder.

Entry points:

* ``consume_agent_stream(result, ctx)`` — iterates
  ``RunResultStreaming.stream_events()`` and writes text, reasoning, tool
  calls, handoffs and usage to *ctx*.
* ``agent_tool_stream_handler(ctx)`` — returns a callback for
  ``Agent.as_tool(on_stream=...)`` so events from nested agents-as-tools are
  rendered as reasoning notes (or their own tool parts) instead of leaking into
  the top-level answer text.
* ``NestedAgentTranscripts(ctx)`` — opt-in, request-scoped alternative to
  ``agent_tool_stream_handler``: streams each sub-agent's live transcript
  (text, reasoning, nested tools) into its *own* parent tool card as AI SDK
  preliminary tool results.  Pass ``transcripts.on_stream`` to ``as_tool`` and
  ``nested=transcripts`` to ``consume_agent_stream``.

Install with the ``agents`` extra::

    pip install "ai-sdk-stream-python[agents]"

The ``openai-agents`` package is only needed for building the agents; this
module only imports it lazily to resolve configured handoff names.

See the README's OpenAI Agents SDK section for a FastAPI endpoint example.

``consume_agent_stream`` does **not** call ``ctx.finish()``; use it inside
``ctx.run(...)`` (which finishes, and turns exceptions into ``error`` events)
or finish the context yourself.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic_core import PydanticSerializationError, to_jsonable_python

from .._ids import _make_id
from ..collect import DataPartRecord
from ..context import StreamContext
from ..types import (
    DataUIPart,
    MessagePart,
    ReasoningUIPart,
    StepStartUIPart,
    TextUIPart,
    ToolUIPart,
    UIMessage,
)

if TYPE_CHECKING:
    from agents import AgentToolStreamEvent, CustomTool, RunResultStreaming
    from agents.items import ToolCallOutputItem
    from agents.stream_events import RunItemStreamEvent
    from agents.tool import CustomToolCustomDataContext
    from agents.tool_context import ToolContext

logger = logging.getLogger(__name__)

#: Hook for ``mcp_list_tools`` / ``mcp_approval_*`` run-item events.
#: Receives the ``RunItemStreamEvent`` and the context; may be sync or async.
McpEventHook = Callable[["RunItemStreamEvent", StreamContext[Any]], Any]

#: Returns the error text when a tool output represents a failure, else ``None``.
ToolErrorDetector = Callable[["ToolCallOutputItem"], "str | None"]

#: Text returned by the SDK's ``default_tool_error_function`` when a function
#: tool raises.  The SDK reports tool failures as ordinary string outputs.
SDK_DEFAULT_TOOL_ERROR = "An error occurred while running the tool. Please try again."
_SDK_REJECTION = "Tool execution was not approved."
_SDK_TIMEOUT = re.compile(r"Tool '[^']+' timed out after [\d.e+-]+ seconds\.")

_MCP_EVENTS = frozenset(
    {"mcp_list_tools", "mcp_approval_requested", "mcp_approval_response"}
)
#: Hosted tools whose result is embedded in the call item itself — no
#: ``tool_output`` event follows, so the tool part is completed right away.
_HOSTED_TOOL_TYPES = frozenset(
    {
        "web_search_call",
        "file_search_call",
        "code_interpreter_call",
        "image_generation_call",
        "mcp_call",
    }
)
#: Output item types that are a call the SDK itself will execute.  Their raw
#: ``response.output_item.done`` arrives while the model's turn is still
#: streaming — before the tool runs — whereas the matching ``tool_called`` run
#: item is only queued once the step's tools have returned.  Opening the tool
#: part from the raw item is what makes a card appear *while* its tool works.
_RUN_TOOL_CALL_TYPES = frozenset({"function_call"})


# ── Helpers ────────────────────────────────────────────────────────────────────


def _get(obj: Any, name: str, default: Any = None) -> Any:
    """Read *name* from a pydantic model / dataclass or a plain dict."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _call_id(raw: Any) -> str | None:
    return _get(raw, "call_id") or _get(raw, "id")


def _tool_name(item: Any) -> str:
    name = getattr(item, "tool_name", None) or _get(item.raw_item, "name")
    return name or _get(item.raw_item, "type") or "tool"


def _tool_input(raw: Any) -> dict[str, Any]:
    """Parse a tool call's arguments into a dict (``{}`` when unavailable)."""
    args = _get(raw, "arguments")
    if args is None:
        args = _get(raw, "input")
    if args is None:
        actions = _get(raw, "actions")
        if actions is not None:
            return {"actions": [_dump(action) for action in actions]}
        args = _dump(_get(raw, "action"))
    if args is None:
        args = _dump(_get(raw, "operation"))
    if args is None:
        # Hosted tools report their input directly on the completed item,
        # including when the provider failed to produce any results.
        return {
            key: value
            for key in ("queries", "code")
            if (value := _get(raw, key)) is not None
        }
    if isinstance(args, dict):
        return args
    if isinstance(args, str) and args:
        try:
            parsed = json.loads(args)
        except json.JSONDecodeError:
            return {"arguments": args}
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    return {}


def _dump(raw: Any) -> Any:
    dump = getattr(raw, "model_dump", None)
    return dump(exclude_none=True) if callable(dump) else raw


def _message_text(raw: Any) -> str:
    parts = _get(raw, "content") or []
    return "".join(
        _get(p, "text") or ""
        for p in parts
        if _get(p, "type") in ("output_text", "text", None)
    )


_CUSTOM_FAILED = "_ai_sdk_stream_custom_tool_failed"


def with_custom_tool_errors(tool: CustomTool) -> CustomTool:
    """Return a copy that records raised exceptions in SDK-only custom data.

    The SDK converts both an exception and a successful return into plain
    text for CustomTool. Mark the invocation before that distinction is lost.
    """

    async def invoke(context: ToolContext[Any], text: str) -> Any:
        try:
            value = tool.on_invoke_tool(context, text)
            return await value if inspect.isawaitable(value) else value
        except Exception:
            setattr(context, _CUSTOM_FAILED, True)
            raise

    async def extract(data: CustomToolCustomDataContext) -> Mapping[str, Any] | None:
        metadata = None
        if tool.custom_data_extractor is not None:
            value = tool.custom_data_extractor(data)
            metadata = await value if inspect.isawaitable(value) else value
        if getattr(data.tool_context, _CUSTOM_FAILED, False):
            return {**(metadata or {}), _CUSTOM_FAILED: True}
        return metadata

    return replace(tool, on_invoke_tool=invoke, custom_data_extractor=extract)


def _default_tool_error(item: ToolCallOutputItem) -> str | None:
    output = item.output
    if _get(_get(item, "custom_data"), _CUSTOM_FAILED):
        return str(output) or "Custom tool failed"
    if isinstance(output, BaseException):
        return str(output) or type(output).__name__
    if isinstance(output, str):
        if output in (SDK_DEFAULT_TOOL_ERROR, _SDK_REJECTION) or _SDK_TIMEOUT.fullmatch(
            output
        ):
            return output
        # Older SDK versions appended internal exception details.
        if output.startswith(
            (
                f"{SDK_DEFAULT_TOOL_ERROR} Error: ",
                "An error occurred while parsing tool arguments. Please try again with valid JSON. Error: ",
            )
        ):
            return SDK_DEFAULT_TOOL_ERROR
    return None


def _reasoning_summary(raw: Any) -> str:
    return "\n\n".join(_get(s, "text") or "" for s in _get(raw, "summary") or [])


async def _maybe_await(value: Any) -> None:
    if inspect.isawaitable(value):
        await value


async def _write_note(ctx: StreamContext[Any], note: str) -> None:
    """Write a reasoning note, separated from preceding reasoning text."""
    sep = "\n\n" if ctx.current_reasoning_id is not None else ""
    await ctx.write_reasoning(f"{sep}{note}")


@dataclass(frozen=True)
class _ToolSuccess:
    output: Any


@dataclass(frozen=True)
class _ToolFailure:
    error: str


_ToolResult = _ToolSuccess | _ToolFailure


def _hosted_result(raw: Any) -> _ToolResult | None:
    """Result embedded in a hosted tool call item, or ``None`` if not hosted."""
    if _get(raw, "type") not in _HOSTED_TOOL_TYPES:
        return None
    error = _get(raw, "error")
    if error:
        return _ToolFailure(str(error))
    status = _get(raw, "status")
    if status in ("failed", "cancelled", "incomplete"):
        return _ToolFailure(f"Hosted tool {status}")
    output = _get(raw, "output")
    return _ToolSuccess(output if output is not None else _dump(raw))


def _output_result(item: Any, detect: ToolErrorDetector) -> _ToolResult:
    """Result of a ``tool_output`` item, classified by *detect*."""
    raw = item.raw_item
    status = _get(raw, "status")
    if _get(raw, "type") == "shell_call_output":
        # The executor itself can complete even when a command timed out.
        # Preserve the SDK's rendered partial output, including earlier commands.
        for entry in _get(raw, "output") or ():
            outcome = _get(entry, "outcome")
            if _get(outcome, "type") == "timeout":
                return _ToolFailure(f"Shell timeout: {item.output}".rstrip())
            if _get(outcome, "exit_code") not in (None, 0):
                return _ToolFailure(str(item.output) or "Shell command failed")
    if status in ("failed", "cancelled", "incomplete"):
        return _ToolFailure(str(_get(raw, "output") or f"Tool {status}"))
    if _get(raw, "type") == "tool_search_output":
        return _ToolSuccess(to_jsonable_python(_get(raw, "tools", [])))
    error = detect(item)
    if error is not None:
        return _ToolFailure(error)
    try:
        return _ToolSuccess(to_jsonable_python(item.output))
    except (PydanticSerializationError, ValueError):
        # The SDK keeps the Python return object on the item but provides
        # its model-facing representation on the raw function call output.
        return _ToolSuccess(to_jsonable_python(_get(item.raw_item, "output")))


async def _resolve_tool(
    ctx: StreamContext[Any], call_id: str, result: _ToolResult
) -> None:
    if isinstance(result, _ToolFailure):
        await ctx.fail_tool_call(call_id, result.error)
    else:
        await ctx.complete_tool_call(call_id, result.output)


def _reasoning_delta_key(data: Any) -> tuple[Any, ...]:
    """Identity of one reasoning text stream (item + summary/content part)."""
    return (
        _get(data, "item_id"),
        _get(data, "type"),
        _get(data, "summary_index"),
        _get(data, "content_index"),
    )


@dataclass(frozen=True)
class _Delta:
    item_id: str
    text: str = ""
    reasoning: str = ""
    key: tuple[Any, ...] = ()


def _raw_delta(data: Any) -> _Delta | None:
    """Normalize Responses and Chat Completions deltas for either UI scope."""
    kind = _get(data, "type")
    if kind == "response.output_text.delta":
        return _Delta(_get(data, "item_id"), text=_get(data, "delta"))
    if kind in (
        "response.reasoning_text.delta",
        "response.reasoning_summary_text.delta",
    ):
        return _Delta(
            _get(data, "item_id"),
            reasoning=_get(data, "delta"),
            key=_reasoning_delta_key(data),
        )
    choices = _get(data, "choices")
    if (
        kind
        and kind != "chat.completion.chunk"
        and not choices
        and not _get(data, "reasoning_content")
    ):
        return None
    delta = _get(choices[0], "delta") if choices else _get(data, "delta", data)
    return _Delta(
        "chat",
        reasoning=_get(delta, "reasoning_content")
        or _get(data, "reasoning_content")
        or "",
        text=_get(delta, "content") or "",
        key=("chat",),
    )


_ACTIVE_TOOLS = "openai_agents"


@dataclass(frozen=True)
class _RunUpdate:
    """Interpret SDK run items once for all three renderers."""

    name: str
    item: Any
    call_id: str
    tool_name: str | None = None
    is_output: bool = False
    handoff: dict[str, str | None] | None = None

    @property
    def note(self) -> str:
        if self.tool_name:
            return f"Calling {self.tool_name}"
        if self.handoff:
            return f"Handing off to {self.handoff['to'] or 'another agent'}"
        if self.name == "message_output_created":
            return _message_text(self.item.raw_item)
        return ""


@dataclass
class _RunItems:
    """Normalize run items, pairing tool discovery requests and responses."""

    searches: set[str] = field(default_factory=set)

    def interpret(self, event: Any) -> _RunUpdate:
        name, item = self._normalize(event)
        call_id = _call_id(_get(item, "raw_item")) or ""
        if name == "tool_called":
            return _RunUpdate(name, item, call_id, tool_name=_tool_name(item))
        if name == "tool_output":
            return _RunUpdate(name, item, call_id, is_output=True)
        if name == "handoff_occured":
            return _RunUpdate(
                name,
                item,
                call_id,
                handoff={
                    "from": _get(_get(item, "source_agent"), "name"),
                    "to": _get(_get(item, "target_agent"), "name"),
                },
            )
        return _RunUpdate(name, item, call_id)

    def _normalize(self, event: Any) -> tuple[str, Any]:
        name, item = event.name, event.item
        if name == "tool_search_called":
            raw = _dump(item.raw_item)
            call_id = _call_id(raw) or _make_id()
            self.searches.add(call_id)
            return "tool_called", _SearchItem({**raw, "call_id": call_id})
        if name == "tool_search_output_created":
            raw = _dump(item.raw_item)
            call_id = _get(raw, "call_id")
            # Server-side search can omit call_id on both items. Their item
            # IDs differ; only one outstanding search can be paired safely.
            if not call_id and len(self.searches) == 1:
                call_id = next(iter(self.searches))
            if call_id in self.searches:
                self.searches.remove(call_id)
                return "tool_output", _SearchItem({**raw, "call_id": call_id})
            logger.warning("Ignoring unmatched tool search result %r", call_id)
        return name, item


@dataclass
class _SearchItem:
    raw_item: dict[str, Any]
    tool_name: str = "tool_search"


def _executing_calls(result: Any) -> list[Any]:
    """
    Top-level call objects a resumed run is executing.

    The SDK can rebuild call objects on resume without emitting them again, and
    has no public accessor for the rebuilt ones. Without this attribute callers
    fall back to comparing signatures.
    """
    processed = _get(_get(result, "_state"), "_last_processed_response")
    return [_get(run, "tool_call") for run in _get(processed, "functions") or ()]


def _unanswered_calls(result: Any) -> dict[str, Any]:
    """Tool call items restored with a resumed run that have no output yet."""
    calls: dict[str, Any] = {}
    for item in _get(result, "new_items") or ():
        call_id = _call_id(_get(item, "raw_item"))
        if not call_id:
            continue
        if _get(item, "type") == "tool_call_item":
            calls[call_id] = item
        elif _get(item, "type") == "tool_call_output_item":
            calls.pop(call_id, None)
    return calls


def _restored_call(result: Any, provider_id: str) -> Any:
    """The latest tool call item with this ID, whatever its tool type."""
    return next(
        (
            item
            for item in reversed(_get(result, "new_items") or ())
            if _get(item, "type") == "tool_call_item"
            and _call_id(_get(item, "raw_item")) == provider_id
        ),
        None,
    )


@dataclass(eq=False)
class _Origin:
    """An SDK call and its execution copies share one set of child cards."""

    raw: Any
    owner: _Run | None = None
    aliases: list[Any] = field(default_factory=list)
    # Child call ID → open cards, oldest first.
    calls: dict[str, list[str]] = field(default_factory=dict)
    items: _RunItems = field(default_factory=_RunItems)
    resumable: bool = False
    retired: bool = False
    provisional: bool = False
    observed: bool = False

    @property
    def call_id(self) -> str:
        return _get(self.raw, "call_id")

    def approval(self, local_id: str) -> Any:
        return self.owner.approvals.get(local_id) if self.owner else None

    def flat_id(self, local_id: str) -> str:
        # A fresh request knows the two provider IDs, but not a previous
        # request's UUIDs. Include the length to keep the pair unambiguous.
        return f"flat:{len(self.call_id)}:{self.call_id}:{local_id}"

    def retire(self) -> None:
        self.owner = None
        self.retired = True
        self.resumable = False
        self.calls.clear()
        self.items.searches.clear()


_Callback = Callable[["AgentToolStreamEvent"], Awaitable[None]]


@dataclass(eq=False)
class _Run:
    """One ``consume_agent_stream`` call and the top-level cards it owns."""

    result: Any
    # Provider IDs of its calls, and wire IDs of their unresolved cards.
    calls: set[str] = field(default_factory=set)
    pending: set[str] = field(default_factory=set)
    items: _RunItems = field(default_factory=_RunItems)
    deferred: list[tuple[_Callback, AgentToolStreamEvent]] = field(default_factory=list)
    callback_error: Exception | None = None
    unregister_pause: Callable[[], None] | None = None
    approvals: dict[str, Any] = field(default_factory=dict)
    usage_key: object = field(default_factory=object)

    def track(self, provider_id: str, wire_id: str) -> None:
        self.calls.add(provider_id)
        self.pending.add(wire_id)

    def end_pause(self) -> None:
        if self.unregister_pause is not None:
            self.unregister_pause()
            self.unregister_pause = None


@dataclass
class _AgentTools:
    """Request-local tool state shared by the consumers and callbacks."""

    active: list[_Run] = field(default_factory=list)
    paused: list[_Run] = field(default_factory=list)
    # Flat callbacks also work without a consumer, so only reject after one.
    started: bool = False
    # Unresolved flat child cards.
    pending: set[str] = field(default_factory=set)
    callback_error: Exception | None = None
    origins: dict[int, _Origin] = field(default_factory=dict)
    parents: dict[str, _Origin] = field(default_factory=dict)
    unrouted: set[str] = field(default_factory=set)
    usage: dict[object, Any] = field(default_factory=dict)

    @property
    def idle(self) -> bool:
        return not self.active and not self.paused

    def open(self, result: RunResultStreaming) -> _Run:
        self.started = True
        run = _Run(result)
        # A fresh run has no restored items and leaves paused runs alone.
        items = _get(result, "new_items")
        restored = {_call_id(_get(item, "raw_item")) for item in items or ()}
        interruptions = _get(_get(result, "_state"), "get_interruptions")
        if items and interruptions is not None:
            for approval in interruptions():
                if local_id := _call_id(approval.raw_item):
                    run.approvals[local_id] = approval
        for paused in list(self.paused):
            if items is None or not paused.calls or paused.calls & restored:
                self.paused.remove(paused)
                paused.end_pause()
                run.usage_key = paused.usage_key
                run.calls |= paused.calls
                run.pending |= paused.pending
                run.deferred.extend(paused.deferred)
                run.items.searches.update(paused.items.searches)
                for invocation in set(self.origins.values()):
                    if invocation.owner is paused:
                        invocation.owner = run
                        invocation.resumable = bool(invocation.calls)
                for item in items or ():
                    raw = _get(item, "raw_item")
                    if _get(item, "type") != "tool_call_item":
                        continue
                    original = self.parents.get(_get(raw, "call_id"))
                    if (
                        original
                        and original.owner is run
                        and _same_call(original.raw, raw)
                    ):
                        # RunState.from_string recreates even the historical items.
                        if id(raw) not in self.origins:
                            self.alias(original, raw)
                        original.resumable = True
        self.active.append(run)
        self.bind_executing_calls(run)
        return run

    def pause(self, run: _Run, unregister: Callable[[], None]) -> None:
        self.active.remove(run)
        self.paused.append(run)
        run.unregister_pause = unregister

    async def replay(self, run: _Run) -> None:
        deferred, run.deferred = run.deferred, []
        for callback, payload in deferred:
            await callback(payload)

    def alias(self, invocation: _Origin, call: Any) -> None:
        # Retain copies to prevent reuse of their Python object IDs.
        invocation.aliases.append(call)
        self.origins[id(call)] = invocation

    def remember_parent(
        self,
        run: _Run,
        call: Any,
        *,
        provisional: bool = False,
        announcement: bool = False,
        restored: bool = False,
    ) -> _Origin:
        """Return the single origin used by both flat and transcript callbacks."""
        parent = self.parents.get(_get(call, "call_id"))
        # response.completed is the execution input and can replace a
        # provisional output_item.done. An SDK tool_called announcement
        # can be a copy; it must not replace an already active invocation.
        if (
            parent is not None
            and parent.owner is run
            and (not parent.provisional or provisional or parent.observed)
        ):
            if id(call) not in self.origins and _same_call(parent.raw, call):
                self.alias(parent, call)
            if not provisional:
                parent.provisional = False
            return parent
        invocation = self.origins.get(id(call))
        if invocation is None and (announcement or restored):
            # Without a raw response the SDK may announce a copy after the
            # child has already streamed. Never guess between identical calls.
            matches = {
                entry
                for entry in self.origins.values()
                if entry.observed
                and not entry.retired
                and entry.owner in (None, run)
                and _same_call(entry.raw, call)
            }
            if len(matches) == 1:
                invocation = matches.pop()
                self.alias(invocation, call)
        if invocation is None or invocation.retired:
            # A model may emit the same object again as a new invocation.
            invocation = self.origins[id(call)] = _Origin(call)
        invocation.owner = run
        invocation.provisional = provisional
        invocation.resumable = (restored or announcement) and not invocation.observed
        self.parents[invocation.call_id] = invocation
        return invocation

    def bind_executing_calls(self, run: _Run) -> None:
        # A deeper agent can repeat a paused parent's entire signature. Reserve
        # the parent's execution object before matching outstanding flat cards.
        for raw in _executing_calls(run.result):
            parent = self.parents.get(_get(raw, "call_id"))
            if (
                parent is not None
                and parent.owner is run
                and _same_call(parent.raw, raw)
            ):
                if id(raw) not in self.origins:
                    self.alias(parent, raw)
                parent.resumable = False

    def admit(
        self, payload: AgentToolStreamEvent, callback: _Callback
    ) -> _Origin | None:
        """Match exact SDK identities first, then unambiguous restored calls."""
        call = payload.get("tool_call")
        call_id = _get(call, "call_id")
        if self.started and self.idle:
            return None
        if not call_id or call_id == _FAKE_CALL_ID:
            agent = _get(payload.get("agent"), "name") or "agent"
            if agent not in self.unrouted:
                self.unrouted.add(agent)
                logger.warning(
                    "Dropping nested events from %r: no unique originating tool call id",
                    agent,
                )
            return None
        if id(call) not in self.origins:
            for run in self.active:
                self.bind_executing_calls(run)
        invocation = self.origins.get(id(call))
        if invocation is not None and invocation.retired:
            return None
        paused = next(
            (
                r
                for r in self.paused
                if call_id in r.calls
                or (invocation is not None and invocation.owner is r)
            ),
            None,
        )
        if not self.active and len(self.paused) == 1:
            paused = self.paused[0]
        if paused is not None:
            # Runner.run_streamed can start delivering events before the
            # resumed consumer can inspect its restored RunState.
            paused.deferred.append((callback, payload))
            return None
        if invocation is None:
            candidates = {
                entry
                for entry in self.origins.values()
                if entry.resumable
                and entry.owner in self.active
                and _same_call(entry.raw, call)
            }
            if len(candidates) == 1:
                invocation = candidates.pop()
                self.alias(invocation, call)
            else:
                invocation = self.origins[id(call)] = _Origin(call)
        if invocation.owner is None and len(self.active) == 1:
            invocation.owner = self.active[0]
        invocation.resumable = False
        invocation.observed = True
        return invocation

    def finish_parent(self, run: _Run, provider_id: str, wire_id: str) -> None:
        run.pending.discard(wire_id)
        run.calls.discard(provider_id)
        if parent := self.parents.pop(provider_id, None):
            for children in parent.calls.values():
                run.pending.update(children)
            parent.retire()

    async def finish_handoff(
        self, ctx: StreamContext[Any], run: _Run, provider_id: str, output: Any
    ) -> bool:
        wire_id = ctx.current_tool_call_id(provider_id)
        if wire_id not in run.pending:
            return False
        await ctx.complete_tool_call(wire_id, output)
        self.finish_parent(run, provider_id, wire_id)
        return True

    async def apply_flat(
        self,
        ctx: StreamContext[Any],
        invocation: _Origin,
        update: _RunUpdate,
        detect: ToolErrorDetector,
    ) -> None:
        local_id = update.call_id
        try:
            call = update.item if update.tool_name else invocation.approval(local_id)
            if call and (update.tool_name or local_id not in invocation.calls):
                requested = invocation.flat_id(local_id)
                if ctx.has_open_tool_call(ctx.current_tool_call_id(requested)):
                    requested = _make_id()
                wire_id = await _begin_tool(ctx, call, requested)
                if ctx.has_open_tool_call(wire_id):
                    invocation.calls.setdefault(local_id, []).append(wire_id)
                    self.pending.add(wire_id)
            if update.is_output and (cards := invocation.calls.get(local_id)):
                wire_id = cards.pop(0)
                await _resolve_tool(ctx, wire_id, _output_result(update.item, detect))
                self.pending.discard(wire_id)
                if not cards:
                    del invocation.calls[local_id]
        except Exception as exc:
            # The SDK logs and swallows callback failures. Surface the
            # original exception to the consumer before parent success.
            if invocation.owner is not None:
                invocation.owner.callback_error = exc
            else:
                self.callback_error = exc
            raise

    def raise_pending(self, run: _Run) -> None:
        if run.callback_error is not None:
            raise run.callback_error
        if self.callback_error is not None:
            raise self.callback_error

    def close(self, ctx: StreamContext[Any], run: _Run, *, fail: bool = True) -> None:
        """End *run*, leaving cards of other runs on this context alone.

        ``fail=False`` keeps its cards pending, for an approval that a later
        request will answer.
        """
        for runs in (self.active, self.paused):
            if run in runs:
                runs.remove(run)
        run.end_pause()
        cards = set(run.pending)
        run.pending.clear()
        if self.idle:
            cards |= self.pending
        for invocation in set(self.origins.values()):
            if self.idle or invocation.owner is run:
                for children in invocation.calls.values():
                    cards.update(children)
                invocation.retire()
        self.pending -= cards
        if fail and not ctx.is_finished:
            for call_id in cards:
                if ctx.has_open_tool_call(call_id):
                    ctx.fail_tool_call_nowait(call_id, "Tool run did not complete")
        for provider_id in run.calls:
            self.parents.pop(provider_id, None)
        if self.idle:
            self.parents.clear()
            self.callback_error = None


def _active_tools(ctx: StreamContext[Any]) -> _AgentTools:
    return ctx._adapter_state.setdefault(_ACTIVE_TOOLS, _AgentTools())


async def _begin_tool(
    ctx: StreamContext[Any], item: Any, call_id: str | None = None
) -> str:
    """Emit a tool part for a ``tool_called`` item; return its ``toolCallId``."""
    raw = item.raw_item
    handle = await ctx.begin_tool_call(
        _tool_name(item), _tool_input(raw), tool_call_id=call_id or _call_id(raw)
    )
    result = _hosted_result(raw)
    if result is not None:
        await _resolve_tool(ctx, handle.toolCallId, result)
    return handle.toolCallId


def _handoff_names(agent: Any) -> set[str]:
    """Resolve both Agent and Handoff entries using the SDK's naming rules."""
    handoffs = _get(agent, "handoffs")
    if not handoffs:
        return set()
    from agents import Handoff

    return {
        h.tool_name if isinstance(h, Handoff) else Handoff.default_tool_name(h)
        for h in handoffs
    }


@dataclass(frozen=True)
class _RawUpdate:
    """Shared interpretation of provider events for both UI scopes."""

    delta: _Delta | None = None
    new_response: bool = False
    reasoning: Any = None
    calls: tuple[Any, ...] = ()
    completed: bool = False
    flush: bool = False


def _raw_update(data: Any) -> _RawUpdate:
    kind = _get(data, "type")
    if kind == "response.created":
        return _RawUpdate(new_response=True)
    if kind == "response.output_item.done":
        item = _get(data, "item")
        if _get(item, "type") == "reasoning":
            return _RawUpdate(reasoning=item, flush=True)
        items = [item]
    elif kind == "response.completed":
        items = _get(_get(data, "response"), "output") or []
    else:
        return _RawUpdate(delta=_raw_delta(data))
    return _RawUpdate(
        calls=tuple(raw for raw in items if _get(raw, "type") in _RUN_TOOL_CALL_TYPES),
        completed=kind == "response.completed",
        flush=True,
    )


async def _write_usage(ctx: StreamContext[Any], tools: _AgentTools, run: _Run) -> None:
    usage = _get(_get(run.result, "context_wrapper"), "usage")
    if usage is None:
        return
    # SDK usage is cumulative on resume. Replace that run's contribution;
    # independent consumers of this context each contribute once.
    tools.usage[run.usage_key] = usage
    totals = list(tools.usage.values())
    prompt = [_get(u, "input_tokens") for u in totals]
    output = [_get(u, "output_tokens") for u in totals]
    reasoning = [
        _get(_get(u, "output_tokens_details"), "reasoning_tokens") for u in totals
    ]
    reasoning_tokens = sum(n or 0 for n in reasoning)
    await ctx.set_usage(
        prompt_tokens=sum(prompt) if None not in prompt else None,
        reasoning_tokens=reasoning_tokens if None not in reasoning else None,
        answer_tokens=sum(output) - reasoning_tokens if None not in output else None,
    )


# ── Public API ─────────────────────────────────────────────────────────────────


async def consume_agent_stream(
    result: RunResultStreaming,
    ctx: StreamContext[Any],
    *,
    handoff_notes: bool = True,
    detect_tool_error: ToolErrorDetector | None = None,
    on_mcp_event: McpEventHook | None = None,
    nested: NestedAgentTranscripts | None = None,
) -> None:
    """
    Consume ``RunResultStreaming.stream_events()`` and write it to *ctx*.

    Event mapping:

    ==========================================  ==================================
    Agents SDK event                            ``StreamContext`` write
    ==========================================  ==================================
    raw ``response.output_text.delta``          ``write_text``
    raw ``response.reasoning_text.delta`` /     ``write_reasoning``
    ``response.reasoning_summary_text.delta``
    ``reasoning_item_created`` (not streamed)   ``write_reasoning`` (summary text)
    raw ``response.output_item.done``           ``begin_tool_call`` (id = call_id)
    (a ``function_call`` item)
    ``tool_called`` (a call not opened above)   ``begin_tool_call`` (id = call_id)
    ``tool_output``                             ``complete_tool_call`` /
                                                ``fail_tool_call``
    ``handoff_occured``                         reasoning note "Handing off to X"
    ``agent_updated_stream_event``              ``new_step``
    ``mcp_list_tools`` / ``mcp_approval_*``     *on_mcp_event* hook (else ignored)
    end of stream                               ``set_usage`` from
                                                ``result.context_wrapper.usage``
    ==========================================  ==================================

    Tool calls are tracked by ``call_id``, so parallel calls whose outputs
    arrive interleaved are each resolved on the right tool part.

    A tool part opens as soon as the model has emitted the call, not when the
    tool returns: the SDK queues ``tool_called`` only after the step's tools
    have finished, so a card built from it alone would appear already
    complete.  The raw item is used instead for calls the SDK runs itself
    (``function_call``), which is what lets a slow tool show as running — and
    what gives *nested* a parent part to publish its sub-agent transcript on
    while the sub-agent is still working.  Hosted tools (web search, MCP, …)
    carry their own result and are still opened and resolved from
    ``tool_called``.

    Exceptions raised by ``stream_events()`` (``MaxTurnsExceeded``, guardrail
    tripwires, model errors) propagate unchanged, so ``ctx.run()`` emits them
    as an ``error`` event.  If this coroutine is cancelled, or *ctx* is
    finished by someone else (e.g. aborted after a client disconnect), the run
    is stopped with ``result.cancel()``.

    Does **not** call ``ctx.finish()``.

    Parameters
    ----------
    result:
        The object returned by ``Runner.run_streamed(...)``.
    ctx:
        The active ``StreamContext``.
    handoff_notes:
        Write a short reasoning note when a handoff occurs.  Default ``True``.
    detect_tool_error:
        ``(ToolCallOutputItem) -> str | None`` returning the error text when a
        tool output is a failure.  The SDK reports tool exceptions as ordinary
        outputs produced by the tool's ``failure_error_function``, so the
        default recognises exception objects and the SDK's standard failure,
        timeout and rejection messages. Supply your own for custom messages.
    on_mcp_event:
        Called with ``(event, ctx)`` for MCP list-tools / approval run items,
        which are ignored by default.  May be sync or async.
    nested:
        A :class:`NestedAgentTranscripts` whose ``on_stream`` is wired into
        the run's agents-as-tools.  Its sub-agent transcripts are published
        once the parent tool part exists and finalized from the parent's
        ``tool_output``.  Exceptions raised inside its callback surface here.
        The same instance may be passed to several sequential runs (e.g. a
        resume after an approval interruption).
    """
    detect = detect_tool_error or _default_tool_error
    streamed_reasoning: set[str] = set()
    reasoning_key: tuple[Any, ...] | None = None
    tools = _active_tools(ctx)
    run = tools.open(result)
    resolved: set[str] = set()
    handoff_requests: dict[str, str] = {}
    handoffs = _handoff_names(_get(result, "current_agent"))
    failed = False

    def close_tools(*, fail: bool = True) -> None:
        if nested is not None and nested._ctx is ctx:
            nested._end(run, fail=fail)
        tools.close(ctx, run, fail=fail)

    def stop() -> None:
        # A hook may abort from the consumer task itself. Cancel the provider
        # immediately, even when it won't produce another event.
        if not result.is_complete:
            result.cancel()
        close_tools()

    unregister = None
    try:
        if nested is not None:
            nested._open(ctx, tools, run)
        unregister = ctx.cancel_on_disconnect(stop)
        if ctx.is_finished or ctx.is_disconnected:
            result.cancel()
            return
        # A resumed run does not announce its paused calls again. Reopen any
        # card that belongs to an earlier request's stream.
        for provider_id, item in _unanswered_calls(result).items():
            raw = item.raw_item
            if _get(raw, "type") not in _RUN_TOOL_CALL_TYPES or ctx.has_open_tool_call(
                ctx.current_tool_call_id(provider_id)
            ):
                continue
            run.track(provider_id, await _begin_tool(ctx, item))
            origin = tools.remember_parent(run, raw, restored=True)
            if nested is not None:
                nested._parent_started(origin)
        tools.bind_executing_calls(run)
        await tools.replay(run)
        async for event in result.stream_events():
            tools.raise_pending(run)
            if ctx.is_finished or ctx.is_disconnected:
                break

            if event.type == "raw_response_event":
                update = _raw_update(event.data)
                delta = update.delta
                if delta is not None:
                    if delta.reasoning:
                        streamed_reasoning.add(delta.item_id)
                        # Keep separate reasoning summary parts readable.
                        sep = (
                            "\n\n"
                            if reasoning_key not in (None, delta.key)
                            and ctx.current_reasoning_id is not None
                            else ""
                        )
                        reasoning_key = delta.key
                        await ctx.write_reasoning(sep + delta.reasoning)
                    if delta.text:
                        await ctx.write_text(delta.text)
                elif update.new_response:
                    streamed_reasoning.clear()
                    resolved.clear()
                    reasoning_key = None
                elif (
                    update.reasoning is not None
                    and _get(update.reasoning, "id") not in streamed_reasoning
                ):
                    # The SDK emits ``reasoning_item_created`` only after the
                    # turn's text has streamed, so write the summary here to
                    # keep reasoning ahead of the answer text.
                    streamed_reasoning.add(_get(update.reasoning, "id"))
                    summary = _reasoning_summary(update.reasoning)
                    if summary:
                        await ctx.write_reasoning(summary)
                elif update.calls:
                    for raw in update.calls:
                        provider_id = _call_id(raw)
                        if _get(raw, "name") in handoffs:
                            if provider_id:
                                handoff_requests[provider_id] = _get(raw, "name")
                            continue
                        if not provider_id or provider_id in resolved:
                            continue
                        origin = tools.remember_parent(
                            run, raw, provisional=not update.completed
                        )
                        if not ctx.has_open_tool_call(
                            ctx.current_tool_call_id(provider_id)
                        ):
                            handle = await ctx.begin_tool_call(
                                _get(raw, "name") or "tool",
                                _tool_input(raw),
                                tool_call_id=provider_id,
                            )
                            run.track(provider_id, handle.toolCallId)
                        if nested is not None:
                            nested._parent_started(origin)

            elif event.type == "agent_updated_stream_event":
                handoffs = _handoff_names(event.new_agent)
                await ctx.new_step()

            elif event.type == "run_item_stream_event":
                change = run.items.interpret(event)
                name, item = change.name, change.item
                if change.tool_name:
                    provider_id = change.call_id
                    if not ctx.has_open_tool_call(
                        ctx.current_tool_call_id(provider_id)
                    ):
                        call_id = await _begin_tool(ctx, item)
                        if not ctx.has_open_tool_call(call_id):  # hosted tool
                            resolved.add(provider_id)
                            continue
                        resolved.discard(provider_id)
                        run.track(provider_id, call_id)
                    if _get(item.raw_item, "type") == "function_call":
                        origin = tools.remember_parent(
                            run, item.raw_item, announcement=True
                        )
                        if nested is not None:
                            nested._parent_started(origin)
                elif change.is_output:
                    provider_id = change.call_id
                    if not provider_id or provider_id in resolved:
                        continue
                    # The SDK reports a tool output for each unselected handoff.
                    if provider_id in handoff_requests:
                        handoff_requests.pop(provider_id)
                        resolved.add(provider_id)
                        continue
                    call_id = ctx.current_tool_call_id(provider_id)
                    # Approval resumes can supply only the output. The input is
                    # on this context, or among the items restored by the SDK.
                    if not ctx.has_open_tool_call(call_id):
                        call = _restored_call(result, provider_id)
                        if call is None:
                            raise ValueError(
                                f"Tool output without input for {call_id!r}"
                            )
                        call_id = await _begin_tool(ctx, call)
                        if _get(call.raw_item, "type") == "function_call":
                            origin = tools.remember_parent(
                                run, call.raw_item, restored=True
                            )
                            if nested is not None:
                                nested._parent_started(origin)
                    run.track(provider_id, call_id)
                    if nested is None or not nested._finalize(item, detect):
                        await _resolve_tool(ctx, call_id, _output_result(item, detect))
                    tools.finish_parent(run, provider_id, call_id)
                    resolved.add(provider_id)
                elif name == "reasoning_item_created":
                    raw = item.raw_item
                    if _get(raw, "id") not in streamed_reasoning:
                        summary = _reasoning_summary(raw)
                        if summary:
                            await ctx.write_reasoning(summary)
                elif name == "handoff_requested":
                    handoff_requests[change.call_id] = _tool_name(item)
                elif change.handoff:
                    call_id = change.call_id
                    handoff_requests.pop(call_id, None)
                    if await tools.finish_handoff(
                        ctx, run, call_id, _get(item.raw_item, "output")
                    ):
                        resolved.add(call_id)
                    if handoff_notes:
                        await _write_note(ctx, change.note)
                elif name in _MCP_EVENTS and on_mcp_event is not None:
                    await _maybe_await(on_mcp_event(event, ctx))
                    if ctx.is_finished or ctx.is_disconnected:
                        break
                # message_output_created: already streamed via text deltas.
        tools.raise_pending(run)
        if handoff_notes and not ctx.is_finished:
            for name in handoff_requests.values():
                await _write_note(ctx, f"Handoff requested: {name}")
        if nested is not None:
            nested._raise_pending(run)
    except BaseException:
        failed = True
        # Cancellation (client gone) or a failed ctx write: stop the run so its
        # background model/tool tasks don't keep going.  Errors raised by the
        # run itself leave it complete, so this is a no-op for them.
        if not getattr(result, "is_complete", False):
            result.cancel()
        raise
    finally:
        paused = (
            not failed
            and not ctx.is_finished
            and not ctx.is_disconnected
            and bool(_get(result, "interruptions"))
        )
        if unregister is None:
            tools.close(ctx, run)
        else:
            if paused:
                # Finishing the stream leaves the cards waiting: a later request
                # can answer the approval. Any other ending abandons the run.
                unregister()
                unregister = ctx.cancel_on_disconnect(
                    stop, on_finish=lambda: close_tools(fail=False)
                )
                tools.pause(run, unregister)
                if nested is not None:
                    nested._pause(run)
            else:
                unregister()
                close_tools()

    if not ctx.is_finished and not ctx.is_disconnected:
        await _write_usage(ctx, tools, run)


def agent_tool_stream_handler(
    ctx: StreamContext[Any],
    *,
    nested_tool_calls: bool = False,
    detect_tool_error: ToolErrorDetector | None = None,
) -> Callable[[AgentToolStreamEvent], Awaitable[None]]:
    """
    Build an ``on_stream`` callback for ``Agent.as_tool(...)``.

    Events from a nested agent run (a sub-agent called as a tool, possibly
    several in parallel) never touch the top-level text part.  The parent
    tool part (keyed by the originating ``tool_call.call_id``) is created and
    resolved by :func:`consume_agent_stream` as usual; this handler only adds
    the nested activity.  By default it is rendered as whole-item reasoning
    notes, each prefixed with the sub-agent's name:

    * a nested tool call → ``"[Researcher] Calling search"``
    * a nested final message → ``"[Researcher] <message text>"``
    * a nested handoff → ``"[Researcher] Handing off to X"``

    Per-token deltas from nested runs are not streamed, so parallel sub-agents
    cannot interleave characters inside one reasoning part.

    Parameters
    ----------
    ctx:
        The same ``StreamContext`` passed to :func:`consume_agent_stream`.
    nested_tool_calls:
        When ``True``, nested tool calls are rendered as their own tool parts
        (input, then output or error) instead of reasoning notes.
    detect_tool_error:
        Same as in :func:`consume_agent_stream`; used when
        *nested_tool_calls* is ``True``.
    """
    detect = detect_tool_error or _default_tool_error

    async def on_stream(payload: AgentToolStreamEvent) -> None:
        if ctx.is_finished or ctx.is_disconnected:
            return
        tools = _active_tools(ctx)
        invocation = tools.admit(payload, on_stream)
        if invocation is None:
            return
        event = payload["event"]
        if event.type != "run_item_stream_event":
            return
        agent_name = getattr(payload.get("agent"), "name", None) or "agent"
        change = invocation.items.interpret(event)
        if nested_tool_calls and (change.tool_name or change.is_output):
            await tools.apply_flat(ctx, invocation, change, detect)
        elif note := change.note:
            await _write_note(ctx, f"[{agent_name}] {note}")

    return on_stream


# ── Nested agent transcripts (preliminary tool results) ──────────────────────

#: ``output["kind"]`` of the envelope published by :class:`NestedAgentTranscripts`.
SUBAGENT_OUTPUT_KIND = "subagent"
#: ``output["version"]`` of that envelope.
SUBAGENT_OUTPUT_VERSION = 1
#: Data part name (``data-subagent-transcript``) carrying the transcript of a
#: failed or cancelled sub-agent, since the AI SDK discards a tool part's
#: ``output`` on ``tool-output-error``.
SUBAGENT_TRANSCRIPT_DATA = "subagent-transcript"

#: Placeholder id the Agents SDK uses when a provider returns no tool call id.
#: Every such call shares it, so it cannot identify one invocation.
_FAKE_CALL_ID = "__fake_id__"

_CANCELLED_ERROR = "Sub-agent run did not complete"
_RENDER_ERROR = "Failed to render the sub-agent transcript"


def unwrap_subagent_output(output: Any) -> Any:
    """
    Return the value the parent model received for a tool output.

    The final output that :class:`NestedAgentTranscripts` writes to a parent
    tool part is the transcript envelope plus ``"result"``.  The transcript
    is for the UI only: when converting a stored message back into model
    input, send ``unwrap_subagent_output(part.output)`` instead, or the
    model receives the sub-agent's whole transcript on the next turn.
    Any other value is returned unchanged.
    """
    if (
        isinstance(output, dict)
        and output.get("kind") == SUBAGENT_OUTPUT_KIND
        and output.get("version") == SUBAGENT_OUTPUT_VERSION
        and "message" in output
        and "result" in output
    ):
        return output["result"]
    return output


_Part = TypeVar("_Part", bound=MessagePart)


def _same_call(raw: Any, call: Any) -> bool:
    return all(
        _get(raw, key) == _get(call, key)
        for key in ("call_id", "name", "id", "arguments")
    )


@dataclass
class _ChildRun:
    """Accumulated UI message of one sub-agent invocation (one parent call)."""

    origin: _Origin
    agent_name: str
    include_reasoning: bool
    detect: ToolErrorDetector
    wire_id: str = field(init=False)
    message: UIMessage = field(init=False)
    # Child-local ids → part; scoped to this call so ids that repeat across
    # parallel child runs (e.g. two runs that both produce ``msg_1``) are
    # kept apart.
    texts: dict[str, TextUIPart] = field(default_factory=dict)
    reasonings: dict[str, ReasoningUIPart] = field(default_factory=dict)
    # Reasoning item id → key of the summary/content part last streamed into it.
    reasoning_keys: dict[str, tuple[Any, ...]] = field(default_factory=dict)
    tools: dict[str, ToolUIPart] = field(default_factory=dict)
    items: _RunItems = field(default_factory=_RunItems)
    handoffs: set[str] = field(default_factory=set)
    new_step: bool = True
    dirty: bool = False
    last_publish: float | None = None
    timer: asyncio.TimerHandle | None = None
    error: BaseException | None = None

    def __post_init__(self) -> None:
        self.wire_id = self.origin.call_id
        self.message = UIMessage(id=f"child_{self.wire_id}", role="assistant")

    def bind_card(self, wire_id: str) -> None:
        self.wire_id = wire_id
        self.message.id = f"child_{wire_id}"

    def cancel_timer(self) -> None:
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None

    def finish_parts(self) -> None:
        for part in self.message.parts:
            if isinstance(part, (TextUIPart, ReasoningUIPart)):
                part.state = "done"
            elif isinstance(part, ToolUIPart) and part.state == "input-available":
                _resolve_part(part, _ToolFailure("Tool run did not complete"))

    def add(self, part: _Part) -> _Part:
        if self.new_step:
            self.new_step = False
            self.message.parts.append(StepStartUIPart())
        self.message.parts.append(part)
        self.dirty = True
        return part

    def append(self, delta: _Delta) -> None:
        item_id = delta.item_id
        if self.include_reasoning and delta.reasoning:
            reasoning = self.reasonings.get(item_id)
            if reasoning is None:
                reasoning = self.reasonings[item_id] = self.add(
                    ReasoningUIPart(text="", state="streaming")
                )
            elif self.reasoning_keys.get(item_id) != delta.key and reasoning.text:
                reasoning.text += "\n\n"
            self.reasoning_keys[item_id] = delta.key
            reasoning.text += delta.reasoning
            self.dirty = True
        if delta.text:
            text = self.texts.get(item_id)
            if text is None:
                text = self.texts[item_id] = self.add(
                    TextUIPart(text="", state="streaming")
                )
            text.text += delta.text
            self.dirty = True

    def add_tool(self, raw: Any, name: str) -> None:
        tcid = _call_id(raw) or _make_id()
        previous = self.tools.get(tcid)
        if previous is not None and previous.state == "input-available":
            return
        part = ToolUIPart(
            type="dynamic-tool",
            toolName=name,
            toolCallId=tcid if previous is None else _make_id(),
            state="input-available",
            input=_tool_input(raw),
        )
        self.tools[tcid] = self.add(part)
        result = _hosted_result(raw)
        if result is not None:
            _resolve_part(part, result)

    def resolve_tool(self, item: Any) -> None:
        local_id = _call_id(item.raw_item) or ""
        part = self.tools.get(local_id)
        if part is None and (approval := self.origin.approval(local_id)):
            self.add_tool(approval.raw_item, _tool_name(approval))
            part = self.tools.get(local_id)
        if part is None or part.state != "input-available":
            return
        _resolve_part(part, _output_result(item, self.detect))
        self.dirty = True

    def _done_reasoning(self, raw: Any) -> None:
        if not self.include_reasoning:
            return
        item_id = _get(raw, "id")
        part = self.reasonings.get(item_id)
        if part is not None:
            if part.state != "done":
                part.state = "done"
                self.dirty = True
        elif summary := _reasoning_summary(raw):
            self.reasonings[item_id] = self.add(
                ReasoningUIPart(text=summary, state="done")
            )

    def _done_message(self, raw: Any) -> None:
        msg_id = _get(raw, "id")
        text = _message_text(raw)
        part = self.texts.get(msg_id) if msg_id is not None else None
        if part is None:
            # Some providers use different IDs for deltas and completed items.
            part = next(
                (
                    p
                    for p in self.texts.values()
                    if p.state == "streaming" and p.text == text
                ),
                None,
            )
        if part is not None:
            if part.state != "done" or (text and text != part.text):
                part.text = text or part.text
                part.state = "done"
                self.dirty = True
        elif text:
            part = self.add(TextUIPart(text=text, state="done"))
        if msg_id is not None and part is not None:
            self.texts[msg_id] = part

    def _apply_raw(self, data: Any) -> bool:
        update = _raw_update(data)
        if update.delta is not None:
            self.append(update.delta)
        elif update.new_response:
            # Chat Completions reuses item IDs across responses. Keep tool
            # history so each repeated provider ID gets a distinct wire ID.
            self.new_step = True
            self.texts.clear()
            self.reasonings.clear()
            self.reasoning_keys.clear()
        elif update.reasoning is not None:
            self._done_reasoning(update.reasoning)
        for raw in update.calls:
            if _call_id(raw) and _get(raw, "name") not in self.handoffs:
                self.add_tool(raw, _get(raw, "name") or "tool")
        return update.flush

    def apply(self, event: Any) -> bool:
        """Accumulate one event and indicate whether to flush immediately."""
        if event.type == "raw_response_event":
            return self._apply_raw(event.data)
        if event.type == "agent_updated_stream_event":
            self.handoffs = _handoff_names(event.new_agent)
            self.new_step = True
            return False
        if event.type != "run_item_stream_event":
            return False
        change = self.items.interpret(event)
        name, item = change.name, change.item
        raw = getattr(item, "raw_item", None)
        if name == "message_output_created":
            self._done_message(raw)
        elif name == "reasoning_item_created":
            self._done_reasoning(raw)
        elif change.tool_name:
            self.add_tool(raw, change.tool_name)
        elif change.is_output:
            self.resolve_tool(item)
        elif change.handoff:
            tool = self.tools.get(change.call_id)
            if tool is not None and tool.state == "input-available":
                _resolve_part(tool, _ToolSuccess(_get(raw, "output")))
            self.add(DataUIPart(type="data-handoff", data=change.handoff))
        return True

    def snapshot(self) -> dict[str, Any]:
        message = self.message.model_dump(mode="json", exclude_none=True)
        for part in message["parts"]:
            if part.get("state") == "output-available":
                part.setdefault("output", None)
        return {
            "kind": SUBAGENT_OUTPUT_KIND,
            "version": SUBAGENT_OUTPUT_VERSION,
            "agentName": self.agent_name,
            "message": message,
        }


def _resolve_part(part: ToolUIPart, result: _ToolResult) -> None:
    if isinstance(result, _ToolFailure):
        part.state = "output-error"
        part.errorText = result.error
    else:
        part.output = result.output
        part.state = "output-available"


class NestedAgentTranscripts:
    """
    Stream sub-agent transcripts into their parent tool cards.

    A request-scoped, opt-in alternative to :func:`agent_tool_stream_handler`.
    Each ``Agent.as_tool(on_stream=...)`` invocation is identified by its
    originating ``tool_call.call_id`` (never by agent name), so parallel calls
    of the same agent stay separate.  Its events are accumulated into a child
    UI message and published as AI SDK *preliminary tool results* on that
    parent tool part::

        {
            "type": "tool-output-available",
            "toolCallId": "call_research_1",
            "preliminary": true,
            "output": {
                "kind": "subagent",
                "version": 1,
                "agentName": "Researcher",
                "message": {
                    "id": "child_call_research_1",
                    "role": "assistant",
                    "parts": [
                        {"type": "step-start"},
                        {
                            "type": "text",
                            "text": "Findings so far…",
                            "state": "streaming",
                        },
                    ],
                },
            },
        }

    Every output is a complete snapshot (the AI SDK replaces the previous
    one).  When the parent run reports the tool's output, the card is
    finalized once with the same envelope plus ``"result"`` — the value the
    parent model received for this turn — and without ``preliminary``.

    .. note::
       That final envelope is what message history stores as the tool
       output.  Before sending history back to a model, replace it with
       :func:`unwrap_subagent_output` (``contrib.openai``'s
       ``convert_to_openai_messages`` does this automatically), or the model
       receives the sub-agent's full transcript on the next turn.

    If the tool failed (per *detect_tool_error*), or the run ended before the
    tool returned (cancellation, a sibling's error), the card gets a
    ``tool-output-error`` instead.  The AI SDK drops a part's ``output`` on
    error, so the transcript so far is sent as a separate
    ``data-subagent-transcript`` part (``id`` ``"subagent_<call_id>"``,
    ``data`` = the envelope plus ``"toolCallId"``) and kept in
    ``ToolCallRecord.preliminary_output``.

    Child ``message.parts`` use AI SDK ``UIMessage`` part shapes:
    ``step-start``, ``text`` / ``reasoning`` (``state`` ``"streaming"`` or
    ``"done"``), ``dynamic-tool`` (``input-available`` / ``output-available``
    / ``output-error``) and ``data-handoff`` (``{"from", "to"}``).

    Nothing is ever written to the parent's text or reasoning parts, and no
    child ``finish`` reaches the outer stream.

    Usage::

        transcripts = NestedAgentTranscripts(ctx)
        tool = researcher.as_tool(
            tool_name="research",
            tool_description="Research a topic",
            on_stream=transcripts.on_stream,
        )
        ...
        await consume_agent_stream(result, ctx, nested=transcripts)

    Behaviour details:

    * **Ordering** — snapshots are buffered until ``consume_agent_stream`` has
      emitted the parent tool part, so a callback that races the parent's
      ``tool_called`` event never produces output before input.
    * **Throttling** — at most one snapshot per *throttle* seconds per call
      while tokens stream (full snapshots on every token cost quadratic
      bandwidth); pending changes are flushed on the trailing edge, on every
      completed run item, and at finalization.  ``throttle=0`` publishes on
      every event.  Events that change nothing publish nothing.
    * **Unroutable events** — events without ``payload["tool_call"]``, or
      whose call has no real id (the SDK's ``__fake_id__`` placeholder,
      shared by every id-less call), cannot be attributed to one card and
      are dropped (logged once per agent).
    * **Failures** — an exception inside the callback (which the SDK would
      log and swallow) is stored; when that call is finalized its card gets a
      ``tool-output-error`` and the exception is re-raised from
      ``consume_agent_stream``, so the request fails visibly instead of
      showing an incomplete "successful" card.  Errors from runs whose parent
      tool part never appeared (e.g. a deeper agent wired to the same
      callback) are only logged.
    * **End of run** — an approval interruption pauses publication until
      resume or explicit close. Otherwise ``consume_agent_stream`` calls
      :meth:`close`: pending timers are cancelled, cards still running
      are failed (unless the context is already finished), state is cleared
      and late callbacks are ignored until the next ``consume_agent_stream``
      reuses the instance.

    Parameters
    ----------
    ctx:
        The same ``StreamContext`` passed to :func:`consume_agent_stream`.
    throttle:
        Minimum seconds between two snapshots of the same call.  Default 0.1.
    include_reasoning:
        Include the sub-agent's reasoning parts.  Default ``True``.
    detect_tool_error:
        Detects failed *nested* tool outputs; see
        :func:`consume_agent_stream`.
    """

    def __init__(
        self,
        ctx: StreamContext[Any],
        *,
        throttle: float = 0.1,
        include_reasoning: bool = True,
        detect_tool_error: ToolErrorDetector | None = None,
    ) -> None:
        self._ctx = ctx
        self._throttle = throttle
        self._include_reasoning = include_reasoning
        self._detect = detect_tool_error or _default_tool_error
        # Keep callbacks that raced the parent separate by SDK object identity.
        self._runs: dict[_Origin, _ChildRun] = {}
        # Parent tool parts begun and not yet resolved in the current run.
        self._open_calls: dict[str, _Origin] = {}
        self._tools: _AgentTools | None = None
        # Consumers using this instance, including runs paused for approval.
        self._consumers: list[_Run] = []
        self._closed = False

    # ── SDK callback ──────────────────────────────────────────────────────

    async def on_stream(self, payload: AgentToolStreamEvent) -> None:
        """``Agent.as_tool(on_stream=...)`` callback."""
        if self._closed or self._ctx.is_finished or self._ctx.is_disconnected:
            return
        agent_name = getattr(payload.get("agent"), "name", None) or "agent"
        tools = self._tools or _active_tools(self._ctx)
        origin = tools.admit(payload, self.on_stream)
        if origin is None:
            return
        call_id = origin.call_id
        # A deeper agent can reuse a sibling's call ID. The SDK supplies the
        # originating function call with every callback, including on resume.
        parent = self._open_calls.get(call_id)
        if parent is not None and parent is not origin and not parent.provisional:
            return
        run = self._runs.get(origin)
        if run is None:
            run = self._runs[origin] = _ChildRun(
                origin, agent_name, self._include_reasoning, self._detect
            )
            run.handoffs = _handoff_names(payload.get("agent"))
            if parent is origin:
                run.bind_card(self._ctx.current_tool_call_id(call_id))
        if run.error is not None:
            return
        try:
            flush = run.apply(payload["event"])
            self._touch(run, flush=flush)
        except Exception as exc:
            logger.exception("Failed to render nested agent event")
            run.error = exc
            run.cancel_timer()

    # ── Publishing ────────────────────────────────────────────────────────

    def _can_publish(self, run: _ChildRun) -> bool:
        return (
            not self._closed
            and run.error is None
            and self._open_calls.get(run.origin.call_id) is run.origin
            and not self._ctx.is_finished
        )

    def _touch(self, run: _ChildRun, *, flush: bool = False) -> None:
        if not run.dirty or not self._can_publish(run):
            return
        loop = asyncio.get_running_loop()
        now = loop.time()
        wait = (
            0.0
            if flush or run.last_publish is None
            else self._throttle - (now - run.last_publish)
        )
        if wait <= 0:
            self._publish(run)
        elif run.timer is None:
            run.timer = loop.call_later(wait, self._publish_from_timer, run)

    def _publish_from_timer(self, run: _ChildRun) -> None:
        run.timer = None
        try:
            self._publish(run)
        except Exception as exc:
            logger.exception("Failed to publish nested agent transcript")
            run.error = exc

    def _publish(self, run: _ChildRun) -> None:
        run.cancel_timer()
        if not run.dirty or not self._can_publish(run):
            return
        run.dirty = False
        run.last_publish = asyncio.get_running_loop().time()
        self._ctx.publish_tool_snapshot(run.wire_id, run.snapshot())

    def _fail(self, run: _ChildRun, error: str) -> None:
        """Resolve *run*'s parent card as failed, keeping its transcript."""
        run.cancel_timer()
        self._open_calls.pop(run.origin.call_id, None)
        ctx = self._ctx
        run.finish_parts()
        transcript = None
        data_part = None
        if run.message.parts:
            transcript = run.snapshot()
            data_part = DataPartRecord(
                name=SUBAGENT_TRANSCRIPT_DATA,
                id=f"subagent_{run.wire_id}",
                data={"toolCallId": run.wire_id, **transcript},
            )
        ctx.fail_tool_call_nowait(
            run.wire_id, error, partial=transcript, data_part=data_part
        )

    # ── Parent lifecycle (called by consume_agent_stream) ─────────────────

    def _open(self, ctx: StreamContext[Any], tools: _AgentTools, run: _Run) -> None:
        """Start accepting callbacks for a new ``consume_agent_stream``."""
        if ctx is not self._ctx:
            raise ValueError("NestedAgentTranscripts must use the same StreamContext")
        self._tools = tools
        # ``tools.open`` merged a paused run into the one resuming it.
        self._consumers = [
            r for r in self._consumers if r in tools.active or r in tools.paused
        ]
        self._consumers.append(run)
        self._closed = False

    def _parent_started(self, origin: _Origin) -> None:
        call_id = origin.call_id
        if call_id == _FAKE_CALL_ID or self._open_calls.get(call_id) is origin:
            return
        self._open_calls[call_id] = origin
        run = self._runs.get(origin)
        if run is not None:
            run.bind_card(self._ctx.current_tool_call_id(call_id))
            self._touch(run, flush=True)

    def _finalize(self, item: Any, detect: ToolErrorDetector) -> bool:
        """Resolve the parent tool part; ``False`` if *item* isn't ours."""
        call_id = _call_id(item.raw_item)
        if call_id is None or call_id not in self._open_calls:
            return False
        origin = self._open_calls[call_id]
        run = self._runs.get(origin)
        if run is None:
            self._open_calls.pop(call_id, None)
            return False
        if run.error is not None:
            raise run.error
        result = _output_result(item, detect)
        if isinstance(result, _ToolFailure):
            self._fail(run, result.error)
            del self._runs[origin]
            return True
        run.cancel_timer()
        run.finish_parts()
        final = run.snapshot()
        # A structured child return value may contain fields omitted by the
        # SDK when constructing the parent's function_call_output.
        final["result"] = to_jsonable_python(
            _get(item.raw_item, "output", result.output)
        )
        self._ctx.publish_tool_snapshot(run.wire_id, final, final=True)
        self._open_calls.pop(call_id, None)
        del self._runs[origin]
        return True

    def _pause(self, run: _Run) -> None:
        """Retain live child parts across an SDK approval interruption."""
        for child in self._runs.values():
            if child.origin.call_id in run.calls:
                self._publish(child)

    def close(self) -> None:
        """
        End every run using this instance: cancel timers, fail cards still
        running and ignore late callbacks.

        Call explicitly to abandon an approval while keeping the stream open.
        A run that ends, or whose stream closes, cleans up after itself.
        """
        tools = self._tools
        for run in list(self._consumers):
            self._end(run)
            if tools is not None:
                tools.close(self._ctx, run)
        self._closed = True

    def _end(self, run: _Run, *, fail: bool = True) -> None:
        """Close the cards of *run*; ``fail=False`` leaves them pending."""
        if run not in self._consumers:
            return
        self._consumers.remove(run)
        last = not self._consumers
        writable = fail and not self._ctx.is_finished
        for origin, child in list(self._runs.items()):
            parent = self._open_calls.get(origin.call_id) is origin
            if not last and not (parent and origin.call_id in run.calls):
                continue
            child.cancel_timer()
            if parent and writable:
                self._fail(child, _RENDER_ERROR if child.error else _CANCELLED_ERROR)
            elif child.error is not None:
                logger.warning(
                    "Discarding nested transcript error for unmatched call %r: %r",
                    origin.call_id,
                    child.error,
                )
            del self._runs[origin]
        # A run can stop at an approval gate before the first child callback.
        # Abandoning that run must also close those empty cards.
        for provider_id in list(self._open_calls):
            if not last and provider_id not in run.calls:
                continue
            del self._open_calls[provider_id]
            wire_id = self._ctx.current_tool_call_id(provider_id)
            if writable and self._ctx.has_open_tool_call(wire_id):
                self._ctx.fail_tool_call_nowait(wire_id, _CANCELLED_ERROR)
        if last:
            self._closed = True
            self._runs.clear()
            self._open_calls.clear()
            self._tools = None

    def _raise_pending(self, run: _Run) -> None:
        """Re-raise a stored error of a card *run* opened but never closed."""
        for child in self._runs.values():
            if (
                child.error is not None
                and child.origin.call_id in run.calls
                and self._open_calls.get(child.origin.call_id) is child.origin
            ):
                raise child.error


__all__ = [
    "SDK_DEFAULT_TOOL_ERROR",
    "SUBAGENT_OUTPUT_KIND",
    "SUBAGENT_OUTPUT_VERSION",
    "SUBAGENT_TRANSCRIPT_DATA",
    "McpEventHook",
    "NestedAgentTranscripts",
    "ToolErrorDetector",
    "agent_tool_stream_handler",
    "consume_agent_stream",
    "unwrap_subagent_output",
    "with_custom_tool_errors",
]
