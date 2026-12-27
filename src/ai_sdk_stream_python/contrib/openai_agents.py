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
module reads events by duck typing and never imports it at runtime.

Usage::

    from agents import Agent, Runner
    from ai_sdk_stream_python import StreamContext
    from ai_sdk_stream_python.contrib.openai_agents import (
        agent_tool_stream_handler,
        consume_agent_stream,
    )


    @app.post("/chat")
    async def chat(request: ChatRequest) -> StreamingResponse:
        ctx = StreamContext()
        researcher_tool = researcher.as_tool(
            tool_name="research",
            tool_description="Research a topic",
            on_stream=agent_tool_stream_handler(ctx),
        )
        agent = Agent(name="Assistant", tools=[researcher_tool])

        async def work(ctx: StreamContext) -> None:
            result = Runner.run_streamed(agent, request.messages[-1].text)
            await consume_agent_stream(result, ctx)

        await ctx.run(work)
        return StreamingResponse(
            ctx.stream(),
            media_type="text/event-stream",
            headers=ctx.response_headers,
        )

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
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic_core import to_jsonable_python

from ..context import StreamContext
from ..events import DataEvent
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
    from agents import AgentToolStreamEvent, RunResultStreaming
    from agents.items import ToolCallOutputItem
    from agents.stream_events import RunItemStreamEvent

logger = logging.getLogger(__name__)

#: Hook for ``mcp_list_tools`` / ``mcp_approval_*`` run-item events.
#: Receives the ``RunItemStreamEvent`` and the context; may be sync or async.
McpEventHook = Callable[["RunItemStreamEvent", StreamContext[Any]], Any]

#: Returns the error text when a tool output represents a failure, else ``None``.
ToolErrorDetector = Callable[["ToolCallOutputItem"], "str | None"]

#: Text returned by the SDK's ``default_tool_error_function`` when a function
#: tool raises.  The SDK reports tool failures as ordinary string outputs.
SDK_DEFAULT_TOOL_ERROR = "An error occurred while running the tool. Please try again."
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


def _default_tool_error(item: ToolCallOutputItem) -> str | None:
    output = item.output
    if isinstance(output, BaseException):
        return str(output) or type(output).__name__
    if isinstance(output, str):
        if output == SDK_DEFAULT_TOOL_ERROR or _SDK_TIMEOUT.fullmatch(output):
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


#: ``(error, output)`` — *output* is meaningful only when *error* is ``None``.
_ToolResult = tuple[str | None, Any]


def _hosted_result(raw: Any) -> _ToolResult | None:
    """Result embedded in a hosted tool call item, or ``None`` if not hosted."""
    if _get(raw, "type") not in _HOSTED_TOOL_TYPES:
        return None
    error = _get(raw, "error")
    if error:
        return str(error), None
    output = _get(raw, "output")
    return None, output if output is not None else _dump(raw)


def _output_result(item: Any, detect: ToolErrorDetector) -> _ToolResult:
    """Result of a ``tool_output`` item, classified by *detect*."""
    error = detect(item)
    return (error, None) if error is not None else (None, item.output)


async def _resolve_tool(
    ctx: StreamContext[Any], call_id: str, result: _ToolResult
) -> None:
    error, output = result
    if error is not None:
        await ctx.fail_tool_call(call_id, error)
    else:
        await ctx.complete_tool_call(call_id, output)


def _reasoning_delta_key(data: Any) -> tuple[Any, ...]:
    """Identity of one reasoning text stream (item + summary/content part)."""
    return (
        _get(data, "item_id"),
        _get(data, "type"),
        _get(data, "summary_index"),
        _get(data, "content_index"),
    )


def _chat_deltas(data: Any) -> tuple[str, str]:
    """Some compatible providers pass Chat Completions chunks through verbatim."""
    choices = _get(data, "choices")
    delta = _get(choices[0], "delta") if choices else _get(data, "delta", data)
    return (
        _get(delta, "reasoning_content") or _get(data, "reasoning_content") or "",
        _get(delta, "content") or "",
    )


async def _begin_tool(ctx: StreamContext[Any], item: Any) -> str:
    """Emit a tool part for a ``tool_called`` item; return its ``toolCallId``."""
    raw = item.raw_item
    handle = await ctx.begin_tool_call(
        _tool_name(item), _tool_input(raw), tool_call_id=_call_id(raw)
    )
    result = _hosted_result(raw)
    if result is not None:
        await _resolve_tool(ctx, handle.toolCallId, result)
    return handle.toolCallId


def _raw_calls(data: Any) -> list[Any]:
    """Some models only send completed items in the final response."""
    if _get(data, "type") == "response.output_item.done":
        items = [data.item]
    elif _get(data, "type") == "response.completed":
        items = _get(data.response, "output") or []
    else:
        return []
    return [raw for raw in items if _get(raw, "type") in _RUN_TOOL_CALL_TYPES]


async def _end_tool(
    ctx: StreamContext[Any], item: Any, detect_tool_error: ToolErrorDetector
) -> None:
    """Emit the output (or error) for a ``tool_output`` item."""
    call_id = _call_id(item.raw_item)
    if call_id is None:
        return
    await _resolve_tool(ctx, call_id, _output_result(item, detect_tool_error))


async def _write_usage(ctx: StreamContext[Any], result: Any) -> None:
    usage = getattr(getattr(result, "context_wrapper", None), "usage", None)
    if usage is None:
        return
    output_tokens = getattr(usage, "output_tokens", None)
    details = getattr(usage, "output_tokens_details", None)
    reasoning_tokens = getattr(details, "reasoning_tokens", None)
    answer_tokens = output_tokens
    if output_tokens is not None and reasoning_tokens:
        answer_tokens = output_tokens - reasoning_tokens
    await ctx.set_usage(
        prompt_tokens=getattr(usage, "input_tokens", None),
        reasoning_tokens=reasoning_tokens,
        answer_tokens=answer_tokens,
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
        default only recognises exception objects and the SDK's default
        failure message (:data:`SDK_DEFAULT_TOOL_ERROR`).  Supply your own
        when you use a custom ``failure_error_function``.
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
    opened_tools: set[str] = set()
    resolved: set[str] = set()
    handoff_requests: dict[str, str] = {}

    owner = asyncio.current_task()
    if owner is not None:
        ctx._disconnect_tasks.add(owner)
    try:
        if nested is not None:
            nested._open(ctx)
        if ctx.is_finished:
            result.cancel()
            return
        async for event in result.stream_events():
            if ctx.is_finished:
                result.cancel()
                break

            if event.type == "raw_response_event":
                data = event.data
                dtype = _get(data, "type")
                if (
                    not dtype
                    or dtype == "chat.completion.chunk"
                    or _get(data, "reasoning_content")
                ):
                    reasoning, content = _chat_deltas(data)
                    if reasoning:
                        await ctx.write_reasoning(reasoning)
                    if content:
                        await ctx.write_text(content)
                elif data.type == "response.created":
                    streamed_reasoning.clear()
                    reasoning_key = None
                elif data.type == "response.output_text.delta":
                    await ctx.write_text(data.delta)
                elif (
                    data.type == "response.reasoning_text.delta"
                    or data.type == "response.reasoning_summary_text.delta"
                ):
                    streamed_reasoning.add(data.item_id)
                    # Separate summary parts / items like the non-streamed
                    # path (``_reasoning_summary``) does.
                    key = _reasoning_delta_key(data)
                    sep = (
                        "\n\n"
                        if reasoning_key not in (None, key)
                        and ctx.current_reasoning_id is not None
                        else ""
                    )
                    reasoning_key = key
                    await ctx.write_reasoning(sep + data.delta)
                elif (
                    data.type == "response.output_item.done"
                    and _get(data.item, "type") == "reasoning"
                    and _get(data.item, "id") not in streamed_reasoning
                ):
                    # The SDK emits ``reasoning_item_created`` only after the
                    # turn's text has streamed, so write the summary here to
                    # keep reasoning ahead of the answer text.
                    streamed_reasoning.add(_get(data.item, "id"))
                    summary = _reasoning_summary(data.item)
                    if summary:
                        await ctx.write_reasoning(summary)
                elif dtype in ("response.output_item.done", "response.completed"):
                    for raw in _raw_calls(data):
                        call_id = _call_id(raw)
                        if (
                            not call_id
                            or call_id in opened_tools
                            or call_id in resolved
                        ):
                            continue
                        await ctx.begin_tool_call(
                            _get(raw, "name") or "tool",
                            _tool_input(raw),
                            tool_call_id=call_id,
                        )
                        opened_tools.add(call_id)
                        if nested is not None:
                            nested._parent_started(call_id)

            elif event.type == "agent_updated_stream_event":
                await ctx.new_step()

            elif event.type == "run_item_stream_event":
                name, item = event.name, event.item
                if name == "tool_called":
                    if _call_id(item.raw_item) not in opened_tools:
                        call_id = await _begin_tool(ctx, item)
                        resolved.discard(call_id)
                        opened_tools.add(call_id)
                        if nested is not None:
                            nested._parent_started(call_id)
                elif name == "tool_output":
                    call_id = _call_id(item.raw_item)
                    if not call_id or call_id in resolved:
                        continue
                    if call_id not in opened_tools:
                        raise ValueError(f"Tool output without input for {call_id!r}")
                    if nested is None or not await nested._finalize(item, detect):
                        await _end_tool(ctx, item, detect)
                    opened_tools.discard(call_id)
                    resolved.add(call_id)
                elif name == "reasoning_item_created":
                    raw = item.raw_item
                    if _get(raw, "id") not in streamed_reasoning:
                        summary = _reasoning_summary(raw)
                        if summary:
                            await ctx.write_reasoning(summary)
                elif name == "handoff_requested" and handoff_notes:
                    handoff_requests[_call_id(item.raw_item) or ""] = _tool_name(item)
                elif name == "handoff_occured":
                    call_id = _call_id(item.raw_item) or ""
                    handoff_requests.pop(call_id, None)
                    if call_id in opened_tools:
                        await ctx.complete_tool_call(
                            call_id, _get(item.raw_item, "output")
                        )
                        opened_tools.remove(call_id)
                        resolved.add(call_id)
                    if handoff_notes:
                        target = getattr(item, "target_agent", None)
                        target_name = getattr(target, "name", None) or "another agent"
                        await _write_note(ctx, f"Handing off to {target_name}")
                elif name in _MCP_EVENTS and on_mcp_event is not None:
                    await _maybe_await(on_mcp_event(event, ctx))
                # message_output_created: already streamed via text deltas.
        if not ctx.is_finished:
            for name in handoff_requests.values():
                await _write_note(ctx, f"Handoff requested: {name}")
        if nested is not None:
            nested._raise_pending()
    except BaseException:
        # Cancellation (client gone) or a failed ctx write: stop the run so its
        # background model/tool tasks don't keep going.  Errors raised by the
        # run itself leave it complete, so this is a no-op for them.
        if not getattr(result, "is_complete", False):
            result.cancel()
        raise
    finally:
        if owner is not None:
            ctx._disconnect_tasks.discard(owner)
        if nested is not None and nested._ctx is ctx:
            nested.close()

    await _write_usage(ctx, result)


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
        if ctx.is_finished:
            return
        event = payload["event"]
        if event.type != "run_item_stream_event":
            return
        agent_name = getattr(payload.get("agent"), "name", None) or "agent"
        name, item = event.name, event.item

        if name == "tool_called":
            if nested_tool_calls:
                await _begin_tool(ctx, item)
            else:
                await _write_note(ctx, f"[{agent_name}] Calling {_tool_name(item)}")
        elif name == "tool_output":
            if nested_tool_calls:
                await _end_tool(ctx, item, detect)
        elif name == "message_output_created":
            text = _message_text(item.raw_item)
            if text:
                await _write_note(ctx, f"[{agent_name}] {text}")
        elif name == "handoff_occured":
            target = getattr(getattr(item, "target_agent", None), "name", None)
            await _write_note(
                ctx, f"[{agent_name}] Handing off to {target or 'another agent'}"
            )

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


@dataclass
class _ChildRun:
    """Accumulated UI message of one sub-agent invocation (one parent call)."""

    call_id: str
    agent_name: str
    message: UIMessage = field(init=False)
    # Child-local ids → part; scoped to this call so ids that repeat across
    # parallel child runs (e.g. two runs that both produce ``msg_1``) are
    # kept apart.
    texts: dict[str, TextUIPart] = field(default_factory=dict)
    reasonings: dict[str, ReasoningUIPart] = field(default_factory=dict)
    # Reasoning item id → key of the summary/content part last streamed into it.
    reasoning_keys: dict[str, tuple[Any, ...]] = field(default_factory=dict)
    tools: dict[str, ToolUIPart] = field(default_factory=dict)
    new_step: bool = True
    dirty: bool = False
    last_publish: float | None = None
    timer: asyncio.TimerHandle | None = None
    error: BaseException | None = None

    def __post_init__(self) -> None:
        self.message = UIMessage(id=f"child_{self.call_id}", role="assistant")

    def cancel_timer(self) -> None:
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None

    def finish_parts(self) -> None:
        for part in self.message.parts:
            if isinstance(part, (TextUIPart, ReasoningUIPart)):
                part.state = "done"


_Part = TypeVar("_Part", bound=MessagePart)


def _resolve_part(part: ToolUIPart, result: _ToolResult) -> None:
    error, output = result
    if error is not None:
        part.state = "output-error"
        part.errorText = error
    else:
        # Validate before mutating so serialization errors go to the producer.
        part.output = to_jsonable_python(output)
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
    * **End of run** — when ``consume_agent_stream`` ends for any reason it
      calls :meth:`close`: pending timers are cancelled, cards still running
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
        # Child runs of the current consume_agent_stream, keyed by parent
        # call id; removed when finalized.
        self._runs: dict[str, _ChildRun] = {}
        # Parent tool parts begun and not yet resolved in the current run.
        self._open_calls: set[str] = set()
        self._closed = False
        self._unrouted: set[str] = set()

    # ── SDK callback ──────────────────────────────────────────────────────

    async def on_stream(self, payload: AgentToolStreamEvent) -> None:
        """``Agent.as_tool(on_stream=...)`` callback."""
        if self._closed or self._ctx.is_finished:
            return
        agent_name = getattr(payload.get("agent"), "name", None) or "agent"
        call_id = _get(payload.get("tool_call"), "call_id")
        if not call_id or call_id == _FAKE_CALL_ID:
            if agent_name not in self._unrouted:
                self._unrouted.add(agent_name)
                logger.warning(
                    "Dropping nested events from %r: no unique originating "
                    "tool call id",
                    agent_name,
                )
            return
        run = self._runs.get(call_id)
        if run is None:
            run = self._runs[call_id] = _ChildRun(call_id, agent_name)
        if run.error is not None:
            return
        try:
            flush = self._apply(run, payload["event"])
            self._touch(run, flush=flush)
        except Exception as exc:
            logger.exception("Failed to render nested agent event")
            run.error = exc
            run.cancel_timer()

    # ── Accumulation ──────────────────────────────────────────────────────

    def _add(self, run: _ChildRun, part: _Part) -> _Part:
        if run.new_step:
            run.new_step = False
            run.message.parts.append(StepStartUIPart())
        run.message.parts.append(part)
        run.dirty = True
        return part

    def _done_reasoning(self, run: _ChildRun, item_id: Any, summary: str) -> None:
        part = run.reasonings.get(item_id)
        if part is not None and part.state != "done":
            part.state = "done"
            run.dirty = True
        elif part is None and self._include_reasoning and summary:
            run.reasonings[item_id] = self._add(
                run, ReasoningUIPart(text=summary, state="done")
            )

    def _apply(self, run: _ChildRun, event: Any) -> bool:
        """Fold *event* into *run*; return ``True`` to publish without throttle.

        Sets ``run.dirty`` only when the transcript actually changed.
        """
        etype = event.type
        if etype == "raw_response_event":
            data = event.data
            dtype = _get(data, "type")
            if (
                not dtype
                or dtype == "chat.completion.chunk"
                or _get(data, "reasoning_content")
            ):
                reasoning, content = _chat_deltas(data)
                if reasoning and self._include_reasoning:
                    self._append_reasoning(run, "chat", reasoning, ("chat",))
                if content:
                    self._append_text(run, "chat", content)
            else:
                self._apply_raw(run, data)
            return dtype in ("response.output_item.done", "response.completed")

        if etype == "agent_updated_stream_event":
            run.new_step = True
            return False

        if etype != "run_item_stream_event":
            return False

        name, item = event.name, event.item
        raw = getattr(item, "raw_item", None)
        if name == "message_output_created":
            msg_id = _get(raw, "id")
            text = _message_text(raw)
            part = run.texts.get(msg_id) if msg_id is not None else None
            if part is None:
                # Streamed under a different item id: match by content.
                part = next(
                    (
                        p
                        for p in run.texts.values()
                        if p.state == "streaming" and p.text == text
                    ),
                    None,
                )
            if part is not None:
                # Already streamed as deltas: the completed item is
                # authoritative, but never duplicated.
                if part.state != "done" or (text and text != part.text):
                    part.text = text or part.text
                    part.state = "done"
                    run.dirty = True
            elif text:
                part = self._add(run, TextUIPart(text=text, state="done"))
            if msg_id is not None and part is not None:
                run.texts[msg_id] = part
        elif name == "reasoning_item_created":
            self._done_reasoning(run, _get(raw, "id"), _reasoning_summary(raw))
        elif name == "tool_called":
            self._add_tool(run, raw, _tool_name(item))
        elif name == "tool_output":
            tcid = _call_id(raw)
            part = run.tools.get(tcid) if tcid is not None else None
            if part is not None:
                _resolve_part(part, _output_result(item, self._detect))
                run.dirty = True
        elif name == "handoff_occured":
            tool = run.tools.get(_call_id(raw) or "")
            if tool is not None:
                _resolve_part(tool, (None, _get(raw, "output")))
            source = getattr(getattr(item, "source_agent", None), "name", None)
            target = getattr(getattr(item, "target_agent", None), "name", None)
            self._add(
                run,
                DataUIPart(type="data-handoff", data={"from": source, "to": target}),
            )
        return True

    def _add_tool(self, run: _ChildRun, raw: Any, name: str) -> None:
        tcid = _call_id(raw) or f"tool_{len(run.tools)}"
        if tcid in run.tools:
            return
        part = ToolUIPart(
            type="dynamic-tool",
            toolName=name,
            toolCallId=tcid,
            state="input-available",
            input=_tool_input(raw),
        )
        run.tools[tcid] = self._add(run, part)
        result = _hosted_result(raw)
        if result is not None:
            _resolve_part(part, result)

    def _apply_raw(self, run: _ChildRun, data: Any) -> None:
        dtype = _get(data, "type")
        if dtype == "response.created":
            # Item ids are only unique within one model response (Chat
            # Completions models reuse a fake id for every item).
            run.new_step = True
            run.texts.clear()
            run.reasonings.clear()
            run.reasoning_keys.clear()
        elif dtype == "response.output_text.delta":
            if data.delta:
                self._append_text(run, data.item_id, data.delta)
        elif dtype in (
            "response.reasoning_text.delta",
            "response.reasoning_summary_text.delta",
        ):
            if not self._include_reasoning or not data.delta:
                return
            self._append_reasoning(
                run, data.item_id, data.delta, _reasoning_delta_key(data)
            )
        elif (
            dtype == "response.output_item.done"
            and _get(data.item, "type") == "reasoning"
        ):
            self._done_reasoning(
                run, _get(data.item, "id"), _reasoning_summary(data.item)
            )
        elif dtype in ("response.output_item.done", "response.completed"):
            for raw in _raw_calls(data):
                if _call_id(raw):
                    self._add_tool(run, raw, _get(raw, "name") or "tool")

    def _append_text(self, run: _ChildRun, item_id: str, delta: str) -> None:
        part = run.texts.get(item_id)
        if part is None:
            part = run.texts[item_id] = self._add(
                run, TextUIPart(text="", state="streaming")
            )
        part.text += delta
        run.dirty = True

    def _append_reasoning(
        self, run: _ChildRun, item_id: str, delta: str, key: tuple[Any, ...]
    ) -> None:
        part = run.reasonings.get(item_id)
        if part is None:
            part = run.reasonings[item_id] = self._add(
                run, ReasoningUIPart(text="", state="streaming")
            )
        elif run.reasoning_keys.get(item_id) != key and part.text:
            part.text += "\n\n"
        run.reasoning_keys[item_id] = key
        part.text += delta
        run.dirty = True

    # ── Publishing ────────────────────────────────────────────────────────

    def _envelope(self, run: _ChildRun) -> dict[str, Any]:
        return {
            "kind": SUBAGENT_OUTPUT_KIND,
            "version": SUBAGENT_OUTPUT_VERSION,
            "agentName": run.agent_name,
            "message": run.message.model_dump(mode="json", exclude_none=True),
        }

    def _can_publish(self, run: _ChildRun) -> bool:
        return (
            not self._closed
            and run.error is None
            and run.call_id in self._open_calls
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
        self._ctx._write_preliminary_tool_output(run.call_id, self._envelope(run))

    def _fail(self, run: _ChildRun, error: str) -> None:
        """Resolve *run*'s parent card as failed, keeping its transcript."""
        run.cancel_timer()
        self._open_calls.discard(run.call_id)
        ctx = self._ctx
        run.finish_parts()
        transcript = None
        if run.message.parts:
            transcript = self._envelope(run)
            ctx.write_event_to_stream(
                DataEvent(
                    type=f"data-{SUBAGENT_TRANSCRIPT_DATA}",
                    id=f"subagent_{run.call_id}",
                    data={"toolCallId": run.call_id, **transcript},
                )
            )
        ctx._fail_tool_call(run.call_id, error, partial=transcript)

    # ── Parent lifecycle (called by consume_agent_stream) ─────────────────

    def _open(self, ctx: StreamContext[Any]) -> None:
        """Start accepting callbacks for a new ``consume_agent_stream``."""
        if ctx is not self._ctx:
            raise ValueError("NestedAgentTranscripts must use the same StreamContext")
        self._closed = False

    def _parent_started(self, call_id: str) -> None:
        if call_id == _FAKE_CALL_ID:
            return
        self._open_calls.add(call_id)
        run = self._runs.get(call_id)
        if run is not None:
            self._touch(run, flush=True)

    async def _finalize(self, item: Any, detect: ToolErrorDetector) -> bool:
        """Resolve the parent tool part; ``False`` if *item* isn't ours."""
        call_id = _call_id(item.raw_item)
        if call_id is None or call_id not in self._open_calls:
            return False
        run = self._runs.get(call_id)
        if run is None:
            self._open_calls.discard(call_id)
            return False
        if run.error is not None:
            raise run.error
        error, output = _output_result(item, detect)
        if error is not None:
            self._fail(run, error)
            del self._runs[call_id]
            return True
        run.cancel_timer()
        run.finish_parts()
        final = self._envelope(run)
        final["result"] = to_jsonable_python(output)
        await self._ctx.complete_tool_call(run.call_id, final)
        self._open_calls.discard(call_id)
        del self._runs[call_id]
        return True

    def close(self) -> None:
        """
        End the current run: cancel timers, fail cards still running and
        ignore late callbacks.

        Called by ``consume_agent_stream`` when it ends for any reason.  The
        instance can then be reused by a later ``consume_agent_stream``.
        """
        self._closed = True
        writable = not self._ctx.is_finished
        for run in self._runs.values():
            run.cancel_timer()
            if run.call_id in self._open_calls and writable:
                self._fail(run, _RENDER_ERROR if run.error else _CANCELLED_ERROR)
            elif run.error is not None:
                logger.warning(
                    "Discarding nested transcript error for unmatched call %r: %r",
                    run.call_id,
                    run.error,
                )
        self._runs.clear()
        self._open_calls.clear()

    def _raise_pending(self) -> None:
        """Re-raise a stored error of a card the parent opened but never closed."""
        for run in self._runs.values():
            if run.error is not None and run.call_id in self._open_calls:
                raise run.error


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
]
