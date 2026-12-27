"""
Tests for contrib.openai_agents.

Scripted event sequences built from real ``openai-agents`` types — no network.
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from stream_helpers import collect

pytest.importorskip("agents")

from agents import (
    Agent,
    AgentToolStreamEvent,
    ApplyPatchTool,
    CustomTool,
    MaxTurnsExceeded,
    RunConfig,
    Runner,
    RunState,
    ShellCallOutcome,
    ShellCommandOutput,
    ShellResult,
    ShellTool,
    ToolSearchTool,
    function_tool,
)
from agents.items import (
    HandoffCallItem,
    HandoffOutputItem,
    MessageOutputItem,
    ReasoningItem,
    ToolCallItem,
    ToolCallOutputItem,
)
from agents.models.interface import Model
from agents.stream_events import (
    AgentUpdatedStreamEvent,
    RawResponsesStreamEvent,
    RunItemStreamEvent,
)
from agents.usage import Usage
from openai.types.responses import (
    Response,
    ResponseApplyPatchToolCall,
    ResponseCodeInterpreterToolCall,
    ResponseCompletedEvent,
    ResponseComputerToolCall,
    ResponseCreatedEvent,
    ResponseCustomToolCall,
    ResponseFileSearchToolCall,
    ResponseFunctionShellToolCall,
    ResponseFunctionToolCall,
    ResponseFunctionWebSearch,
    ResponseOutputItemDoneEvent,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseReasoningItem,
    ResponseReasoningSummaryTextDeltaEvent,
    ResponseTextDeltaEvent,
    ResponseToolSearchCall,
    ResponseToolSearchOutputItem,
)
from openai.types.responses.response_function_web_search import ActionSearch
from openai.types.responses.response_reasoning_item import Summary
from openai.types.responses.response_usage import OutputTokensDetails
from pydantic import BaseModel

from ai_sdk_stream_python import StreamContext
from ai_sdk_stream_python.contrib.openai_agents import (
    SDK_DEFAULT_TOOL_ERROR,
    NestedAgentTranscripts,
    agent_tool_stream_handler,
    consume_agent_stream,
    unwrap_subagent_output,
    with_custom_tool_errors,
)

MAIN = Agent(name="Main")
HELPER = Agent(name="Helper")
RESEARCHER = Agent(name="Researcher")

# ---------------------------------------------------------------------------
# Event builders
# ---------------------------------------------------------------------------


def text(delta: str, item_id: str = "msg_1") -> RawResponsesStreamEvent:
    return RawResponsesStreamEvent(
        data=ResponseTextDeltaEvent(
            content_index=0,
            delta=delta,
            item_id=item_id,
            logprobs=[],
            output_index=0,
            sequence_number=0,
            type="response.output_text.delta",
        )
    )


def reasoning(
    delta: str, item_id: str = "rs_1", *, summary_index: int = 0
) -> RawResponsesStreamEvent:
    return RawResponsesStreamEvent(
        data=ResponseReasoningSummaryTextDeltaEvent(
            delta=delta,
            item_id=item_id,
            output_index=0,
            sequence_number=0,
            summary_index=summary_index,
            type="response.reasoning_summary_text.delta",
        )
    )


def reasoning_done(item_id: str, summary: str) -> RawResponsesStreamEvent:
    return RawResponsesStreamEvent(
        data=ResponseOutputItemDoneEvent(
            item=ResponseReasoningItem(
                id=item_id,
                summary=[Summary(text=summary, type="summary_text")],
                type="reasoning",
            ),
            output_index=0,
            sequence_number=0,
            type="response.output_item.done",
        )
    )


def reasoning_item(item_id: str, summary: str, agent: Agent = MAIN):
    return RunItemStreamEvent(
        name="reasoning_item_created",
        item=ReasoningItem(
            agent=agent,
            raw_item=ResponseReasoningItem(
                id=item_id,
                summary=[Summary(text=summary, type="summary_text")],
                type="reasoning",
            ),
        ),
    )


def fn_call(
    call_id: str, name: str, args: dict[str, Any] | None = None
) -> ResponseFunctionToolCall:
    return ResponseFunctionToolCall(
        arguments=json.dumps(args or {}),
        call_id=call_id,
        name=name,
        type="function_call",
        id=f"fc_{call_id}",
    )


def fn_call_done(
    call_id: str, name: str, args: dict[str, Any] | None = None
) -> RawResponsesStreamEvent:
    """The raw item the model emits for a call — before the SDK runs the tool."""
    return call_item_done(fn_call(call_id, name, args))


def call_item_done(call: ResponseFunctionToolCall) -> RawResponsesStreamEvent:
    return RawResponsesStreamEvent(
        data=ResponseOutputItemDoneEvent(
            item=call,
            output_index=0,
            sequence_number=0,
            type="response.output_item.done",
        )
    )


def tool_called(
    call_id: str, name: str, args: dict[str, Any], agent: Agent = MAIN
) -> RunItemStreamEvent:
    return RunItemStreamEvent(
        name="tool_called",
        item=ToolCallItem(agent=agent, raw_item=fn_call(call_id, name, args)),
    )


def tool_output(call_id: str, output: Any, agent: Agent = MAIN) -> RunItemStreamEvent:
    return RunItemStreamEvent(
        name="tool_output",
        item=ToolCallOutputItem(
            agent=agent,
            raw_item={
                "call_id": call_id,
                "output": str(output),
                "type": "function_call_output",
            },
            output=output,
        ),
    )


def message(text_: str, agent: Agent) -> RunItemStreamEvent:
    return RunItemStreamEvent(
        name="message_output_created",
        item=MessageOutputItem(
            agent=agent,
            raw_item=ResponseOutputMessage(
                id="msg_x",
                content=[
                    ResponseOutputText(annotations=[], text=text_, type="output_text")
                ],
                role="assistant",
                status="completed",
                type="message",
            ),
        ),
    )


def handoff(source: Agent, target: Agent) -> list[RunItemStreamEvent]:
    call = ResponseFunctionToolCall(
        arguments="{}",
        call_id="call_h",
        name=f"transfer_to_{target.name.lower()}",
        type="function_call",
    )
    return [
        RunItemStreamEvent(
            name="handoff_requested", item=HandoffCallItem(agent=source, raw_item=call)
        ),
        RunItemStreamEvent(
            name="handoff_occured",
            item=HandoffOutputItem(
                agent=source,
                raw_item={
                    "call_id": "call_h",
                    "output": "{}",
                    "type": "function_call_output",
                },
                source_agent=source,
                target_agent=target,
            ),
        ),
    ]


def agent_updated(agent: Agent) -> AgentUpdatedStreamEvent:
    return AgentUpdatedStreamEvent(new_agent=agent)


# ---------------------------------------------------------------------------
# Fake RunResultStreaming
# ---------------------------------------------------------------------------


class FakeRun:
    """Stands in for ``RunResultStreaming``.

    *script* items are stream events, or async callables that run in-between
    (simulating the SDK invoking ``on_stream`` while a tool executes).
    """

    def __init__(
        self,
        script: list[Any],
        *,
        usage: Usage | None = None,
        raise_exc: BaseException | None = None,
        hang: bool = False,
    ) -> None:
        self.script = script
        self.raise_exc = raise_exc
        self.hang = hang
        self.is_complete = False
        self.cancelled = False
        self.context_wrapper = type("CW", (), {"usage": usage or Usage()})()
        self.yielded = asyncio.Event()

    def cancel(self, mode: str = "immediate") -> None:
        self.cancelled = True
        self.is_complete = True

    async def stream_events(self) -> AsyncIterator[Any]:
        for step in self.script:
            if callable(step):
                await step()  # type: ignore[misc]
                continue
            yield step
            self.yielded.set()
        if self.raise_exc is not None:
            self.is_complete = True
            raise self.raise_exc
        if self.hang:
            await asyncio.Event().wait()
        self.is_complete = True


async def run_agent(run: FakeRun, **kwargs: Any) -> tuple[list[dict], StreamContext]:
    ctx = StreamContext(collect=True)

    async def work(ctx: StreamContext) -> None:
        await consume_agent_stream(run, ctx, **kwargs)  # type: ignore[arg-type]

    await ctx.run(work)
    return await collect(ctx), ctx


def types(events: list[dict]) -> list[str]:
    return [e["type"] for e in events]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


async def test_text_only_run():
    events, ctx = await run_agent(
        FakeRun([agent_updated(MAIN), text("Hel"), text("lo")])
    )
    assert types(events) == [
        "start",
        "start-step",
        "text-start",
        "text-delta",
        "text-delta",
        "text-end",
        "finish-step",
        "finish",
    ]
    assert ctx.record is not None
    assert ctx.record.text == "Hello"


async def test_reasoning_then_text():
    events, ctx = await run_agent(
        FakeRun(
            [
                agent_updated(MAIN),
                reasoning("think"),
                reasoning("ing"),
                reasoning_item("rs_1", "thinking"),  # already streamed → skipped
                text("answer"),
            ]
        )
    )
    assert types(events)[2:9] == [
        "reasoning-start",
        "reasoning-delta",
        "reasoning-delta",
        "reasoning-end",
        "text-start",
        "text-delta",
        "text-end",
    ]
    assert ctx.record is not None
    assert ctx.record.reasoning == "thinking"


async def test_reasoning_item_written_before_text_when_run_item_arrives_late():
    """The SDK emits reasoning_item_created after the item's text streamed."""
    events, ctx = await run_agent(
        FakeRun(
            [
                agent_updated(MAIN),
                reasoning_done("rs_1", "summary only"),
                text("answer"),
                reasoning_item("rs_1", "summary only"),  # late; must not duplicate
            ]
        )
    )
    t = types(events)
    assert t.index("reasoning-delta") < t.index("text-delta")
    assert t.count("reasoning-delta") == 1
    assert ctx.record is not None
    assert ctx.record.reasoning == "summary only"


async def test_unstreamed_reasoning_item_written_from_summary():
    events, _ = await run_agent(FakeRun([reasoning_item("rs_9", "summary only")]))
    deltas = [e["delta"] for e in events if e["type"] == "reasoning-delta"]
    assert deltas == ["summary only"]


async def test_parallel_tool_calls_interleaved_outputs():
    events, ctx = await run_agent(
        FakeRun(
            [
                agent_updated(MAIN),
                tool_called("call_a", "weather", {"city": "Paris"}),
                tool_called("call_b", "weather", {"city": "Rome"}),
                tool_output("call_b", "sunny"),
                tool_output("call_a", "rainy"),
                text("done"),
            ]
        )
    )
    inputs = {
        e["toolCallId"]: e["input"]
        for e in events
        if e["type"] == "tool-input-available"
    }
    outputs = [
        (e["toolCallId"], e["output"])
        for e in events
        if e["type"] == "tool-output-available"
    ]
    assert inputs == {"call_a": {"city": "Paris"}, "call_b": {"city": "Rome"}}
    assert outputs == [("call_b", "sunny"), ("call_a", "rainy")]
    assert ctx.record is not None
    assert {tc.tool_call_id: tc.output for tc in ctx.record.tool_calls} == {
        "call_a": "rainy",
        "call_b": "sunny",
    }


async def test_tool_error_default_message_and_exception():
    events, _ = await run_agent(
        FakeRun(
            [
                tool_called("c1", "flaky", {}),
                tool_called("c2", "boom", {}),
                tool_output("c1", SDK_DEFAULT_TOOL_ERROR),
                tool_output("c2", ValueError("bad input")),
            ]
        )
    )
    errors = {
        e["toolCallId"]: e["errorText"]
        for e in events
        if e["type"] == "tool-output-error"
    }
    assert errors == {"c1": SDK_DEFAULT_TOOL_ERROR, "c2": "bad input"}
    assert "tool-output-available" not in types(events)


async def test_tool_error_custom_detector():
    def detect(item: Any) -> str | None:
        out = item.output
        return (
            out.removeprefix("ERR:")
            if isinstance(out, str) and out.startswith("ERR:")
            else None
        )

    events, _ = await run_agent(
        FakeRun([tool_called("c1", "t", {}), tool_output("c1", "ERR:nope")]),
        detect_tool_error=detect,
    )
    assert [e["errorText"] for e in events if e["type"] == "tool-output-error"] == [
        "nope"
    ]


@pytest.mark.parametrize(
    "failure",
    [
        f"{SDK_DEFAULT_TOOL_ERROR} Error: private exception",
        "Tool 'research' timed out after 0.1 seconds.",
    ],
)
async def test_sdk_failure_strings_preserve_nested_activity(failure: str):
    def script(t: NestedAgentTranscripts) -> list[Any]:
        child = nested_via(t, RESEARCHER, fn_call("c", "research"))
        return [
            tool_called("c", "research", {}),
            child(text("partial")),
            tool_output("c", failure),
        ]

    events, ctx, _ = await run_nested(script)
    assert tool_outputs(events, "c")[-1]["type"] == "tool-output-error"
    assert "private exception" not in json.dumps(events)
    assert ctx.record is not None
    assert child_texts(ctx.record.tool_calls[0].preliminary_output) == ["partial"]


def web_search(status: str) -> RunItemStreamEvent:
    return RunItemStreamEvent(
        name="tool_called",
        item=ToolCallItem(
            agent=MAIN,
            raw_item=ResponseFunctionWebSearch(
                id="ws_1",
                action=ActionSearch(type="search", query="news"),
                status=status,
                type="web_search_call",
            ),
        ),
    )


async def test_hosted_tool_completed_immediately():
    events, _ = await run_agent(FakeRun([web_search("completed")]))
    start = next(e for e in events if e["type"] == "tool-input-start")
    out = next(e for e in events if e["type"] == "tool-output-available")
    assert start["toolCallId"] == out["toolCallId"] == "ws_1"
    assert out["output"]["status"] == "completed"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            ResponseFileSearchToolCall(
                id="fs", type="file_search_call", status="failed", queries=["which fox"]
            ),
            {"queries": ["which fox"]},
        ),
        (
            ResponseCodeInterpreterToolCall(
                id="ci",
                type="code_interpreter_call",
                status="failed",
                container_id="sandbox",
                code="1+2",
            ),
            {"code": "1+2"},
        ),
    ],
)
async def test_failed_hosted_tools_keep_their_input(raw: Any, expected: dict):
    event = RunItemStreamEvent(
        name="tool_called", item=ToolCallItem(agent=MAIN, raw_item=raw)
    )

    def script(t: NestedAgentTranscripts) -> list[Any]:
        child = nested_via(t, RESEARCHER, fn_call("p", "research"))
        return [
            event,
            tool_called("p", "research", {}),
            child(event),
            tool_output("p", "done"),
        ]

    events, ctx, _ = await run_nested(script)
    assert ctx.record is not None
    assert ctx.record.tool_calls[0].input == expected
    part = tool_outputs(events, "p")[-1]["output"]["message"]["parts"][-1]
    assert part["state"] == "output-error"
    assert part["input"] == expected


async def test_batched_computer_actions_preserve_order_in_both_scopes():
    actions = [{"type": "type", "text": "hello"}, {"type": "wait"}]
    raw = ResponseComputerToolCall(
        id="item",
        call_id="computer",
        pending_safety_checks=[],
        type="computer_call",
        status="completed",
        actions=actions,
    )
    event = RunItemStreamEvent(
        name="tool_called", item=ToolCallItem(agent=MAIN, raw_item=raw)
    )

    def script(t: NestedAgentTranscripts) -> list[Any]:
        child = nested_via(t, RESEARCHER, fn_call("p", "research"))
        return [
            event,
            tool_output("computer", "done"),
            tool_called("p", "research", {}),
            child(event),
            child(tool_output("computer", "done")),
            tool_output("p", "ok"),
        ]

    events, ctx, _ = await run_nested(script)
    assert ctx.record is not None
    assert ctx.record.tool_calls[0].input == {"actions": actions}
    parts = tool_outputs(events, "p")[-1]["output"]["message"]["parts"]
    assert parts[1]["input"] == {"actions": actions}


async def test_reused_child_hosted_tool_id_gets_a_new_part():
    def script(t: NestedAgentTranscripts) -> list[Any]:
        child = nested_via(t, RESEARCHER, fn_call("p", "research"))
        return [
            tool_called("p", "research", {}),
            child(web_search("completed")),
            child(web_search("failed")),
            tool_output("p", "ok"),
        ]

    events, _, _ = await run_nested(script)
    parts = tool_outputs(events, "p")[-1]["output"]["message"]["parts"]
    first, second = [part for part in parts if part["type"] == "dynamic-tool"]
    assert first["toolCallId"] == "ws_1" != second["toolCallId"]
    assert first["state"] == "output-available"
    assert second["state"] == "output-error"


async def test_hosted_failure_and_null_child_success():
    def script(t: NestedAgentTranscripts) -> list[Any]:
        child = nested_via(t, RESEARCHER, fn_call("p", "research"))
        return [
            web_search("failed"),
            tool_called("p", "research", {}),
            child(web_search("failed")),
            child(tool_called("inner", "fetch", {})),
            child(tool_output("inner", None)),
            tool_output("p", "ok"),
        ]

    events, _, _ = await run_nested(script)
    assert tool_outputs(events, "ws_1")[0]["type"] == "tool-output-error"
    parts = tool_outputs(events, "p")[-1]["output"]["message"]["parts"]
    assert parts[1]["state"] == "output-error"
    assert parts[1]["input"]["query"] == "news"
    assert parts[2]["state"] == "output-available"
    assert parts[2]["output"] is None


async def test_handoff_note_and_new_step():
    events, _ = await run_agent(
        FakeRun(
            [
                agent_updated(MAIN),
                text("let me transfer you"),
                *handoff(MAIN, HELPER),
                agent_updated(HELPER),
                text("hi, helper here"),
            ]
        )
    )
    notes = [e["delta"] for e in events if e["type"] == "reasoning-delta"]
    assert notes == ["Handing off to Helper"]
    assert types(events).count("start-step") == 2
    assert types(events).count("finish-step") == 2
    # handoff_requested does not create a tool part
    assert "tool-input-start" not in types(events)


async def test_handoff_notes_opt_out():
    events, _ = await run_agent(
        FakeRun([*handoff(MAIN, HELPER), text("x")]), handoff_notes=False
    )
    assert "reasoning-delta" not in types(events)


def mcp_list_tools() -> RunItemStreamEvent:
    from agents.items import MCPListToolsItem
    from openai.types.responses.response_output_item import McpListTools

    return RunItemStreamEvent(
        name="mcp_list_tools",
        item=MCPListToolsItem(
            agent=MAIN,
            raw_item=McpListTools(
                id="m1", server_label="srv", tools=[], type="mcp_list_tools"
            ),
        ),
    )


async def test_mcp_events_ignored_by_default_and_hook_opt_in():
    mcp = mcp_list_tools()
    events, _ = await run_agent(FakeRun([mcp, text("x")]))
    assert types(events) == [
        "start",
        "start-step",
        "text-start",
        "text-delta",
        "text-end",
        "finish-step",
        "finish",
    ]

    seen: list[str] = []

    async def hook(event: Any, ctx: StreamContext) -> None:
        seen.append(event.name)
        await ctx.write_data("mcp", {"server": event.item.raw_item.server_label})

    events, _ = await run_agent(FakeRun([mcp]), on_mcp_event=hook)
    assert seen == ["mcp_list_tools"]
    assert any(e["type"] == "data-mcp" for e in events)


async def test_mcp_abort_stops_before_waiting_for_more_events():
    ctx = StreamContext()
    run = FakeRun([mcp_list_tools()], hang=True)

    async def abort(event: Any, ctx: StreamContext) -> None:
        await ctx.abort()
        assert run.cancelled

    async def work(ctx: StreamContext) -> None:
        await consume_agent_stream(run, ctx, on_mcp_event=abort)  # type: ignore[arg-type]

    task = await ctx.run(work)
    await asyncio.wait_for(task, 1)
    assert run.cancelled
    assert types(await collect(ctx)) == ["abort"]


async def test_provider_stopping_without_an_output_closes_the_card():
    events, ctx = await run_agent(FakeRun([fn_call_done("unfinished", "fetch")]))
    assert types(events)[-3:] == ["tool-output-error", "finish-step", "finish"]
    assert ctx.record is not None
    assert ctx.record.tool_calls[0].state == "output-error"


async def test_usage_copied_to_record():
    usage = Usage(
        requests=1,
        input_tokens=100,
        output_tokens=50,
        output_tokens_details=OutputTokensDetails(reasoning_tokens=20),
        total_tokens=150,
    )
    _, ctx = await run_agent(FakeRun([text("hi")], usage=usage))
    assert ctx.record is not None
    assert ctx.record.prompt_tokens == 100
    assert ctx.record.reasoning_tokens == 20
    assert ctx.record.answer_tokens == 30


async def test_stream_exception_goes_through_ctx_run_error_path():
    run = FakeRun(
        [text("partial")], raise_exc=MaxTurnsExceeded("Max turns (3) exceeded")
    )
    events, _ = await run_agent(run)
    assert events[-1] == {"type": "error", "errorText": "Max turns (3) exceeded"}
    assert not run.cancelled  # the run had already ended on its own


async def test_cancellation_mid_run_cancels_agent_run():
    run = FakeRun([text("partial")], hang=True)
    ctx = StreamContext()
    task = asyncio.create_task(consume_agent_stream(run, ctx))  # type: ignore[arg-type]
    await run.yielded.wait()
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert run.cancelled


async def test_disconnect_before_adapter_registration():
    ctx = StreamContext(collect=True)
    ready = asyncio.Event()
    run = FakeRun([text("late")], hang=True)

    async def work(ctx: StreamContext) -> None:
        await ctx.write_text("loading")
        await ready.wait()
        await consume_agent_stream(run, ctx)  # type: ignore[arg-type]

    task = await ctx.run(work)
    stream = ctx.stream()
    await anext(stream)
    await stream.aclose()
    ready.set()
    await asyncio.wait_for(task, 1)
    assert run.cancelled
    assert ctx.record is not None and ctx.record.text == "loading"


async def test_close_before_reading_any_frames():
    ctx = StreamContext()
    await ctx.stream().aclose()
    run = FakeRun([], hang=True)
    await asyncio.wait_for(consume_agent_stream(run, ctx), 1)  # type: ignore[arg-type]
    assert run.cancelled and ctx.is_disconnected


@pytest.mark.parametrize("fail_at", ["http.response.start", "http.response.body"])
async def test_asgi_send_failure_cancels_idle_agent(fail_at: str):
    from starlette.requests import ClientDisconnect

    ctx = StreamContext()
    run = FakeRun([text("first")], hang=True)
    task = await ctx.run(lambda ctx: consume_agent_stream(run, ctx))  # type: ignore[arg-type]
    await run.yielded.wait()
    response = ctx.response()

    async def send(message: dict) -> None:
        if message["type"] == fail_at:
            raise OSError("client disconnected")

    async def receive() -> dict:
        return {"type": "http.disconnect"}

    with pytest.raises(ClientDisconnect):
        await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
    assert ctx.is_disconnected and run.cancelled
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)


async def test_discarded_unread_stream_stops_the_provider():
    from starlette.responses import StreamingResponse

    ctx = StreamContext()
    run = FakeRun([text("first")], hang=True)
    task = await ctx.run(lambda ctx: consume_agent_stream(run, ctx))  # type: ignore[arg-type]
    await run.yielded.wait()
    response = StreamingResponse(ctx.stream())
    del response
    gc.collect()
    await asyncio.sleep(0)
    assert ctx.is_disconnected and run.cancelled
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)


async def test_stream_exception_marks_active_parent_and_child_tools_failed():
    ctx = StreamContext(collect=True)
    nested = NestedAgentTranscripts(ctx)
    parent = fn_call("p", "research")
    child = nested_via(nested, RESEARCHER, parent)
    run = FakeRun(
        [
            fn_call_done("t", "fetch"),
            call_item_done(parent),
            child(fn_call_done("t", "search")),
        ],
        raise_exc=ValueError("tool failed"),
    )
    await ctx.run(lambda ctx: consume_agent_stream(run, ctx, nested=nested))  # type: ignore[arg-type]
    events = await collect(ctx)
    assert events[-1]["type"] == "error"
    assert [e["toolCallId"] for e in events if e["type"] == "tool-output-error"] == [
        "p",
        "t",
    ]
    assert ctx.record is not None
    partial = ctx.record.tool_calls[1].preliminary_output
    assert partial["message"]["parts"][-1]["state"] == "output-error"


async def test_consumer_disconnect_cancels_idle_run_and_keeps_partial_transcript():
    ctx = StreamContext(collect=True)
    nested = NestedAgentTranscripts(ctx, throttle=60)
    parent = fn_call("id", "research")
    child = nested_via(nested, RESEARCHER, parent)
    run = FakeRun(
        [call_item_done(parent), child(text("first")), child(text(" second"))],
        hang=True,
    )

    async def work(ctx: StreamContext) -> None:
        await consume_agent_stream(run, ctx, nested=nested)  # type: ignore[arg-type]

    task = await ctx.run(work)
    stream = ctx.stream()
    await anext(stream)
    await stream.aclose()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    assert run.cancelled
    await child(text("too late"))()
    assert ctx.record is not None
    call = ctx.record.tool_calls[0]
    assert call.state == "output-error"
    assert child_texts(call.preliminary_output) == ["first second"]


async def test_chat_completions_deltas_in_parent_and_child():
    def chunk(reasoning: str, content: str) -> Any:
        return SimpleNamespace(
            type="raw_response_event",
            data=SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            reasoning_content=reasoning, content=content
                        )
                    )
                ]
            ),
        )

    def script(t: NestedAgentTranscripts) -> list[Any]:
        child = nested_via(t, RESEARCHER, fn_call("c", "research"))
        return [
            tool_called("c", "research", {}),
            child(chunk("plan", "answer")),
            tool_output("c", "ok"),
            chunk("parent plan", "parent answer"),
        ]

    events, ctx, _ = await run_nested(script)
    assert ctx.record is not None
    assert ctx.record.reasoning == "parent plan"
    assert ctx.record.text == "parent answer"
    parts = tool_outputs(events, "c")[-1]["output"]["message"]["parts"]
    assert [(p["type"], p["text"]) for p in parts[1:]] == [
        ("reasoning", "plan"),
        ("text", "answer"),
    ]


async def test_ctx_aborted_mid_run_cancels_agent_run():
    ctx = StreamContext()

    async def abort() -> None:
        await ctx.abort("client disconnected")

    run = FakeRun([text("partial"), abort, text("never")])
    await consume_agent_stream(run, ctx)  # type: ignore[arg-type]
    assert run.cancelled
    events = await collect(ctx)
    assert [e["delta"] for e in events if e["type"] == "text-delta"] == ["partial"]
    assert events[-1]["type"] == "abort"


async def test_abort_keeps_pending_throttled_activity():
    ctx = StreamContext(collect=True)
    nested = NestedAgentTranscripts(ctx, throttle=60)
    parent = fn_call("p", "research")
    child = nested_via(nested, RESEARCHER, parent)
    run = FakeRun(
        [call_item_done(parent), child(text("one")), child(text(" two"))],
        hang=True,
    )
    task = await ctx.run(lambda ctx: consume_agent_stream(run, ctx, nested=nested))  # type: ignore[arg-type]
    await run.yielded.wait()
    await ctx.abort()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert run.cancelled
    events = await collect(ctx)
    assert types(events)[-3:] == [
        "data-subagent-transcript",
        "tool-output-error",
        "abort",
    ]
    assert ctx.record is not None
    card = ctx.record.tool_calls[0]
    assert card.state == "output-error"
    assert child_texts(card.preliminary_output) == ["one two"]


async def test_nested_as_tool_run_with_on_stream():
    """Two sub-agents run in parallel as tools; their activity becomes
    reasoning notes and never leaks into the top-level text part."""
    ctx = StreamContext(collect=True)
    on_stream = agent_tool_stream_handler(ctx)
    parent_a = fn_call("call_a", "research", {"q": "a"})
    parent_b = fn_call("call_b", "research", {"q": "b"})

    a = nested_via(on_stream, RESEARCHER, parent_a)
    b = nested_via(on_stream, HELPER, parent_b)

    run = FakeRun(
        [
            agent_updated(MAIN),
            tool_called("call_a", "research", {"q": "a"}),
            tool_called("call_b", "research", {"q": "b"}),
            a(agent_updated(RESEARCHER)),
            a(text("inner text A")),
            a(tool_called("in_1", "search", {}, RESEARCHER)),
            b(text("inner text B")),
            a(tool_output("in_1", "hits", RESEARCHER)),
            a(message("found A", RESEARCHER)),
            b(message("found B", HELPER)),
            tool_output("call_b", "B"),
            tool_output("call_a", "A"),
            text("final answer"),
        ]
    )

    async def work(ctx: StreamContext) -> None:
        await consume_agent_stream(run, ctx)  # type: ignore[arg-type]

    await ctx.run(work)
    events = await collect(ctx)

    text_deltas = [e["delta"] for e in events if e["type"] == "text-delta"]
    assert text_deltas == ["final answer"]
    reasoning_text = "".join(
        e["delta"] for e in events if e["type"] == "reasoning-delta"
    )
    assert reasoning_text == (
        "[Researcher] Calling search\n\n[Researcher] found A\n\n[Helper] found B"
    )
    # Only the two parent tool parts exist, resolved by call_id.
    assert [e["toolCallId"] for e in events if e["type"] == "tool-input-start"] == [
        "call_a",
        "call_b",
    ]
    assert [
        (e["toolCallId"], e["output"])
        for e in events
        if e["type"] == "tool-output-available"
    ] == [("call_b", "B"), ("call_a", "A")]
    # Nested agent_updated must not open a new top-level step.
    assert types(events).count("start-step") == 1


async def test_nested_tool_calls_as_tool_parts():
    ctx = StreamContext()
    on_stream = agent_tool_stream_handler(ctx, nested_tool_calls=True)
    parent = fn_call("call_a", "research")

    async def work(ctx: StreamContext) -> None:
        await ctx.begin_tool_call("research", {}, tool_call_id="call_a")
        for ev in [
            tool_called("in_1", "search", {"q": "x"}, RESEARCHER),
            tool_output("in_1", "hits", RESEARCHER),
            tool_called("in_2", "fetch", {}, RESEARCHER),
            tool_output("in_2", SDK_DEFAULT_TOOL_ERROR, RESEARCHER),
        ]:
            await on_stream({"event": ev, "agent": RESEARCHER, "tool_call": parent})
        await ctx.complete_tool_call("call_a", "done")

    await ctx.run(work)
    events = await collect(ctx)
    parent_id, search_id, fetch_id = [
        e["toolCallId"] for e in events if e["type"] == "tool-input-start"
    ]
    assert parent_id == "call_a"
    assert len({parent_id, search_id, fetch_id}) == 3
    assert tool_outputs(events, search_id)[0]["output"] == "hits"
    assert tool_outputs(events, fetch_id)[0]["type"] == "tool-output-error"
    assert "reasoning-delta" not in types(events)


@pytest.mark.parametrize("second_id", ["a", "b"])
async def test_legacy_flat_tool_parts_are_scoped_by_parent(second_id: str):
    ctx = StreamContext(collect=True)
    handler = agent_tool_stream_handler(ctx, nested_tool_calls=True)
    first = nested_via(handler, RESEARCHER, fn_call("a", "research"))
    second = nested_via(handler, RESEARCHER, fn_call(second_id, "research"))
    await first(tool_called("inner", "fetch", {}))()
    await second(tool_called("inner", "fetch", {}))()
    await second(tool_output("inner", "B"))()
    await first(tool_output("inner", "A"))()
    await ctx.finish()
    events = await collect(ctx)
    assert ctx.record is not None
    a, b = ctx.record.tool_calls
    assert a.tool_call_id != b.tool_call_id
    assert (a.output, b.output) == ("A", "B")
    assert tool_outputs(events, b.tool_call_id)[0]["output"] == "B"


@pytest.mark.parametrize("stop", ["error", "cancel", "disconnect"])
async def test_run_failure_closes_flat_child_tools(stop: str):
    ctx = StreamContext(collect=True)
    handler = agent_tool_stream_handler(ctx, nested_tool_calls=True)
    child = nested_via(handler, RESEARCHER, fn_call("parent", "research"))
    run = FakeRun(
        [
            tool_called("parent", "research", {}),
            child(tool_called("inner", "fetch", {})),
        ],
        raise_exc=RuntimeError("stopped") if stop == "error" else None,
        hang=stop != "error",
    )
    if stop == "error":
        with pytest.raises(RuntimeError, match="stopped"):
            await consume_agent_stream(run, ctx)  # type: ignore[arg-type]
        await ctx.finish()
    else:
        task = await ctx.run(lambda ctx: consume_agent_stream(run, ctx))  # type: ignore[arg-type]
        await run.yielded.wait()
        if stop == "cancel":
            task.cancel()
        else:
            stream = ctx.stream()
            await anext(stream)
            await stream.aclose()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1)
    events = await collect(ctx)
    assert types(events).count("tool-output-error") == 2
    assert ctx.record is not None
    assert all(t.state == "output-error" for t in ctx.record.tool_calls)


async def test_flat_callbacks_are_ignored_between_runs():
    ctx = StreamContext(collect=True)
    handler = agent_tool_stream_handler(ctx, nested_tool_calls=True)
    child = nested_via(handler, RESEARCHER, fn_call("same", "research"))
    first = FakeRun([child(message("first", RESEARCHER))])
    await consume_agent_stream(first, ctx)  # type: ignore[arg-type]
    await child(tool_called("late", "fetch", {}))()
    await child(message("late", RESEARCHER))()
    fresh = nested_via(handler, RESEARCHER, fn_call("same", "research"))
    resumed = FakeRun(
        [
            child(tool_called("late", "fetch", {})),
            child(tool_output("late", "stale")),
            fresh(tool_called("fresh", "fetch", {})),
            fresh(tool_output("fresh", "ok")),
        ]
    )
    await consume_agent_stream(resumed, ctx)  # type: ignore[arg-type]
    await ctx.finish()
    assert ctx.record is not None
    assert [t.output for t in ctx.record.tool_calls] == ["ok"]
    assert "late" not in json.dumps(await collect(ctx))


async def test_abandoning_paused_transcripts_closes_flat_cards_too():
    ctx = StreamContext(collect=True)
    nested = NestedAgentTranscripts(ctx)
    parent = fn_call("p", "research")
    flat = nested_via(
        agent_tool_stream_handler(ctx, nested_tool_calls=True), RESEARCHER, parent
    )
    child = nested_via(nested, RESEARCHER, parent)
    run = FakeRun(
        [
            call_item_done(parent),
            child(text("partial")),
            flat(tool_called("inner", "fetch", {})),
        ]
    )
    run.interruptions = [object()]
    await consume_agent_stream(run, ctx, nested=nested)  # type: ignore[arg-type]
    nested.close()
    await flat(tool_called("late", "fetch", {}))()
    await ctx.finish()
    assert ctx.record is not None
    outer, inner = ctx.record.tool_calls
    assert outer.state == inner.state == "output-error"
    assert child_texts(outer.preliminary_output) == ["partial"]
    assert types(await collect(ctx)).count("tool-output-error") == 2


@pytest.mark.parametrize("early", [False, True])
async def test_paused_sibling_keeps_its_identity_while_completed_calls_retire(
    early: bool,
):
    ctx = StreamContext(collect=True)
    nested = NestedAgentTranscripts(ctx, throttle=0)
    a = fn_call("a", "research")
    b = fn_call("b", "research")
    flat = nested_via(
        agent_tool_stream_handler(ctx, nested_tool_calls=True), RESEARCHER, a
    )
    child = nested_via(nested, RESEARCHER, b)
    unrelated = nested_via(nested, RESEARCHER, b.model_copy())
    if early:
        await unrelated(text("unmatched"))()
    first = FakeRun(
        [
            RawResponsesStreamEvent(
                data=ResponseCompletedEvent(
                    response=_response([a, b]),
                    sequence_number=1,
                    type="response.completed",
                )
            ),
            flat(message("first", RESEARCHER)),
            child(text("partial")),
            *([] if early else [unrelated(text("unmatched"))]),
            tool_output("a", "done"),
        ]
    )
    first.interruptions = [object()]
    await consume_agent_stream(first, ctx, nested=nested)  # type: ignore[arg-type]
    resumed = FakeRun(
        [
            flat(message("late", RESEARCHER)),
            flat(tool_called("late", "fetch", {})),
            unrelated(text("unmatched after")),
            child(text(" correct")),
            tool_output("b", "done"),
        ]
    )
    resumed.new_items = [ToolCallItem(agent=MAIN, raw_item=b)]
    await consume_agent_stream(resumed, ctx, nested=nested)  # type: ignore[arg-type]
    await ctx.finish()
    events = await collect(ctx)
    assert "unmatched" not in json.dumps(events)
    assert "late" not in json.dumps(events)
    assert ctx.record is not None
    _, card = ctx.record.tool_calls
    assert child_texts(card.output) == ["partial correct"]


@pytest.mark.parametrize("parent", [None, fn_call("__fake_id__", "research")])
async def test_unattributed_flat_activity_is_dropped(parent, caplog):
    ctx = StreamContext(collect=True)
    child = nested_via(
        agent_tool_stream_handler(ctx, nested_tool_calls=True), RESEARCHER, parent
    )
    await child(tool_called("inner", "fetch", {}))()
    await child(tool_output("inner", "unattributed"))()
    await ctx.finish()
    assert ctx.record is not None and not ctx.record.tool_calls
    assert caplog.text.count("no unique originating tool call id") == 1


@pytest.mark.parametrize("raw", [True, False])
async def test_copied_announcements_keep_the_observed_parent_across_approval(raw: bool):
    ctx = StreamContext(collect=True)
    nested = NestedAgentTranscripts(ctx, throttle=0)
    a, b = fn_call("a", "research"), fn_call("b", "research")
    flat = nested_via(
        agent_tool_stream_handler(ctx, nested_tool_calls=True), RESEARCHER, a
    )
    child = nested_via(nested, RESEARCHER, b)
    first = FakeRun(
        [
            *([call_item_done(a), call_item_done(b)] if raw else []),
            flat(message("first", RESEARCHER)),
            child(text("before")),
            tool_called("a", "research", {}),
            tool_called("b", "research", {}),
            tool_output("a", "done"),
        ]
    )
    first.interruptions = [object()]
    await consume_agent_stream(first, ctx, nested=nested)  # type: ignore[arg-type]
    restored = b.model_copy()
    await nested_via(nested, RESEARCHER, restored)(text(" after"))()
    resumed = resumes_with(
        FakeRun([flat(tool_called("late", "fetch", {})), tool_output("b", "ok")]),
        restored,
    )
    await consume_agent_stream(resumed, ctx, nested=nested)  # type: ignore[arg-type]
    await ctx.finish()
    assert "late" not in json.dumps(await collect(ctx))
    assert ctx.record is not None
    _, card = ctx.record.tool_calls
    assert child_texts(card.output) == ["before after"]


async def test_completing_parent_does_not_retire_identical_deeper_invocation():
    ctx = StreamContext(collect=True)
    handler = agent_tool_stream_handler(ctx, nested_tool_calls=True)
    parent = fn_call("p", "research")
    other = nested_via(handler, RESEARCHER, parent.model_copy())
    run = FakeRun(
        [
            call_item_done(parent),
            other(tool_called("inner", "fetch", {})),
            tool_output("p", "done"),
            other(tool_output("inner", "still active")),
        ]
    )
    await consume_agent_stream(run, ctx)  # type: ignore[arg-type]
    await ctx.finish()
    assert ctx.record is not None
    assert [card.output for card in ctx.record.tool_calls] == ["done", "still active"]


async def test_child_first_flat_tool_cannot_claim_parent_id():
    ctx = StreamContext(collect=True)
    child = nested_via(
        agent_tool_stream_handler(ctx, nested_tool_calls=True),
        RESEARCHER,
        fn_call("same", "research"),
    )
    run = FakeRun(
        [
            child(tool_called("same", "fetch", {})),
            tool_called("same", "research", {}),
            child(tool_output("same", "inner")),
            tool_output("same", "outer"),
        ]
    )
    await consume_agent_stream(run, ctx)  # type: ignore[arg-type]
    assert ctx.record is not None
    inner, outer = ctx.record.tool_calls
    assert inner.tool_call_id != outer.tool_call_id == "same"
    assert (inner.output, outer.output) == ("inner", "outer")


async def test_nested_handler_noop_after_finish():
    ctx = StreamContext()
    on_stream = agent_tool_stream_handler(ctx)
    await ctx.finish()
    await on_stream(
        {"event": message("late", RESEARCHER), "agent": RESEARCHER, "tool_call": None}
    )
    assert types(await collect(ctx)) == ["start", "finish"]


# ---------------------------------------------------------------------------
# NestedAgentTranscripts — sub-agent transcripts as preliminary tool results
# ---------------------------------------------------------------------------


def nested_via(
    transcripts: NestedAgentTranscripts
    | Callable[[AgentToolStreamEvent], Awaitable[None]],
    agent: Agent,
    parent: ResponseFunctionToolCall | None,
):
    """Return ``ev -> async callable`` that feeds *ev* to the handler."""
    handler = (
        transcripts.on_stream
        if isinstance(transcripts, NestedAgentTranscripts)
        else transcripts
    )

    def wrap(event: Any):
        async def emit() -> None:
            await handler({"event": event, "agent": agent, "tool_call": parent})

        return emit

    return wrap


def failing_detector(item: Any) -> str | None:
    raise ValueError("detector exploded")


async def wait_for_throttle() -> None:
    await asyncio.sleep(0.1)


def tool_outputs(events: list[dict], call_id: str) -> list[dict]:
    return [
        e
        for e in events
        if e["type"] in ("tool-output-available", "tool-output-error")
        and e["toolCallId"] == call_id
    ]


def child_texts(output: dict) -> list[str]:
    return [p["text"] for p in output["message"]["parts"] if p["type"] == "text"]


async def run_nested(
    script_fn: Any, **kwargs: Any
) -> tuple[list[dict], StreamContext, FakeRun]:
    ctx = StreamContext(collect=True)
    transcripts = NestedAgentTranscripts(ctx, throttle=0, **kwargs)
    run = FakeRun(script_fn(transcripts))

    async def work(ctx: StreamContext) -> None:
        await consume_agent_stream(run, ctx, nested=transcripts)  # type: ignore[arg-type]

    await ctx.run(work)
    return await collect(ctx), ctx, run


async def test_child_text_streams_into_parent_card_before_return():
    parent = fn_call("call_a", "research", {"q": "x"})

    def script(t: NestedAgentTranscripts) -> list[Any]:
        child = nested_via(t, RESEARCHER, parent)
        return [
            tool_called("call_a", "research", {"q": "x"}),
            child(text("child ", item_id="msg_x")),
            child(text("answer", item_id="msg_x")),
            child(message("child answer", RESEARCHER)),
            tool_output("call_a", "concise result"),
            text("final"),
        ]

    events, ctx, _ = await run_nested(script)
    outs = tool_outputs(events, "call_a")
    assert [o.get("preliminary") for o in outs] == [True, True, True, None]
    # Snapshots accumulate (not aliased to later mutable state).
    assert [child_texts(o["output"]) for o in outs] == [
        ["child "],
        ["child answer"],
        ["child answer"],
        ["child answer"],
    ]
    first = outs[0]["output"]
    assert first["kind"] == "subagent"
    assert first["version"] == 1
    assert first["agentName"] == "Researcher"
    assert first["message"]["id"] == "child_call_a"
    assert first["message"]["parts"][0] == {"type": "step-start"}
    assert first["message"]["parts"][1]["state"] == "streaming"
    final = outs[-1]["output"]
    assert final["result"] == "concise result"
    assert final["message"]["parts"][1]["state"] == "done"
    # Child text never reaches the parent text part.
    assert [e["delta"] for e in events if e["type"] == "text-delta"] == ["final"]
    assert "reasoning-delta" not in types(events)
    # Parent input comes before any output; exactly one finish.
    idx = types(events)
    assert idx.index("tool-input-available") < idx.index("tool-output-available")
    assert idx.count("finish") == 1
    assert ctx.record is not None
    tc = ctx.record.tool_calls[0]
    assert tc.state == "output-available"
    assert tc.output["result"] == "concise result"


async def test_parallel_same_agent_with_colliding_child_ids_stay_separate():
    pa = fn_call("call_a", "research", {"q": "a"})
    pb = fn_call("call_b", "research", {"q": "b"})

    def script(t: NestedAgentTranscripts) -> list[Any]:
        a = nested_via(t, RESEARCHER, pa)
        b = nested_via(t, RESEARCHER, pb)
        return [
            tool_called("call_a", "research", {"q": "a"}),
            tool_called("call_b", "research", {"q": "b"}),
            a(text("A1", item_id="msg_1")),
            b(text("B1", item_id="msg_1")),
            a(text("A2", item_id="msg_1")),
            b(text("B2", item_id="msg_1")),
            tool_output("call_b", "B"),
            tool_output("call_a", "A"),
        ]

    events, _, _ = await run_nested(script)
    final_a = tool_outputs(events, "call_a")[-1]["output"]
    final_b = tool_outputs(events, "call_b")[-1]["output"]
    assert child_texts(final_a) == ["A1A2"]
    assert child_texts(final_b) == ["B1B2"]
    assert final_a["result"] == "A"
    assert final_b["result"] == "B"


async def test_nested_tools_render_inside_child_transcript():
    parent = fn_call("call_a", "research")

    def script(t: NestedAgentTranscripts) -> list[Any]:
        child = nested_via(t, RESEARCHER, parent)
        return [
            tool_called("call_a", "research", {}),
            child(fn_call_done("in_1", "search", {"q": "x"})),
            child(tool_called("in_1", "search", {"q": "x"}, RESEARCHER)),
            child(tool_output("in_1", "hits", RESEARCHER)),
            child(tool_called("in_2", "fetch", {}, RESEARCHER)),
            child(tool_output("in_2", SDK_DEFAULT_TOOL_ERROR, RESEARCHER)),
            child(tool_output("in_2", "late duplicate", RESEARCHER)),
            tool_output("call_a", "done"),
        ]

    events, _, _ = await run_nested(script)
    # Nested tools are not top-level tool parts.
    assert [e["toolCallId"] for e in events if e["type"] == "tool-input-start"] == [
        "call_a"
    ]
    parts = tool_outputs(events, "call_a")[-1]["output"]["message"]["parts"]
    tools = [p for p in parts if p["type"] == "dynamic-tool"]
    assert tools == [
        {
            "type": "dynamic-tool",
            "toolName": "search",
            "toolCallId": "in_1",
            "state": "output-available",
            "input": {"q": "x"},
            "output": "hits",
        },
        {
            "type": "dynamic-tool",
            "toolName": "fetch",
            "toolCallId": "in_2",
            "state": "output-error",
            "input": {},
            "errorText": SDK_DEFAULT_TOOL_ERROR,
        },
    ]


async def test_generated_inner_id_does_not_collide_with_provider_id():
    def script(t: NestedAgentTranscripts) -> list[Any]:
        child = nested_via(t, RESEARCHER, fn_call("c", "research"))
        unnamed = tool_called("unused", "fetch", {})
        unnamed.item.raw_item.call_id = ""
        unnamed.item.raw_item.id = None
        return [
            tool_called("c", "research", {}),
            child(tool_called("tool_1", "search", {})),
            child(tool_output("tool_1", "hits")),
            child(unnamed),
            tool_output("c", "ok"),
        ]

    events, _, _ = await run_nested(script)
    parts = tool_outputs(events, "c")[-1]["output"]["message"]["parts"]
    ids = [part["toolCallId"] for part in parts if part["type"] == "dynamic-tool"]
    assert len(set(ids)) == 2
    assert ids[0] == "tool_1"


async def test_completed_message_does_not_duplicate_streamed_text():
    parent = fn_call("call_a", "research")

    def script(t: NestedAgentTranscripts) -> list[Any]:
        child = nested_via(t, RESEARCHER, parent)
        return [
            tool_called("call_a", "research", {}),
            child(text("hello", item_id="msg_x")),
            child(message("hello", RESEARCHER)),  # id msg_x
            child(reasoning("thinking", item_id="rs_9")),
            child(reasoning_item("rs_9", "thinking", RESEARCHER)),
            child(message("hello", RESEARCHER)),
            tool_output("call_a", "ok"),
        ]

    events, _, _ = await run_nested(script)
    parts = tool_outputs(events, "call_a")[-1]["output"]["message"]["parts"]
    assert [(p["type"], p.get("text")) for p in parts] == [
        ("step-start", None),
        ("text", "hello"),
        ("reasoning", "thinking"),
    ]


def response_created() -> Any:
    return SimpleNamespace(
        type="raw_response_event", data=SimpleNamespace(type="response.created")
    )


async def test_fake_item_ids_are_scoped_to_one_model_response():
    """Chat Completions models reuse ``__fake_id__`` for every item."""
    parent = fn_call("call_a", "research")
    fake = "__fake_id__"

    def script(t: NestedAgentTranscripts) -> list[Any]:
        child = nested_via(t, RESEARCHER, parent)
        return [
            tool_called("call_a", "research", {}),
            child(response_created()),
            child(text("first", item_id=fake)),
            child(tool_called("in_1", "search", {}, RESEARCHER)),
            child(tool_output("in_1", "hits", RESEARCHER)),
            child(response_created()),
            child(text("second", item_id=fake)),
            child(message("second", RESEARCHER)),
            tool_output("call_a", "ok"),
        ]

    events, _, _ = await run_nested(script)
    parts = tool_outputs(events, "call_a")[-1]["output"]["message"]["parts"]
    assert [(p["type"], p.get("text")) for p in parts] == [
        ("step-start", None),
        ("text", "first"),
        ("dynamic-tool", None),
        ("step-start", None),
        ("text", "second"),
    ]


async def test_non_streamed_message_is_added_once():
    parent = fn_call("call_a", "research")

    def script(t: NestedAgentTranscripts) -> list[Any]:
        child = nested_via(t, RESEARCHER, parent)
        return [
            tool_called("call_a", "research", {}),
            child(reasoning_item("rs_1", "plan", RESEARCHER)),
            child(message("whole", RESEARCHER)),
            tool_output("call_a", "ok"),
        ]

    events, _, _ = await run_nested(script, include_reasoning=False)
    parts = tool_outputs(events, "call_a")[-1]["output"]["message"]["parts"]
    assert [(p["type"], p.get("text")) for p in parts] == [
        ("step-start", None),
        ("text", "whole"),
    ]


async def test_callback_before_parent_tool_called_is_buffered():
    called = tool_called("call_a", "research", {})
    parent = called.item.raw_item

    def script(t: NestedAgentTranscripts) -> list[Any]:
        child = nested_via(t, RESEARCHER, parent)
        return [
            child(text("early")),
            called,
            tool_output("call_a", "ok"),
        ]

    events, _, _ = await run_nested(script)
    ts = types(events)
    assert ts.index("tool-input-available") < ts.index("tool-output-available")
    outs = tool_outputs(events, "call_a")
    assert [o.get("preliminary") for o in outs] == [True, None]
    assert child_texts(outs[0]["output"]) == ["early"]


async def test_failed_subagent_keeps_partial_transcript():
    parent = fn_call("call_a", "research")

    def script(t: NestedAgentTranscripts) -> list[Any]:
        child = nested_via(t, RESEARCHER, parent)
        return [
            tool_called("call_a", "research", {}),
            child(text("partial")),
            tool_output("call_a", SDK_DEFAULT_TOOL_ERROR),
        ]

    events, ctx, _ = await run_nested(script)
    outs = tool_outputs(events, "call_a")
    assert outs[-1]["type"] == "tool-output-error"
    assert outs[-1]["errorText"] == SDK_DEFAULT_TOOL_ERROR
    assert ctx.record is not None
    tc = ctx.record.tool_calls[0]
    assert tc.state == "output-error"
    assert tc.output is None
    assert child_texts(tc.preliminary_output) == ["partial"]


async def test_cancellation_stops_late_writes_and_timers():
    ctx = StreamContext()
    transcripts = NestedAgentTranscripts(ctx, throttle=10)
    parent = fn_call("call_a", "research")
    child = nested_via(transcripts, RESEARCHER, parent)
    run = FakeRun(
        [tool_called("call_a", "research", {}), child(text("a")), child(text("b"))],
        hang=True,
    )
    task = asyncio.create_task(consume_agent_stream(run, ctx, nested=transcripts))  # type: ignore[arg-type]
    await run.yielded.wait()
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert run.cancelled
    # The throttled trailing snapshot was cancelled; late callbacks are ignored.
    assert transcripts._runs == {}
    await child(text("late"))()
    await ctx.finish()
    events = await collect(ctx)
    outs = tool_outputs(events, "call_a")
    # The card is resolved instead of staying "running" forever.
    assert [o["type"] for o in outs] == ["tool-output-available", "tool-output-error"]
    assert child_texts(outs[0]["output"]) == ["a"]
    data = [e for e in events if e["type"] == "data-subagent-transcript"]
    assert len(data) == 1
    assert data[0]["id"] == "subagent_call_a"
    assert data[0]["data"]["toolCallId"] == "call_a"
    assert child_texts(data[0]["data"]) == ["ab"]
    assert {p["state"] for p in data[0]["data"]["message"]["parts"][1:]} == {"done"}


async def test_throttle_coalesces_deltas_and_flushes_trailing_edge():
    ctx = StreamContext()
    transcripts = NestedAgentTranscripts(ctx, throttle=0.05)
    parent = fn_call("call_a", "research")
    child = nested_via(transcripts, RESEARCHER, parent)

    run = FakeRun(
        [
            tool_called("call_a", "research", {}),
            child(text("a")),
            child(text("b")),
            child(text("c")),
            wait_for_throttle,  # trailing-edge timer fires here
            tool_output("call_a", "ok"),
        ]
    )

    async def work(ctx: StreamContext) -> None:
        await consume_agent_stream(run, ctx, nested=transcripts)  # type: ignore[arg-type]

    await ctx.run(work)
    events = await collect(ctx)
    outs = tool_outputs(events, "call_a")
    assert [(child_texts(o["output"]), o.get("preliminary")) for o in outs] == [
        (["a"], True),
        (["abc"], True),
        (["abc"], None),
    ]


async def test_missing_originating_tool_call_is_dropped():
    def script(t: NestedAgentTranscripts) -> list[Any]:
        child = nested_via(t, RESEARCHER, None)
        return [child(text("orphan")), text("final")]

    events, _, _ = await run_nested(script)
    assert "tool-output-available" not in types(events)
    assert [e["delta"] for e in events if e["type"] == "text-delta"] == ["final"]


async def test_adapter_failure_surfaces_as_request_error():
    parent = fn_call("call_a", "research")

    def script(t: NestedAgentTranscripts) -> list[Any]:
        child = nested_via(t, RESEARCHER, parent)
        return [
            tool_called("call_a", "research", {}),
            child(tool_called("in_1", "search", {}, RESEARCHER)),
            child(tool_output("in_1", "hits", RESEARCHER)),
            tool_output("call_a", "ok"),
        ]

    events, ctx, _ = await run_nested(script, detect_tool_error=failing_detector)
    assert events[-1] == {"type": "error", "errorText": "detector exploded"}
    # Never a successful final result — the card is failed, not left running.
    outs = tool_outputs(events, "call_a")
    assert [o["type"] for o in outs if o.get("preliminary") is None] == [
        "tool-output-error"
    ]
    assert ctx.record is not None
    assert ctx.record.tool_calls[0].state == "output-error"


async def test_handoff_inside_child_is_recorded_as_data_part():
    parent = fn_call("call_a", "research")

    def script(t: NestedAgentTranscripts) -> list[Any]:
        child = nested_via(t, RESEARCHER, parent)
        return [
            tool_called("call_a", "research", {}),
            *[child(e) for e in handoff(RESEARCHER, HELPER)],
            child(agent_updated(HELPER)),
            child(text("helper says")),
            tool_output("call_a", "ok"),
        ]

    events, _, _ = await run_nested(script)
    parts = tool_outputs(events, "call_a")[-1]["output"]["message"]["parts"]
    assert parts == [
        {"type": "step-start"},
        {"type": "data-handoff", "data": {"from": "Researcher", "to": "Helper"}},
        {"type": "step-start"},
        {"type": "text", "text": "helper says", "state": "done"},
    ]
    assert types(events).count("start-step") == 1


async def test_tools_without_transcript_are_unchanged():
    def script(t: NestedAgentTranscripts) -> list[Any]:
        return [tool_called("call_w", "weather", {}), tool_output("call_w", "sunny")]

    events, _, _ = await run_nested(script)
    assert [
        (e["output"], e.get("preliminary")) for e in tool_outputs(events, "call_w")
    ] == [("sunny", None)]


async def test_final_envelope_unwraps_to_the_model_result():
    parent = fn_call("call_a", "research")

    def script(t: NestedAgentTranscripts) -> list[Any]:
        child = nested_via(t, RESEARCHER, parent)
        return [
            tool_called("call_a", "research", {}),
            child(reasoning("private thoughts")),
            tool_output("call_a", "concise result"),
        ]

    events, ctx, _ = await run_nested(script)
    final = tool_outputs(events, "call_a")[-1]["output"]
    assert unwrap_subagent_output(final) == "concise result"
    assert unwrap_subagent_output({"other": 1}) == {"other": 1}
    assert ctx.record is not None
    # Superseded by the final output — not stored twice.
    assert ctx.record.tool_calls[0].preliminary_output is None


async def test_run_error_resolves_running_sibling_cards():
    """A failing run (e.g. a sibling raised) must not leave cards running."""
    pa = fn_call("call_a", "research")
    pb = fn_call("call_b", "research")
    ctx = StreamContext(collect=True)
    transcripts = NestedAgentTranscripts(ctx, throttle=0)
    a = nested_via(transcripts, RESEARCHER, pa)
    b = nested_via(transcripts, RESEARCHER, pb)
    run = FakeRun(
        [
            tool_called("call_a", "research", {}),
            tool_called("call_b", "research", {}),
            a(text("A partial")),
            b(text("B partial")),
        ],
        raise_exc=RuntimeError("model failed"),
    )

    async def work(ctx: StreamContext) -> None:
        await consume_agent_stream(run, ctx, nested=transcripts)  # type: ignore[arg-type]

    await ctx.run(work)
    events = await collect(ctx)
    for cid, txt in (("call_a", "A partial"), ("call_b", "B partial")):
        outs = tool_outputs(events, cid)
        assert outs[-1]["type"] == "tool-output-error"
        data = [
            e
            for e in events
            if e["type"] == "data-subagent-transcript"
            and e["data"]["toolCallId"] == cid
        ]
        assert child_texts(data[0]["data"]) == [txt]
    ts = types(events)
    assert ts.index("tool-output-error") < ts.index("error")
    assert ctx.record is not None
    assert {tc.state for tc in ctx.record.tool_calls} == {"output-error"}


async def test_failed_subagent_sends_transcript_as_data_part_without_wasted_flush():
    ctx = StreamContext(collect=True)
    transcripts = NestedAgentTranscripts(ctx, throttle=10)
    parent = fn_call("call_a", "research")
    child = nested_via(transcripts, RESEARCHER, parent)
    run = FakeRun(
        [
            tool_called("call_a", "research", {}),
            child(text("a")),
            child(text("b")),  # throttled: still dirty at failure
            tool_output("call_a", SDK_DEFAULT_TOOL_ERROR),
        ]
    )

    async def work(ctx: StreamContext) -> None:
        await consume_agent_stream(run, ctx, nested=transcripts)  # type: ignore[arg-type]

    await ctx.run(work)
    events = await collect(ctx)
    outs = tool_outputs(events, "call_a")
    # No preliminary right before the error: the client would discard it.
    assert [(o["type"], o.get("preliminary")) for o in outs] == [
        ("tool-output-available", True),
        ("tool-output-error", None),
    ]
    data = [e for e in events if e["type"] == "data-subagent-transcript"]
    assert child_texts(data[0]["data"]) == ["ab"]
    assert ctx.record is not None
    assert len(ctx.record.data_parts) == 1
    saved = ctx.record.data_parts[0]
    assert saved.name == "subagent-transcript"
    assert saved.id == data[0]["id"]
    assert saved.data == data[0]["data"]
    tc = ctx.record.tool_calls[0]
    # Finalized states in the record, even though nothing was re-published.
    assert child_texts(tc.preliminary_output) == ["ab"]
    assert tc.preliminary_output["message"]["parts"][1]["state"] == "done"


async def test_transcripts_reusable_across_sequential_runs():
    ctx = StreamContext(collect=True)
    transcripts = NestedAgentTranscripts(ctx, throttle=0)

    def script(call_id: str, txt: str) -> FakeRun:
        child = nested_via(transcripts, RESEARCHER, fn_call(call_id, "research"))
        return FakeRun(
            [
                tool_called(call_id, "research", {}),
                child(text(txt)),
                tool_output(call_id, "ok"),
            ]
        )

    async def work(ctx: StreamContext) -> None:
        await consume_agent_stream(script("call_1", "one"), ctx, nested=transcripts)  # type: ignore[arg-type]
        await consume_agent_stream(script("call_2", "two"), ctx, nested=transcripts)  # type: ignore[arg-type]

    await ctx.run(work)
    events = await collect(ctx)
    final = tool_outputs(events, "call_2")[-1]["output"]
    assert final["kind"] == "subagent"
    assert child_texts(final) == ["two"]


async def test_throttle_timer_does_not_publish_after_callback_error():
    ctx = StreamContext()
    transcripts = NestedAgentTranscripts(
        ctx, throttle=0.05, detect_tool_error=failing_detector
    )
    parent = fn_call("call_a", "research")
    child = nested_via(transcripts, RESEARCHER, parent)

    run = FakeRun(
        [
            tool_called("call_a", "research", {}),
            child(tool_called("in_1", "search", {}, RESEARCHER)),  # published
            child(text("a")),  # throttled: schedules the trailing-edge timer
            child(text("bc")),
            child(tool_output("in_1", "hits", RESEARCHER)),  # raises
            wait_for_throttle,
            tool_output("call_a", "ok"),
        ]
    )

    async def work(ctx: StreamContext) -> None:
        await consume_agent_stream(run, ctx, nested=transcripts)  # type: ignore[arg-type]

    await ctx.run(work)
    events = await collect(ctx)
    prelim = [o for o in tool_outputs(events, "call_a") if o.get("preliminary")]
    # The pending timer must not publish the half-applied snapshot.
    assert [child_texts(o["output"]) for o in prelim] == [[]]


async def test_fake_parent_call_id_is_not_routed():
    """Id-less calls all share ``__fake_id__`` and would merge transcripts."""
    fake = "__fake_id__"

    def script(t: NestedAgentTranscripts) -> list[Any]:
        a = nested_via(t, RESEARCHER, fn_call(fake, "research"))
        return [
            tool_called(fake, "research", {}),
            a(text("A")),
            a(text("B")),
            tool_output(fake, "plain"),
        ]

    events, _, _ = await run_nested(script)
    assert [
        (o["output"], o.get("preliminary")) for o in tool_outputs(events, fake)
    ] == [("plain", None)]


async def test_reused_call_id_gets_a_fresh_transcript():
    parent = fn_call("call_a", "research")

    def script(t: NestedAgentTranscripts) -> list[Any]:
        child = nested_via(t, RESEARCHER, parent)
        return [
            call_item_done(parent),
            child(text("first")),
            tool_output("call_a", "1"),
            response_created(),
            call_item_done(parent),
            child(text("second")),
            tool_output("call_a", "2"),
        ]

    events, ctx, _ = await run_nested(script)
    assert ctx.record is not None
    assert [c.output["result"] for c in ctx.record.tool_calls] == ["1", "2"]
    ids = [c.tool_call_id for c in ctx.record.tool_calls]
    assert ids[0] == "call_a" and ids[0] != ids[1]
    finals = [tool_outputs(events, cid)[-1] for cid in ids]
    assert [o["output"]["message"]["id"] for o in finals] == [
        f"child_{cid}" for cid in ids
    ]
    assert [(child_texts(o["output"]), o["output"]["result"]) for o in finals] == [
        (["first"], "1"),
        (["second"], "2"),
    ]


async def test_final_snapshot_owns_mutable_results_and_ignores_duplicate_outputs():
    result = {"values": [1]}
    outer = tool_output("c", result)
    outer.item.raw_item["output"] = result

    async def mutate() -> None:
        result["values"].append(2)

    def script(t: NestedAgentTranscripts) -> list[Any]:
        child = nested_via(t, RESEARCHER, fn_call("c", "research"))
        return [
            tool_called("c", "research", {}),
            child(tool_called("inner", "fetch", {})),
            child(tool_output("inner", result)),
            outer,
            mutate,
            tool_output("c", "duplicate"),
        ]

    events, ctx, _ = await run_nested(script)
    assert ctx.record is not None
    final = ctx.record.tool_calls[0].output
    assert final["result"] == {"values": [1]}
    assert final["message"]["parts"][-1]["output"] == {"values": [1]}
    assert [
        e["output"] for e in tool_outputs(events, "c") if not e.get("preliminary")
    ] == [final]


async def test_error_in_unmatched_child_run_does_not_fail_request(caplog):
    """Errors from runs whose parent card never appeared are only logged."""

    stray = fn_call("call_grandchild", "search")

    def script(t: NestedAgentTranscripts) -> list[Any]:
        child = nested_via(t, RESEARCHER, stray)
        return [
            child(tool_called("in_1", "search", {}, RESEARCHER)),
            child(tool_output("in_1", "hits", RESEARCHER)),
            text("final"),
        ]

    ctx = StreamContext()
    transcripts = NestedAgentTranscripts(
        ctx, throttle=0, detect_tool_error=failing_detector
    )
    run = FakeRun(script(transcripts))

    async def work(ctx: StreamContext) -> None:
        await consume_agent_stream(run, ctx, nested=transcripts)  # type: ignore[arg-type]

    await ctx.run(work)
    events = await collect(ctx)
    assert "error" not in types(events)
    assert transcripts._runs == {}
    assert "Discarding nested transcript error" in caplog.text


async def test_streamed_reasoning_summary_parts_are_separated():
    parent = fn_call("call_a", "research")

    def script(t: NestedAgentTranscripts) -> list[Any]:
        child = nested_via(t, RESEARCHER, parent)
        return [
            tool_called("call_a", "research", {}),
            child(reasoning("**Plan** ")),
            child(reasoning("search")),
            child(reasoning("**Next** verify", summary_index=1)),
            tool_output("call_a", "ok"),
        ]

    events, _, _ = await run_nested(script)
    parts = tool_outputs(events, "call_a")[-1]["output"]["message"]["parts"]
    assert [p["text"] for p in parts if p["type"] == "reasoning"] == [
        "**Plan** search\n\n**Next** verify"
    ]


async def test_parent_streamed_reasoning_summary_parts_are_separated():
    events, _ = await run_agent(
        FakeRun(
            [
                reasoning("**Plan** "),
                reasoning("search"),
                reasoning("**Next** verify", summary_index=1),
            ]
        )
    )
    deltas = "".join(e["delta"] for e in events if e["type"] == "reasoning-delta")
    assert deltas == "**Plan** search\n\n**Next** verify"


async def test_events_that_change_nothing_publish_nothing():
    parent = fn_call("call_a", "research")

    def script(t: NestedAgentTranscripts) -> list[Any]:
        child = nested_via(t, RESEARCHER, parent)
        return [
            tool_called("call_a", "research", {}),
            child(text("x")),
            child(reasoning("hidden")),  # include_reasoning=False
            child(reasoning_done("rs_1", "hidden")),
            child(reasoning_item("rs_1", "hidden", RESEARCHER)),
            child(tool_output("unknown", "?", RESEARCHER)),
            child(message("", RESEARCHER)),
            tool_output("call_a", "ok"),
        ]

    events, _, _ = await run_nested(script, include_reasoning=False)
    prelim = [o for o in tool_outputs(events, "call_a") if o.get("preliminary")]
    assert [child_texts(o["output"]) for o in prelim] == [["x"]]


async def test_context_does_not_copy_the_adapter_snapshot_again(monkeypatch):
    """The typed message dump already returns a private copy."""
    import ai_sdk_stream_python.context as context_mod

    calls = 0

    def counting(value: Any, *args: Any) -> Any:
        nonlocal calls
        calls += 1
        return value

    monkeypatch.setattr(context_mod, "copy", SimpleNamespace(deepcopy=counting))
    parent = fn_call("call_a", "research")

    def script(t: NestedAgentTranscripts) -> list[Any]:
        child = nested_via(t, RESEARCHER, parent)
        return [
            tool_called("call_a", "research", {}),
            child(text("x")),
            child(text("y")),
            tool_output("call_a", "ok"),
        ]

    events, _, _ = await run_nested(script)
    assert len([o for o in tool_outputs(events, "call_a") if o.get("preliminary")]) == 2
    assert calls == 0


# ---------------------------------------------------------------------------
# End-to-end with the real SDK Runner and a scripted (network-free) model
# ---------------------------------------------------------------------------

FIXTURE = Path(__file__).parent / "fixtures" / "nested_agent_transcript.sse"


def _response(output: list[Any]) -> Response:
    return Response(
        id="resp",
        created_at=0,
        model="scripted",
        object="response",
        output=output,
        parallel_tool_calls=True,
        tool_choice="auto",
        tools=[],
    )


def _out_message(text_: str) -> ResponseOutputMessage:
    return ResponseOutputMessage(
        id="msg_1",
        role="assistant",
        status="completed",
        type="message",
        content=[ResponseOutputText(annotations=[], text=text_, type="output_text")],
    )


class ScriptedModel(Model):
    """Streams ``turn(input) -> (text deltas, output items)``; item ids repeat."""

    def __init__(self, turn: Any) -> None:
        self.turn = turn
        self.inputs: list[Any] = []

    async def get_response(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    async def stream_response(  # type: ignore[override]
        self, system_instructions: Any, input: Any, *args: Any, **kwargs: Any
    ) -> AsyncIterator[Any]:
        self.inputs.append(input)
        deltas, items = self.turn(input)
        yield ResponseCreatedEvent(
            response=_response([]), sequence_number=0, type="response.created"
        )
        for delta in deltas:
            yield ResponseTextDeltaEvent(
                content_index=0,
                delta=delta,
                item_id="msg_1",
                logprobs=[],
                output_index=0,
                sequence_number=0,
                type="response.output_text.delta",
            )
        yield ResponseCompletedEvent(
            response=_response(items), sequence_number=0, type="response.completed"
        )


def _child_turn(input: Any) -> tuple[list[str], list[Any]]:
    tag = "A" if "alpha" in str(input) else "B"
    return [f"{tag}-one ", f"{tag}-two"], [_out_message(f"{tag}-one {tag}-two")]


def _parent_turn(input: Any) -> tuple[list[str], list[Any]]:
    if any(
        isinstance(i, dict) and i.get("type") == "function_call_output" for i in input
    ):
        return ["done"], [_out_message("done")]
    return [], [
        fn_call("call_a", "research", {"input": "alpha"}),
        fn_call("call_b", "research", {"input": "beta"}),
    ]


def _normalize(lines: list[str]) -> list[str]:
    """Replace random text-part ids so the stream is reproducible."""
    ids: dict[str, str] = {}
    out = []
    for line in lines:
        body = line.strip().removeprefix("data: ")
        if body != "[DONE]":
            chunk = json.loads(body)
            if chunk["type"].startswith("text-"):
                chunk["id"] = ids.setdefault(chunk["id"], f"text-{len(ids)}")
            body = json.dumps(chunk, separators=(",", ":"))
        out.append(f"data: {body}")
    return out


@pytest.mark.parametrize("serialized", [False, True])
@pytest.mark.parametrize("early", [False, True])
async def test_approval_resume_uses_the_original_card(serialized: bool, early: bool):
    ctx = StreamContext(collect=True)
    nested = NestedAgentTranscripts(ctx)
    config = RunConfig(tracing_disabled=True)
    child = Agent(name="Researcher", model=ScriptedModel(_child_turn))
    both_done = asyncio.Event()
    completed = set()

    async def on_stream(payload: AgentToolStreamEvent) -> None:
        await nested.on_stream(payload)
        if getattr(payload["event"], "name", None) == "message_output_created":
            completed.add(payload["tool_call"].call_id)
            if len(completed) == 2:
                both_done.set()

    tool = child.as_tool(
        tool_name="research",
        tool_description="Research",
        needs_approval=True,
        on_stream=on_stream,
    )
    parent = Agent(name="Main", model=ScriptedModel(_parent_turn), tools=[tool])
    run = Runner.run_streamed(parent, "go", run_config=config)
    await consume_agent_stream(run, ctx, nested=nested)
    state = run.to_state()
    if serialized:
        state = await RunState.from_string(parent, state.to_string())
    assert len(run.interruptions) == 2
    for interruption in state.get_interruptions():
        state.approve(interruption)
    resumed = Runner.run_streamed(parent, state, run_config=config)
    if early:
        await asyncio.wait_for(both_done.wait(), 10)
    await consume_agent_stream(resumed, ctx, nested=nested)
    await ctx.finish()
    events = await collect(ctx)
    assert types(events).count("tool-input-start") == 2
    for cid, tag in (("call_a", "A"), ("call_b", "B")):
        outputs = tool_outputs(events, cid)
        assert outputs[0]["preliminary"]
        assert outputs[-1]["output"]["result"] == f"{tag}-one {tag}-two"
        assert sum(not event.get("preliminary") for event in outputs) == 1


async def test_fresh_resume_after_parallel_children_finished():
    next_turn = asyncio.Event()
    config = RunConfig(tracing_disabled=True)
    saved = []

    def parent_turn(items: Any):
        deltas, output = _parent_turn(items)
        if deltas:
            next_turn.set()
        return deltas, output

    async def work(ctx: StreamContext) -> None:
        nested = NestedAgentTranscripts(ctx)
        child = Agent(name="Researcher", model=ScriptedModel(_child_turn))
        tool = child.as_tool(
            "research", "Research", needs_approval=True, on_stream=nested.on_stream
        )
        parent = Agent(name="Main", model=ScriptedModel(parent_turn), tools=[tool])
        if not saved:
            run = Runner.run_streamed(parent, "go", run_config=config)
            await consume_agent_stream(run, ctx, nested=nested)
            saved.append(run.to_state().to_string())
            return
        state = await RunState.from_string(parent, saved[0])
        for interruption in state.get_interruptions():
            state.approve(interruption)
        resumed = Runner.run_streamed(parent, state, run_config=config)
        await asyncio.wait_for(next_turn.wait(), 10)
        assert sum(i.type == "tool_call_output_item" for i in resumed.new_items) == 2
        await consume_agent_stream(resumed, ctx, nested=nested)

    first = StreamContext()
    await first.run(work)
    assert "error" not in types(await collect(first))
    second = StreamContext(message_id=first.message_id)
    await second.run(work)
    events = await collect(second)
    assert "error" not in types(events)
    for cid, tag in (("call_a", "A"), ("call_b", "B")):
        outputs = tool_outputs(events, cid)
        assert outputs[0]["preliminary"]
        final = outputs[-1]["output"]
        assert child_texts(final) == [final["result"]] == [f"{tag}-one {tag}-two"]


async def test_rejected_agent_approvals_fail_without_running_children():
    ctx = StreamContext(collect=True)
    nested = NestedAgentTranscripts(ctx)
    config = RunConfig(tracing_disabled=True)
    child_model = ScriptedModel(_child_turn)
    child = Agent(name="Researcher", model=child_model)
    tool = child.as_tool(
        "research", "Research", needs_approval=True, on_stream=nested.on_stream
    )
    model = ScriptedModel(_parent_turn)
    parent = Agent(name="Main", model=model, tools=[tool])

    async def work(ctx: StreamContext) -> None:
        run = Runner.run_streamed(parent, "go", run_config=config)
        await consume_agent_stream(run, ctx, nested=nested)
        state = await RunState.from_string(parent, run.to_state().to_string())
        for interruption in state.get_interruptions():
            state.reject(interruption)
        resumed = Runner.run_streamed(parent, state, run_config=config)
        await consume_agent_stream(resumed, ctx, nested=nested)

    await ctx.run(work)
    events = await collect(ctx)
    assert not child_model.inputs
    assert ctx.record is not None
    assert [card.state for card in ctx.record.tool_calls] == ["output-error"] * 2
    assert types(events).count("tool-output-error") == 2
    assert "Tool execution was not approved." in str(model.inputs[-1])


async def test_approved_tool_raising_closes_original_card():
    @function_tool(needs_approval=True, failure_error_function=None)
    def fetch() -> str:
        raise ValueError("fetch failed")

    model = ScriptedModel(lambda _: ([], [fn_call("fetch_id", "fetch")]))
    parent = Agent(name="Main", model=model, tools=[fetch])
    ctx = StreamContext(collect=True)
    config = RunConfig(tracing_disabled=True)

    async def work(ctx: StreamContext) -> None:
        run = Runner.run_streamed(parent, "go", run_config=config)
        await consume_agent_stream(run, ctx)
        state = run.to_state()
        state.approve(run.interruptions[0])
        resumed = Runner.run_streamed(parent, state, run_config=config)
        await consume_agent_stream(resumed, ctx)

    await ctx.run(work)
    events = await collect(ctx)
    assert types(events)[-2:] == ["tool-output-error", "error"]
    assert ctx.record is not None
    assert ctx.record.tool_calls[0].state == "output-error"


async def run_child_approval(
    stop: str, *, flat: bool = False, deep: bool = False
) -> tuple[list[dict], StreamContext]:
    # SDK 0.19.1 looks up pending approvals by call signature across runs.
    # Give each abandoned approval its own ID, as a provider would.
    scope = "flat" if flat else "nested"
    parent_id = f"approval_{scope}_{stop}_{'deep' if deep else 'direct'}"

    @function_tool(needs_approval=True)
    def fetch() -> str:
        return "approved"

    def child_turn(items: Any):
        if any(
            isinstance(i, dict) and i.get("type") == "function_call_output"
            for i in items
        ):
            return ["after"], [_out_message("after")]
        return ["before"], [_out_message("before"), fn_call("inner", "fetch")]

    def parent_turn(items: Any):
        deltas, output = _parent_turn(items)
        if deltas:
            return deltas, output
        return [], [fn_call(parent_id, "research", {"input": "alpha"})]

    ctx = StreamContext(collect=True)
    nested = None if flat else NestedAgentTranscripts(ctx)
    callback = (
        nested.on_stream
        if nested
        else agent_tool_stream_handler(
            ctx,
            nested_tool_calls=True,
            detect_tool_error=failing_detector if stop == "detector" else None,
        )
    )
    config = RunConfig(tracing_disabled=True)
    child = Agent(name="Researcher", model=ScriptedModel(child_turn), tools=[fetch])
    if deep:

        def middle_turn(items: Any):
            if "function_call_output" in str(items):
                return ["middle"], [_out_message("middle")]
            return [], [fn_call("deep", "delegate", {"input": "alpha"})]

        child = Agent(
            name="Middle",
            model=ScriptedModel(middle_turn),
            tools=[child.as_tool("delegate", "Delegate", on_stream=callback)],
        )
    tool = child.as_tool("research", "Research", on_stream=callback)
    parent = Agent(name="Main", model=ScriptedModel(parent_turn), tools=[tool])
    run = Runner.run_streamed(parent, "go", run_config=config)
    paused = asyncio.Event()

    async def work(ctx: StreamContext) -> None:
        await consume_agent_stream(run, ctx, nested=nested)
        paused.set()
        if stop not in ("resume", "restore", "reject", "detector"):
            await asyncio.Event().wait()
        state = run.to_state()
        if stop == "restore":
            state = await RunState.from_string(parent, state.to_string())
        decision = state.reject if stop == "reject" else state.approve
        decision(state.get_interruptions()[0])
        resumed = Runner.run_streamed(parent, state, run_config=config)
        await consume_agent_stream(resumed, ctx, nested=nested)

    task = await ctx.run(work)
    await asyncio.wait_for(paused.wait(), 30)
    assert len(run.interruptions) == 1
    if stop in ("resume", "restore", "reject", "detector"):
        await task
    else:
        assert ctx.has_open_tool_call(parent_id)
        if stop == "abort":
            await ctx.abort()
        elif stop == "cancel":
            task.cancel()
        else:
            await ctx.stream().aclose()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1)
    return await collect(ctx), ctx


async def test_child_rejection_marks_only_the_denied_tool_failed():
    events, ctx = await run_child_approval("reject")
    assert ctx.record is not None
    [parent] = ctx.record.tool_calls
    assert parent.state == "output-available"
    assert "error" not in types(events)
    [inner] = [
        part
        for part in parent.output["message"]["parts"]
        if part["type"] == "dynamic-tool"
    ]
    assert inner["state"] == "output-error"
    assert inner["errorText"] == "Tool execution was not approved."


@pytest.mark.parametrize("stop", ["resume", "restore"])
async def test_flat_grandchild_approval_keeps_original_cards(stop: str):
    events, ctx = await run_child_approval(stop, flat=True, deep=True)
    assert ctx.record is not None
    assert "tool-output-error" not in types(events)
    assert sorted(card.output for card in ctx.record.tool_calls) == [
        "after",
        "approved",
        "middle",
    ]


@pytest.mark.parametrize("stop", ["resume", "restore", "cancel", "detector"])
async def test_flat_child_approval_resolves_both_cards(stop: str):
    events, ctx = await run_child_approval(stop, flat=True)
    assert ctx.record is not None
    parent, child = ctx.record.tool_calls
    if stop in ("resume", "restore"):
        assert (parent.output, child.output) == ("after", "approved")
    else:
        assert types(events).count("tool-output-error") == 2
        assert parent.state == child.state == "output-error"
        if stop == "detector":
            assert events[-1] == {"type": "error", "errorText": "detector exploded"}


@pytest.mark.parametrize("stop", ["resume", "restore", "abort", "disconnect", "cancel"])
async def test_child_approval_preserves_active_transcript(stop: str):
    events, ctx = await run_child_approval(stop)
    if stop not in ("resume", "restore"):
        retained = next(
            e["data"] for e in events if e["type"] == "data-subagent-transcript"
        )
        assert child_texts(retained) == ["before"]
        assert types(events).count("tool-output-error") == 1
        return
    assert "tool-output-error" not in types(events)
    assert types(events).count("tool-input-start") == 1
    assert ctx.record is not None
    final = tool_outputs(events, ctx.record.tool_calls[0].tool_call_id)[-1]["output"]
    assert child_texts(final) == ["before", "after"]
    assert final["result"] == "after"
    tools = [
        part for part in final["message"]["parts"] if part["type"] == "dynamic-tool"
    ]
    assert [part["output"] for part in tools] == ["approved"]


@pytest.mark.parametrize("handoff_notes", [True, False])
async def test_real_handoff_does_not_open_a_tool_card(handoff_notes: bool):
    helper = Agent(name="Helper", model=ScriptedModel(_child_turn))
    other = Agent(name="Other", model=ScriptedModel(_child_turn))
    parent = Agent(
        name="Main",
        model=ScriptedModel(
            lambda _: (
                [],
                [
                    fn_call("call_h", "transfer_to_helper"),
                    fn_call("call_o", "transfer_to_other"),
                ],
            )
        ),
        handoffs=[helper, other],
    )
    ctx = StreamContext(collect=True)
    run = Runner.run_streamed(parent, "go", run_config=RunConfig(tracing_disabled=True))
    await consume_agent_stream(run, ctx, handoff_notes=handoff_notes)
    await ctx.finish()
    events = await collect(ctx)
    assert types(events).count("reasoning-delta") == int(handoff_notes)
    assert "text-delta" in types(events)
    assert "tool-input-start" not in types(events)
    assert ctx.record is not None and not ctx.record.tool_calls


async def test_structured_subagent_result_uses_model_facing_output():
    class Structured(BaseModel):
        value: str
        internal: str

        def __str__(self):
            return self.value

    def script(t: NestedAgentTranscripts) -> list[Any]:
        child = nested_via(t, RESEARCHER, fn_call("p", "research"))
        return [
            tool_called("p", "research", {}),
            child(text("visible")),
            tool_output("p", Structured(value="compact", internal="extra")),
        ]

    events, _, _ = await run_nested(script)
    assert tool_outputs(events, "p")[-1]["output"]["result"] == "compact"
    assert "extra" not in json.dumps(events)


async def test_custom_tool_object_uses_sdk_serialization():
    class Result:
        def __str__(self):
            return "compact result"

    events, ctx = await run_agent(
        FakeRun([tool_called("c", "fetch", {}), tool_output("c", Result())])
    )
    assert tool_outputs(events, "c")[0]["output"] == "compact result"
    assert ctx.record is not None
    assert ctx.record.tool_calls[0].output == "compact result"
    assert types(events)[-1] == "finish"


@pytest.mark.parametrize("early", [True, False])
async def test_identical_early_callbacks_wait_for_the_originating_call(early: bool):
    def script(t: NestedAgentTranscripts) -> list[Any]:
        parent = fn_call("p", "research")
        child = nested_via(t, RESEARCHER, parent)
        deeper = nested_via(t, RESEARCHER, parent.model_copy())
        return [
            deeper(text("unrelated")),
            *([child(text("correct"))] if early else []),
            fn_call_done("p", "research"),
            RawResponsesStreamEvent(
                data=ResponseCompletedEvent(
                    response=_response([parent]),
                    sequence_number=1,
                    type="response.completed",
                )
            ),
            deeper(text("also unrelated")),
            *([] if early else [child(text("correct"))]),
            tool_output("p", "ok"),
        ]

    events, _, _ = await run_nested(script)
    outputs = tool_outputs(events, "p")
    assert [child_texts(e["output"]) for e in outputs] == [["correct"], ["correct"]]


@pytest.mark.parametrize("identical", [True, False])
async def test_deeper_agent_cannot_write_into_a_parallel_sibling(identical: bool):
    ctx = StreamContext(collect=True)
    nested = NestedAgentTranscripts(ctx, throttle=0)
    name = "research" if identical else "deeper"

    def parent_turn(items: Any):
        deltas, output = _parent_turn(items)
        if not deltas:
            output[1].id = None
        return deltas, output

    def research_turn(items: Any):
        if "alpha" not in str(items):
            return ["B-final"], [_out_message("B-final")]
        if "function_call_output" in str(items):
            return ["A-final"], [_out_message("A-final")]
        call = fn_call("call_b", name, {"input": "beta" if identical else "deep"})
        call.id = None
        return [], [call]

    deep = Agent(
        name="Deeper",
        model=ScriptedModel(lambda _: (["A-only"], [_out_message("A-only")])),
    )
    researcher = Agent(
        name="Researcher",
        model=ScriptedModel(research_turn),
        tools=[deep.as_tool(name, "Deep", on_stream=nested.on_stream)],
    )
    parent = Agent(
        name="Main",
        model=ScriptedModel(parent_turn),
        tools=[researcher.as_tool("research", "Research", on_stream=nested.on_stream)],
    )
    run = Runner.run_streamed(parent, "go", run_config=RunConfig(tracing_disabled=True))
    await consume_agent_stream(run, ctx, nested=nested)
    await ctx.finish()
    events = await collect(ctx)
    assert child_texts(tool_outputs(events, "call_a")[-1]["output"]) == ["A-final"]
    outputs = tool_outputs(events, "call_b")
    assert child_texts(outputs[-1]["output"]) == ["B-final"]
    assert "A-only" not in json.dumps(outputs)
    assert ctx.record is not None
    assert child_texts(ctx.record.tool_calls[1].output) == ["B-final"]


async def test_custom_tool_error_marker_keeps_identical_successful_result():
    async def invoke(context: Any, text: str) -> str:
        if text == "fail":
            raise ValueError("bad input")
        return "bad input"

    def turn(items: Any):
        if "custom_tool_call_output" in str(items):
            return ["done"], [_out_message("done")]
        return [], [
            ResponseCustomToolCall(
                call_id=key, type="custom_tool_call", name="custom", input=key
            )
            for key in ("fail", "success")
        ]

    original = CustomTool(
        name="custom",
        description="Custom",
        on_invoke_tool=invoke,
        custom_data_extractor=lambda data: {"other": 1},
    )
    model = ScriptedModel(turn)
    agent = Agent(name="Main", model=model, tools=[with_custom_tool_errors(original)])
    ctx = StreamContext()
    run = Runner.run_streamed(agent, "go", run_config=RunConfig(tracing_disabled=True))
    await ctx.run(lambda ctx: consume_agent_stream(run, ctx))
    events = await collect(ctx)
    assert tool_outputs(events, "fail")[0]["errorText"] == "bad input"
    assert tool_outputs(events, "success")[0]["output"] == "bad input"
    assert original.on_invoke_tool is invoke
    results = [
        i
        for i in model.inputs[-1]
        if isinstance(i, dict) and i.get("type") == "custom_tool_call_output"
    ]
    assert [i["output"] for i in results] == ["bad input", "bad input"]
    assert "custom_data" not in str(results)
    assert all(
        i.custom_data["other"] == 1
        for i in run.new_items
        if isinstance(i, ToolCallOutputItem)
    )


@pytest.mark.parametrize("serialized", [False, True])
@pytest.mark.parametrize("flat", [False, True])
async def test_deeper_resume_cannot_claim_a_sibling_awaiting_approval(
    serialized: bool, flat: bool
):
    """A resumed deeper call can repeat the signature of a call still paused."""
    sibling = f"sibling_{serialized}_{flat}"

    @function_tool(needs_approval=True)
    def fetch() -> str:
        return "approved"

    def after_tool(tag: str, call: ResponseFunctionToolCall):
        def turn(items: Any):
            if "function_call_output" in str(items):
                return [f"{tag}-after"], [_out_message(f"{tag}-after")]
            return [f"{tag}-before"], [_out_message(f"{tag}-before"), call]

        return turn

    def research_turn(items: Any):
        if "beta" in str(items) and "alpha" not in str(items):
            return ["B-final"], [_out_message("B-final")]
        return after_tool("A", fn_call(sibling, "research", {"input": "beta"}))(items)

    def parent_turn(items: Any):
        if "function_call_output" in str(items):
            return ["done"], [_out_message("done")]
        return [], [
            fn_call(f"a_{sibling}", "research", {"input": "alpha"}),
            fn_call(sibling, "research", {"input": "beta"}),
        ]

    async def beta_only(_ctx: Any, params: dict[str, Any], _call_id: str) -> bool:
        return params["input"] == "beta"

    ctx = StreamContext(collect=True)
    nested = None if flat else NestedAgentTranscripts(ctx, throttle=0)
    on_stream = (
        nested.on_stream
        if nested
        else agent_tool_stream_handler(ctx, nested_tool_calls=True)
    )
    config = RunConfig(tracing_disabled=True)
    deep_model = ScriptedModel(after_tool("deep", fn_call("inner", "fetch")))
    deep = Agent(name="Deeper", model=deep_model, tools=[fetch])
    researcher = Agent(
        name="Researcher",
        model=ScriptedModel(research_turn),
        tools=[deep.as_tool("research", "Deep", on_stream=on_stream)],
    )
    outer = researcher.as_tool(
        "research", "Research", on_stream=on_stream, needs_approval=beta_only
    )
    parent = Agent(name="Main", model=ScriptedModel(parent_turn), tools=[outer])

    run = Runner.run_streamed(parent, "go", run_config=config)
    await consume_agent_stream(run, ctx, nested=nested)
    if len(run.interruptions) == 3:
        pytest.skip("SDK 0.19 shares pending approvals between identical calls")
    assert len(run.interruptions) == 2
    # Approve the deeper call first, leaving the sibling at its approval gate.
    for name in ("fetch", "research"):
        state = run.to_state()
        if serialized:
            state = await RunState.from_json(
                parent, json.loads(json.dumps(state.to_json()))
            )
        [approval] = [i for i in state.get_interruptions() if i.name == name]
        state.approve(approval)
        run = Runner.run_streamed(parent, state, run_config=config)
        await consume_agent_stream(run, ctx, nested=nested)
    assert not run.interruptions
    await ctx.finish()

    events = await collect(ctx)
    assert "tool-output-error" not in types(events)
    outputs = tool_outputs(events, sibling)
    assert "deep" not in json.dumps(outputs)
    assert ctx.record is not None
    results = {t.tool_call_id: t.output for t in ctx.record.tool_calls}
    if flat:
        assert results[sibling] == "B-final"
        assert results[f"a_{sibling}"] == "A-after"
        assert sorted(map(str, results.values())) == [
            "A-after",
            "B-final",
            "approved",
            "deep-after",
        ]
    else:
        assert child_texts(results[sibling]) == ["B-final"]
        assert child_texts(results[f"a_{sibling}"]) == ["A-before", "A-after"]


def resumes_with(run: FakeRun, *calls: ResponseFunctionToolCall) -> FakeRun:
    """Expose the rebuilt call objects as the SDK does on resume."""
    functions = [SimpleNamespace(tool_call=call) for call in calls]
    run._state = SimpleNamespace(  # type: ignore[attr-defined]
        _last_processed_response=SimpleNamespace(functions=functions)
    )
    return run


async def test_resumed_transcript_waits_for_its_own_call():
    ctx = StreamContext(collect=True)
    nested = NestedAgentTranscripts(ctx, throttle=0)
    call = fn_call("same", "research")
    child = nested_via(nested, RESEARCHER, call)
    run = FakeRun([call_item_done(call), child(message("before", RESEARCHER))])
    run.interruptions = [object()]
    await consume_agent_stream(run, ctx, nested=nested)  # type: ignore[arg-type]
    rebuilt = call.model_copy()
    child = nested_via(nested, RESEARCHER, rebuilt)
    deeper = nested_via(nested, RESEARCHER, call.model_copy())
    script = [
        deeper(message("deeper", RESEARCHER)),
        child(response_created()),
        child(message("after", RESEARCHER)),
        tool_output("same", "ok"),
    ]
    run = resumes_with(FakeRun(script), rebuilt)
    await consume_agent_stream(run, ctx, nested=nested)  # type: ignore[arg-type]
    await ctx.finish()
    assert "deeper" not in json.dumps(await collect(ctx))
    assert ctx.record is not None
    assert child_texts(ctx.record.tool_calls[0].output) == ["before", "after"]


@pytest.mark.parametrize("resume", [False, True])
async def test_overlapping_flat_calls_with_identical_ids_stay_separate(resume: bool):
    ctx = StreamContext(collect=True)
    handler = agent_tool_stream_handler(ctx, nested_tool_calls=True)
    # The top-level call and a deeper one, sharing an ID and a signature.
    top, deeper = fn_call("same", "research"), fn_call("same", "research")
    first, second = (nested_via(handler, RESEARCHER, c) for c in (top, deeper))
    opening = [
        call_item_done(top),
        first(tool_called("inner", "fetch", {"n": 1})),
        second(tool_called("inner", "fetch", {"n": 2})),
    ]
    if resume:
        run = FakeRun(opening)
        run.interruptions = [object()]
        await consume_agent_stream(run, ctx)  # type: ignore[arg-type]
        top, deeper = top.model_copy(), deeper.model_copy()
        first, second = (nested_via(handler, RESEARCHER, c) for c in (top, deeper))
        opening = []
    run = FakeRun(
        [
            *opening,
            second(tool_output("inner", "two")),
            first(tool_output("inner", "one")),
            tool_output("same", "ok"),
        ]
    )
    if resume:
        resumes_with(run, top)
    await consume_agent_stream(run, ctx)  # type: ignore[arg-type]
    assert ctx.record is not None
    assert [(t.input, t.output) for t in ctx.record.tool_calls] == [
        ({}, "ok"),
        ({"n": 1}, "one"),
        ({"n": 2}, "two"),
    ]


async def test_flat_child_repeating_an_open_id_resolves_every_card():
    ctx = StreamContext(collect=True)
    handler = agent_tool_stream_handler(ctx, nested_tool_calls=True)
    child = nested_via(handler, RESEARCHER, fn_call("p", "research"))
    run = FakeRun(
        [
            child(tool_called("inner", "fetch", {"n": 1})),
            child(tool_called("inner", "fetch", {"n": 2})),
            child(tool_output("inner", "one")),
            child(tool_output("inner", "two")),
        ]
    )
    await consume_agent_stream(run, ctx)  # type: ignore[arg-type]
    assert ctx.record is not None
    assert [t.output for t in ctx.record.tool_calls] == ["one", "two"]


@pytest.mark.parametrize("transcripts", [False, True])
async def test_completed_sibling_cannot_write_during_another_resume(transcripts: bool):
    ctx = StreamContext(collect=True)
    nested = NestedAgentTranscripts(ctx, throttle=0) if transcripts else None
    flat = agent_tool_stream_handler(ctx, nested_tool_calls=True)
    done, waiting = fn_call("a", "research"), fn_call("b", "research")
    late, live = (nested_via(flat, RESEARCHER, c) for c in (done, waiting))
    transcript = nested_via(nested or flat, RESEARCHER, done)
    run = FakeRun(
        [
            call_item_done(done),
            call_item_done(waiting),
            transcript(message("on time", RESEARCHER)),
            tool_output("a", "A"),
        ]
    )
    run.interruptions = [object()]
    await consume_agent_stream(run, ctx, nested=nested)  # type: ignore[arg-type]
    resumed = FakeRun(
        [
            late(tool_called("stale", "fetch", {})),
            late(message("stale", RESEARCHER)),
            transcript(message("stale", RESEARCHER)),
            live(message("live", RESEARCHER)),
            tool_output("b", "B"),
        ]
    )
    await consume_agent_stream(resumed, ctx, nested=nested)  # type: ignore[arg-type]
    await ctx.finish()
    events = json.dumps(await collect(ctx))
    assert "stale" not in events
    assert "live" in events
    assert ctx.record is not None
    assert [t.tool_call_id for t in ctx.record.tool_calls] == ["a", "b"]


# ---------------------------------------------------------------------------
# Approvals answered by a later request, and runs sharing one context
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["plain", "flat", "transcript"])
@pytest.mark.parametrize("reject", [True, False])
async def test_approval_answered_by_a_new_request(mode: str, reject: bool):
    """The paused card stays pending, and the resumed stream reopens it."""
    # SDK 0.19.1 caches pending calls by signature across requests.
    case = f"{mode}_{reject}"
    waiting, finished = f"wait_{case}", f"done_{case}"

    @function_tool(needs_approval=True)
    def fetch() -> str:
        return "approved"

    @function_tool
    def quick() -> str:
        return "quick"

    def child_turn(items: Any):
        if "function_call_output" in str(items):
            return ["after"], [_out_message("after")]
        return ["before"], [_out_message("before"), fn_call(f"in_{case}", "fetch")]

    def parent_turn(items: Any):
        if "function_call_output" in str(items):
            return ["done"], [_out_message("done")]
        call = (
            fn_call(waiting, "fetch")
            if mode == "plain"
            else fn_call(waiting, "research", {"input": "x"})
        )
        return [], [fn_call(finished, "quick"), call]

    def build(
        ctx: StreamContext,
    ) -> tuple[Agent, NestedAgentTranscripts | None]:
        nested = NestedAgentTranscripts(ctx) if mode == "transcript" else None
        child = Agent(name="Researcher", model=ScriptedModel(child_turn), tools=[fetch])
        research = child.as_tool(
            "research",
            "Research",
            on_stream=nested.on_stream
            if nested
            else agent_tool_stream_handler(ctx, nested_tool_calls=True),
        )
        model = ScriptedModel(parent_turn)
        return Agent(name="Main", model=model, tools=[fetch, quick, research]), nested

    config = RunConfig(tracing_disabled=True)
    saved: list[str] = []

    async def ask(ctx: StreamContext) -> None:
        agent, nested = build(ctx)
        run = Runner.run_streamed(agent, "go", run_config=config)
        await consume_agent_stream(run, ctx, nested=nested)
        saved.append(run.to_state().to_string())

    async def answer(ctx: StreamContext) -> None:
        agent, nested = build(ctx)
        state = await RunState.from_string(agent, saved[0])
        decision = state.reject if reject else state.approve
        decision(state.get_interruptions()[0])
        run = Runner.run_streamed(agent, state, run_config=config)
        await consume_agent_stream(run, ctx, nested=nested)

    first, second = StreamContext(collect=True), StreamContext(collect=True)
    await first.run(ask)
    asked = await collect(first)
    assert types(asked)[-1] == "finish"
    assert "tool-output-error" not in types(asked)
    assert first.record is not None
    states = {t.tool_call_id: t.state for t in first.record.tool_calls}
    assert states[finished] == "output-available"
    assert states[waiting] == "input-available"

    await second.run(answer)
    answered = await collect(second)
    assert "error" not in types(answered)
    assert types(answered).count("tool-output-error") == int(
        reject and mode != "transcript"
    )
    assert second.record is not None
    [card] = [t for t in second.record.tool_calls if t.tool_call_id == waiting]
    expected = "output-error" if reject else "output-available"
    assert card.state == (expected if mode == "plain" else "output-available")
    if mode == "flat":
        [inner] = [t for t in second.record.tool_calls if t.tool_name == "fetch"]
        assert states[inner.tool_call_id] == "input-available"
        assert inner.state == expected
        assert inner.output == (None if reject else "approved")
    if mode == "transcript":
        assert card.output["result"] == "after"
        assert child_texts(card.output) == ["after"]
        [part] = [
            p for p in card.output["message"]["parts"] if p["type"] == "dynamic-tool"
        ]
        assert part["toolName"] == "fetch"
        assert part["state"] == expected
        if reject:
            assert part["errorText"] == "Tool execution was not approved."
        else:
            assert part["output"] == "approved"
    elif mode == "plain" and reject:
        assert card.error == "Tool execution was not approved."
    else:
        assert card.output == ("approved" if mode == "plain" else "after")
    assert second.record.text == "done"


@pytest.mark.parametrize("transcripts", [False, True])
async def test_concurrent_runs_share_a_context(transcripts: bool):
    ctx = StreamContext(collect=True)
    nested = NestedAgentTranscripts(ctx, throttle=0) if transcripts else None
    slow, fast = fn_call("slow", "research"), fn_call("fast", "research")
    handler = nested or agent_tool_stream_handler(ctx, nested_tool_calls=True)
    child = nested_via(handler, RESEARCHER, slow)
    opened, release = asyncio.Event(), asyncio.Event()

    async def wait() -> None:
        opened.set()
        await release.wait()

    slow_run = FakeRun(
        [
            call_item_done(slow),
            child(tool_called("inner", "fetch", {})),
            wait,
            child(tool_output("inner", "inner result")),
            tool_output("slow", "slow result"),
        ]
    )
    task = asyncio.create_task(consume_agent_stream(slow_run, ctx, nested=nested))  # type: ignore[arg-type]
    await opened.wait()
    interrupted = nested_via(handler, RESEARCHER, fast)
    fast_run = FakeRun(
        [
            call_item_done(fast),
            interrupted(tool_called("inner", "unfinished", {})),
            tool_output("fast", "fast result"),
        ]
    )
    await consume_agent_stream(fast_run, ctx, nested=nested)  # type: ignore[arg-type]
    assert ctx.has_open_tool_call("slow")
    if not transcripts:
        assert ctx.record is not None
        assert ctx.record.tool_calls[-1].state == "output-error"
    # A run that stops early fails only its own cards.
    await consume_agent_stream(
        FakeRun([call_item_done(fn_call("broken", "research"))]),  # type: ignore[arg-type]
        ctx,
        nested=nested,
    )
    release.set()
    await asyncio.wait_for(task, 1)
    await ctx.finish()
    assert ctx.record is not None
    cards = {t.tool_call_id: t for t in ctx.record.tool_calls}
    fast_output = cards["fast"].output
    assert (fast_output["result"] if transcripts else fast_output) == "fast result"
    assert cards["broken"].state == "output-error"
    if transcripts:
        final = cards["slow"].output
        assert final["result"] == "slow result"
        assert final["message"]["parts"][-1]["output"] == "inner result"
    else:
        assert cards["slow"].output == "slow result"
        [inner] = [t for t in ctx.record.tool_calls if t.tool_name == "fetch"]
        assert inner.output == "inner result"


async def test_concurrent_usage_counts_each_run_once_on_resume():
    ctx = StreamContext(collect=True)

    def result(tokens: int) -> FakeRun:
        return FakeRun(
            [text("answer")],
            usage=Usage(
                input_tokens=tokens,
                output_tokens=tokens,
                output_tokens_details=OutputTokensDetails(reasoning_tokens=tokens // 5),
            ),
        )

    async def work(ctx: StreamContext) -> None:
        pause = result(5)
        pause.interruptions = [object()]
        await consume_agent_stream(pause, ctx)  # type: ignore[arg-type]
        await asyncio.gather(
            consume_agent_stream(result(10), ctx),  # type: ignore[arg-type]
            consume_agent_stream(result(20), ctx),  # type: ignore[arg-type]
        )

    await ctx.run(work)
    assert "error" not in types(await collect(ctx))
    assert ctx.record is not None
    assert ctx.record.prompt_tokens == 30
    assert ctx.record.reasoning_tokens == 6
    assert ctx.record.answer_tokens == 24


async def test_adapter_state_stays_out_of_the_user_store():
    ctx = StreamContext()
    await ctx.store.set("user", "ada")
    await consume_agent_stream(FakeRun([text("hi")]), ctx)  # type: ignore[arg-type]
    assert ctx.store.snapshot() == {"user": "ada"}


@pytest.mark.parametrize(
    "outcome",
    [
        ShellCallOutcome(type="timeout"),
        ShellCallOutcome(type="exit", exit_code=1),
        ShellCallOutcome(type="exit", exit_code=0),
    ],
)
async def test_nested_shell_command_outcomes_keep_partial_output(
    outcome: ShellCallOutcome,
):
    def child_turn(items: Any):
        if "shell_call_output" in str(items):
            return ["finished"], [_out_message("finished")]
        return [], [
            ResponseFunctionShellToolCall(
                id="shell",
                call_id="s",
                type="shell_call",
                status="completed",
                action={"commands": ["first", "second"]},
            )
        ]

    def execute(request: Any):
        return ShellResult(
            output=[
                ShellCommandOutput(
                    stdout="first", outcome=ShellCallOutcome(type="exit", exit_code=0)
                ),
                ShellCommandOutput(stdout="partial", outcome=outcome),
            ]
        )

    ctx = StreamContext()
    nested = NestedAgentTranscripts(ctx)
    child = Agent(
        name="Child",
        model=ScriptedModel(child_turn),
        tools=[ShellTool(executor=execute)],
    )
    parent = Agent(
        name="Main",
        model=ScriptedModel(_parent_turn),
        tools=[child.as_tool("research", "Research", on_stream=nested.on_stream)],
    )
    run = Runner.run_streamed(parent, "go", run_config=RunConfig(tracing_disabled=True))
    await ctx.run(lambda ctx: consume_agent_stream(run, ctx, nested=nested))
    events = await collect(ctx)
    for call_id in ("call_a", "call_b"):
        final = tool_outputs(events, call_id)[-1]["output"]
        assert final["result"] == "finished"
        [part] = [p for p in final["message"]["parts"] if p["type"] == "dynamic-tool"]
        success = outcome.exit_code == 0
        assert part["state"] == ("output-available" if success else "output-error")
        rendered = part["output" if success else "errorText"]
        assert "first" in rendered and "partial" in rendered
        if outcome.type == "timeout":
            assert "timeout" in rendered


@pytest.mark.parametrize("search_id", ["search", None])
async def test_nested_tool_search_and_failed_editor(search_id: str | None):
    class Editor:
        async def delete_file(self, operation: Any) -> None:
            raise ValueError("editor refused")

    def child_turn(items: Any):
        if "apply_patch_call_output" in str(items):
            return ["finished"], [_out_message("finished")]
        return [], [
            ResponseToolSearchCall(
                type="tool_search_call",
                id="query",
                call_id=search_id,
                arguments={"query": "edit"},
                execution="server",
                status="completed",
            ),
            ResponseToolSearchOutputItem(
                type="tool_search_output",
                id="results",
                call_id=search_id,
                tools=[{"type": "apply_patch"}],
                execution="server",
                status="completed",
            ),
            ResponseApplyPatchToolCall(
                id="op",
                call_id="edit",
                type="apply_patch_call",
                status="completed",
                operation={"type": "delete_file", "path": "example.txt"},
            ),
        ]

    ctx = StreamContext()
    nested = NestedAgentTranscripts(ctx)
    child = Agent(
        name="Child",
        model=ScriptedModel(child_turn),
        tools=[ToolSearchTool(), ApplyPatchTool(editor=Editor())],
    )
    parent = Agent(
        name="Main",
        model=ScriptedModel(
            lambda items: (
                (["done"], [_out_message("done")])
                if "function_call_output" in str(items)
                else ([], [fn_call("p", "research", {"input": "edit"})])
            )
        ),
        tools=[child.as_tool("research", "Research", on_stream=nested.on_stream)],
    )
    run = Runner.run_streamed(parent, "go", run_config=RunConfig(tracing_disabled=True))
    await ctx.run(lambda ctx: consume_agent_stream(run, ctx, nested=nested))
    events = await collect(ctx)
    parts = tool_outputs(events, "p")[-1]["output"]["message"]["parts"]
    search, patch = [p for p in parts if p["type"] == "dynamic-tool"]
    assert search["input"] == {"query": "edit"}
    assert search["output"][0]["type"] == "apply_patch"
    assert patch["input"] == {"type": "delete_file", "path": "example.txt"}
    assert patch["state"] == "output-error"
    assert "editor refused" in patch["errorText"]


async def test_real_runner_parallel_subagents_end_to_end():
    ctx = StreamContext(message_id="msg_fixture", collect=True)
    transcripts = NestedAgentTranscripts(ctx, throttle=0)
    child = Agent(name="Researcher", model=ScriptedModel(_child_turn))
    parent_model = ScriptedModel(_parent_turn)
    parent = Agent(
        name="Main",
        model=parent_model,
        tools=[
            child.as_tool(
                tool_name="research",
                tool_description="Research a topic",
                on_stream=transcripts.on_stream,
            )
        ],
    )

    async def work(ctx: StreamContext) -> None:
        result = Runner.run_streamed(
            parent, "go", run_config=RunConfig(tracing_disabled=True)
        )
        await consume_agent_stream(result, ctx, nested=transcripts)

    await ctx.run(work)
    lines = [line async for line in ctx.stream()]
    events = [json.loads(line.removeprefix("data: ")) for line in lines[:-1]]
    for call_id, tag in (("call_a", "A"), ("call_b", "B")):
        outs = tool_outputs(events, call_id)
        assert [o.get("preliminary") for o in outs][-1] is None
        assert all(o.get("preliminary") for o in outs[:-1])
        assert len(outs) > 1  # visible before the child returned
        assert child_texts(outs[0]["output"]) == [f"{tag}-one "]
        assert child_texts(outs[-1]["output"]) == [f"{tag}-one {tag}-two"]
        assert outs[-1]["output"]["result"] == f"{tag}-one {tag}-two"

    # The parent model got the concise SDK result, not the UI transcript.
    tool_results = {
        i["call_id"]: i["output"]
        for i in parent_model.inputs[-1]
        if isinstance(i, dict) and i.get("type") == "function_call_output"
    }
    assert tool_results == {"call_a": "A-one A-two", "call_b": "B-one B-two"}
    assert [e["delta"] for e in events if e["type"] == "text-delta"] == ["done"]
    assert types(events).count("finish") == 1
    assert lines[-1] == "data: [DONE]\n\n"

    # Protocol fixture for AI SDK v6 (replay: fixtures/verify_nested_fixture.mjs).
    normalized = "\n\n".join(_normalize(lines)) + "\n\n"
    if os.environ.get("UPDATE_FIXTURES"):
        FIXTURE.write_text(normalized)

    # SDK versions schedule sibling callbacks differently. Compare the order
    # within each card and the outer lifecycle independently.
    def by_call(sse: str) -> dict[str | None, list[str]]:
        streams: dict[str | None, list[str]] = {}
        for frame in sse.strip().split("\n\n"):
            body = frame.removeprefix("data: ")
            key = None if body == "[DONE]" else json.loads(body).get("toolCallId")
            streams.setdefault(key, []).append(frame)
        return streams

    assert by_call(normalized) == by_call(FIXTURE.read_text())


FAILURE_FIXTURE = Path(__file__).parent / "fixtures" / "nested_agent_failure.sse"


async def test_failed_and_interrupted_subagents_fixture():
    """Protocol fixture for the failure path (replay: verify_nested_failure_fixture.mjs).

    ``call_b`` fails outright; the run then raises while ``call_a`` is still
    running.  Both cards must be resolved and keep their transcripts.
    """
    ctx = StreamContext(message_id="msg_fixture")
    t = NestedAgentTranscripts(ctx, throttle=0)
    a = nested_via(t, RESEARCHER, fn_call("call_a", "research"))
    b = nested_via(t, RESEARCHER, fn_call("call_b", "research"))
    run = FakeRun(
        [
            tool_called("call_a", "research", {}),
            tool_called("call_b", "research", {}),
            a(text("A partial")),
            b(text("B partial")),
            tool_output("call_b", SDK_DEFAULT_TOOL_ERROR),
        ],
        raise_exc=RuntimeError("model failed"),
    )

    async def work(ctx: StreamContext) -> None:
        await consume_agent_stream(run, ctx, nested=t)  # type: ignore[arg-type]

    await ctx.run(work)
    lines = [raw async for raw in ctx.stream()]
    normalized = "\n\n".join(_normalize(lines)) + "\n\n"
    if os.environ.get("UPDATE_FIXTURES"):
        FAILURE_FIXTURE.write_text(normalized)
    assert normalized == FAILURE_FIXTURE.read_text()


# ---------------------------------------------------------------------------
# Tool cards open while the tool runs
#
# The SDK queues ``tool_called`` only after the step's tools have returned, so
# the raw ``function_call`` item — emitted while the model's turn is still
# streaming — is what opens the card in time.
# ---------------------------------------------------------------------------


async def test_the_card_opens_from_the_raw_item_not_the_finished_call():
    run = FakeRun(
        [
            fn_call_done("call_a", "search", {"q": "x"}),
            tool_called("call_a", "search", {"q": "x"}),
            tool_output("call_a", "hits"),
        ]
    )

    events, ctx = await run_agent(run)

    # One card, opened once, resolved once.
    assert [e for e in events if e["type"] == "tool-input-start"] == [
        {"type": "tool-input-start", "toolCallId": "call_a", "toolName": "search"}
    ]
    assert [e["output"] for e in events if e["type"] == "tool-output-available"] == [
        "hits"
    ]
    assert ctx.record is not None
    assert len(ctx.record.tool_calls) == 1
    assert ctx.record.tool_calls[0].input == {"q": "x"}


async def test_a_call_with_no_raw_item_still_opens_from_tool_called():
    """Not every provider path emits the raw item; the run item is the fallback."""
    run = FakeRun(
        [tool_called("call_a", "search", {"q": "x"}), tool_output("call_a", "hits")]
    )

    events, _ = await run_agent(run)

    assert [e["type"] for e in events if e.get("toolCallId") == "call_a"] == [
        "tool-input-start",
        "tool-input-available",
        "tool-output-available",
    ]


async def test_the_card_reaches_the_client_before_the_tool_returns():
    """The whole point: the card is on the wire while the tool is still working."""
    ctx = StreamContext()
    stream = ctx.stream()
    seen: list[str] = []

    async def while_the_tool_runs() -> None:
        for _ in range(4):
            frame = await asyncio.wait_for(anext(stream), 1)
            seen.append(json.loads(frame.strip().removeprefix("data: "))["type"])

    run = FakeRun(
        [
            fn_call_done("call_a", "slow", {}),
            while_the_tool_runs,
            tool_called("call_a", "slow", {}),
            tool_output("call_a", "done"),
        ]
    )
    await consume_agent_stream(run, ctx)  # type: ignore[arg-type]
    await ctx.finish()

    assert seen == ["start", "start-step", "tool-input-start", "tool-input-available"]


async def test_a_hosted_tools_raw_item_does_not_open_a_card_of_its_own():
    """Hosted calls carry their own result; opening one early would never resolve."""
    web = ResponseFunctionWebSearch(
        id="ws_1",
        action=ActionSearch(type="search", query="news"),
        status="completed",
        type="web_search_call",
    )
    raw = RawResponsesStreamEvent(
        data=ResponseOutputItemDoneEvent(
            item=web,
            output_index=0,
            sequence_number=0,
            type="response.output_item.done",
        )
    )
    run = FakeRun(
        [
            raw,
            RunItemStreamEvent(
                name="tool_called", item=ToolCallItem(agent=MAIN, raw_item=web)
            ),
        ]
    )

    events, _ = await run_agent(run)

    assert [e["type"] for e in events if e.get("toolCallId") == "ws_1"] == [
        "tool-input-start",
        "tool-input-available",
        "tool-output-available",
    ]


async def test_the_sub_agent_transcript_streams_before_its_call_returns():
    """A sub-agent's work reaches its card while it works, in the SDK's real order."""
    parent = fn_call("call_a", "research", {"q": "x"})
    ctx = StreamContext(collect=True)
    transcripts = NestedAgentTranscripts(ctx, throttle=0)
    child = nested_via(transcripts, RESEARCHER, parent)
    run = FakeRun(
        [
            call_item_done(parent),
            child(text("half ")),
            child(text("an answer")),
            tool_called("call_a", "research", {"q": "x"}),
            tool_output("call_a", "concise result"),
        ]
    )

    async def work(ctx: StreamContext) -> None:
        await consume_agent_stream(run, ctx, nested=transcripts)  # type: ignore[arg-type]

    await ctx.run(work)
    events = await collect(ctx)

    outs = tool_outputs(events, "call_a")
    # Published as the sub-agent wrote, not coalesced into the final result.
    assert [(child_texts(o["output"]), o.get("preliminary")) for o in outs] == [
        (["half "], True),
        (["half an answer"], True),
        (["half an answer"], None),
    ]
    assert unwrap_subagent_output(outs[-1]["output"]) == "concise result"
