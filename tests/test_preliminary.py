"""Preliminary tool outputs (AI SDK ``tool-output-available`` + ``preliminary``)."""

from __future__ import annotations

from threading import Lock

import pytest
from pydantic import BaseModel, PrivateAttr, ValidationError
from stream_helpers import collect

from ai_sdk_stream_python import StreamContext
from ai_sdk_stream_python.events import (
    ToolInputAvailableEvent,
    ToolInputStartEvent,
    ToolOutputAvailableEvent,
    ToolOutputErrorEvent,
)


def outputs(events: list[dict]) -> list[tuple[object, bool | None]]:
    return [
        (e["output"], e.get("preliminary"))
        for e in events
        if e["type"] == "tool-output-available"
    ]


def test_event_preliminary_field_is_optional_on_the_wire():
    final = ToolOutputAvailableEvent(toolCallId="t", output=1)
    assert "preliminary" not in final.encode()
    prelim = ToolOutputAvailableEvent(toolCallId="t", output=1, preliminary=True)
    assert '"preliminary":true' in prelim.encode()


def test_null_output_and_legacy_error_field_on_the_wire():
    assert (
        '"output":null'
        in ToolOutputAvailableEvent(toolCallId="t", output=None).encode()
    )
    error = ToolOutputErrorEvent.model_validate({"toolCallId": "t", "error": "failed"})
    assert error.error == "failed"
    assert '"errorText":"failed"' in error.encode()
    assert '"error":' not in error.encode()


async def test_preliminary_then_final_snapshots():
    ctx = StreamContext(collect=True)
    h = await ctx.begin_tool_call("count", {})
    await ctx.write_preliminary_tool_output(h.toolCallId, {"n": 1})
    await ctx.write_preliminary_tool_output(h.toolCallId, {"n": 2})
    await ctx.complete_tool_call(h.toolCallId, {"n": 3})
    await ctx.finish()
    events = await collect(ctx)
    assert outputs(events) == [({"n": 1}, True), ({"n": 2}, True), ({"n": 3}, None)]

    assert ctx.record is not None
    tc = ctx.record.tool_calls[0]
    assert tc.state == "output-available"
    assert tc.output == {"n": 3}
    # The final output supersedes the last snapshot (no 2x storage).
    assert tc.preliminary_output is None
    assert ctx.record.to_dict()["tool_calls"][0]["preliminary_output"] is None


async def test_partial_output_is_not_recorded_as_success():
    ctx = StreamContext(collect=True)
    h = await ctx.begin_tool_call("count", {})
    await ctx.write_preliminary_tool_output(h.toolCallId, {"n": 1})
    assert ctx.record is not None
    tc = ctx.record.tool_calls[0]
    assert tc.state == "input-available"
    assert tc.output is None
    assert not tc.is_complete
    assert tc.preliminary_output == {"n": 1}


async def test_failure_keeps_partial_output_and_emits_error():
    ctx = StreamContext(collect=True)
    h = await ctx.begin_tool_call("count", {})
    await ctx.write_preliminary_tool_output(h.toolCallId, {"n": 1})
    await ctx.fail_tool_call(h.toolCallId, "boom")
    await ctx.finish()
    events = await collect(ctx)
    assert [e["errorText"] for e in events if e["type"] == "tool-output-error"] == [
        "boom"
    ]
    assert ctx.record is not None
    tc = ctx.record.tool_calls[0]
    assert tc.state == "output-error"
    assert tc.is_complete
    assert tc.output is None
    assert tc.preliminary_output == {"n": 1}
    d = ctx.record.to_dict()["tool_calls"][0]
    assert d["state"] == "output-error"
    assert d["preliminary_output"] == {"n": 1}


async def test_recorded_preliminary_output_is_not_aliased():
    ctx = StreamContext(collect=True)
    h = await ctx.begin_tool_call("t", {})
    snapshot = {"parts": ["a"]}
    await ctx.write_preliminary_tool_output(h.toolCallId, snapshot)
    snapshot["parts"].append("b")
    assert ctx.record is not None
    assert ctx.record.tool_calls[0].preliminary_output == {"parts": ["a"]}
    await ctx.finish()
    assert outputs(await collect(ctx)) == [({"parts": ["a"]}, True)]


async def test_streaming_input_states():
    ctx = StreamContext(collect=True)
    h = await ctx.start_tool_input("t")
    assert ctx.record is not None
    assert ctx.record.tool_calls[0].state == "input-streaming"
    await ctx.finish_tool_input(h.toolCallId, "t", {"a": 1})
    assert ctx.record.tool_calls[0].state == "input-available"


async def test_mutating_a_final_result_does_not_change_the_record_or_stream():
    ctx = StreamContext(collect=True)
    h = await ctx.begin_tool_call("t", {})
    snapshot = {"parts": ["a"]}
    await ctx.complete_tool_call(h.toolCallId, snapshot)
    snapshot["parts"].append("b")
    await ctx.finish()
    assert ctx.record is not None
    assert ctx.record.tool_calls[0].output == {"parts": ["a"]}
    assert outputs(await collect(ctx)) == [({"parts": ["a"]}, None)]


async def test_preliminary_before_tool_part_starts_raises():
    ctx = StreamContext()
    with pytest.raises(RuntimeError, match="No open tool call"):
        await ctx.write_preliminary_tool_output("missing", {"n": 1})


@pytest.mark.parametrize("resolve", ["complete", "fail"])
async def test_preliminary_after_final_result_raises(resolve: str):
    ctx = StreamContext(collect=True)
    h = await ctx.begin_tool_call("count", {})
    if resolve == "complete":
        await ctx.complete_tool_call(h.toolCallId, {"n": 3})
    else:
        await ctx.fail_tool_call(h.toolCallId, "boom")
    with pytest.raises(RuntimeError, match="No open tool call"):
        await ctx.write_preliminary_tool_output(h.toolCallId, {"n": 4})
    await ctx.finish()
    events = await collect(ctx)
    assert not [e for e in events if e.get("preliminary")]
    assert ctx.record is not None
    assert ctx.record.tool_calls[0].preliminary_output is None


async def test_preliminary_allowed_on_streaming_input_part():
    ctx = StreamContext()
    h = await ctx.start_tool_input("t")
    await ctx.write_preliminary_tool_output(h.toolCallId, {"n": 1})
    await ctx.finish()
    assert outputs(await collect(ctx)) == [({"n": 1}, True)]


async def test_terminal_outputs_require_open_input_and_never_repeat():
    ctx = StreamContext(collect=True)
    with pytest.raises(RuntimeError, match="No open tool call"):
        await ctx.complete_tool_call("c", "premature")
    await ctx.begin_tool_call("fetch", {}, tool_call_id="c")
    await ctx.complete_tool_call("c", "done")
    with pytest.raises(RuntimeError, match="No open tool call"):
        await ctx.fail_tool_call("c", "late")
    await ctx.finish()
    events = await collect(ctx)
    assert events[0]["type"] == "start"
    assert outputs(events) == [("done", None)]
    assert not any(e["type"] == "tool-output-error" for e in events)


async def test_typed_input_events_allow_high_level_completion():
    ctx = StreamContext()
    await ctx.write(ToolInputStartEvent(toolCallId="c", toolName="fetch"))
    await ctx.write(ToolInputAvailableEvent(toolCallId="c", toolName="fetch", input={}))
    await ctx.complete_tool_call("c", "ok")
    await ctx.finish()
    assert outputs(await collect(ctx)) == [("ok", None)]


async def test_rejected_input_cannot_mutate_finished_record():
    ctx = StreamContext(collect=True)
    h = await ctx.start_tool_input("fetch")
    await ctx.finish()
    assert ctx.record is not None
    before = ctx.record.to_dict()
    with pytest.raises(RuntimeError, match="finished"):
        await ctx.finish_tool_input(h.toolCallId, "fetch", {"late": True})
    assert ctx.record.to_dict() == before


async def test_invalid_collection_does_not_open_or_reserve_a_card():
    ctx = StreamContext()
    with pytest.raises(RuntimeError, match="collect"):
        await ctx.begin_tool_call("fetch", {}, tool_call_id="c", collect=True)
    handle = await ctx.start_tool_input("fetch", tool_call_id="c")
    assert handle.toolCallId == "c"
    await ctx.finish()
    events = await collect(ctx)
    assert [e["type"] for e in events if "toolCallId" in e] == ["tool-input-start"]


async def test_invalid_or_duplicate_tool_does_not_split_text_or_open_a_card():
    ctx = StreamContext(collect=True)
    await ctx.begin_tool_call("fetch", {}, tool_call_id="c")
    await ctx.write_text("before")
    with pytest.raises(RuntimeError, match="already open"):
        await ctx.start_tool_input("fetch", tool_call_id="c")
    with pytest.raises(ValidationError):
        await ctx.begin_tool_call("fetch", "invalid", tool_call_id="bad")  # type: ignore[arg-type]
    await ctx.write_text("after")
    await ctx.finish()
    events = await collect(ctx)
    assert sum(e["type"] == "text-start" for e in events) == 1
    assert sum(e["type"] == "tool-input-start" for e in events) == 1
    assert ctx.record is not None and len(ctx.record.tool_calls) == 1


async def test_serializable_result_with_a_private_lock():
    class Output(BaseModel):
        value: str
        _lock = PrivateAttr(default_factory=Lock)

    ctx = StreamContext(collect=True)
    handle = await ctx.begin_tool_call("fetch", {})
    result = Output(value="original")
    await ctx.complete_tool_call(handle.toolCallId, result)
    result.value = "changed"
    await ctx.finish()
    assert outputs(await collect(ctx)) == [({"value": "original"}, None)]
    assert ctx.record is not None
    assert ctx.record.tool_calls[0].output == {"value": "original"}
