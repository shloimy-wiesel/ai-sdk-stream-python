"""StreamRecord.parts / to_ui_parts(): collected content in the client's order."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from stream_helpers import collect

from ai_sdk_stream_python import (
    DataPartRecord,
    StreamContext,
    StreamRecord,
    ToolCallRecord,
    UIMessage,
)


def client_parts(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What ``useChat`` builds from the wire (``processUIMessageStream``, ai v6)."""
    parts: list[dict[str, Any]] = []
    open_parts: dict[str, dict[str, Any]] = {}
    for ev in events:
        kind = ev["type"]
        if kind == "start-step":
            parts.append({"type": "step-start"})
        elif kind in ("text-start", "reasoning-start"):
            part = {"type": kind.removesuffix("-start"), "text": "", "state": "done"}
            open_parts[ev["id"]] = part
            parts.append(part)
        elif kind in ("text-delta", "reasoning-delta"):
            open_parts[ev["id"]]["text"] += ev["delta"]
        elif kind == "tool-input-start":
            part = {"type": f"tool-{ev['toolName']}", "toolCallId": ev["toolCallId"]}
            open_parts[ev["toolCallId"]] = part
            parts.append(part)
        elif kind == "tool-input-available":
            open_parts[ev["toolCallId"]].update(
                state="input-available", input=ev["input"]
            )
        elif kind == "tool-output-available":
            open_parts[ev["toolCallId"]].update(
                state="output-available", output=ev["output"]
            )
        elif kind == "tool-output-error":
            part = open_parts[ev["toolCallId"]]
            part.pop("output", None)
            part.update(state="output-error", errorText=ev["errorText"])
        elif kind in ("source-url", "file"):
            parts.append(ev)
        elif kind.startswith("data-") and not ev.get("transient"):
            same = [p for p in parts if p["type"] == kind and p.get("id") == ev["id"]]
            if same:
                same[0]["data"] = ev["data"]
            else:
                parts.append(ev)
    return parts


async def recorded(ctx: StreamContext) -> tuple[StreamRecord, list[dict[str, Any]]]:
    if not ctx.is_finished:
        await ctx.finish()
    events = await collect(ctx)
    assert ctx.record is not None
    return ctx.record, events


async def assert_matches_client(ctx: StreamContext) -> list[dict[str, Any]]:
    record, events = await recorded(ctx)
    ui_parts = record.to_ui_parts()
    assert ui_parts == client_parts(events)
    json.dumps(ui_parts, allow_nan=False)
    UIMessage.model_validate(
        {"id": record.message_id, "role": "assistant", "parts": ui_parts}
    )
    return ui_parts


async def test_interleaved_turn_matches_the_client():
    ctx = StreamContext(collect=True)
    await ctx.write_reasoning("think ")
    await ctx.write_reasoning("first")
    await ctx.write_text("Searching. ")
    a = await ctx.begin_tool_call("search", {"q": "a"})
    b = await ctx.start_tool_input("search")
    await ctx.finish_tool_input(b.toolCallId, "search", {"q": "b"})
    # Results arrive out of order; the cards must not move.
    await ctx.fail_tool_call(b.toolCallId, "timed out")
    await ctx.write_preliminary_tool_output(a.toolCallId, {"n": 1})
    await ctx.complete_tool_call(a.toolCallId, {"n": 2})
    await ctx.new_step()
    await ctx.write_reasoning("think again")
    await ctx.write_text("Done")
    await ctx.write_source("s1", "https://example.com", "Doc")
    await ctx.write_text("!")
    await ctx.write_file("https://example.com/a.png", "image/png")
    await ctx.write_text("After the file")
    parts = await assert_matches_client(ctx)
    assert [p["type"] for p in parts] == [
        "step-start",
        "reasoning",
        "text",
        "tool-search",
        "tool-search",
        "step-start",
        "reasoning",
        "text",
        "source-url",
        "file",
        "text",
    ]
    assert parts[3]["output"] == {"n": 2}
    assert parts[4]["errorText"] == "timed out"
    assert parts[7]["text"] == "Done!"


async def test_tool_calls_in_reasoning_keep_one_reasoning_part():
    ctx = StreamContext(collect=True, tool_calls_in_reasoning=True)
    await ctx.write_reasoning("before ")
    handle = await ctx.begin_tool_call("search", {})
    await ctx.write_reasoning("after")
    await ctx.complete_tool_call(handle.toolCallId, None)
    parts = await assert_matches_client(ctx)
    assert [p["type"] for p in parts] == ["step-start", "reasoning", "tool-search"]
    assert parts[1]["text"] == "before after"
    assert parts[2]["output"] is None


async def test_data_part_with_the_same_id_is_replaced_in_place():
    ctx = StreamContext(collect=True)
    await ctx.write_data("progress", 1, id="p")
    await ctx.write_text("working")
    await ctx.write_data("progress", 2, id="p")
    await ctx.write_data("progress", 3, id="p", transient=True)
    parts = await assert_matches_client(ctx)
    assert [p["type"] for p in parts] == ["data-progress", "step-start", "text"]
    assert parts[0]["data"] == 2
    assert ctx.record is not None
    assert [p.data for p in ctx.record.data_parts] == [1, 2]


async def test_data_parts_without_id_are_all_kept():
    ctx = StreamContext(collect=True)
    await ctx.write_data("note", "a")
    await ctx.write_data("note", None)
    record, _ = await recorded(ctx)
    assert record.to_ui_parts() == [
        {"type": "data-note", "data": "a"},
        {"type": "data-note", "data": None},
    ]


async def test_unresolved_call_leaves_out_its_preliminary_output():
    ctx = StreamContext(collect=True)
    handle = await ctx.begin_tool_call("search", {"q": "a"})
    await ctx.write_preliminary_tool_output(handle.toolCallId, "partial")
    record, _ = await recorded(ctx)
    assert record.to_ui_parts()[-1] == {
        "type": "tool-search",
        "toolCallId": handle.toolCallId,
        "state": "input-available",
        "input": {"q": "a"},
    }


async def test_content_with_collect_false_is_left_out():
    ctx = StreamContext(collect=True)
    await ctx.write_text("kept")
    hidden = await ctx.begin_tool_call("secret", {}, collect=False)
    await ctx.complete_tool_call(hidden.toolCallId, "x")
    await ctx.write_text("not kept", collect=False)
    await ctx.write_text(" kept too")
    record, _ = await recorded(ctx)
    # The hidden card still separates two text parts, as on screen.
    assert [p.get("text") for p in record.to_ui_parts()] == [None, "kept", " kept too"]


async def test_text_hidden_by_a_filter_is_not_in_the_parts():
    ctx = StreamContext(collect=True, stream_exclude=["<s>"], store_exclude=["<d>"])
    await ctx.write_text("<s>")
    await ctx.write_source("s1", "https://example.com")
    await ctx.write_text("a<d>")
    await ctx.write_text("<s>b")
    await ctx.write_reasoning("<s>")
    record, _ = await recorded(ctx)
    assert record.text == "<s>a<s>b"
    assert record.to_ui_parts() == [
        {"type": "source-url", "sourceId": "s1", "url": "https://example.com"},
        {"type": "step-start"},
        {"type": "text", "text": "ab", "state": "done"},
    ]


async def test_part_opened_by_an_uncollected_write_keeps_its_position():
    ctx = StreamContext(collect=True, tool_calls_in_reasoning=True)
    await ctx.write_reasoning("a", collect=False)
    await ctx.begin_tool_call("search", {})
    await ctx.write_reasoning("b")
    await ctx.write_text("c", collect=False)
    await ctx.write_source("s1", "https://example.com")
    await ctx.write_text("d")
    await ctx.write_text("e")
    record, _ = await recorded(ctx)
    parts = record.to_ui_parts()
    assert [(p["type"], p.get("text")) for p in parts] == [
        ("step-start", None),
        ("reasoning", "b"),
        ("tool-search", None),
        ("text", "de"),
        ("source-url", None),
    ]


async def test_parts_share_the_records_of_the_other_lists():
    ctx = StreamContext(collect=True)
    handle = await ctx.begin_tool_call("search", {})
    await ctx.write_data("note", 1)
    await ctx.complete_tool_call(handle.toolCallId, "x")
    record, _ = await recorded(ctx)
    tools = [p for p in record.parts if isinstance(p, ToolCallRecord)]
    data = [p for p in record.parts if isinstance(p, DataPartRecord)]
    assert tools[0] is record.tool_calls[0]
    assert data[0] is record.data_parts[0]


class Result(BaseModel):
    my_id: int = Field(default=1, serialization_alias="myId")
    note: str | None = None
    score: float = float("nan")


class AliasedResult(Result):
    model_config = ConfigDict(serialize_by_alias=True, ser_json_inf_nan="strings")


async def test_values_are_encoded_as_on_the_wire():
    ctx = StreamContext(collect=True)
    value = {
        "model": Result(),
        "aliased": AliasedResult(),
        "nan": float("nan"),
        "none": None,
    }
    handle = await ctx.begin_tool_call("search", value)
    await ctx.complete_tool_call(handle.toolCallId, value)
    await ctx.write_data("stats", value, id="s")
    parts = await assert_matches_client(ctx)
    assert parts[1]["output"] == {
        "model": {"my_id": 1, "note": None, "score": None},
        "aliased": {"myId": 1, "note": None, "score": "NaN"},
        "nan": None,
        "none": None,
    }


async def test_rejected_source_is_not_recorded():
    ctx = StreamContext(collect=True)
    with pytest.raises(ValidationError):
        await ctx.write_source("s1", "https://example.com", 1)  # type: ignore[arg-type]
    record, _ = await recorded(ctx)
    assert record.sources == record.parts == []


async def test_error_closes_running_cards_in_the_parts():
    ctx = StreamContext(collect=True)
    await ctx.begin_tool_call("search", {})
    await ctx.error("boom")
    parts = await assert_matches_client(ctx)
    assert parts[-1]["state"] == "output-error"


async def test_empty_and_uncollected_streams():
    ctx = StreamContext(collect=True)
    record, _ = await recorded(ctx)
    assert record.to_ui_parts() == []
    plain = StreamContext()
    await plain.write_text("x")
    await plain.finish()
    assert plain.record is None
