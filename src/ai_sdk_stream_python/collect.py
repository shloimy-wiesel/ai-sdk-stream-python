"""
collect.py — StreamRecord and supporting dataclasses for stream data collection.

When StreamContext is created with ``collect=True``, all emitted content is
accumulated here and exposed via ``ctx.record`` after the stream finishes.
Useful for persisting the conversation turn to a database or audit log.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from pydantic import TypeAdapter

from .types import ToolUIPartState

#: Lifecycle state of a collected tool call (the AI SDK ``ToolUIPart`` states).
ToolCallState = ToolUIPartState


_ANY: TypeAdapter[Any] = TypeAdapter(Any)


@dataclass
class ToolCallRecord:
    """
    A single tool call with its input and resolved output (or error).

    ``output`` / ``error`` are only set by the *final* result
    (``complete_tool_call`` / ``fail_tool_call``).  Intermediate snapshots
    written with ``write_preliminary_tool_output`` go to
    ``preliminary_output`` instead, so a partial result is never mistaken for
    a successful one.  ``complete_tool_call`` clears ``preliminary_output``
    (the final output supersedes it); after ``fail_tool_call`` it keeps the
    last snapshot (e.g. the partial transcript of a failed sub-agent).
    """

    tool_call_id: str
    tool_name: str
    input: dict[str, Any]
    output: Any = None
    error: str | None = None
    state: ToolCallState = "input-available"
    preliminary_output: Any = None

    @property
    def is_complete(self) -> bool:
        """``True`` once a final output or an error has been recorded."""
        return self.state in ("output-available", "output-error")


@dataclass
class SourceRecord:
    """A cited source URL emitted via ``write_source``."""

    source_id: str
    url: str
    title: str | None = None


@dataclass
class FileRecord:
    """A file/image emitted via ``write_file``."""

    url: str
    media_type: str


@dataclass
class DataPartRecord:
    """A non-transient custom data part emitted via ``write_data``."""

    name: str
    data: Any
    id: str | None = None


@dataclass
class TextPartRecord:
    """One text part: the deltas between its ``text-start`` and ``text-end``."""

    text: str = ""


@dataclass
class ReasoningPartRecord:
    """One reasoning part: the deltas between its start and end events."""

    text: str = ""


@dataclass
class StepStartRecord:
    """The start of a step (the AI SDK ``step-start`` part)."""


#: One entry of :attr:`StreamRecord.parts`.
PartRecord = (
    StepStartRecord
    | TextPartRecord
    | ReasoningPartRecord
    | ToolCallRecord
    | SourceRecord
    | FileRecord
    | DataPartRecord
)


def _wire_json(value: Any, *, exclude_none: bool = False) -> Any:
    """``value`` as the client received it.

    Uses the events' own serializer: ``to_jsonable_python`` treats aliases and
    NaN differently.
    """
    return json.loads(_ANY.dump_json(value, exclude_none=exclude_none))


def _ui_part(part: PartRecord) -> dict[str, Any]:
    if isinstance(part, StepStartRecord):
        return {"type": "step-start"}
    if isinstance(part, TextPartRecord):
        return {"type": "text", "text": part.text, "state": "done"}
    if isinstance(part, ReasoningPartRecord):
        return {"type": "reasoning", "text": part.text, "state": "done"}
    if isinstance(part, FileRecord):
        return {"type": "file", "mediaType": part.media_type, "url": part.url}
    if isinstance(part, SourceRecord):
        source = {"type": "source-url", "sourceId": part.source_id, "url": part.url}
        return source if part.title is None else {**source, "title": part.title}
    if isinstance(part, DataPartRecord):
        data = {
            "type": f"data-{part.name}",
            "data": _wire_json(part.data, exclude_none=True),
        }
        return data if part.id is None else {**data, "id": part.id}
    tool: dict[str, Any] = {
        "type": f"tool-{part.tool_name}",
        "toolCallId": part.tool_call_id,
        "state": part.state,
        "input": _wire_json(part.input, exclude_none=True),
    }
    if part.state == "output-available":
        tool["output"] = _wire_json(part.output)
    elif part.state == "output-error":
        tool["errorText"] = part.error
    return tool


@dataclass
class StreamRecord:
    """
    Accumulated content from one assistant stream turn.

    Populated incrementally as events are emitted; fully available
    after ``ctx.finish()`` returns.

    Attributes
    ----------
    message_id:
        The message ID of the stream (matches ``ctx.message_id``).
    text:
        All text deltas concatenated in order.
    reasoning:
        All reasoning deltas concatenated in order.
    tool_calls:
        One entry per ``begin_tool_call`` call, with ``output`` or ``error``
        filled in once ``complete_tool_call`` / ``fail_tool_call`` is called.
    sources:
        All source URLs emitted via ``write_source``.
    parts:
        Everything collected, in the order the client shows it.  A part keeps
        the position where it opened: a tool call's output lands on its
        existing entry.  Tool calls, sources, files and data parts are the
        same objects as in their own lists.  Text removed by either
        ``stream_exclude`` or ``store_exclude`` is left out.  A data part
        written again with the same id is a new entry here;
        :meth:`to_ui_parts` merges them and returns AI SDK message parts.
    finish_reason:
        The finish reason passed to ``finish()``.  ``None`` if the stream
        was terminated via ``abort()`` without a proper finish.
    step_count:
        Number of steps opened during the stream (including the first
        implicit step).
    reasoning_tokens:
        Auto-counted tokens from ``write_reasoning`` deltas.
    answer_tokens:
        Auto-counted tokens from ``write_text`` deltas.
    prompt_tokens:
        Prompt/input tokens — only available if set via ``ctx.set_usage()``.
    created_at:
        UTC datetime set automatically when the ``StreamRecord`` is created
        (i.e. when ``StreamContext(collect=True)`` is instantiated).
    finished_at:
        UTC datetime set automatically when ``ctx.finish()`` completes.
        ``None`` if the stream was terminated via ``abort()`` or has not
        yet finished.
    duration_ms:
        Wall-clock duration in milliseconds from ``created_at`` to
        ``finished_at``.  ``None`` until the stream is finished.
    """

    message_id: str
    text: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    sources: list[SourceRecord] = field(default_factory=list)
    files: list[FileRecord] = field(default_factory=list)
    data_parts: list[DataPartRecord] = field(default_factory=list)
    finish_reason: str | None = None
    step_count: int = 0
    reasoning_tokens: int = 0
    answer_tokens: int = 0
    prompt_tokens: int | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    finished_at: datetime | None = None
    parts: list[PartRecord] = field(default_factory=list)

    @property
    def total_output_tokens(self) -> int:
        return self.reasoning_tokens + self.answer_tokens

    @property
    def total_tokens(self) -> int | None:
        if self.prompt_tokens is None:
            return None
        return self.prompt_tokens + self.total_output_tokens

    @property
    def duration_ms(self) -> float | None:
        """Wall-clock duration in milliseconds, or None if not yet finished."""
        if self.finished_at is not None:
            return (self.finished_at - self.created_at).total_seconds() * 1000
        return None

    def to_ui_parts(self) -> list[dict[str, Any]]:
        """
        The collected parts as AI SDK v6 ``UIMessage.parts``, ready for JSON.

        Save them to show the message again as it was streamed.  A data part
        written again with the same name and ``id`` replaces the earlier one
        in place, as in the client.  Text and reasoning are always ``done``,
        also after ``abort()`` or ``error()``.

        Tool inputs and data are recorded by reference, so do not change them
        after writing.

        Not included: preliminary tool outputs (a call without a final result
        keeps its input state), input that was still streaming when a call
        ended (its ``input`` is ``{}``), and anything written with
        ``collect=False``.  A data part whose first write was not collected
        appears where it was first collected.
        """
        ui_parts: list[dict[str, Any]] = []
        data_index: dict[tuple[str, str], int] = {}
        for part in self.parts:
            if isinstance(part, DataPartRecord) and part.id is not None:
                key = (part.name, part.id)
                if key in data_index:
                    ui_parts[data_index[key]] = _ui_part(part)
                    continue
                data_index[key] = len(ui_parts)
            ui_parts.append(_ui_part(part))
        return ui_parts

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize to a plain dict suitable for DB persistence.

        Content is grouped by kind; :meth:`to_ui_parts` keeps its order.
        """
        return {
            "message_id": self.message_id,
            "text": self.text,
            "reasoning": self.reasoning,
            "tool_calls": [
                {
                    "tool_call_id": tc.tool_call_id,
                    "tool_name": tc.tool_name,
                    "input": tc.input,
                    "output": tc.output,
                    "error": tc.error,
                    "state": tc.state,
                    "preliminary_output": tc.preliminary_output,
                }
                for tc in self.tool_calls
            ],
            "sources": [
                {
                    "source_id": s.source_id,
                    "url": s.url,
                    "title": s.title,
                }
                for s in self.sources
            ],
            "files": [
                {
                    "url": f.url,
                    "media_type": f.media_type,
                }
                for f in self.files
            ],
            "data_parts": [
                {
                    "name": dp.name,
                    "data": dp.data,
                    "id": dp.id,
                }
                for dp in self.data_parts
            ],
            "finish_reason": self.finish_reason,
            "step_count": self.step_count,
            "reasoning_tokens": self.reasoning_tokens,
            "answer_tokens": self.answer_tokens,
            "prompt_tokens": self.prompt_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_tokens,
            "created_at": self.created_at.isoformat(),
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "duration_ms": self.duration_ms,
        }


__all__ = [
    "DataPartRecord",
    "FileRecord",
    "PartRecord",
    "ReasoningPartRecord",
    "SourceRecord",
    "StepStartRecord",
    "StreamRecord",
    "TextPartRecord",
    "ToolCallRecord",
    "ToolCallState",
]
