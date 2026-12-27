# Library Internals — `ai_sdk_stream_python`

## OVERVIEW

Lifecycle state machine + typed event models that guarantee correct Vercel AI SDK v6 UIMessageStream SSE ordering from Python backends.

## MODULE MAP

| Module | Role | Key exports |
|--------|------|-------------|
| `context.py` (729 LOC) | State machine + public API | `StreamContext`, `ToolCallHandle`, `OnFinishCallback` |
| `events.py` (235 LOC) | 20 Pydantic event models + SSE encode | `BaseEvent`, `UIMessageStreamEvent`, all `*Event` classes |
| `state.py` | Async dot-path key/value store | `StateStore` |
| `collect.py` | Optional event recording for persistence | `StreamRecord`, `ToolCallRecord`, `SourceRecord`, `FileRecord`, `DataPartRecord`, `PartRecord` (`TextPartRecord`, `ReasoningPartRecord`, `StepStartRecord`) |
| `types.py` (245 LOC) | Incoming request deserialization | `ChatRequest`, `UIMessage`, `MessagePart`, all `*UIPart` classes |
| `testing.py` | Canned streams for trying a frontend without an LLM | `test_stream`, `test_stream_response`, `FakeToolCall` |
| `contrib/openai.py` (433 LOC) | OpenAI adapter (duck-typed, no hard dep) | `consume_openai_stream`, `convert_to_openai_messages`, `ConsumeResult` |
| `contrib/openai_agents.py` | OpenAI Agents SDK adapter (`[agents]` extra; duck-typed at runtime) | `consume_agent_stream`, `agent_tool_stream_handler`, `NestedAgentTranscripts` |

## STATE MACHINE (`context.py`)

### Internal flags

```python
_started: bool         # StartEvent emitted?
_step_open: bool       # StartStepEvent emitted, FinishStepEvent not yet?
_text_id: str | None   # Currently-open text part ID
_reasoning_id: str | None  # Currently-open reasoning part ID
_text_part / _reasoning_part: _OpenPart | None  # Its record; set and cleared with the ID
_finished: bool        # finish()/abort()/error() called?
```

### Transition helpers (private)

| Helper | Trigger | Events emitted |
|--------|---------|----------------|
| `_ensure_started()` | Any write when `_started=False` | `StartEvent` |
| `_ensure_step_open()` | Any content write when `_step_open=False` | `StartStepEvent` (calls `_ensure_started` first) |
| `_ensure_text_closed()` | Switching to reasoning/tool/step-close | `TextEndEvent` |
| `_ensure_reasoning_closed()` | Switching to text/tool/step-close | `ReasoningEndEvent` |
| `_ensure_step_closed()` | `new_step()`/`finish()` | Closes text+reasoning, then `FinishStepEvent` |

### Public methods → events

| Method | Auto-emits predecessors | Primary event(s) |
|--------|------------------------|-------------------|
| `write_text(delta)` | start, start-step, close reasoning | `TextStartEvent` (if new), `TextDeltaEvent` |
| `write_reasoning(delta)` | start, start-step, close text | `ReasoningStartEvent` (if new), `ReasoningDeltaEvent` |
| `begin_tool_call(name, input)` | start, start-step, close text+reasoning | `ToolInputStartEvent` + `ToolInputAvailableEvent` |
| `start_tool_input(name)` | start, start-step, close text+reasoning | `ToolInputStartEvent` |
| `stream_tool_input_delta(id, delta)` | — | `ToolInputDeltaEvent` |
| `finish_tool_input(id, name, input)` | — | `ToolInputAvailableEvent` |
| `complete_tool_call(id, output)` | — | `ToolOutputAvailableEvent` |
| `write_preliminary_tool_output(id, output)` | — | `ToolOutputAvailableEvent(preliminary=True)` (full snapshot, not a delta); `RuntimeError` unless the tool call is open |
| `fail_tool_call(id, error)` | — | `ToolOutputErrorEvent` |
| `write_source(id, url, title)` | start | `SourceUrlEvent` |
| `write_file(url, media_type)` | start, start-step | `FileEvent` |
| `write_data(name, data)` | start | `DataEvent` (type=`"data-{name}"`) |
| `new_step()` | — | close step → `FinishStepEvent` + `StartStepEvent` |
| `finish(reason)` | start, close step | `FinishEvent` → `None` sentinel |
| `abort(reason)` | — | `AbortEvent` → `None` sentinel (no FinishEvent) |
| `error(text)` | start | `ErrorEvent` → `None` sentinel |
| `write(event)` | start only | Enqueues raw event (caller manages ordering) |
| `write_event_to_stream(ev)` | nothing | Lowest-level sync push (no auto-emit) |

### `ctx.run(coro)` guarantees

1. **Auto-finish**: `finally` block calls `ctx.finish()` if not finished
2. **Auto-error**: catches exceptions → `ctx.error(str(exc))`
3. **GC-safe**: stores `asyncio.Task` reference on `self._task`

A client disconnect only stops producers registered with `cancel_on_disconnect()` (the Agents adapter). Others keep running so `on_finish` sees the full response.

## EVENT ENCODING (`events.py`)

- `BaseEvent.encode()` → `"data: " + model_dump_json(exclude_none=True) + "\n\n"`
- `DataEvent.encode()` overrides to force `"data"` field present even when `None`
- `None` sentinel in queue → `"data: [DONE]\n\n"` (stream termination)

## COLLECTION (`collect.py`)

When `StreamContext(collect=True)` or `on_finish` callback provided:

| Field | Updated by |
|-------|-----------|
| `text` | `write_text` (concatenated) |
| `reasoning` | `write_reasoning` (concatenated) |
| `tool_calls: list[ToolCallRecord]` | `begin_tool_call` / `complete_tool_call` / `fail_tool_call`; `state` tracks lifecycle; `write_preliminary_tool_output` only sets `preliminary_output` (deep copy), cleared by `complete_tool_call`, kept by `fail_tool_call` |
| `sources: list[SourceRecord]` | `write_source` |
| `files: list[FileRecord]` | `write_file` |
| `data_parts: list[DataPartRecord]` | `write_data` (non-transient only) |
| `parts: list[PartRecord]` | Everything above in client order, sharing the same objects. Text / reasoning take the position of their start event (`_OpenPart`); other kinds go through `_record_part`; `_ensure_step_open` adds steps. A new collected kind must be added here and in `_ui_part` |
| `answer_tokens / reasoning_tokens` | Incremented by count_func per delta |
| `finish_reason` | Set by `finish()` |
| `finished_at / duration_ms` | Set by `finish()` |

`to_ui_parts()` turns `parts` into AI SDK `UIMessage.parts`, encoded as the events are (`_wire_json`).

Per-call `collect=False` streams event but skips recording. Per-call `collect=True` on non-collecting context **raises**.

## REQUEST TYPES (`types.py`)

`ChatRequest` ← `useChat` POST body. Contains `messages: list[UIMessage]`.
`UIMessage.parts` is a discriminated union (`_discriminate_part`) of 8 part types.
All models use `ConfigDict(extra="allow")` for forward-compatibility.

## OPENAI ADAPTER (`contrib/openai.py`)

- **Input**: `convert_to_openai_messages(messages)` — maps UIMessage parts to OpenAI `ChatCompletionMessageParam` dicts. Handles text, images, tool calls (with results), reasoning (opt-in).
- **Output**: `consume_openai_stream(stream, ctx)` — async iterator over OpenAI chunks → `ctx.write_*()` calls. Buffers tool calls by index; supports streaming deltas (`stream_tool_deltas=True`). Returns `ConsumeResult`. Does NOT call `ctx.finish()`.
- Duck-typed: works with any `openai`-compatible client. No import-time dependency.

## OPENAI AGENTS SDK ADAPTER (`contrib/openai_agents.py`)

- `consume_agent_stream(result, ctx)` iterates `RunResultStreaming.stream_events()`; meant to run inside `ctx.run()`. Does NOT call `ctx.finish()`.
- Tool parts keyed by SDK `call_id` (parallel-safe). Hosted tools (`web_search_call`, `mcp_call`, …) are completed immediately from the call item.
- SDK has no tool-error flag — `detect_tool_error` hook; default matches exception outputs + `SDK_DEFAULT_TOOL_ERROR`.
- `consume_agent_stream` opens a tool part from the raw `response.output_item.done` `function_call` item (the SDK queues `tool_called` only *after* the step's tools return, so a card built from it alone appears already finished); `ctx.has_open_tool_call()` keeps `tool_called` from opening a second one. Hosted types are left to `tool_called`, which resolves them inline.
- `agent_tool_stream_handler(ctx)` → `as_tool(on_stream=...)`. Nested runs never write text; default = whole-item reasoning notes, `nested_tool_calls=True` = own tool parts.
- `NestedAgentTranscripts(ctx)` — opt-in: `.on_stream` for `as_tool`, `nested=` for `consume_agent_stream`. State keyed by the SDK's originating call object (`_Origin`), since a deeper agent can repeat a `call_id`; child item ids scoped per call *and* per model response (`response.created` resets — Chat Completions reuses `__fake_id__`). Publishes `{"kind": "subagent", "version": 1, "agentName", "message": {id, role, parts}}` as preliminary outputs (throttled via `loop.call_later`, buffered until `_parent_started`); `_finalize` on the parent `tool_output` sends the final envelope + `result`; on failure it sends `tool-output-error` plus a `data-subagent-transcript` part (the client drops `output` on error). `unwrap_subagent_output` strips the envelope back to `result` for model input (`convert_to_openai_messages` uses it). Calls with `__fake_id__` are unroutable. Callback exceptions fail the card and are re-raised from `consume_agent_stream`; errors from never-opened runs are only logged. `_end(run)` (in the consumer's `finally`) fails that run's open cards; `close()` abandons every run; `_open()` re-arms the instance for the next run.
- `_AgentTools` (in `ctx._adapter_state`, never `ctx.store`) is shared by all consumers and callbacks of one context. Each `consume_agent_stream` owns a `_Run`, so concurrent runs close only their own cards. An approval interruption moves the run to `paused`: `ctx.finish()` leaves its cards pending, while abort, error, disconnect and cancellation fail them. A resumed run adopts the paused one, or reopens the cards from `result.new_items` on a new context.
- `with_custom_tool_errors(tool)` marks `CustomTool` exceptions, which the SDK otherwise turns into plain text.
- On cancellation / external `ctx` finish → `result.cancel()`.
- Keep SDK annotations under `TYPE_CHECKING`. `_handoff_names()` imports `Handoff` lazily for configured handoffs so it can use the SDK's default naming rules. Verify the adapter imports without `openai-agents` installed.

## CONVENTIONS (THIS PACKAGE)

- All `_ensure_*` helpers are sync-safe (no await needed internally, they call `write_event_to_stream` which is sync `put_nowait`).
- Event IDs generated via `_make_id()` (UUID4 hex prefix).
- `on_finish` callbacks: sync or async accepted; exceptions swallowed (logged, never block termination).
- `StateStore` lock is `asyncio.Lock` — single-event-loop safe only. `snapshot()` is NOT lock-protected.
