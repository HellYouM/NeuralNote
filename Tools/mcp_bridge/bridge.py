#!/usr/bin/env python3
"""
NeuralNote MCP Bridge  –  official Python MCP SDK (mcp==1.29.1)

Exposes the NeuralNote standalone tools through the MCP stdio transport.
All MCP protocol handling (initialize, tools/list, notifications/initialized,
tool result formatting) is delegated entirely to the SDK.

Architecture
------------
    Codex (MCP client)
        │  MCP stdio JSON-RPC
        ▼
    bridge.py  (this file, async)
        │  length-framed JSON-RPC over Unix socket
        ▼
    NeuralNote.app  (standalone, --mcp flag)

Usage
-----
    python3 bridge.py [socket_path]

    If socket_path is omitted, the platform default is used:
      macOS: ~/Library/NeuralNote/mcp_bridge.sock
      Linux: ~/.config/NeuralNote/mcp_bridge.sock
    (This matches JUCE File::userApplicationDataDirectory + "/NeuralNote".)

Stdout: reserved for MCP protocol messages (SDK manages this).
Stderr: all log output.

Dependencies: mcp==1.29.1 (already installed)
"""

from __future__ import annotations

import asyncio
import json
import logging
import struct
import sys
from pathlib import Path
from typing import Any

import mcp.types as types
from mcp.server import Server
from mcp.server.stdio import stdio_server

# ── Logging ──────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("neuralnote_bridge")

# ── Constants ────────────────────────────────────────────────────────────────

MAX_FRAME_BYTES: int = 1 << 20   # 1 MiB – must match C++ kMaxFrameBytes
SOCKET_TIMEOUT: float = 30.0     # seconds per single read/write step
OVERALL_DEADLINE: float = 60.0   # seconds for a whole send+receive operation


# ── Platform default socket path ─────────────────────────────────────────────

def _default_socket_path() -> str:
    # Must match the C++ endpoint, which uses JUCE
    # File::userApplicationDataDirectory + "/NeuralNote".
    # On macOS JUCE resolves userApplicationDataDirectory to ~/Library
    # (NOT ~/Library/Application Support — see juce_Files_mac.mm), so the
    # socket lives at ~/Library/NeuralNote/mcp_bridge.sock.
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "NeuralNote"
    else:
        # On Linux JUCE userApplicationDataDirectory is ~/.config.
        base = Path.home() / ".config" / "NeuralNote"
    return str(base / "mcp_bridge.sock")


# ── Async socket client ───────────────────────────────────────────────────────

class UncertainOutcomeError(RuntimeError):
    """
    Raised when a request was sent but its outcome cannot be confirmed (timeout,
    disconnect or malformed/mismatched response after the write). The command may
    or may not have taken effect on the app; the caller must treat it as uncertain
    and must NOT be auto-replayed.
    """


class NeuralNoteSocket:
    """
    Async Unix-socket client that speaks the NeuralNote framed JSON-RPC.

    One request is in flight at a time. Every reply is matched against the exact
    request id. Any timeout, disconnect, or malformed / mismatched reply closes
    and invalidates the connection; the next call transparently reconnects, but
    the failed command is never replayed.
    """

    def __init__(self, socket_path: str) -> None:
        self._path = socket_path
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._lock = asyncio.Lock()   # one request in flight at a time
        self._req_id = 0

    async def connect(self) -> None:
        self._reader, self._writer = await asyncio.open_unix_connection(self._path)
        logger.info("Connected to NeuralNote at %s", self._path)

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    async def _invalidate(self) -> None:
        """Tear down the current connection so the next call reconnects clean."""
        if self._writer is not None:
            try:
                self._writer.close()
                # Do not await wait_closed here: we may be inside an error path
                # where the peer is gone; closing the fd is enough.
            except Exception:
                pass
        self._reader = None
        self._writer = None

    async def _ensure_connected(self) -> None:
        if self._reader is None or self._writer is None:
            await self.connect()

    async def call(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """
        Send a tools/call JSON-RPC request, read the response and return the
        parsed object.

        Reconnects transparently if the previous connection was invalidated, but
        the current command is only ever sent once. On a timeout / disconnect /
        malformed-or-mismatched reply the connection is invalidated and either
        UncertainOutcomeError (request already sent) or RuntimeError (never sent)
        is raised.

        An overall deadline (OVERALL_DEADLINE) bounds the whole send+receive
        operation; the per-await SOCKET_TIMEOUT only bounds a single I/O step.
        """
        async with self._lock:
            try:
                await self._ensure_connected()
            except Exception as exc:
                await self._invalidate()
                # Nothing was sent yet, so this is a plain transport error.
                raise RuntimeError(f"Could not connect to NeuralNote endpoint: {exc}")

            assert self._reader is not None and self._writer is not None

            req_id = self._next_id()
            request = json.dumps({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": arguments},
            })

            payload = request.encode("utf-8")
            if len(payload) > MAX_FRAME_BYTES:
                raise RuntimeError(f"Request too large: {len(payload)} bytes")

            deadline = asyncio.get_running_loop().time() + OVERALL_DEADLINE

            def _remaining() -> float:
                # No positive floor: an exhausted operation budget expires now.
                return max(0, min(SOCKET_TIMEOUT, deadline - asyncio.get_running_loop().time()))

            sent = False
            try:
                # ── Write request (before this point nothing is sent) ──
                header = struct.pack(">I", len(payload))
                sent = True  # write() itself may transmit before drain() completes.
                self._writer.write(header + payload)
                await asyncio.wait_for(self._writer.drain(), timeout=_remaining())


                # ── Read length header ──
                len_bytes = await asyncio.wait_for(
                    self._reader.readexactly(4), timeout=_remaining()
                )
                (resp_len,) = struct.unpack(">I", len_bytes)
                if resp_len == 0 or resp_len > MAX_FRAME_BYTES:
                    raise UncertainOutcomeError(
                        f"Invalid response frame length {resp_len}; outcome uncertain")

                # ── Read payload ──
                resp_bytes = await asyncio.wait_for(
                    self._reader.readexactly(resp_len), timeout=_remaining()
                )

                try:
                    resp = json.loads(resp_bytes.decode("utf-8"))
                except (ValueError, UnicodeDecodeError) as exc:
                    raise UncertainOutcomeError(
                        f"Malformed response JSON ({exc}); outcome uncertain")

                # ── Validate the response id matches the request id ──
                if not isinstance(resp, dict):
                    raise UncertainOutcomeError("Response is not an object; outcome uncertain")
                resp_id = resp.get("id")
                if resp_id != req_id:
                    raise UncertainOutcomeError(
                        f"Response id {resp_id!r} does not match request id {req_id!r}; "
                        f"outcome uncertain")

                return resp

            except asyncio.CancelledError:
                await self._invalidate()
                raise
            except asyncio.TimeoutError:
                await self._invalidate()
                if sent:
                    raise UncertainOutcomeError(
                        f"Timed out awaiting response for '{tool_name}'; outcome uncertain")
                raise RuntimeError(f"Timed out sending '{tool_name}' (not sent)")
            except asyncio.IncompleteReadError:
                await self._invalidate()
                raise UncertainOutcomeError(
                    f"Connection closed while awaiting response for '{tool_name}'; "
                    f"outcome uncertain")
            except UncertainOutcomeError:
                await self._invalidate()
                raise
            except Exception as exc:
                await self._invalidate()
                if sent:
                    raise UncertainOutcomeError(
                        f"Transport error after sending '{tool_name}' ({exc}); outcome uncertain")
                raise RuntimeError(f"Transport error sending '{tool_name}': {exc}")

    async def close(self) -> None:
        if self._writer:
            try:
                self._writer.close()
                await self._writer.wait_closed()
            except Exception:
                pass
            self._writer = None
            self._reader = None


# ── Tool definitions ──────────────────────────────────────────────────────────
# inputSchema follows JSON Schema draft-07.  Every tool gets typed properties
# so Codex can construct calls without guessing.

def _action_schema(*choices: str) -> dict[str, Any]:
    return {"type": "string", "enum": list(choices)}


def _model_schema() -> dict[str, Any]:
    return {"type": "string", "enum": ["small", "medium", "large"],
            "description": "Transcription model size."}


TOOL_DEFS: list[types.Tool] = [
    # ── Status / discovery ───────────────────────────────────────────────────
    types.Tool(
        name="get_status",
        description=(
            "Get app state, loaded source, transcription progress and "
            "correction/batch state. Correction diagnostics include "
            "correction_state, correction_outcome, correction_error and "
            "correction_operation; a failed correction is still a successful "
            "status call."
        ),
        inputSchema={"type": "object", "properties": {}, "additionalProperties": False},
    ),
    types.Tool(
        name="list_profiles",
        description="List model sizes (small/medium/large), not saved instrument profiles; use list_instrument_profiles for those.",
        inputSchema={"type": "object", "properties": {}, "additionalProperties": False},
    ),
    types.Tool(
        name="list_runtime_options",
        description="List available models and compute devices.",
        inputSchema={"type": "object", "properties": {}, "additionalProperties": False},
    ),
    # ── Audio / transcription ────────────────────────────────────────────────
    types.Tool(
        name="load_audio",
        description=(
            "Load an audio file as the transcription source. "
            "Set replace=true to replace a currently loaded source."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "path":    {"type": "string", "description": "Absolute path to the audio file."},
                "replace": {"type": "boolean", "default": False,
                            "description": "Replace an already-loaded source."},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="start_transcription",
        description=(
            "Start transcription of the loaded audio. "
            "Optionally override the model and compute device."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "model":  _model_schema(),
                "device": {"type": "string",
                           "description": "Device label (from list_runtime_options) or 'auto'."},
            },
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="control_transcription",
        description="Pause, resume or discard a running or paused transcription.",
        inputSchema={
            "type": "object",
            "properties": {
                "action": _action_schema("pause", "resume", "discard"),
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="get_notes",
        description=(
            "Return a bounded slice of the current transcription notes. "
            "Notes outside [start_secs, end_secs] are excluded; "
            "at most max_count notes are returned."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "start_secs": {"type": "number", "default": 0.0},
                "end_secs":   {"type": "number", "default": 1e12},
                "max_count":  {"type": "integer", "default": 500, "minimum": 1, "maximum": 10000},
            },
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="export_midi",
        description="Export the current transcription to a MIDI file.",
        inputSchema={
            "type": "object",
            "properties": {
                "path":      {"type": "string", "description": "Absolute destination path."},
                "overwrite": {"type": "boolean", "default": False},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    ),
    # ── Corrections ──────────────────────────────────────────────────────────
    types.Tool(
        name="prepare_region_retry",
        description=(
            "Start a model retry on a selected passage, optionally replacing only "
            "selected instrument groups. The replacement scope does not change "
            "inference conditioning; selected groups must be part of nonempty "
            "conditioning. Omit it for all instruments. Runs inference "
            "asynchronously; poll get_status.correction_state for 'reviewing', "
            "then call get_candidate."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "start_secs":   {"type": "number"},
                "end_secs":     {"type": "number"},
                "context_secs": {"type": "number", "default": 5.0},
                "replacement_scope": {
                    "type": "object",
                    "description": (
                        "Omit for all instruments. selected group_ids are named "
                        "IDs from list_instrument_presets.groups, the same IDs "
                        "set_instrument_groups accepts; duplicates are sorted "
                        "and deduplicated."
                    ),
                    "properties": {
                        "mode": {"type": "string", "enum": ["all", "selected"]},
                        "group_ids": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 1,
                            "description": (
                                "Named instrument-group IDs from "
                                "list_instrument_presets.groups; duplicates are "
                                "normalized."
                            ),
                        },
                    },
                    "required": ["mode"],
                    "additionalProperties": False,
                    "allOf": [
                        {
                            "if": {"properties": {"mode": {"const": "all"}},
                                   "required": ["mode"]},
                            "then": {"not": {"required": ["group_ids"]}},
                        },
                        {
                            "if": {"properties": {"mode": {"const": "selected"}},
                                   "required": ["mode"]},
                            "then": {"required": ["group_ids"]},
                        },
                    ],
                },
            },
            "required": ["start_secs", "end_secs"],
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="prepare_timing_refinement",
        description=(
            "Refine onset timing of accepted notes in a selected passage "
            "without running inference."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "start_secs":              {"type": "number"},
                "end_secs":                {"type": "number"},
                "context_secs":            {"type": "number", "default": 5.0},
                "enabled":                 {"type": "boolean", "default": False},
                "max_displacement_seconds":{"type": "number"},
                "min_confidence":          {"type": "number"},
            },
            "required": ["start_secs", "end_secs"],
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="prepare_dynamics",
        description=(
            "Estimate note velocities from the audio in a selected passage "
            "without running inference."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "start_secs":  {"type": "number"},
                "end_secs":    {"type": "number"},
                "strength":    {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "min_velocity":{"type": "integer", "minimum": 1, "maximum": 127},
                "max_velocity":{"type": "integer", "minimum": 1, "maximum": 127},
            },
            "required": ["start_secs", "end_secs"],
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="get_candidate",
        description=(
            "Return the current candidate proposal when correction_state is "
            "'reviewing'. Returns candidate_handle which must be passed to "
            "accept_candidate or reject_candidate, plus replacement_scope, "
            "scope_group_reports, ignored_by_scope_count and "
            "requires_empty_removal_confirmation for the composed candidate. "
            "Counts and reports describe the whole candidate regardless of notes "
            "pagination. If the last correction failed, returns an app error "
            "with correction_outcome/error/operation in its structured data."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "start_secs": {"type": "number", "default": 0.0},
                "end_secs":   {"type": "number", "default": 1e12},
                "max_count":  {"type": "integer", "default": 500},
            },
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="accept_candidate",
        description=(
            "Accept the current candidate, replacing the selected region. "
            "Pass the candidate_handle obtained from get_candidate."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "candidate_handle":      {"type": "integer"},
                "confirm_empty_removal": {"type": "boolean", "default": False,
                                         "description": "Second confirmation when the candidate removes every note."},
            },
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="reject_candidate",
        description="Reject the current candidate without modifying accepted notes.",
        inputSchema={"type": "object", "properties": {}, "additionalProperties": False},
    ),
    types.Tool(
        name="undo_last_correction",
        description="Undo the last accepted region correction.",
        inputSchema={"type": "object", "properties": {}, "additionalProperties": False},
    ),
    # ── Batch queue ──────────────────────────────────────────────────────────
    types.Tool(
        name="get_batch_queue",
        description="Return the current batch queue document (jobs and dispatch state).",
        inputSchema={"type": "object", "properties": {}, "additionalProperties": False},
    ),
    types.Tool(
        name="add_batch_job",
        description="Add a new job to the batch queue.",
        inputSchema={
            "type": "object",
            "properties": {
                "source_path": {"type": "string", "description": "Absolute path to the source audio file."},
                "output_dir":  {"type": "string", "description": "Absolute path to the output directory."},
                "model":       _model_schema(),
            },
            "required": ["source_path", "output_dir"],
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="update_batch_job",
        description="Update the model or output directory of a queued job.",
        inputSchema={
            "type": "object",
            "properties": {
                "job_id":     {"type": "string"},
                "model":      _model_schema(),
                "output_dir": {"type": "string"},
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="remove_batch_job",
        description="Remove a job from the batch queue (the job must not be active).",
        inputSchema={
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="control_batch",
        description=(
            "Control batch dispatch. "
            "retry_job also requires job_id."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "action": _action_schema(
                    "start", "pause", "stop_after_current",
                    "stop_queue", "cancel_current", "retry_job",
                ),
                "job_id": {"type": "string",
                           "description": "Required when action is 'retry_job'."},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name='get_instrument_settings',
        description='Read inference conditioning selection, preset/profile identity, inclusive melodic output range and current edit permissions.',
        inputSchema={'type': 'object', 'properties': {}, 'additionalProperties': False},
    ),
    types.Tool(
        name='list_instrument_presets',
        description='List existing presets and supported instrument group IDs. Presets condition inference and reset the output range; Custom preserves it.',
        inputSchema={'type': 'object', 'properties': {}, 'additionalProperties': False},
    ),
    types.Tool(
        name='select_instrument_preset',
        description='Select a preset by stable preset_id using UI guards. Group-backed presets and Automatic reset the output range.',
        inputSchema={'type': 'object', 'properties': {'preset_id': {'type': 'string'}}, 'required': ['preset_id'], 'additionalProperties': False},
    ),
    types.Tool(
        name='set_instrument_groups',
        description='Replace inference conditioning groups; empty means Automatic. Preserves output range; does not filter existing notes.',
        inputSchema={'type': 'object', 'properties': {'group_ids': {'type': 'array', 'items': {'type': 'integer'}, 'uniqueItems': True}}, 'required': ['group_ids'], 'additionalProperties': False},
    ),
    types.Tool(
        name='set_output_range',
        description='Set inclusive melodic output MIDI filter without inference. Drums are unaffected. Omitted fields retain current values; at least one is required.',
        inputSchema={'type': 'object', 'properties': {'enabled': {'type': 'boolean'}, 'minimum': {'type': 'integer', 'minimum': 0, 'maximum': 127}, 'maximum': {'type': 'integer', 'minimum': 0, 'maximum': 127}}, 'required': [], 'additionalProperties': False, 'minProperties': 1},
    ),
    types.Tool(
        name='list_instrument_profiles',
        description='List real factory/user instrument profiles with stable IDs and profile-store readability/error status. Profiles contain conditioning groups only.',
        inputSchema={'type': 'object', 'properties': {}, 'additionalProperties': False},
    ),
    types.Tool(
        name='save_instrument_profile',
        description='Save current nonempty conditioning selection as a new named user profile. Requires editable selection; preserves range. Returns effective settings and stable profile_id.',
        inputSchema={'type': 'object', 'properties': {'name': {'type': 'string', 'minLength': 1}}, 'required': ['name'], 'additionalProperties': False},
    ),
    types.Tool(
        name='recall_instrument_profile',
        description='Recall an instrument profile by stable profile_id. Requires editable selection; always preserves output range.',
        inputSchema={'type': 'object', 'properties': {'profile_id': {'type': 'string'}}, 'required': ['profile_id'], 'additionalProperties': False},
    ),
]

# Build a fast name-lookup dict.
TOOL_BY_NAME: dict[str, types.Tool] = {t.name: t for t in TOOL_DEFS}


# ── Server setup ──────────────────────────────────────────────────────────────

def build_server(socket_path: str) -> tuple[Server, NeuralNoteSocket]:
    """Create and configure the MCP Server and the socket client."""

    server = Server("neuralnote-mcp-bridge")
    sock = NeuralNoteSocket(socket_path)

    # ── list_tools ────────────────────────────────────────────────────────────

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return TOOL_DEFS

    # ── call_tool ─────────────────────────────────────────────────────────────

    @server.call_tool()
    async def call_tool(
        name: str, arguments: dict[str, Any]
    ) -> types.CallToolResult | tuple[list[types.TextContent], dict[str, Any]]:
        # The low-level SDK accepts an (content, structuredContent) tuple and,
        # when the content carries an error we signal, marks the CallToolResult
        # with isError. We raise a ToolError-like exception for transport
        # failures so the SDK sets isError=true; app-level errors from the
        # dispatcher are returned as error content with isError via exception too.
        if name not in TOOL_BY_NAME:
            raise ValueError(f"Unknown tool: {name}")

        logger.debug("call_tool: %s args=%s", name, arguments)

        try:
            response = await sock.call(name, arguments or {})
        except UncertainOutcomeError as exc:
            # The command was sent but its outcome is unknown. Surface as an MCP
            # tool error (isError=true) and state the uncertainty explicitly.
            logger.error("Uncertain outcome for tool %s: %s", name, exc)
            raise RuntimeError(f"UNCERTAIN OUTCOME: {exc}")
        except Exception as exc:
            # Pure transport failure, command not sent (or connect failed).
            logger.error("Transport error for tool %s: %s", name, exc)
            raise RuntimeError(f"Transport error: {exc}")

        # The app returned a JSON-RPC 2.0 response.
        if "result" in response:
            result = response["result"]
            structured = result if isinstance(result, dict) else {"result": result}
            return ([types.TextContent(type="text", text=json.dumps(result))], structured)

        if "error" in response:
            err = response["error"]
            msg = err.get("message", "Unknown app error")
            code = err.get("code", -1)
            # Raise so the SDK marks the CallToolResult isError=true.
            return types.CallToolResult(
                isError=True,
                content=[types.TextContent(type="text", text=f"App error ({code}): {msg}")],
                structuredContent={"error": err},
            )

        raise RuntimeError("Unexpected app response structure")

    return server, sock


# ── Main ──────────────────────────────────────────────────────────────────────

async def _run(socket_path: str) -> None:
    server, sock = build_server(socket_path)

    # Try an initial connect, but do not exit if the app is not up yet: the
    # socket client reconnects lazily on the first tool call. This keeps the MCP
    # server available for tools/list even before NeuralNote is launched, and
    # lets a dropped connection recover on the next call.
    try:
        await sock.connect()
    except Exception as exc:
        logger.warning("Initial connect to %s failed (%s); will retry on first call",
                       socket_path, exc)

    logger.info("Bridge ready with %d tools", len(TOOL_DEFS))

    try:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(
                read_stream,
                write_stream,
                server.create_initialization_options(),
            )
    finally:
        await sock.close()
        logger.info("Bridge stopped")


def main() -> None:
    if len(sys.argv) > 2:
        print("Usage: bridge.py [socket_path]", file=sys.stderr)
        sys.exit(1)

    socket_path = sys.argv[1] if len(sys.argv) == 2 else _default_socket_path()
    logger.info("NeuralNote MCP Bridge starting — socket: %s", socket_path)

    asyncio.run(_run(socket_path))


if __name__ == "__main__":
    main()
