#!/usr/bin/env python3
"""
Independent MCP-client conformance test for the NeuralNote bridge companion.

Starts a *fake* NeuralNote endpoint (a Unix socket that speaks the framed
JSON-RPC the C++ endpoint uses), launches bridge.py pointed at it, and drives
the companion with the official MCP SDK's ClientSession over stdio.

Verifies:
  - MCP initialize / protocol negotiation
  - tools/list returns the complete expected tool set with real inputSchema
  - a tool call maps arguments to the socket and wraps the result in content[]
  - an app error is surfaced through the MCP result

No NeuralNote build, no inference, no app launch. Pure protocol conformance.

Run:  python3 test_bridge_client.py
Exit: 0 on success, 1 on failure.
"""

from __future__ import annotations

import asyncio
import json
import os
import struct
import sys
import tempfile
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).resolve().parent
BRIDGE = HERE / "bridge.py"

EXPECTED_TOOLS = {
    "get_status", "list_profiles", "list_runtime_options",
    "get_instrument_settings", "list_instrument_presets", "select_instrument_preset",
            "set_instrument_groups", "set_output_range", "list_instrument_profiles",
            "save_instrument_profile", "recall_instrument_profile",
    "load_audio", "start_transcription", "control_transcription",
    "get_notes", "export_midi",
    "prepare_region_retry", "prepare_timing_refinement", "prepare_dynamics",
    "get_candidate", "accept_candidate", "reject_candidate", "undo_last_correction",
    "get_batch_queue", "add_batch_job", "update_batch_job", "remove_batch_job", "control_batch",
}

_passed = 0
_failed = 0


def check(cond: bool, name: str, detail: str = "") -> None:
    global _passed, _failed
    if cond:
        _passed += 1
        print(f"  PASS: {name}", file=sys.stderr)
    else:
        _failed += 1
        print(f"  FAIL: {name}  {detail}", file=sys.stderr)


# ── Fake NeuralNote endpoint ──────────────────────────────────────────────────

class FakeEndpoint:
    """
    A fake C++ endpoint. Accepts one client, reads framed JSON-RPC requests and
    replies with canned JSON-RPC responses keyed on the tool name.
    """

    def __init__(self, socket_path: str):
        self.socket_path = socket_path
        self.server: asyncio.AbstractServer | None = None
        self.received: list[dict] = []
        self.writers = set()
        self.errors = []
        self.next_response: dict | None = None

    async def start(self):
        self.server = await asyncio.start_unix_server(self._handle, path=self.socket_path)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self.writers.add(writer)
        try:
            while True:
                header = await reader.readexactly(4)
                (length,) = struct.unpack(">I", header)
                payload = await reader.readexactly(length)
                req = json.loads(payload.decode("utf-8"))
                self.received.append(req)

                tool = req.get("params", {}).get("name", "")
                args = req.get("params", {}).get("arguments", {})
                resp = self._respond(req.get("id"), tool, args)

                data = json.dumps(resp).encode("utf-8")
                writer.write(struct.pack(">I", len(data)) + data)
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionResetError):
            pass
        except Exception as exc:
            self.errors.append(exc)
        finally:
            self.writers.discard(writer)
            writer.close()

    def _respond(self, req_id, tool: str, args: dict) -> dict:
        if self.next_response is not None:
            response = self.next_response
            self.next_response = None
            return {"jsonrpc": "2.0", "id": req_id, **response}
        # Canned app responses, mirroring the real dispatcher's JSON-RPC shape.
        if tool == "get_status":
            return {"jsonrpc": "2.0", "id": req_id,
                    "result": {"state": "empty", "source_path": "",
                               "correction_state": "idle", "batch_dispatch": "paused"}}
        if tool == "list_profiles":
            return {"jsonrpc": "2.0", "id": req_id,
                    "result": [{"id": "small"}, {"id": "medium"}, {"id": "large"}]}
        if tool == "load_audio":
            # Echo back the arguments so we can verify arg mapping.
            return {"jsonrpc": "2.0", "id": req_id,
                    "result": {"loaded": True, "echo_path": args.get("path"),
                               "echo_replace": args.get("replace", False)}}
        if tool == "start_transcription":
            # Simulate an app-level error.
            return {"jsonrpc": "2.0", "id": req_id,
                    "error": {"code": -32000, "message": "Audio must be loaded"}}
        if tool == "malformed_marker":
            # Used by the mismatch test below (never a real tool).
            return {"jsonrpc": "2.0", "id": 123456789, "result": {"ok": True}}
        # Default OK: echo the tool name and arguments so a caller can verify the
        # exact arguments reached the socket for every tool.
        return {"jsonrpc": "2.0", "id": req_id,
                "result": {"ok": True, "echo_tool": tool, "echo_args": args}}

    async def stop(self):
        for writer in list(self.writers):
            writer.close()
            await writer.wait_closed()
        if self.server:
            self.server.close()
            await self.server.wait_closed()
        if self.errors:
            raise AssertionError(f"fake endpoint callback errors: {self.errors}")


# ── Test driver ───────────────────────────────────────────────────────────────

async def run() -> int:
    tmpdir = tempfile.mkdtemp(prefix="nn_mcp_test_")
    sock_path = os.path.join(tmpdir, "fake.sock")

    endpoint = FakeEndpoint(sock_path)
    await endpoint.start()

    print("=== MCP client conformance ===", file=sys.stderr)

    params = StdioServerParameters(
        command=sys.executable,
        args=[str(BRIDGE), sock_path],
    )

    try:
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                # 1. initialize (protocol negotiation handled by the SDK)
                init_result = await session.initialize()
                check(init_result.serverInfo.name == "neuralnote-mcp-bridge",
                      "initialize serverInfo.name",
                      str(init_result.serverInfo.name))

                # 2. tools/list returns the complete expected tool set with inputSchema
                tools_result = await session.list_tools()
                names = {t.name for t in tools_result.tools}
                check(names == EXPECTED_TOOLS, "tools/list returns the complete expected tool set",
                      f"missing={EXPECTED_TOOLS - names} extra={names - EXPECTED_TOOLS}")

                # Every tool has an object inputSchema
                all_schemas = all(
                    isinstance(t.inputSchema, dict) and t.inputSchema.get("type") == "object"
                    for t in tools_result.tools
                )
                check(all_schemas, "every tool has an object inputSchema")

                # load_audio declares a required 'path' with typed properties
                load_audio = next(t for t in tools_result.tools if t.name == "load_audio")
                props = load_audio.inputSchema.get("properties", {})
                check("path" in props and props["path"].get("type") == "string",
                      "load_audio.path is a typed string property")
                check("path" in load_audio.inputSchema.get("required", []),
                      "load_audio requires 'path'")

                # control_batch action enum is present
                control_batch = next(t for t in tools_result.tools if t.name == "control_batch")
                action = control_batch.inputSchema["properties"]["action"]
                check("retry_job" in action.get("enum", []),
                      "control_batch.action enum includes retry_job")

                # 3. call a tool, result wrapped in content[]
                res = await session.call_tool("get_status", {})
                check(len(res.content) >= 1 and res.content[0].type == "text",
                      "get_status result has text content[]")
                payload = json.loads(res.content[0].text)
                check(payload.get("state") == "empty",
                      "get_status content carries state=empty", str(payload))

                # Additive correction diagnostics are carried without turning a
                # failed correction into a failed status call.
                correction = {
                    "correction_state": "idle",
                    "correction_outcome": "failed",
                    "correction_error": "worker exploded",
                    "correction_operation": "model_retry",
                }
                endpoint.next_response = {"result": {"state": "populated", **correction}}
                res = await session.call_tool("get_status", {})
                payload = json.loads(res.content[0].text)
                check(not res.isError and all(payload.get(k) == v for k, v in correction.items())
                      and payload.get("state") == "populated",
                      "get_status passes additive correction diagnostics through")

                # A failed candidate is an MCP tool error whose structured data
                # carries the same correction diagnostics.
                failed_candidate = {
                    "code": -32000,
                    "message": "worker exploded",
                    "data": correction,
                }
                endpoint.next_response = {"error": failed_candidate}
                res = await session.call_tool("get_candidate", {})
                check(res.isError is True,
                      "failed get_candidate marks CallToolResult.isError=true")
                check(res.structuredContent == {"error": failed_candidate},
                      "failed get_candidate structured correction data passes through",
                      str(res.structuredContent))
                check("worker exploded" in res.content[0].text,
                      "failed get_candidate actionable message reaches the client")

                # 4. argument mapping — load_audio echoes the path through the socket
                res2 = await session.call_tool("load_audio", {"path": "/tmp/x.wav", "replace": True})
                echo = json.loads(res2.content[0].text)
                check(echo.get("echo_path") == "/tmp/x.wav" and echo.get("echo_replace") is True,
                      "load_audio arguments mapped to the socket", str(echo))

                # 5. app error surfaced as an MCP tool error with isError=true
                res3 = await session.call_tool("start_transcription", {})
                check(res3.isError is True,
                      "app error marks CallToolResult.isError=true")
                err_text = res3.content[0].text if res3.content else ""
                check("Audio must be loaded" in err_text,
                      "app error message reaches the client", err_text)

                # 6. argument mapping for ALL tools: send a representative set
                #    of arguments per tool and verify every one reaches the socket
                #    unchanged (the fake endpoint echoes echo_tool / echo_args).
                sample_args = {
                    "get_status": {},
                    "get_instrument_settings": {},
                    "list_instrument_presets": {},
                    "select_instrument_preset": {"preset_id": "electric_bass"},
                    "set_instrument_groups": {"group_ids": [5, 8, 36]},
                    "set_output_range": {"enabled": True, "minimum": 40, "maximum": 76},
                    "list_instrument_profiles": {},
                    "save_instrument_profile": {"name": "My band"},
                    "recall_instrument_profile": {"profile_id": "user_17"},
                    "list_profiles": {},
                    "list_runtime_options": {},
                    "load_audio": {"path": "/a/b.wav", "replace": False},
                    "start_transcription": {"model": "medium", "device": "auto"},
                    "control_transcription": {"action": "pause"},
                    "get_notes": {"start_secs": 1.0, "end_secs": 2.0, "max_count": 10},
                    "export_midi": {"path": "/a/out.mid", "overwrite": True},
                    "prepare_region_retry": {"start_secs": 1.0, "end_secs": 2.0, "context_secs": 3.0},
                    "prepare_timing_refinement": {"start_secs": 1.0, "end_secs": 2.0, "enabled": True},
                    "prepare_dynamics": {"start_secs": 1.0, "end_secs": 2.0, "strength": 0.5},
                    "get_candidate": {"start_secs": 0.0, "end_secs": 5.0, "max_count": 50},
                    "accept_candidate": {"candidate_handle": 7, "confirm_empty_removal": True},
                    "reject_candidate": {},
                    "undo_last_correction": {},
                    "get_batch_queue": {},
                    "add_batch_job": {"source_path": "/s.wav", "output_dir": "/o", "model": "large"},
                    "update_batch_job": {"job_id": "j1", "model": "small"},
                    "remove_batch_job": {"job_id": "j1"},
                    "control_batch": {"action": "retry_job", "job_id": "j1"},
                }
                for tool_name, call_args in sample_args.items():
                    before = len(endpoint.received)
                    await session.call_tool(tool_name, call_args)
                    captured = endpoint.received[before:]
                    check(len(captured) == 1 and captured[0]["params"] == {
                        "name": tool_name, "arguments": call_args},
                        f"{tool_name}: exact request arguments captured once")

                check(set(sample_args) == EXPECTED_TOOLS, "mapping samples cover exact complete tool set")
                new_tools = {
                    "get_instrument_settings", "list_instrument_presets", "select_instrument_preset",
                    "set_instrument_groups", "set_output_range", "list_instrument_profiles",
                    "save_instrument_profile", "recall_instrument_profile",
                }
                effective = {"changed": False, "settings": {"group_ids": [5, 8, 36],
                    "preset_id": "custom", "profile_id": "user_17", "profile_label": "My band",
                    "selection_editable": False, "range": {"enabled": True, "minimum": 40,
                    "maximum": 76, "inclusive": True, "editable": True, "drums_affected": False}}}
                for tool in sorted(new_tools):
                    endpoint.next_response = {"result": effective}
                    res = await session.call_tool(tool, sample_args[tool])
                    check(not res.isError and json.loads(res.content[0].text) == effective
                          and res.structuredContent == effective,
                          f"{tool}: effective result preserved including unchanged value")
                    error = {"code": -32000, "message": "Profile store locked or settings owned by active batch.",
                             "data": effective["settings"]}
                    endpoint.next_response = {"error": error}
                    res = await session.call_tool(tool, sample_args[tool])
                    check(res.isError is True and "Profile store locked" in res.content[0].text
                          and res.structuredContent == {"error": error},
                          f"{tool}: actionable error and effective settings propagate with isError")
                for tool, args in [
                    ("set_output_range", {"minimum": -1}),
                    ("set_output_range", {"maximum": 128}),
                    ("set_output_range", {"minimum": 40.5}),
                    ("set_output_range", {"enabled": 1}),
                    ("set_output_range", {}),
                    ("set_output_range", {"enabled": True, "unexpected": 1}),
                    ("set_instrument_groups", {"group_ids": [True]}),
                    ("set_instrument_groups", {}),
                    ("save_instrument_profile", {"name": 42}),
                    ("recall_instrument_profile", {}),
                    ("select_instrument_preset", {"preset_id": False}),
                ]:
                    before = len(endpoint.received)
                    res = await session.call_tool(tool, args)
                    check(res.isError and len(endpoint.received) == before,
                          f"{tool}: invalid schema blocked before native request: {args}")
                # The scoped-retry extension is schema-equivalent to the native
                # dispatcher and forwards arguments verbatim. Normalization and
                # app validation stay in C++.
                prepare_tool = next(t for t in tools_result.tools if t.name == "prepare_region_retry")
                scope_schema = prepare_tool.inputSchema["properties"]["replacement_scope"]
                check(scope_schema.get("type") == "object"
                      and scope_schema.get("additionalProperties") is False
                      and scope_schema.get("required") == ["mode"],
                      "prepare_region_retry advertises a closed replacement_scope")
                mode_schema = scope_schema["properties"]["mode"]
                ids_schema = scope_schema["properties"]["group_ids"]
                check(mode_schema.get("enum") == ["all", "selected"],
                      "replacement_scope.mode enum is all/selected")
                check(ids_schema.get("type") == "array"
                      and ids_schema.get("items", {}).get("type") == "integer"
                      and ids_schema.get("minItems") == 1
                      and "uniqueItems" not in ids_schema,
                      "replacement_scope.group_ids requires integers and normalizes duplicates")
                check(len(scope_schema.get("allOf", [])) == 2,
                      "replacement_scope conditionals bind mode to group_ids")
                check("replacement scope" in prepare_tool.description
                      and "conditioning" in prepare_tool.description,
                      "prepare_region_retry description distinguishes scope from conditioning")
                candidate_tool = next(t for t in tools_result.tools if t.name == "get_candidate")
                check(all(field in candidate_tool.description for field in (
                          "replacement_scope", "scope_group_reports",
                          "ignored_by_scope_count", "requires_empty_removal_confirmation",
                          "pagination")),
                      "get_candidate description documents the additive scope report")

                scoped_args = {
                    "start_secs": 0.5,
                    "end_secs": 2.0,
                    "context_secs": 1.0,
                    "replacement_scope": {"mode": "selected", "group_ids": [8, 0, 8]},
                }
                before = len(endpoint.received)
                await session.call_tool("prepare_region_retry", scoped_args)
                captured = endpoint.received[before:]
                check(len(captured) == 1 and captured[0]["params"] == {
                          "name": "prepare_region_retry", "arguments": scoped_args},
                      "prepare_region_retry forwards the exact selected scope, duplicates included")
                check(captured and captured[0]["params"]["arguments"]["replacement_scope"]["group_ids"] == [8, 0, 8],
                      "the Python companion never reorders or deduplicates group_ids")

                before = len(endpoint.received)
                await session.call_tool("prepare_region_retry", {
                    "start_secs": 0.5, "end_secs": 2.0,
                    "replacement_scope": {"mode": "all"}})
                captured = endpoint.received[before:]
                check(len(captured) == 1 and captured[0]["params"]["arguments"] == {
                          "start_secs": 0.5, "end_secs": 2.0,
                          "replacement_scope": {"mode": "all"}},
                      "prepare_region_retry forwards explicit all without adding group_ids")

                for args, label in [
                    ({"start_secs": 0.5, "end_secs": 2.0, "replacement_scope": None},
                     "null replacement_scope"),
                    ({"start_secs": 0.5, "end_secs": 2.0, "replacement_scope": {}},
                     "missing mode"),
                    ({"start_secs": 0.5, "end_secs": 2.0,
                      "replacement_scope": {"mode": "bogus"}}, "unknown mode"),
                    ({"start_secs": 0.5, "end_secs": 2.0,
                      "replacement_scope": {"mode": "all", "group_ids": [0]}},
                     "group_ids with all"),
                    ({"start_secs": 0.5, "end_secs": 2.0,
                      "replacement_scope": {"mode": "selected"}},
                     "selected without group_ids"),
                    ({"start_secs": 0.5, "end_secs": 2.0,
                      "replacement_scope": {"mode": "selected", "group_ids": []}},
                     "empty selected group_ids"),
                    ({"start_secs": 0.5, "end_secs": 2.0,
                      "replacement_scope": {"mode": "selected", "group_ids": [True]}},
                     "boolean group ID"),
                    ({"start_secs": 0.5, "end_secs": 2.0,
                      "replacement_scope": {"mode": "selected", "group_ids": ["0"]}},
                     "string group ID"),
                    ({"start_secs": 0.5, "end_secs": 2.0,
                      "replacement_scope": {"mode": "all", "unexpected": 1}},
                     "unknown nested scope field"),
                ]:
                    before = len(endpoint.received)
                    res = await session.call_tool("prepare_region_retry", args)
                    check(res.isError and len(endpoint.received) == before,
                          f"prepare_region_retry invalid schema blocked before native request: {label}")

                scoped_candidate = {
                    "candidate_handle": 3,
                    "note_count": 4,
                    "notes": [{"start": 1.0, "end": 1.25, "pitch": 41,
                               "amplitude": 0.55, "program": 33, "is_drum": False}],
                    "operation": "model_retry",
                    "replacement_scope": {"mode": "selected", "group_ids": [0, 8, 9]},
                    "scope_group_reports": [
                        {"group_id": 0, "group_label": "Piano", "replaceable_count": 1,
                         "removed_count": 1, "inserted_count": 0,
                         "ignored_candidate_count": 0, "would_empty": True,
                         "zero_result": False},
                        {"group_id": 4, "group_label": "Acoustic Guitar",
                         "replaceable_count": 1, "removed_count": 0,
                         "inserted_count": 0, "ignored_candidate_count": 1,
                         "would_empty": False, "zero_result": True},
                        {"group_id": 9, "group_label": "Violin", "replaceable_count": 0,
                         "removed_count": 0, "inserted_count": 0,
                         "ignored_candidate_count": 0, "would_empty": False,
                         "zero_result": True},
                    ],
                    "ignored_by_scope_count": 3,
                    "requires_empty_removal_confirmation": True,
                }
                endpoint.next_response = {"result": scoped_candidate}
                res = await session.call_tool("get_candidate", {"start_secs": 0.0, "end_secs": 1.0,
                                                                 "max_count": 1})
                check(not res.isError and res.structuredContent == scoped_candidate
                      and json.loads(res.content[0].text) == scoped_candidate,
                      "get_candidate passes scope reports and confirmation through unchanged")

                prepare_error = {
                    "code": -32000,
                    "message": "The replacement scope must be part of the conditioning groups.",
                    "data": {"correction_state": "idle"},
                }
                endpoint.next_response = {"error": prepare_error}
                res = await session.call_tool("prepare_region_retry", {
                    "start_secs": 0.5, "end_secs": 2.0,
                    "replacement_scope": {"mode": "selected", "group_ids": [9]}})
                check(res.isError is True and res.structuredContent == {"error": prepare_error}
                      and "replacement scope" in res.content[0].text,
                      "prepare_region_retry app error keeps isError and structured data")

                model_tool = next(t for t in tools_result.tools if t.name == "list_profiles")
                check("model sizes" in model_tool.description and "list_instrument_profiles" in model_tool.description,
                      "legacy list_profiles description distinguishes instrument catalog")

                # Transport failures must also carry MCP isError, independently
                # of app errors. Force the next connection attempt to fail.
                await endpoint.stop()
                for writer in list(endpoint.writers):
                    writer.close()
                    await writer.wait_closed()
                res = await session.call_tool("get_status", {})
                check(res.isError is True, "transport error marks CallToolResult.isError=true")

    finally:
        await endpoint.stop()

    print(f"\nResults: {_passed} passed, {_failed} failed\n", file=sys.stderr)
    return 0 if _failed == 0 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(run()))
