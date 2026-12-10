#!/usr/bin/env python3
"""Bounded SDK checks against an isolated standalone and real-processor note fixture.

macOS only. Uses CFFIXED_USER_HOME/HOME for private app/profile/queue storage;
never connects to the user's running endpoint. No inference or .nnstate APIs.
The fixture executable is McpBridgeTests --settings-fixture, not a mock endpoint.
All temporary app/profile/MIDI files are removed; optional JSON evidence survives.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from test_bridge_client import EXPECTED_TOOLS

HERE = Path(__file__).resolve().parent


@asynccontextmanager
async def client(path):
    params = StdioServerParameters(command=sys.executable, args=[str(HERE / "bridge.py"), str(path)])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


async def call(session, name, arguments=None, error=False):
    result = await session.call_tool(name, arguments or {})
    assert bool(result.isError) == error, (name, result)
    return result.structuredContent if error else json.loads(result.content[0].text)


async def wait_for(predicate, process, seconds=30):
    async with asyncio.timeout(seconds):
        while not predicate():
            assert process.poll() is None, f"Process exited {process.returncode}"
            await asyncio.sleep(0.05)


def verify_owner(path, process):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.settimeout(1)
        probe.connect(str(path))
        assert probe.getsockopt(0, 2) == process.pid, "Endpoint must belong to our isolated process"


def stop_process(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def midi_events(path):
    """Read channel events with absolute ticks and track identity (stdlib only)."""
    data = path.read_bytes()
    assert data[:4] == b"MThd"
    header_len = int.from_bytes(data[4:8], "big")
    _, track_count, division = struct.unpack(">HHH", data[8:14])
    offset = 8 + header_len
    events = []
    for track in range(track_count):
        assert data[offset:offset + 4] == b"MTrk"
        length = int.from_bytes(data[offset + 4:offset + 8], "big")
        chunk = data[offset + 8:offset + 8 + length]
        offset += 8 + length
        pos = ticks = running = 0

        def vlq():
            nonlocal pos
            value = 0
            while True:
                byte = chunk[pos]
                pos += 1
                value = value * 128 + (byte & 127)
                if byte < 128:
                    return value

        while pos < len(chunk):
            ticks += vlq()
            if chunk[pos] >= 128:
                status = chunk[pos]
                pos += 1
            else:
                status = running
            if status == 0xff:
                pos += 1  # meta type
                count = vlq()
                pos += count
                continue
            if status in (0xf0, 0xf7):
                count = vlq()
                pos += count
                continue
            running = status
            count = 1 if status & 0xf0 in (0xc0, 0xd0) else 2
            payload = tuple(chunk[pos:pos + count])
            pos += count
            events.append((track, ticks, status, payload))
    return division, events


async def run(args):
    assert sys.platform == "darwin", "Isolation and listener ownership checks currently require macOS"
    evidence = {"inference_run": False, "session_restore_tested": False, "checks": []}
    with tempfile.TemporaryDirectory(prefix="nnset_", dir="/tmp") as tmp:
        root = Path(tmp)
        home = root / "home"
        home.mkdir()
        env = dict(os.environ, HOME=str(home), CFFIXED_USER_HOME=str(home))
        endpoint = home / "Library/NeuralNote/mcp_bridge.sock"
        # Probe short, private socket only; user's default endpoint is untouched.
        with (root / "standalone.log").open("w") as log:
            process = subprocess.Popen([str(args.app.resolve()), "--mcp"], env=env, stdout=log, stderr=log)
            try:
                await wait_for(endpoint.exists, process)
                verify_owner(endpoint, process)
                async with client(endpoint) as session:
                    tools = await session.list_tools()
                    assert {t.name for t in tools.tools} == EXPECTED_TOOLS
                    initial = await call(session, "get_instrument_settings")
                    assert initial["selection_editable"]
                    assert (await call(session, "get_status"))["state"] == "empty"
                    presets = await call(session, "list_instrument_presets")
                    assert {p["id"] for p in presets["presets"]} >= {"automatic", "electric_bass", "drums", "custom"}
                    result = await call(session, "select_instrument_preset", {"preset_id": "electric_bass"})
                    assert result["changed"] and result["settings"]["group_ids"] == [8]
                    result = await call(session, "set_instrument_groups", {"group_ids": [36, 8, 5]})
                    assert result["settings"]["group_ids"] == [5, 8, 36]
                    result = await call(session, "set_output_range", {"enabled": True, "minimum": 40, "maximum": 72})
                    expected_range = result["settings"]["range"]
                    assert expected_range["minimum"] == 40 and expected_range["maximum"] == 72
                    saved = await call(session, "save_instrument_profile", {"name": "Isolated MCP test"})
                    profile_id = saved["profile_id"]
                    catalog = await call(session, "list_instrument_profiles")
                    assert catalog["store_readable"] and any(p["id"] == profile_id and not p["factory"] for p in catalog["profiles"])
                    store_path = home / "Library/NeuralNote/instrument_profiles.json"
                    assert store_path.exists(), "Profile must be stored only in the isolated home"
                    await call(session, "set_instrument_groups", {"group_ids": [0]})
                    recalled = await call(session, "recall_instrument_profile", {"profile_id": profile_id})
                    assert recalled["settings"]["group_ids"] == [5, 8, 36]
                    assert recalled["settings"]["range"] == expected_range
                    assert (await call(session, "get_instrument_settings")) == recalled["settings"]
                    assert not (await call(session, "recall_instrument_profile", {"profile_id": profile_id}))["changed"]
                    factory = next(p for p in catalog["profiles"] if p["factory"])
                    assert (await call(session, "recall_instrument_profile", {"profile_id": factory["id"]}))["settings"]["range"] == expected_range
                    await call(session, "select_instrument_preset", {"preset_id": "automatic"})
                    assert await call(session, "get_instrument_settings") == initial, "Restore standalone settings before termination"
                    evidence["checks"].append("isolated standalone: full catalog, settings read/change/readback, preset/groups, profile save/factory-user recall, range preservation, settings restored")
                    evidence["standalone_profile_id"] = profile_id
                    evidence["discovered_tools"] = sorted(EXPECTED_TOOLS)
            finally:
                stop_process(process)
            if process.returncode not in (0, -15):
                print((root / "standalone.log").read_text()[-3000:], file=sys.stderr)

        # Test-only endpoint owns a real processor and installs known raw notes on a file marker.
        fixture = root / "fixture"
        fixture.mkdir()
        with (root / "fixture.log").open("w") as log:
            process = subprocess.Popen([str(args.fixture.resolve()), "--settings-fixture", str(fixture)], env=env, stdout=log, stderr=log)
            try:
                await wait_for((fixture / "ready").exists, process)
                fixture_socket = fixture / "fixture.sock"
                verify_owner(fixture_socket, process)
                # Compare the native typed extension schemas with those advertised by the SDK.
                # The native initialize response is internal JSON-RPC (not an MCP handshake).
                reader, writer = await asyncio.open_unix_connection(str(fixture_socket))
                request = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).encode()
                writer.write(struct.pack(">I", len(request)) + request)
                await writer.drain()
                length, = struct.unpack(">I", await reader.readexactly(4))
                native_tools = json.loads(await reader.readexactly(length))["result"]["capabilities"]["tools"]
                writer.close()
                await writer.wait_closed()
                async with client(fixture_socket) as session:
                    tools = await session.list_tools()
                    assert set(native_tools) == EXPECTED_TOOLS
                    for tool in tools.tools:
                        if tool.name in {"get_instrument_settings", "list_instrument_presets", "select_instrument_preset", "set_instrument_groups", "set_output_range", "list_instrument_profiles", "save_instrument_profile", "recall_instrument_profile"}:
                            assert native_tools[tool.name]["inputSchema"] == tool.inputSchema, tool.name
                    (fixture / "populate").touch()
                    await wait_for((fixture / "populated").exists, process)
                    initial_settings = await call(session, "get_instrument_settings")
                    assert not initial_settings["selection_editable"] and initial_settings["range"]["editable"]
                    notes = await call(session, "get_notes")
                    assert notes["total_count"] == 4
                    baseline = fixture / "baseline.mid"
                    filtered = fixture / "filtered.mid"
                    recovered = fixture / "recovered.mid"
                    await call(session, "export_midi", {"path": str(baseline)})
                    result = await call(session, "set_output_range", {"enabled": True, "minimum": 60, "maximum": 60})
                    assert result["changed"]
                    cropped = await call(session, "get_notes")
                    assert {(n["pitch"], n["program"]) for n in cropped["notes"]} == {(60, 0), (38, 128)}
                    assert all(n in notes["notes"] for n in cropped["notes"]), "Survivor timing and amplitudes must be identical"
                    await call(session, "export_midi", {"path": str(filtered)})
                    division, all_events = midi_events(baseline)
                    filtered_division, crop_events = midi_events(filtered)
                    assert division == filtered_division
                    all_ons = [e for e in all_events if e[2] & 0xf0 == 0x90 and e[3][1] > 0]
                    crop_ons = [e for e in crop_events if e[2] & 0xf0 == 0x90 and e[3][1] > 0]
                    assert len(all_ons) == 4 and len(crop_ons) == 2
                    assert {e[3][0] for e in crop_ons} == {60, 38}
                    # Track/channel indices may compact when an entire instrument disappears.
                    # Compare absolute ticks, pitch, velocity and drum channel treatment.
                    crop_notes = [e for e in crop_events if e[2] & 0xf0 in (0x80, 0x90)]
                    all_notes = [e for e in all_events if e[2] & 0xf0 in (0x80, 0x90)]
                    for _, tick, status, payload in crop_notes:
                        assert any(t == tick and p == payload and s & 0xf0 == status & 0xf0
                                   for _, t, s, p in all_notes)
                        assert (status & 15 == 9) == (payload[0] == 38)
                    for tool, arguments in [
                        ("set_instrument_groups", {"group_ids": []}),
                        ("select_instrument_preset", {"preset_id": "automatic"}),
                        ("save_instrument_profile", {"name": "locked"}),
                        ("recall_instrument_profile", {"profile_id": "user_1"}),
                    ]:
                        error = await call(session, tool, arguments, error=True)
                        assert error["error"]["code"] == -32000
                        assert error["error"]["data"]["selection_editable"] is False
                    assert not (await call(session, "set_output_range", {"enabled": True}))["changed"]
                    # Full settings restoration includes bounds, even while disabled.
                    await call(session, "set_output_range", {"enabled": False, "minimum": 0, "maximum": 127})
                    assert await call(session, "get_instrument_settings") == initial_settings
                    assert await call(session, "get_notes") == notes
                    await call(session, "export_midi", {"path": str(recovered)})
                    assert baseline.read_bytes() == recovered.read_bytes()
                    evidence["checks"].append("real processor endpoint + SDK: native/companion schema equality; singleton inclusive filtering; drums retained; timing/velocities unchanged; locked selection errors; no-op success; full settings/note/MIDI recovery")
                    evidence["note_counts"] = [notes["total_count"], cropped["total_count"], notes["total_count"]]
                    evidence["midi_recovery_byte_identical"] = True
                    evidence["baseline_note_on_velocities"] = [e[3][1] for e in all_ons]
                    evidence["midi_export_ticks_per_quarter"] = division
                    (fixture / "stop").touch()
            finally:
                stop_process(process)
    evidence["temporary_home_profiles_exports_removed"] = True
    evidence["user_app_state_touched"] = False
    if args.evidence:
        args.evidence.parent.mkdir(parents=True, exist_ok=True)
        args.evidence.write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--evidence", type=Path)
    asyncio.run(run(parser.parse_args()))
