#!/usr/bin/env python3
"""
Focused regression tests for the NeuralNote socket client robustness fixes.

These drive bridge.NeuralNoteSocket directly against small, controllable fake
endpoints so each failure mode is deterministic and no inference is involved:

  1. response-ID mismatch           → UncertainOutcomeError, connection invalidated
  2. timeout, then a later call     → first UncertainOutcomeError, second reconnects & succeeds
  3. disconnect, then reconnect     → UncertainOutcomeError, next call reconnects & succeeds
  4. malformed (non-JSON) response  → UncertainOutcomeError
  5. partial frame then disconnect  → UncertainOutcomeError (connection closed mid-read)
  6. overall deadline bounds a stalled server (short OVERALL_DEADLINE override)

Run:  python3 test_bridge_robustness.py
Exit: 0 on success, 1 on failure.
"""

from __future__ import annotations

import asyncio
import json
import os
import struct
import sys
import tempfile

import bridge  # the module under test
from bridge import NeuralNoteSocket, UncertainOutcomeError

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


# ── Controllable fake endpoints ───────────────────────────────────────────────

async def _read_one_request(reader):
    header = await reader.readexactly(4)
    (length,) = struct.unpack(">I", header)
    payload = await reader.readexactly(length)
    return json.loads(payload.decode("utf-8"))


def _frame(obj: dict) -> bytes:
    data = json.dumps(obj).encode("utf-8")
    return struct.pack(">I", len(data)) + data


class FakeServer:
    """Starts a Unix server with a per-connection handler coroutine."""

    def __init__(self, path, handler):
        self.path = path
        self.handler = handler
        self.server = None
        self.tasks = set()
        self.errors = []

    async def __aenter__(self):
        self.server = await asyncio.start_unix_server(self._handle, path=self.path)
        return self

    async def _handle(self, reader, writer):
        task = asyncio.current_task()
        self.tasks.add(task)
        try:
            await self.handler(reader, writer)
        except (ConnectionResetError, BrokenPipeError):
            # Expected when a timeout test deliberately closes its client.
            pass
        except Exception as exc:
            self.errors.append(exc)
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionResetError, BrokenPipeError):
                pass
            self.tasks.discard(task)

    async def __aexit__(self, *exc):
        self.server.close()
        await self.server.wait_closed()
        tasks = list(self.tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self.errors:
            raise AssertionError(f"fake-server callback errors: {self.errors}")


async def _tmp_sock() -> str:
    d = tempfile.mkdtemp(prefix="nn_robust_")
    return os.path.join(d, "s.sock")


# ── 1. Response-ID mismatch ───────────────────────────────────────────────────

async def test_id_mismatch():
    print("\n=== response-id mismatch ===", file=sys.stderr)
    path = await _tmp_sock()

    async def handler(reader, writer):
        await _read_one_request(reader)
        # Reply with a deliberately wrong id.
        writer.write(_frame({"jsonrpc": "2.0", "id": 999999, "result": {"ok": True}}))
        await writer.drain()

    async with FakeServer(path, handler):
        sock = NeuralNoteSocket(path)
        raised = False
        try:
            await sock.call("get_status", {})
        except UncertainOutcomeError:
            raised = True
        check(raised, "id mismatch raises UncertainOutcomeError")
        # Connection must be invalidated after the mismatch.
        check(sock._reader is None and sock._writer is None,
              "connection invalidated after id mismatch")
        await sock.close()


# ── 2. Timeout, then a later call reconnects and succeeds ─────────────────────

async def test_timeout_then_next_call():
    print("\n=== timeout then next call ===", file=sys.stderr)
    path = await _tmp_sock()

    state = {"first": True, "requests": []}

    async def handler(reader, writer):
        req = await _read_one_request(reader)
        state["requests"].append(req["params"]["name"])
        if state["first"]:
            state["first"] = False
            # Never reply → the client times out. Hold the connection open a bit.
            await asyncio.sleep(2.0)
            return
        # Second connection: reply correctly.
        writer.write(_frame({"jsonrpc": "2.0", "id": req["id"], "result": {"ok": True}}))
        await writer.drain()

    async with FakeServer(path, handler):
        sock = NeuralNoteSocket(path)
        # Shrink the deadline so the first call times out quickly.
        saved = bridge.OVERALL_DEADLINE
        bridge.OVERALL_DEADLINE = 0.5
        try:
            raised = False
            try:
                await sock.call("start_transcription", {})
            except UncertainOutcomeError:
                raised = True
            check(raised, "no-reply times out as UncertainOutcomeError")

            # A subsequent call reconnects (new connection) and succeeds.
            bridge.OVERALL_DEADLINE = 5.0
            resp = await sock.call("get_status", {})
            check(resp.get("result", {}).get("ok") is True,
                  "subsequent call reconnects and succeeds")
            check(state["requests"] == ["start_transcription", "get_status"],
                  "timed-out modifying command is never replayed")
        finally:
            bridge.OVERALL_DEADLINE = saved
            await sock.close()


# ── 3. Disconnect, then reconnect ─────────────────────────────────────────────

async def test_disconnect_then_reconnect():
    print("\n=== disconnect then reconnect ===", file=sys.stderr)
    path = await _tmp_sock()

    state = {"first": True}

    async def handler(reader, writer):
        await _read_one_request(reader)
        if state["first"]:
            state["first"] = False
            # Close immediately without replying → client sees EOF mid-exchange.
            writer.close()
            return
        req_id_resp = {"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}
        # Re-read the id to echo it correctly on the healthy connection.
        writer.write(_frame(req_id_resp))
        await writer.drain()

    # The second handler invocation needs the right id, so use a fresh handler
    # that echoes. Simplest: track and reply with the request id.
    async def handler2(reader, writer):
        req = await _read_one_request(reader)
        if state["first"]:
            state["first"] = False
            writer.close()
            return
        writer.write(_frame({"jsonrpc": "2.0", "id": req["id"], "result": {"ok": True}}))
        await writer.drain()

    async with FakeServer(path, handler2):
        sock = NeuralNoteSocket(path)
        raised = False
        try:
            await sock.call("get_status", {})
        except UncertainOutcomeError:
            raised = True
        check(raised, "disconnect mid-exchange raises UncertainOutcomeError")
        check(sock._reader is None and sock._writer is None,
              "connection invalidated after disconnect")

        resp = await sock.call("get_status", {})
        check(resp.get("result", {}).get("ok") is True,
              "next call reconnects and succeeds")
        await sock.close()


# ── 4. Malformed (non-JSON) response ──────────────────────────────────────────

async def test_malformed_response():
    print("\n=== malformed response ===", file=sys.stderr)
    path = await _tmp_sock()

    async def handler(reader, writer):
        await _read_one_request(reader)
        # Correctly framed length, but the payload is not JSON.
        bad = b"this is not json"
        writer.write(struct.pack(">I", len(bad)) + bad)
        await writer.drain()

    async with FakeServer(path, handler):
        sock = NeuralNoteSocket(path)
        raised = False
        try:
            await sock.call("get_status", {})
        except UncertainOutcomeError:
            raised = True
        check(raised, "malformed JSON raises UncertainOutcomeError")
        await sock.close()


# ── 5. Partial frame then disconnect ──────────────────────────────────────────

async def test_partial_frame():
    print("\n=== partial frame then disconnect ===", file=sys.stderr)
    path = await _tmp_sock()

    async def handler(reader, writer):
        await _read_one_request(reader)
        # Announce a 100-byte payload but send only 10 bytes, then close.
        writer.write(struct.pack(">I", 100) + b"0123456789")
        await writer.drain()
        writer.close()

    async with FakeServer(path, handler):
        sock = NeuralNoteSocket(path)
        raised = False
        try:
            await sock.call("get_status", {})
        except UncertainOutcomeError:
            raised = True
        check(raised, "truncated payload raises UncertainOutcomeError")
        await sock.close()


# ── 6. Overall deadline bounds a stalled server ───────────────────────────────

async def test_overall_deadline():
    print("\n=== overall deadline bounds a stalled server ===", file=sys.stderr)
    path = await _tmp_sock()

    async def handler(reader, writer):
        await _read_one_request(reader)
        # Dribble one byte well within each poll tick but never finish the frame:
        # the OVERALL_DEADLINE must still fire.
        writer.write(struct.pack(">I", 50))  # header says 50-byte payload
        await writer.drain()
        for _ in range(100):
            writer.write(b"x")
            await writer.drain()
            await asyncio.sleep(0.05)

    async with FakeServer(path, handler):
        sock = NeuralNoteSocket(path)
        saved = bridge.OVERALL_DEADLINE
        bridge.OVERALL_DEADLINE = 0.5
        try:
            loop = asyncio.get_running_loop()
            t0 = loop.time()
            raised = False
            try:
                await sock.call("get_status", {})
            except UncertainOutcomeError:
                raised = True
            elapsed = loop.time() - t0
            check(raised, "stalled dribble raises UncertainOutcomeError")
            check(elapsed < 3.0, f"overall deadline bounded the wait (elapsed={elapsed:.2f}s)")
        finally:
            bridge.OVERALL_DEADLINE = saved
            await sock.close()


async def test_failed_drain():
    class Writer:
        writes = 0
        def write(self, data):
            self.writes += 1
        async def drain(self):
            raise ConnectionResetError("drain failed after write")
        def close(self):
            pass
    sock = NeuralNoteSocket("unused")
    writer = Writer()
    sock._writer = writer
    sock._reader = asyncio.StreamReader()
    try:
        await sock.call("start_transcription", {})
        check(False, "failed drain reports uncertain outcome")
    except UncertainOutcomeError:
        check(writer.writes == 1 and sock._writer is None,
              "failed drain reports uncertain outcome, invalidates, never replays")


async def run() -> int:
    print("=== Socket client robustness ===", file=sys.stderr)
    await test_failed_drain()
    await test_id_mismatch()
    await test_timeout_then_next_call()
    await test_disconnect_then_reconnect()
    await test_malformed_response()
    await test_partial_frame()
    await test_overall_deadline()
    print(f"\nResults: {_passed} passed, {_failed} failed\n", file=sys.stderr)
    return 0 if _failed == 0 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(run()))
