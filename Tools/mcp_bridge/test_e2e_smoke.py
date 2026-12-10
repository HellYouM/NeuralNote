#!/usr/bin/env python3
"""
End-to-end smoke test against the REAL NeuralNote standalone app.

Launches the locally built NeuralNote.app with --mcp, waits for its socket,
drives the bridge companion with the official MCP SDK, calls get_status, and
verifies a real response came back from the native endpoint. Then terminates
the app it launched.

This exercises the full path:
    MCP client → bridge.py → Unix socket → NeuralNote dispatcher → app state.

Run:  python3 test_e2e_smoke.py /abs/path/to/NeuralNote
Exit: 0 on success, 1 on failure, 2 if the app binary is missing.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from test_bridge_client import EXPECTED_TOOLS
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).resolve().parent
BRIDGE = HERE / "bridge.py"


def _socket_path() -> str:
    if sys.platform == "darwin":
        return str(Path.home() / "Library" / "NeuralNote" / "mcp_bridge.sock")
    return str(Path.home() / ".config" / "NeuralNote" / "mcp_bridge.sock")


async def run(app_path: str) -> int:
    sock_path = _socket_path()

    # Do NOT unlink a socket that a live instance may own: probe it first. If a
    # process is already listening, abort rather than clobber another launch's
    # endpoint — this test only owns resources it creates itself (the app it
    # launches below).
    if os.path.exists(sock_path):
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.settimeout(1.0)
            probe.connect(sock_path)
            probe.close()
            print(f"ERROR: a live instance already owns {sock_path}; aborting so "
                  f"this test never clobbers another launch's socket.", file=sys.stderr)
            return 2
        except OSError:
            # Not connectable → stale file left by a crashed process. The app we
            # launch will replace it; we do not unlink another owner's socket.
            probe.close()
            print(f"Note: stale socket present at {sock_path}; the launched app "
                  f"will replace it.", file=sys.stderr)

    print(f"Launching app: {app_path} --mcp", file=sys.stderr)
    app = subprocess.Popen(
        [app_path, "--mcp"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    owned_identity = None
    try:
        # Wait up to 30s for the socket to appear.
        deadline = time.time() + 30
        while time.time() < deadline:
            if os.path.exists(sock_path):
                # macOS LOCAL_PEERPID identifies the listening process, avoiding
                # startup races with another launch at the shared default path.
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                    probe.settimeout(1.0)
                    try:
                        probe.connect(sock_path)
                        if sys.platform == "darwin":
                            peer_pid = probe.getsockopt(0, 2)  # SOL_LOCAL, LOCAL_PEERPID
                            if peer_pid != app.pid:
                                print("Socket belongs to another process; aborting", file=sys.stderr)
                                return 2
                        else:
                            raise RuntimeError("Smoke ownership check currently requires macOS")
                        st = os.stat(sock_path)
                        owned_identity = (st.st_dev, st.st_ino)
                        break
                    except (ConnectionRefusedError, FileNotFoundError):
                        pass
            if app.poll() is not None:
                print(f"App exited early (code {app.returncode})", file=sys.stderr)
                return 1
            time.sleep(0.25)
        else:
            print("Socket did not appear within 30s", file=sys.stderr)
            return 1

        print(f"Socket present: {sock_path}", file=sys.stderr)

        # Drive the bridge via the real MCP client.
        params = StdioServerParameters(command=sys.executable, args=[str(BRIDGE), sock_path])
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                print(f"Discovered {len(tools.tools)} tools", file=sys.stderr)
                if {t.name for t in tools.tools} != EXPECTED_TOOLS:
                    print(f"Unexpected tool set: {[t.name for t in tools.tools]}", file=sys.stderr)
                    return 1

                res = await session.call_tool("get_status", {})
                payload = json.loads(res.content[0].text)
                print(f"get_status → {payload}", file=sys.stderr)

                # State may be restored from the user's existing session.
                st = os.stat(sock_path)
                owns_socket = (owned_identity == (st.st_dev, st.st_ino)
                               and app.poll() is None)
                ok = (owns_socket and not res.isError and payload.get("state") in
                      ("empty", "audio_loaded", "processing", "paused", "populated", "recording")
                      and "batch_dispatch" in payload)
                if ok:
                    print("E2E smoke test PASSED", file=sys.stderr)
                    return 0
                print("E2E smoke test FAILED: unexpected status payload", file=sys.stderr)
                return 1

    finally:
        # Terminate the app we launched.
        print("Terminating app", file=sys.stderr)
        app.send_signal(signal.SIGTERM)
        try:
            app.wait(timeout=10)
        except subprocess.TimeoutExpired:
            app.kill()
            app.wait(timeout=10)
        # Remove only the socket positively associated with our launched PID.
        try:
            st = os.stat(sock_path)
            if owned_identity == (st.st_dev, st.st_ino):
                os.unlink(sock_path)
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: test_e2e_smoke.py /abs/path/to/NeuralNote", file=sys.stderr)
        sys.exit(2)
    app = sys.argv[1]
    if not os.path.exists(app):
        print(f"App binary not found: {app}", file=sys.stderr)
        sys.exit(2)
    sys.exit(asyncio.run(run(app)))
