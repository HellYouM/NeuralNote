# NeuralNote MCP Bridge

Exposes the NeuralNote standalone app as an MCP (Model Context Protocol) server,
so an MCP client such as Codex can call its transcription, correction and batch
tools.

## Architecture

```
Codex (MCP client)
        │  MCP JSON-RPC over stdio   (official mcp SDK)
        ▼
    bridge.py        (Tools/mcp_bridge/bridge.py)
        │  length-framed JSON-RPC over a Unix domain socket
        ▼
NeuralNote.app       (Standalone, launched with --mcp)
        │  dispatched on the JUCE message thread
        ▼
 existing app methods (SourceAudioManager, TranscriptionManager,
                        RegionRetryController, BatchQueueController, …)
```

## Dependencies

- **Python 3.10+**
- **`mcp==1.29.1`** — the official Python MCP SDK (see `requirements.txt`).

Install (only if not already present):

```bash
pip install -r Tools/mcp_bridge/requirements.txt
# or:  pip install mcp==1.29.1
```

Check whether it is already installed:

```bash
python3 -c "import importlib.metadata as m; print(m.version('mcp'))"
```

## Socket path

The C++ endpoint uses JUCE `File::userApplicationDataDirectory + "/NeuralNote"`.
On macOS JUCE resolves that to `~/Library` (NOT `~/Library/Application Support`
— see `ThirdParty/JUCE/.../juce_Files_mac.mm`), so:

- **macOS**: `~/Library/NeuralNote/mcp_bridge.sock`
- **Linux**: `~/.config/NeuralNote/mcp_bridge.sock`

The companion computes the identical path, so no configuration is needed in the
common case. A different path may be passed as the first CLI argument.

## Building the app (plugin copy disabled)

```bash
cd NeuralNote
cmake -B build-dev -DNEURALNOTE_COPY_PLUGIN_AFTER_BUILD=OFF
cmake --build build-dev --target NeuralNote_Standalone
```

## Enabling the bridge in the app

The bridge endpoint is **disabled by default**. Launch the standalone with the
`--mcp` flag:

```bash
build-dev/NeuralNote_artefacts/Release/Standalone/NeuralNote.app/Contents/MacOS/NeuralNote --mcp
```

On start the app logs the socket path to
`~/Library/NeuralNote/logs/NeuralNote.log`:

```
[Info] MCP bridge enabled on /path/to/user-directory/Library/NeuralNote/mcp_bridge.sock
```

Only one app instance can own the socket at a time; a second `--mcp` launch
refuses the occupied endpoint and leaves the live listener untouched.

## Launching the companion manually

```bash
# Default platform socket path:
python3 Tools/mcp_bridge/bridge.py

# Explicit socket path:
python3 Tools/mcp_bridge/bridge.py /path/to/user-directory/Library/NeuralNote/mcp_bridge.sock
```

stdout carries MCP protocol messages only; all logs go to stderr.

## Configuring Codex

Codex reads `~/.codex/config.toml` and uses a `[mcp_servers.<name>]` table
(see [official OpenAI documentation](https://developers.openai.com/codex/mcp)). Add:

```toml
[mcp_servers.neuralnote]
command = "/path/to/python3"
args = ["/path/to/NeuralNote/Tools/mcp_bridge/bridge.py"]
```

Replace the placeholder paths with your checkout and an interpreter with the MCP SDK installed.
No working directory is required: the script resolves its own directory. Optionally pass the
socket path explicitly:

```toml
[mcp_servers.neuralnote]
command = "/path/to/python3"
args = [
  "/path/to/NeuralNote/Tools/mcp_bridge/bridge.py",
  "/path/to/user-directory/Library/NeuralNote/mcp_bridge.sock",
]
```

Connection order:
1. Build the standalone.
2. Launch it with `--mcp`.
3. Start Codex — it spawns `bridge.py`, which connects to the running app.

## Tools (28; original 20 retained)

| Tool | Description |
|------|-------------|
| `get_status` | App state, loaded source, progress, correction diagnostics and batch state |
| `list_profiles` | Legacy model-size catalog (small / medium / large); use `list_instrument_profiles` for saved selections |
| `list_runtime_options` | Available models and compute devices |
| `load_audio` | Load an audio file (`path`, optional `replace`) |
| `start_transcription` | Start transcription (optional `model`, `device`) |
| `control_transcription` | `action`: pause / resume / discard |
| `get_notes` | Notes in a time range (`start_secs`, `end_secs`, `max_count`) |
| `export_midi` | Export to MIDI (`path`, optional `overwrite`) |
| `prepare_region_retry` | Start a model retry (`start_secs`, `end_secs`, optional `context_secs`) with optional `replacement_scope` (`all` or `selected` `group_ids`) |
| `prepare_timing_refinement` | Refine onset timing on a passage |
| `prepare_dynamics` | Estimate dynamics on a passage |
| `get_candidate` | Read the current candidate (`candidate_handle`, notes, replacement scope and per-group reports); a failed correction returns `-32000` with structured diagnostics |
| `accept_candidate` | Accept the candidate (`candidate_handle`) |
| `reject_candidate` | Reject the candidate |
| `undo_last_correction` | Undo the last accepted correction |
| `get_batch_queue` | Read the batch queue document |
| `add_batch_job` | Add a job (`source_path`, `output_dir`, optional `model`) |
| `update_batch_job` | Update a queued job (`job_id`, optional `model`, `output_dir`) |
| `remove_batch_job` | Remove a queued job (`job_id`) |
| `control_batch` | `action`: start / pause / stop_after_current / stop_queue / cancel_current / retry_job |
| `get_instrument_settings` | Current conditioning `group_ids`, preset/profile identity, range and edit permissions |
| `list_instrument_presets` | Existing presets plus all supported group IDs, labels and MIDI programs |
| `select_instrument_preset` | Select `preset_id`; group-backed presets and Automatic reset the range |
| `set_instrument_groups` | Replace `group_ids` (integer array); empty means Automatic; preserves range |
| `set_output_range` | Set optional `enabled`, `minimum`, `maximum`; at least one field required |
| `list_instrument_profiles` | Real factory/user profiles, stable IDs, group IDs and profile-store health |
| `save_instrument_profile` | Save current nonempty selection under `name`; returns a new stable `profile_id` |
| `recall_instrument_profile` | Recall by `profile_id`; preserves the output range exactly |

Each tool advertises a typed `inputSchema` (properties, required fields, enums),
so the client has usable argument schemas.

## Instrument settings contract

Selection is inference conditioning and decoder restriction, not an output filter.
It is editable in `empty`, `recording` and `audio_loaded`, with no active worker or
active batch job. The UI and MCP share the same current permission check; menu
callbacks also recheck it before applying a change. Presets use
`InstrumentPresetState::tryApplyPreset`; manual groups use the guarded canonical
selection helper. Group IDs come from `list_instrument_presets`, not MIDI program
numbers. Manual edits clear stale profile identity and retain the range.

The melodic range uses inclusive integer MIDI bounds **0–127**, with minimum <=
maximum. Omitted fields retain their current values. The setter accepts an atomic
toggle/bounds update and can remember bounds while disabled; the UI's individual
bounds fields are enabled only while the range is on. Range edits are also allowed
on finished transcriptions, using the existing `refreshPostProcessing()` path so
inspection and MIDI export update immediately. Processing, paused, active-worker,
active-batch and drums-only restrictions return errors. Drums are never cropped;
raw notes, elapsed timing, amplitudes and instrument grouping are preserved.

Mutation results contain `{ "changed": boolean, "settings": { ... } }`.
`changed: false` is a successful request that already had the effective value.
A refused operation is an MCP `isError: true`, even for a requested no-op.
Native errors include current effective settings in `error.data`; the companion
preserves the full error under `structuredContent.error` and an actionable text
message. Settings report `selection_editable`, `profile_save_editable`,
`batch_owned`, selection/range restriction text, `range.editable` and
`range.bounds_editable_in_ui`.

Profiles reuse `InstrumentProfile` and the existing `InstrumentProfileStore`.
The catalog contains factory profiles first, followed by user profiles. A failed
store read returns the available factory catalog with `store_readable: false`
and `store_error`; it does not silently claim there are no saved profiles.
A user-profile recall that cannot read storage reports a store error. Factory
recall remains available. Saves use the existing bounded interprocess lock,
serialized read-modify-write and atomic replacement, and update identity only
after successful storage. An explicit save over corrupt storage first preserves
the existing corrupt-file backup. Profile names follow the app's normalization;
recall never changes range. Rename/delete are outside this extension.

**Session save/load/restore remains deferred.** There are no `.nnstate` bridge
tools or session restore checks in this extension, which does **not** complete
the full Phase 1 persistence/restore acceptance test.

## Tests

```bash
# Native dispatcher + endpoint boundary tests (C++):
cmake -B build-dev -DNEURALNOTE_COPY_PLUGIN_AFTER_BUILD=OFF -DBUILD_UNIT_TESTS=ON
cmake --build build-dev --target McpBridgeTests
./build-dev/Tests/McpBridgeTests_artefacts/Release/McpBridgeTests

# Fresh-process GPU enumeration/shutdown regression (no inference):
./build-dev/Tests/McpBridgeTests_artefacts/Release/McpBridgeTests --device-listing-shutdown

# Companion MCP-conformance test with a real MCP client + fake endpoint:
python3 Tools/mcp_bridge/test_bridge_client.py

# Socket transport regressions (fake endpoints, no inference):
python3 Tools/mcp_bridge/test_bridge_robustness.py

# Optional status-only smoke for a standalone session you control:
python3 Tools/mcp_bridge/test_e2e_smoke.py \
    build-dev/NeuralNote_artefacts/Release/Standalone/NeuralNote.app/Contents/MacOS/NeuralNote
```

The native MCP test binary creates and removes a private `/tmp/nn-mcp-tests-*`
data directory automatically, including its default socket, queue, profiles,
settings and logs. This is enabled only for the `McpBridgeTests` target; production
app paths are unchanged. It can run while the standalone owns its normal MCP
socket. Environment-only home overrides are not required for this native suite.
The `--settings-fixture` mode also uses private default storage in addition to
the explicit fixture socket/profile paths supplied by its caller. This isolation
does not change the separate production-app smoke script's setup requirements.

The shutdown regression starts background device enumeration and immediately
tears down JUCE. It checks that enumeration has completed before shutdown returns.
Waiting only in a C++ static future destructor allowed backend static teardown
to race with enumeration; a JUCE shutdown owner now waits earlier.

## Instrument-scoped retry through MCP

`prepare_region_retry` keeps its historical behavior when `replacement_scope` is
omitted: every instrument not protected by the selected interval is replaced, and
the current conditioning order is passed to the manager unchanged. An explicit
`{"mode":"all"}` is equivalent and must omit `group_ids`. An explicit
`{"mode":"selected","group_ids":[...]}` uses the named group IDs advertised by
`list_instrument_presets.groups`, the same IDs `set_instrument_groups` accepts.
Duplicates are sorted and deduplicated by `RegionRetry::ReplacementScope`; the
companion forwards them verbatim and never normalizes them in Python.

The replacement scope is separate from inference conditioning. Empty conditioning
permits any valid selected scope; nonempty conditioning requires every selected
group to be present, and the manager refuses a mismatch with `-32000`. Null,
non-object or unknown-shaped scopes, missing/unknown modes, non-array or empty
`group_ids`, unsupported IDs and IDs supplied with `mode: all` are `-32602`
before the manager is called. No invalid scope is silently treated as `all`.

While reviewing, `get_candidate` keeps its existing fields and adds:
`replacement_scope`, `scope_group_reports` (one entry per named in-scope group,
plus named out-of-scope groups that own protected notes or ignored candidates),
`ignored_by_scope_count` and `requires_empty_removal_confirmation`. Each report has
`group_id`, `group_label`, `replaceable_count`, `removed_count`, `inserted_count`,
`ignored_candidate_count`, `would_empty` and `zero_result`. These counts and
reports describe the whole candidate even when `get_candidate` paginates `notes`.
Out-of-scope notes and candidate notes for unnamed programs are counted as
ignored, never invented into a report.

`accept_candidate` still requires `confirm_empty_removal: true` when any in-scope
group would lose all its notes in the selection. The existing one-level undo,
accepted-note, preview, MIDI-export and source/range staleness behavior is
unchanged.

## Notes

- Standalone only. The VST3 / AU formats expose no IPC endpoint.
- Socket writes happen on the app's IO thread, never the message or audio
  thread; the message thread only enqueues bytes (non-blocking).
- Long-running operations (transcription, region retry) start asynchronously —
  poll `get_status` for progress, `correction_state`, `correction_outcome`,
  `correction_error` and `correction_operation`.
- After write initiation, timeout/disconnect/malformed or mismatched responses
  report an uncertain outcome and invalidate the connection. The next explicit
  call reconnects; the failed command is never replayed. Inspect status and the
  relevant candidate/queue state before deciding whether to retry a mutation.
- Python bounds send/receive to 60 seconds overall, with at most 30 seconds per
  I/O await. Native framing uses a shared 60-second header/payload deadline and
  a persistent 60-second outbox deadline, checked within the 500 ms poll interval.
- Queued app calls are discarded after their connection is observed disconnected
  or the endpoint shuts down. Re-enable creates a new lifetime token. A command
  already executing may finish, which is why a lost response remains uncertain.
- Socket files are mode 0600. Shutdown removes only the recorded device/inode;
  the smoke test checks the listener PID on macOS before claiming its socket and
  preserves a replacement socket during cleanup.
- `accept_candidate` takes a `candidate_handle` from `get_candidate` so a stale
  handle is rejected before touching app state.
- Windows is not yet supported by the C++ endpoint (`MSG_NOSIGNAL`/`AF_UNIX`
  specifics); macOS and Linux only.

## Correction diagnostics

`get_status` reports `correction_state`, `correction_outcome`,
`correction_error`, and `correction_operation`. A failed correction still
returns a successful status response. A failed `get_candidate` returns the
application error `-32000` and the same structured diagnostics.
