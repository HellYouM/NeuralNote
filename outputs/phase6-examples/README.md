# Phase 6 format examples

These are illustrative synthetic JSON structures, not actual completed jobs or a queue to execute.
All-zero digests and EXAMPLE-DEVICE are deliberate placeholders; no audio/model file is supplied.
Use the native Batch UI to generate real jobs, source/model digests and configuration fingerprints.
Do not place these examples at the app's real queue-store path.

`queue.example.json` shows the per-file snapshot and idle queue checkpoint. Actual output names
include unique job/attempt tokens and never overwrite existing results. `manifest.example.json`
shows the manifest commit point, full captured settings, build/algorithm provenance and artifact
identities. Successful resume requires matching source/configuration and actual artifact digests;
these examples intentionally do not constitute that evidence.

Production defaults: proposals OFF, source-time complete MIDI, WAV export tempo 120 BPM unless
explicitly configured, no automatic backend substitution and all musical review unreviewed.
