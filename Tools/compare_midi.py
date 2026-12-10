#!/usr/bin/env python3
"""Read-only comparison of two MIDI files, with grouping and duplication diagnostics.

This is an offline analysis tool only. It never writes to its inputs, never edits a
MIDI file and never touches the plugin's inference path. It exists so that the
"Automatic vs conditioned" experiments (and later selected-region retries) can be
compared with measured numbers instead of impressions.

Design constraints (from the Phase-2 handoff):

  * Delta ticks are resolved to absolute seconds through the full tempo map, so two
    files with different PPQ or different tempo maps are compared in seconds, not in
    ticks. No tempo change is invented for the performance.
  * Track/channel/program identity is preserved. Note-on velocity 0 is normalised to
    a note-off. Conductor/meta tracks are excluded from note counts but kept as
    metadata. Drums are identified by channel/program convention (channel 10, the
    model's drum program), never by track name alone.
  * Same-pitch notes are matched one-to-one within an onset tolerance using a
    documented greedy heuristic (smallest onset difference, then duration
    difference, then stable index). A single note is never matched to several. The
    result is a *matching heuristic*, not ground truth.
  * Same-group matches, cross-group reassignment candidates, reference-only and
    candidate-only events are reported as *differences*; they are not called
    missed/false notes unless a manually checked reference says so.
  * Cross-group near-unisons inside one file are flagged, not deleted.
  * Selected time windows are reported in absolute source seconds.
  * Report size is bounded: aggregate counts plus a configurable top-N of examples,
    with optional full event JSON. Notes are indexed by pitch and time so the tool
    never builds a quadratic all-song cross-product.

Usage
-----
    python3 Tools/compare_midi.py \
        --reference automatic2.mid \
        --candidate conditioned2.mid \
        --json-out report.json \
        --markdown-out report.md

See `--help` for windows, group overrides, thresholds and the manifest option.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import sys
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

try:
    import mido
except ImportError as exc:  # pragma: no cover - environment guard
    raise SystemExit(
        "mido is required for MIDI parsing. Install it with:\n"
        "    python3 -m pip install mido"
    ) from exc


# --------------------------------------------------------------------------------------
# Model instrument-group mapping.
#
# Mirrors ThirdParty/muscriptor.cpp/cpp/src/instrument_groups.inc (generated, do not
# edit there either). GROUP_REPRESENTATIVE is indexed by the msl group id and holds the
# single program the model emits for that group. These are the model's program numbers,
# not MIDI GM program numbers; the exporter writes them verbatim.
# --------------------------------------------------------------------------------------

GROUP_REPRESENTATIVE = [
    0, 2, 8, 16, 24, 26, 29, 32, 33, 40, 41, 42,
    43, 46, 47, 48, 50, 52, 55, 56, 57, 58, 60, 61,
    64, 66, 67, 68, 69, 70, 71, 72, 80, 88, 100, 101,
    96, 97, 98, 99, 102, 103, 104, 105, 106, 107, 108, 109,
    110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121,
    122, 123, 124, 125, 126, 127,
]

NAMED_GROUPS = {
    0: "acoustic_piano",
    1: "electric_piano",
    2: "chromatic_percussion",
    3: "organ",
    4: "acoustic_guitar",
    5: "clean_electric_guitar",
    6: "distorted_electric_guitar",
    7: "acoustic_bass",
    8: "electric_bass",
    9: "violin",
    10: "viola",
    11: "cello",
    12: "contrabass",
    13: "orchestral_harp",
    14: "timpani",
    15: "string_ensemble",
    16: "synth_strings",
    17: "voice",
    18: "orchestra_hit",
    19: "trumpet",
    20: "trombone",
    21: "tuba",
    22: "french_horn",
    23: "brass_section",
    24: "soprano_and_alto_sax",
    25: "tenor_sax",
    26: "baritone_sax",
    27: "oboe",
    28: "english_horn",
    29: "bassoon",
    30: "clarinet",
    31: "flutes",
    32: "synth_lead",
    33: "synth_pad",
    36: "drums",
}

DRUM_PROGRAM = 128  # msl::DRUM_PROGRAM, what a drum hit carries in the raw notes
DRUM_DECODED_PROGRAM = 96  # a decoded program 96 is routed to the drums group
DRUM_CHANNEL = 9  # zero-based; the exporter writes drums to MIDI channel 10
PROGRAM_TO_LABEL = {}
for _gid, _prog in enumerate(GROUP_REPRESENTATIVE):
    PROGRAM_TO_LABEL.setdefault(_prog, NAMED_GROUPS.get(_gid, f"program_{_prog}"))


def group_label_for(program: int, channel: int) -> str:
    """The instrument group a note belongs to.

    Drums win on channel or program, because the exporter writes the drum kit's
    program (0) on channel 10, which would otherwise read as a melodic program.
    """
    if channel == DRUM_CHANNEL or program in (DRUM_PROGRAM, DRUM_DECODED_PROGRAM):
        return "drums"
    return PROGRAM_TO_LABEL.get(program, f"program_{program}")


def is_drum_note(program: int, channel: int) -> bool:
    return channel == DRUM_CHANNEL or program in (DRUM_PROGRAM, DRUM_DECODED_PROGRAM)


# --------------------------------------------------------------------------------------
# Source-time alignment
#
# Convention: a file's notes carry file-relative seconds. The source-relative time is
#     sourceSeconds = fileSeconds + sourceOffsetSeconds
# A full-song export is file-relative with offset 0. An excerpt MIDI that starts at zero
# carries its offset into the full source. A MIDI that already stores source-relative
# times (for example a full-length export with the excerpt's leading silence preserved)
# declares origin="source", and no offset is added, so the offset is never applied twice.
# --------------------------------------------------------------------------------------

ORIGIN_FILE = "file"
ORIGIN_SOURCE = "source"

SOURCE_TIME_CONVENTION = "sourceSeconds = fileSeconds + sourceOffsetSeconds"


# --------------------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------------------

DEFAULT_TEMPO_US_PER_BEAT = 500_000  # 120 BPM, the MIDI default


@dataclass
class NoteEvent:
    track_index: int
    channel: int
    program: int
    pitch: int
    velocity: int
    start: float  # source-relative seconds after normalization (file-relative before it)
    end: float  # source-relative seconds after normalization (file-relative before it)
    group: str
    is_drum: bool
    index: int  # stable note-on order across the file, used as a tie-breaker
    track_name: str = ""
    # Original file-relative times, kept as provenance only when a source offset was applied.
    file_start: Optional[float] = None
    file_end: Optional[float] = None

    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict:
        data = {
            "index": self.index,
            "track": self.track_index,
            "trackName": self.track_name,
            "channel": self.channel,
            "program": self.program,
            "group": self.group,
            "isDrum": self.is_drum,
            "pitch": self.pitch,
            "velocity": self.velocity,
            "startSeconds": round(self.start, 6),
            "endSeconds": round(self.end, 6),
            "durationSeconds": round(self.duration(), 6),
        }
        if self.file_start is not None:
            data["fileStartSeconds"] = round(self.file_start, 6)
            data["fileEndSeconds"] = round(self.file_end, 6)
        return data


@dataclass
class TrackInfo:
    index: int
    name: str
    note_count: int
    groups: list
    programs: list
    channels: list
    is_conductor: bool
    has_tempo: bool

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "name": self.name,
            "noteCount": self.note_count,
            "groups": self.groups,
            "programs": self.programs,
            "channels": self.channels,
            "isConductor": self.is_conductor,
            "hasTempo": self.has_tempo,
        }


@dataclass
class ParsedMidi:
    path: str
    sha256: str
    size_bytes: int
    ppq: int
    midi_type: int
    tempo_map: list  # list of (absolute_tick, us_per_beat)
    notes: list = field(default_factory=list)
    tracks: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    kind: str = "full"
    # The source offset applied to this file's notes, and the origin convention it came from. A
    # fresh parse is always file-relative; normalize_to_source() sets these.
    source_offset: float = 0.0
    time_origin: str = "file"

    def notes_for_group(self, group: str) -> list:
        return [n for n in self.notes if n.group == group]

    def group_names(self) -> list:
        seen = []
        for n in self.notes:
            if n.group not in seen:
                seen.append(n.group)
        return seen


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _make_tick_to_seconds(ppq: int, tempo_map: list) -> Callable[[float], float]:
    """A function mapping an absolute tick to absolute seconds.

    Builds a segment table so that lookups are O(log n) and the integration across
    tempo changes is exact. A non-positive PPQ is a timing mode this tool cannot
    interpret; it is left for the caller to warn about, and treated as 1 here only so
    that the conversion does not divide by zero.
    """
    safe_ppq = ppq if ppq and ppq > 0 else 1

    segments = []  # (start_tick, seconds_at_that_tick, us_per_beat)
    seconds = 0.0
    prev_tick = 0
    prev_tempo = DEFAULT_TEMPO_US_PER_BEAT

    for tick, tempo in tempo_map:
        if tick > prev_tick:
            segments.append((prev_tick, seconds, prev_tempo))
            seconds += (tick - prev_tick) * prev_tempo / (safe_ppq * 1_000_000)
            prev_tick = tick
        prev_tempo = tempo

    segments.append((prev_tick, seconds, prev_tempo))
    starts = [segment[0] for segment in segments]

    def seconds_at(tick: float) -> float:
        position = bisect.bisect_right(starts, tick) - 1
        if position < 0:
            position = 0
        start_tick, start_seconds, tempo = segments[position]
        return start_seconds + (tick - start_tick) * tempo / (safe_ppq * 1_000_000)

    return seconds_at


def _parse_overrides(raw_entries: list, side: str) -> dict:
    """Turns ``side:selector=group`` strings into a lookup for this side.

    Accepted selectors: ``track:<index>`` and ``channel:<n>``. ``side`` must match
    this file's side (``reference``/``candidate``) or be ``both``. A track override
    wins over a channel override.
    """
    by_track = {}
    by_channel = {}

    for entry in raw_entries:
        if "=" not in entry or ":" not in entry.split("=", 1)[0]:
            raise SystemExit(f"--map entry must be side:selector=group, got {entry!r}")
        left, group = entry.split("=", 1)
        entry_side, selector = left.split(":", 1)
        if entry_side not in ("both", side):
            continue

        if selector.startswith("track:"):
            by_track[int(selector[6:])] = group
        elif selector.startswith("channel:"):
            by_channel[int(selector[8:])] = group
        else:
            raise SystemExit(f"--map selector must be track:<i> or channel:<n>, got {selector!r}")

    return {"by_track": by_track, "by_channel": by_channel}


def parse_midi(path: Path, side: str = "reference", raw_overrides: Optional[list] = None) -> ParsedMidi:
    """Parse a MIDI file into absolute-second note events with group labels.

    Malformed events produce warnings; the notes that could be read are still
    returned. A file that cannot be opened or parsed at all raises ValueError.
    """
    overrides = _parse_overrides(raw_overrides or [], side)

    try:
        midi = mido.MidiFile(str(path))
    except Exception as exc:  # noqa: BLE001 - surface any parser failure as a clean error
        raise ValueError(f"cannot read MIDI file {path}: {exc}") from exc

    ppq = midi.ticks_per_beat
    warnings = []

    if not ppq or ppq <= 0:
        warnings.append(
            "unsupported timing mode: ticks-per-beat is not positive (SMPTE frames-per-second "
            "division is not converted); seconds reported for this file may be unreliable"
        )
    if midi.type == 2:
        warnings.append(
            "MIDI type 2: tracks are independent sequences with separate timelines; cross-track "
            "seconds are not one performance"
        )

    # Absolute ticks and tempo map.
    per_track_events = []
    tempo_changes = []
    for track in midi.tracks:
        absolute_tick = 0
        events = []
        for message in track:
            absolute_tick += message.time
            if message.is_meta and message.type == "set_tempo":
                tempo_changes.append((absolute_tick, message.tempo))
            events.append((absolute_tick, message))
        per_track_events.append(events)

    tempo_changes.sort()
    deduped = {}
    for tick, tempo in tempo_changes:
        deduped[tick] = tempo  # last write at the same tick wins
    tempo_map = sorted(deduped.items())

    tick_to_seconds = _make_tick_to_seconds(ppq, tempo_map)

    notes = []
    tracks = []
    next_index = 0

    for track_index, events in enumerate(per_track_events):
        program_by_channel = {}
        open_notes = {}  # (channel, pitch) -> list of (start_tick, velocity, program, index)
        track_name = ""
        saw_tempo = False
        note_count = 0
        seen_programs = set()
        seen_channels = set()

        for absolute_tick, message in events:
            if message.is_meta:
                if message.type == "track_name":
                    track_name = message.name
                elif message.type == "set_tempo":
                    saw_tempo = True
                continue

            if message.type == "program_change":
                program_by_channel[message.channel] = message.program
                continue

            if message.type == "note_on" and message.velocity > 0:
                program = program_by_channel.get(message.channel, 0)
                open_notes.setdefault((message.channel, message.note), []).append(
                    (absolute_tick, message.velocity, program, next_index)
                )
                next_index += 1
                continue

            if message.type == "note_off" or (message.type == "note_on" and message.velocity == 0):
                key = (message.channel, message.note)
                pending = open_notes.get(key)
                if not pending:
                    warnings.append(
                        f"track {track_index}: note-off for pitch {message.note} on channel "
                        f"{message.channel} has no matching note-on"
                    )
                    continue

                start_tick, velocity, program, index = pending.pop(0)

                override = overrides["by_track"].get(track_index)
                if override is None:
                    override = overrides["by_channel"].get(message.channel)

                group = override if override is not None else group_label_for(program, message.channel)

                notes.append(
                    NoteEvent(
                        track_index=track_index,
                        channel=message.channel,
                        program=program,
                        pitch=message.note,
                        velocity=velocity,
                        start=tick_to_seconds(start_tick),
                        end=tick_to_seconds(absolute_tick),
                        group=group,
                        is_drum=is_drum_note(program, message.channel),
                        index=index,
                        track_name=track_name,
                    )
                )
                seen_programs.add(program)
                seen_channels.add(message.channel)
                note_count += 1

        for (channel, pitch), pending in open_notes.items():
            for start_tick, velocity, program, index in pending:
                warnings.append(
                    f"track {track_index}: note-on pitch {pitch} on channel {channel} was never "
                    f"closed (unmatched note pair)"
                )

        groups_in_track = []
        for note in notes:
            if note.track_index == track_index and note.group not in groups_in_track:
                groups_in_track.append(note.group)

        if len(groups_in_track) > 1:
            warnings.append(
                f"track {track_index} is ambiguous: it carries more than one instrument group "
                f"({', '.join(groups_in_track)})"
            )

        has_drum = any(n.is_drum for n in notes if n.track_index == track_index)
        has_melodic = any(not n.is_drum for n in notes if n.track_index == track_index)
        if has_drum and has_melodic:
            warnings.append(f"track {track_index} mixes drum and melodic notes")

        tracks.append(
            TrackInfo(
                index=track_index,
                name=track_name,
                note_count=note_count,
                groups=groups_in_track,
                programs=sorted(seen_programs),
                channels=sorted(seen_channels),
                is_conductor=(note_count == 0),
                has_tempo=saw_tempo,
            )
        )

    notes.sort(key=lambda n: (n.start, n.end, n.track_index, n.pitch, n.index))

    return ParsedMidi(
        path=str(path),
        sha256=hash_file(path),
        size_bytes=path.stat().st_size,
        ppq=ppq,
        midi_type=midi.type,
        tempo_map=tempo_map,
        notes=notes,
        tracks=tracks,
        warnings=warnings,
    )


def normalize_to_source(parsed: ParsedMidi, offset: float, origin: str = ORIGIN_FILE) -> ParsedMidi:
    """Returns a copy of `parsed` whose note times are source-relative.

    With origin="file" the offset is added to every file-relative time; with origin="source" the
    times are already source-relative and the offset must be zero, so it is never applied twice.
    The original file-relative times are kept on each note as provenance, and the input is not
    modified.
    """
    if origin == ORIGIN_SOURCE:
        return replace(parsed, source_offset=0.0, time_origin=ORIGIN_SOURCE)

    if offset == 0.0:
        return replace(parsed, source_offset=0.0, time_origin=ORIGIN_FILE)

    shifted = [
        replace(note, start=note.start + offset, end=note.end + offset, file_start=note.start, file_end=note.end)
        for note in parsed.notes
    ]

    return replace(parsed, notes=shifted, source_offset=offset, time_origin=ORIGIN_FILE)


# --------------------------------------------------------------------------------------
# Per-file summary
# --------------------------------------------------------------------------------------


def _ranges(values: list) -> Optional[dict]:
    if not values:
        return None
    return {"min": round(min(values), 6), "max": round(max(values), 6)}


def summarize_file(parsed: ParsedMidi) -> dict:
    groups = {}
    for note in parsed.notes:
        entry = groups.setdefault(
            note.group,
            {
                "count": 0,
                "isDrum": note.is_drum,
                "pitchMin": note.pitch,
                "pitchMax": note.pitch,
                "velocityMin": note.velocity,
                "velocityMax": note.velocity,
                "startMin": note.start,
                "endMax": note.end,
                "channels": set(),
                "programs": set(),
            },
        )
        entry["count"] += 1
        entry["pitchMin"] = min(entry["pitchMin"], note.pitch)
        entry["pitchMax"] = max(entry["pitchMax"], note.pitch)
        entry["velocityMin"] = min(entry["velocityMin"], note.velocity)
        entry["velocityMax"] = max(entry["velocityMax"], note.velocity)
        entry["startMin"] = min(entry["startMin"], note.start)
        entry["endMax"] = max(entry["endMax"], note.end)
        entry["channels"].add(note.channel)
        entry["programs"].add(note.program)

    group_reports = {}
    for name, entry in sorted(groups.items()):
        group_reports[name] = {
            "count": entry["count"],
            "isDrum": entry["isDrum"],
            "pitchRange": [entry["pitchMin"], entry["pitchMax"]],
            "velocityRange": [entry["velocityMin"], entry["velocityMax"]],
            "onsetSeconds": round(entry["startMin"], 6),
            "lastEndSeconds": round(entry["endMax"], 6),
            "spanSeconds": round(entry["endMax"] - entry["startMin"], 6),
            "channels": sorted(entry["channels"]),
            "programs": sorted(entry["programs"]),
        }

    first_onset = min((n.start for n in parsed.notes), default=None)
    last_end = max((n.end for n in parsed.notes), default=None)

    return {
        "path": parsed.path,
        "sha256": parsed.sha256,
        "sizeBytes": parsed.size_bytes,
        "kind": parsed.kind,
        "ppq": parsed.ppq,
        "midiType": parsed.midi_type,
        "sourceOffsetSeconds": parsed.source_offset,
        "timeOrigin": parsed.time_origin,
        "tempoMap": [
            {"tick": tick, "usPerBeat": tempo, "bpm": round(60_000_000 / tempo, 3)}
            for tick, tempo in parsed.tempo_map
        ],
        "noteCount": len(parsed.notes),
        "firstOnsetSeconds": None if first_onset is None else round(first_onset, 6),
        "lastEndSeconds": None if last_end is None else round(last_end, 6),
        "groups": group_reports,
        "tracks": [t.to_dict() for t in parsed.tracks],
        "warnings": list(parsed.warnings),
    }


# --------------------------------------------------------------------------------------
# Cross-group near-unison detection (within one file)
# --------------------------------------------------------------------------------------


def find_near_unisons(parsed: ParsedMidi, onset_tolerance: float, overlap_fraction: float) -> dict:
    """Flag same-pitch, near-simultaneous notes that belong to different groups.

    A pair qualifies when the onset difference is within ``onset_tolerance`` and the
    overlap of their sounding intervals is at least ``overlap_fraction`` of the
    shorter positive-duration note. Legitimate same-group unisons are not flagged, and a
    percussion hit and a melodic note at the same pitch are never paired.
    """
    by_key = {}
    for note in parsed.notes:
        by_key.setdefault(_match_key(note), []).append(note)

    pairs = []
    for key, notes in by_key.items():
        notes.sort(key=lambda n: (n.start, n.index))
        starts = [n.start for n in notes]
        for i, first in enumerate(notes):
            j = i + 1
            while j < len(notes) and notes[j].start - first.start <= onset_tolerance:
                second = notes[j]
                if second.group != first.group:
                    first_duration = first.duration()
                    second_duration = second.duration()
                    if first_duration > 0 and second_duration > 0:
                        overlap = min(first.end, second.end) - max(first.start, second.start)
                        shorter = min(first_duration, second_duration)
                        fraction = overlap / shorter if shorter > 0 else 0.0
                        if fraction >= overlap_fraction:
                            pairs.append((first, second, fraction))
                j += 1

    pairs.sort(key=lambda item: (item[0].start, item[1].start, item[0].index, item[1].index))

    return {
        "count": len(pairs),
        "parameters": {
            "onsetToleranceSeconds": onset_tolerance,
            "durationOverlapFractionOfShorter": overlap_fraction,
        },
        "examples": [
            {
                "pitch": first.pitch,
                "onsetDifferenceSeconds": round(abs(second.start - first.start), 6),
                "overlapFractionOfShorter": round(fraction, 4),
                "first": first.to_dict(),
                "second": second.to_dict(),
            }
            for first, second, fraction in pairs
        ],
    }


# --------------------------------------------------------------------------------------
# Reference vs candidate comparison
# --------------------------------------------------------------------------------------


def _match_key(note: NoteEvent):
    """The partition a note may be matched within.

    Percussion and melodic notes are kept apart even at the same pitch number, because a drum hit
    and a melodic note that share a pitch are not the same event and must not be paired.
    """
    return (note.is_drum, note.pitch)


def _diff_stats(differences: list) -> Optional[dict]:
    if not differences:
        return None
    ordered = sorted(differences)
    count = len(ordered)
    return {
        "count": count,
        "mean": round(sum(ordered) / count, 6),
        "median": round(ordered[count // 2], 6),
        "max": round(ordered[-1], 6),
    }


def compare_files(
    reference: ParsedMidi,
    candidate: ParsedMidi,
    onset_tolerance: float,
    top_n: int,
    include_full_events: bool = False,
) -> dict:
    """One-to-one same-pitch matching, then a classification of the differences.

    Matching is partitioned by both ``is_drum`` and pitch, so a percussion hit is never matched to a
    melodic note that happens to share its pitch number (a kick on note 36 must not become a bass
    reassignment). Drum-to-drum and melodic-to-melodic matching are kept, each deterministic and
    one-to-one.
    """
    reference_by_key = {}
    for note in reference.notes:
        reference_by_key.setdefault(_match_key(note), []).append(note)
    reference_starts = {}
    for key, notes in reference_by_key.items():
        notes.sort(key=lambda n: (n.start, n.index))
        reference_starts[key] = [n.start for n in notes]

    # Every candidate/reference pair within tolerance is a candidate match; the greedy
    # pass then accepts them cheapest-first so no note is used twice.
    scored_pairs = []
    for candidate_note in candidate.notes:
        key = _match_key(candidate_note)
        same_key = reference_by_key.get(key)
        if not same_key:
            continue
        starts = reference_starts[key]
        low = bisect.bisect_left(starts, candidate_note.start - onset_tolerance)
        high = bisect.bisect_right(starts, candidate_note.start + onset_tolerance)
        for reference_note in same_key[low:high]:
            onset_difference = abs(reference_note.start - candidate_note.start)
            duration_difference = abs(reference_note.duration() - candidate_note.duration())
            scored_pairs.append(
                (
                    onset_difference,
                    duration_difference,
                    reference_note.index,
                    candidate_note.index,
                    reference_note,
                    candidate_note,
                )
            )

    scored_pairs.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    used_reference = set()
    used_candidate = set()
    same_group_matches = []
    cross_group_matches = []

    for onset_difference, duration_difference, ref_index, cand_index, reference_note, candidate_note in scored_pairs:
        if ref_index in used_reference or cand_index in used_candidate:
            continue
        used_reference.add(ref_index)
        used_candidate.add(cand_index)

        entry = {
            "pitch": reference_note.pitch,
            "onsetDifferenceSeconds": round(onset_difference, 6),
            "durationDifferenceSeconds": round(duration_difference, 6),
            "reference": reference_note.to_dict(),
            "candidate": candidate_note.to_dict(),
        }
        if reference_note.group == candidate_note.group:
            same_group_matches.append(entry)
        else:
            entry["referenceGroup"] = reference_note.group
            entry["candidateGroup"] = candidate_note.group
            cross_group_matches.append(entry)

    reference_only = [n for n in reference.notes if n.index not in used_reference]
    candidate_only = [n for n in candidate.notes if n.index not in used_candidate]

    def _group_counts(notes):
        counts = {}
        for note in notes:
            counts[note.group] = counts.get(note.group, 0) + 1
        return dict(sorted(counts.items()))

    def _by_group_for_matches(matches):
        counts = {}
        for entry in matches:
            pair = f"{entry['reference']['group']} -> {entry['candidate']['group']}"
            counts[pair] = counts.get(pair, 0) + 1
        return dict(sorted(counts.items()))

    def _examples(matches):
        ordered = sorted(matches, key=lambda e: e["onsetDifferenceSeconds"], reverse=True)
        return ordered[:top_n]

    onset_differences = [entry["onsetDifferenceSeconds"] for entry in same_group_matches + cross_group_matches]
    duration_differences = [entry["durationDifferenceSeconds"] for entry in same_group_matches + cross_group_matches]

    # Octave-mismatch diagnostic: a candidate-only note and a reference-only note at
    # almost the same onset whose pitch differs by exactly an octave.
    octave_candidates = _octave_mismatches(
        reference_only, candidate_only, onset_tolerance, top_n
    )

    result = {
        "matchingHeuristic": {
            "description": "Greedy one-to-one matching, partitioned by (is_drum, pitch): pairs "
            "within the onset tolerance are accepted cheapest-first by (onset difference, "
            "duration difference, stable index); no note is matched twice and percussion is never "
            "matched to a melodic note. A matching heuristic, not ground truth.",
            "onsetToleranceSeconds": onset_tolerance,
        },
        "counts": {
            "referenceNotes": len(reference.notes),
            "candidateNotes": len(candidate.notes),
            "sameGroupMatches": len(same_group_matches),
            "crossGroupReassignments": len(cross_group_matches),
            "referenceOnly": len(reference_only),
            "candidateOnly": len(candidate_only),
        },
        "sameGroupMatches": {
            "count": len(same_group_matches),
            "byGroupPair": _by_group_for_matches(same_group_matches),
            "onsetDifferenceSeconds": _diff_stats([e["onsetDifferenceSeconds"] for e in same_group_matches]),
            "durationDifferenceSeconds": _diff_stats([e["durationDifferenceSeconds"] for e in same_group_matches]),
            "examples": _examples(same_group_matches),
        },
        "crossGroupReassignments": {
            "count": len(cross_group_matches),
            "byGroupPair": _by_group_for_matches(cross_group_matches),
            "onsetDifferenceSeconds": _diff_stats([e["onsetDifferenceSeconds"] for e in cross_group_matches]),
            "durationDifferenceSeconds": _diff_stats([e["durationDifferenceSeconds"] for e in cross_group_matches]),
            "examples": _examples(cross_group_matches),
        },
        "referenceOnly": {
            "count": len(reference_only),
            "byGroup": _group_counts(reference_only),
            "examples": [n.to_dict() for n in reference_only[:top_n]],
        },
        "candidateOnly": {
            "count": len(candidate_only),
            "byGroup": _group_counts(candidate_only),
            "examples": [n.to_dict() for n in candidate_only[:top_n]],
        },
        "octaveMismatchCandidates": octave_candidates,
        "onsetDifferenceSecondsOverall": _diff_stats(onset_differences),
        "durationDifferenceSecondsOverall": _diff_stats(duration_differences),
    }

    if include_full_events:
        result["fullEvents"] = {
            "sameGroupMatches": same_group_matches,
            "crossGroupReassignments": cross_group_matches,
            "referenceOnly": [n.to_dict() for n in reference_only],
            "candidateOnly": [n.to_dict() for n in candidate_only],
        }

    return result


def _octave_mismatches(reference_only: list, candidate_only: list, onset_tolerance: float, top_n: int) -> dict:
    found = []
    for candidate_note in candidate_only:
        # Only pitched notes can be an octave wrong; a percussion hit is not.
        if candidate_note.is_drum:
            continue
        for reference_note in reference_only:
            if reference_note.is_drum:
                continue
            if abs(candidate_note.pitch - reference_note.pitch) != 12:
                continue
            if abs(candidate_note.start - reference_note.start) <= onset_tolerance:
                found.append(
                    {
                        "onsetDifferenceSeconds": round(abs(candidate_note.start - reference_note.start), 6),
                        "reference": reference_note.to_dict(),
                        "candidate": candidate_note.to_dict(),
                    }
                )
    found.sort(key=lambda entry: entry["onsetDifferenceSeconds"])
    return {"count": len(found), "examples": found[:top_n]}


# --------------------------------------------------------------------------------------
# Time windows
# --------------------------------------------------------------------------------------


def _note_in_window(note: NoteEvent, start: float, end: float) -> bool:
    """Half-open [start, end): a note overlaps when it starts before the end and ends
    after the start. A zero-length note is treated as a point inside the window."""
    if note.end <= note.start:
        return start <= note.start < end
    return note.start < end and note.end > start


def window_report(parsed: ParsedMidi, windows: list) -> list:
    reports = []
    for window in windows:
        start = window["startSeconds"]
        end = window["endSeconds"]
        inside = [n for n in parsed.notes if _note_in_window(n, start, end)]
        per_group = {}
        for note in inside:
            per_group[note.group] = per_group.get(note.group, 0) + 1
        reports.append(
            {
                "name": window.get("name", f"{start}-{end}"),
                "startSeconds": start,
                "endSeconds": end,
                "noteCount": len(inside),
                "byGroup": dict(sorted(per_group.items())),
            }
        )
    return reports


# --------------------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------------------


def load_manifest(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"cannot read manifest {path}: {exc}") from exc


def windows_from_manifest(manifest: dict) -> list:
    candidate = manifest.get("candidateExperiment", {})
    windows = []
    for window in candidate.get("windowsToReportSeparately", []):
        if "startSeconds" in window and "endSeconds" in window:
            windows.append(window)
    return windows


def context_from_manifest(manifest: dict, path: str) -> Optional[dict]:
    for run in manifest.get("runs", []):
        for output in run.get("outputs", []):
            if output.get("path") == path:
                return {
                    "runId": run.get("runId"),
                    "conditioning": run.get("conditioning"),
                    "instrumentGroups": run.get("instrumentGroups"),
                    "range": run.get("range"),
                    "evidenceStatus": run.get("evidenceStatus"),
                    "completion": run.get("completion"),
                    "sourceOffsetSeconds": run.get("sourceOffsetSeconds"),
                    "timeOrigin": run.get("timeOrigin"),
                }
    return None


def alignment_from_manifest(manifest: Optional[dict], path: str) -> Optional[dict]:
    """The alignment recorded for `path`, or None.

    ``sourceOffsetSeconds`` and ``timeOrigin`` are run-level fields; an output may override either.
    """
    if manifest is None:
        return None

    for run in manifest.get("runs", []):
        for output in run.get("outputs", []):
            if output.get("path") != path:
                continue
            return {
                "runId": run.get("runId"),
                "sourceOffsetSeconds": output.get("sourceOffsetSeconds", run.get("sourceOffsetSeconds")),
                "timeOrigin": output.get("timeOrigin", run.get("timeOrigin")),
            }

    return None


def _require_finite_offset(side: str, source_label: str, value, path: str) -> float:
    """Returns `value` as a float, or refuses if it is not a finite number.

    A NaN or infinite offset would silently poison every timestamp derived from it (nan comparisons
    are always false, so notes would appear unmatched and windows empty), so it is rejected at the
    point of resolution from either the CLI or the manifest.
    """
    number = float(value)
    if not math.isfinite(number):
        raise SystemExit(
            f"the {source_label} offset for the {side} ({path}) must be a finite number of seconds, "
            f"got {value!r}"
        )
    return number


def resolve_alignment(
    side: str,
    kind: str,
    origin_flag: Optional[str],
    offset_flag: Optional[float],
    manifest: Optional[dict],
    path: str,
) -> dict:
    """Resolves one side's time origin and offset, or refuses when the alignment is unknown.

    Precedence: an explicit ``--<side>-origin`` / ``--<side>-offset`` wins; otherwise the manifest;
    otherwise a full export defaults to a zero file-relative offset. An excerpt with no offset
    information is refused rather than silently assumed to start at source zero. origin="source"
    with a non-zero offset is an error, so an offset is never applied twice. Any offset (CLI or
    manifest) must be a finite number.
    """
    entry = alignment_from_manifest(manifest, path) or {}

    origin = origin_flag
    offset = None
    offset_source = None

    if offset_flag is not None:
        offset = _require_finite_offset(side, "CLI", offset_flag, path)
        offset_source = "cli"

    if origin is None and entry.get("timeOrigin") in (ORIGIN_FILE, ORIGIN_SOURCE):
        origin = entry["timeOrigin"]
    if offset is None and entry.get("sourceOffsetSeconds") is not None:
        offset = _require_finite_offset(side, "manifest", entry["sourceOffsetSeconds"], path)
        offset_source = "manifest"

    if origin == ORIGIN_SOURCE:
        if offset:
            raise SystemExit(
                f"--{side}-origin source declares {path} already source-relative, but a non-zero "
                f"offset ({offset}) was given; refusing to apply it twice"
            )
        return {
            "kind": kind,
            "path": path,
            "origin": ORIGIN_SOURCE,
            "offsetSeconds": 0.0,
            "offsetSource": offset_source or "origin-flag",
        }

    if offset is not None:
        return {
            "kind": kind,
            "path": path,
            "origin": ORIGIN_FILE,
            "offsetSeconds": float(offset),
            "offsetSource": offset_source,
        }

    if kind == "excerpt":
        raise SystemExit(
            f"cannot establish alignment for the excerpt {path}: pass --{side}-offset SECONDS "
            f"(its source offset, or 0 if it truly starts at source zero) or --{side}-origin source"
        )

    return {
        "kind": kind,
        "path": path,
        "origin": ORIGIN_FILE,
        "offsetSeconds": 0.0,
        "offsetSource": "default",
    }


# --------------------------------------------------------------------------------------
# Report assembly and rendering
# --------------------------------------------------------------------------------------


def build_report(
    reference: ParsedMidi,
    candidate: ParsedMidi,
    onset_tolerance: float,
    near_unison_onset: float,
    near_unison_overlap: float,
    top_n: int,
    windows: list,
    manifest: Optional[dict],
    include_full_events: bool,
    reference_alignment: Optional[dict] = None,
    candidate_alignment: Optional[dict] = None,
) -> dict:
    # Normalize both sides into the shared source timeline before any comparison or window count, so
    # an excerpt and a full mix line up. Defaults keep a caller that passes no alignment fully
    # file-relative, i.e. offset 0.
    reference_alignment = reference_alignment or {
        "kind": reference.kind,
        "path": reference.path,
        "origin": ORIGIN_FILE,
        "offsetSeconds": 0.0,
        "offsetSource": "default",
    }
    candidate_alignment = candidate_alignment or {
        "kind": candidate.kind,
        "path": candidate.path,
        "origin": ORIGIN_FILE,
        "offsetSeconds": 0.0,
        "offsetSource": "default",
    }

    # Guard every entry point, so an offset passed straight to build_report cannot slip past either.
    _require_finite_offset(
        "reference",
        reference_alignment.get("offsetSource", "alignment"),
        reference_alignment["offsetSeconds"],
        reference.path,
    )
    _require_finite_offset(
        "candidate",
        candidate_alignment.get("offsetSource", "alignment"),
        candidate_alignment["offsetSeconds"],
        candidate.path,
    )

    reference = normalize_to_source(
        reference, reference_alignment["offsetSeconds"], reference_alignment["origin"]
    )
    candidate = normalize_to_source(
        candidate, candidate_alignment["offsetSeconds"], candidate_alignment["origin"]
    )

    comparison = compare_files(reference, candidate, onset_tolerance, top_n, include_full_events)

    report = {
        "schemaVersion": 1,
        "tool": "Tools/compare_midi.py",
        "generatedAtUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parameters": {
            "onsetToleranceSeconds": onset_tolerance,
            "nearUnisonOnsetSeconds": near_unison_onset,
            "nearUnisonOverlapFractionOfShorter": near_unison_overlap,
            "topN": top_n,
            "windows": windows,
            "windowBoundaryRule": "half-open [start, end): a note is counted when note.start < "
            "end and note.end > start; a zero-length note counts when its onset falls in the window",
            "includeFullEvents": include_full_events,
        },
        "alignment": {
            "convention": SOURCE_TIME_CONVENTION,
            "reference": reference_alignment,
            "candidate": candidate_alignment,
        },
        "reference": summarize_file(reference),
        "candidate": summarize_file(candidate),
        "comparison": comparison,
        "nearUnisons": {
            "reference": find_near_unisons(reference, near_unison_onset, near_unison_overlap),
            "candidate": find_near_unisons(candidate, near_unison_onset, near_unison_overlap),
        },
        "windows": {
            "reference": window_report(reference, windows),
            "candidate": window_report(candidate, windows),
        },
        "context": {
            "reference": context_from_manifest(manifest, reference.path) if manifest else None,
            "candidate": context_from_manifest(manifest, candidate.path) if manifest else None,
        },
    }

    return report


def render_markdown(report: dict) -> str:
    lines = []
    params = report["parameters"]
    comparison = report["comparison"]
    counts = comparison["counts"]

    lines.append("# MIDI comparison report")
    lines.append("")
    lines.append(f"Generated: {report['generatedAtUtc']}")
    lines.append("")
    lines.append(
        "Matching is a heuristic (greedy one-to-one, partitioned by percussion/melodic and pitch, "
        f"within {params['onsetToleranceSeconds']} s). These are differences, not missed/false notes."
    )
    lines.append("")

    lines.append("## Files")
    lines.append("")
    alignment = report.get("alignment", {})
    for role in ("reference", "candidate"):
        summary = report[role]
        side_alignment = alignment.get(role, {})
        origin = side_alignment.get("origin", ORIGIN_FILE)
        offset = side_alignment.get("offsetSeconds", 0.0)
        lines.append(
            f"- **{role}**: `{summary['path']}`  \n"
            f"  kind={summary['kind']}, PPQ={summary['ppq']}, type={summary['midiType']}, "
            f"notes={summary['noteCount']}, first onset={summary['firstOnsetSeconds']} s, "
            f"last end={summary['lastEndSeconds']} s  \n"
            f"  time origin={origin}, source offset={offset} s "
            f"({side_alignment.get('offsetSource', 'default')})"
        )
    if alignment:
        lines.append("")
        lines.append(f"Times are source-relative: `{alignment.get('convention', SOURCE_TIME_CONVENTION)}`.")
    lines.append("")

    lines.append("## Per-group summary")
    lines.append("")
    for role in ("reference", "candidate"):
        summary = report[role]
        lines.append(f"### {role}")
        lines.append("")
        lines.append("| group | notes | pitch | velocity | onset s | last end s | channels | programs |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for name, group in summary["groups"].items():
            lines.append(
                f"| {name} | {group['count']} | {group['pitchRange'][0]}-{group['pitchRange'][1]} | "
                f"{group['velocityRange'][0]}-{group['velocityRange'][1]} | {group['onsetSeconds']} | "
                f"{group['lastEndSeconds']} | {group['channels']} | {group['programs']} |"
            )
        lines.append("")

    lines.append("## Comparison")
    lines.append("")
    lines.append(f"- reference notes: {counts['referenceNotes']}")
    lines.append(f"- candidate notes: {counts['candidateNotes']}")
    lines.append(f"- same-group matches: {counts['sameGroupMatches']}")
    lines.append(f"- cross-group reassignment candidates: {counts['crossGroupReassignments']}")
    lines.append(f"- reference-only notes: {counts['referenceOnly']}")
    lines.append(f"- candidate-only notes: {counts['candidateOnly']}")
    lines.append("")

    for section, title in (
        ("crossGroupReassignments", "Cross-group reassignment candidates (by group pair)"),
        ("referenceOnly", "Reference-only notes (by group)"),
        ("candidateOnly", "Candidate-only notes (by group)"),
    ):
        block = comparison[section]
        lines.append(f"### {title}")
        lines.append("")
        if "byGroupPair" in block:
            for pair, count in block["byGroupPair"].items():
                lines.append(f"- {pair}: {count}")
        elif "byGroup" in block:
            for group, count in block["byGroup"].items():
                lines.append(f"- {group}: {count}")
        if not block.get("byGroupPair") and not block.get("byGroup"):
            lines.append("- none")
        lines.append("")

    lines.append("### Octave-mismatch candidates")
    lines.append("")
    lines.append(f"count: {comparison['octaveMismatchCandidates']['count']}")
    lines.append("")

    lines.append("## Cross-group near-unisons within a file")
    lines.append("")
    for role in ("reference", "candidate"):
        block = report["nearUnisons"][role]
        lines.append(f"- {role}: {block['count']} pair(s) within {block['parameters']['onsetToleranceSeconds']} s, "
                     f"overlap >= {block['parameters']['durationOverlapFractionOfShorter']} of the shorter note")
    lines.append("")

    if params["windows"]:
        lines.append("## Time windows (absolute source seconds)")
        lines.append("")
        lines.append("| window | start | end | reference notes | candidate notes |")
        lines.append("|---|---|---|---|---|")
        for ref_window, cand_window in zip(report["windows"]["reference"], report["windows"]["candidate"]):
            lines.append(
                f"| {ref_window['name']} | {ref_window['startSeconds']} | {ref_window['endSeconds']} | "
                f"{ref_window['noteCount']} | {cand_window['noteCount']} |"
            )
        lines.append("")

    all_warnings = []
    for role in ("reference", "candidate"):
        for warning in report[role]["warnings"]:
            all_warnings.append(f"{role}: {warning}")
    lines.append("## Warnings")
    lines.append("")
    if all_warnings:
        for warning in all_warnings:
            lines.append(f"- {warning}")
    else:
        lines.append("- none")
    lines.append("")

    lines.append(
        "> A note count, a match count or a near-unison count is not an accuracy score. "
        "Use these numbers to locate passages worth listening to, not to declare a winner."
    )
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def _parse_window(raw: str) -> dict:
    # name:start:end
    parts = raw.split(":")
    if len(parts) != 3:
        raise SystemExit(f"--window must be name:startSeconds:endSeconds, got {raw!r}")
    return {"name": parts[0], "startSeconds": float(parts[1]), "endSeconds": float(parts[2])}


def parse_args(argv: list) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read-only MIDI comparison for NeuralNote experiments.")
    parser.add_argument("--reference", required=True, help="reference MIDI file")
    parser.add_argument("--candidate", required=True, help="candidate MIDI file")
    parser.add_argument("--json-out", help="write the machine-readable JSON report here")
    parser.add_argument("--markdown-out", help="write the readable Markdown report here")
    parser.add_argument("--manifest", help="experiment manifest JSON, for context and default windows")
    parser.add_argument("--onset-tolerance", type=float, default=0.03, help="matching onset tolerance, seconds")
    parser.add_argument("--near-unison-onset", type=float, default=0.03, help="near-unison onset window, seconds")
    parser.add_argument(
        "--near-unison-overlap",
        type=float,
        default=0.5,
        help="near-unison overlap fraction of the shorter note",
    )
    parser.add_argument("--top-n", type=int, default=20, help="examples to keep per section")
    parser.add_argument(
        "--window",
        action="append",
        default=[],
        help="a time window to report separately, as name:startSeconds:endSeconds (repeatable)",
    )
    parser.add_argument(
        "--reference-kind",
        choices=["full", "excerpt"],
        default="full",
        help="whether the reference is a full export or an excerpt",
    )
    parser.add_argument(
        "--candidate-kind",
        choices=["full", "excerpt"],
        default="full",
        help="whether the candidate is a full export or an excerpt",
    )
    parser.add_argument(
        "--reference-origin",
        choices=[ORIGIN_FILE, ORIGIN_SOURCE],
        default=None,
        help="reference time origin: file (offset added) or source (already source-relative)",
    )
    parser.add_argument(
        "--candidate-origin",
        choices=[ORIGIN_FILE, ORIGIN_SOURCE],
        default=None,
        help="candidate time origin: file (offset added) or source (already source-relative)",
    )
    parser.add_argument(
        "--reference-offset",
        type=float,
        default=None,
        help="reference source offset in seconds, added as source = file + offset",
    )
    parser.add_argument(
        "--candidate-offset",
        type=float,
        default=None,
        help="candidate source offset in seconds, added as source = file + offset",
    )
    parser.add_argument(
        "--map",
        action="append",
        default=[],
        help="group override, side:selector=group where side is reference|candidate|both and "
        "selector is track:<i> or channel:<n> (repeatable)",
    )
    parser.add_argument(
        "--map-reference",
        action="append",
        default=[],
        help="group override for the reference, selector=group (track:<i> or channel:<n>)",
    )
    parser.add_argument(
        "--map-candidate",
        action="append",
        default=[],
        help="group override for the candidate, selector=group (track:<i> or channel:<n>)",
    )
    parser.add_argument("--full-events", action="store_true", help="include every matched/only note event in the JSON")
    return parser.parse_args(argv)


def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])

    manifest = load_manifest(Path(args.manifest)) if args.manifest else None

    windows = [_parse_window(raw) for raw in args.window]
    if not windows and manifest is not None:
        windows = windows_from_manifest(manifest)

    reference_overrides = list(args.map) + [f"reference:{entry}" for entry in args.map_reference]
    candidate_overrides = list(args.map) + [f"candidate:{entry}" for entry in args.map_candidate]

    reference = parse_midi(Path(args.reference), "reference", reference_overrides)
    candidate = parse_midi(Path(args.candidate), "candidate", candidate_overrides)
    reference.kind = args.reference_kind
    candidate.kind = args.candidate_kind

    reference_alignment = resolve_alignment(
        "reference",
        args.reference_kind,
        args.reference_origin,
        args.reference_offset,
        manifest,
        args.reference,
    )
    candidate_alignment = resolve_alignment(
        "candidate",
        args.candidate_kind,
        args.candidate_origin,
        args.candidate_offset,
        manifest,
        args.candidate,
    )

    report = build_report(
        reference,
        candidate,
        onset_tolerance=args.onset_tolerance,
        near_unison_onset=args.near_unison_onset,
        near_unison_overlap=args.near_unison_overlap,
        top_n=args.top_n,
        windows=windows,
        manifest=manifest,
        include_full_events=args.full_events,
        reference_alignment=reference_alignment,
        candidate_alignment=candidate_alignment,
    )

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n")

    markdown = render_markdown(report)
    if args.markdown_out:
        Path(args.markdown_out).write_text(markdown)
    else:
        sys.stdout.write(markdown)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
