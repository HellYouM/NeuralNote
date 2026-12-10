#!/usr/bin/env python3
"""Synthetic tests for Tools/compare_midi.py.

These establish that the report is computed correctly. They say nothing about model
quality: every input here is a hand-built MIDI file with known notes.

Run:
    python3 -m unittest Tools/tests/test_compare_midi.py
    # or
    python3 Tools/tests/test_compare_midi.py
"""

from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import mido

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import compare_midi as cm  # noqa: E402


DEFAULT_TEMPO = 500_000


def ticks_for(seconds: float, ppq: int, tempo: int = DEFAULT_TEMPO) -> int:
    return round(seconds * ppq * 1_000_000 / tempo)


def make_track(events, name=None):
    """events: iterable of (absolute_tick, mido message). Returns a MidiTrack."""
    track = mido.MidiTrack()
    if name is not None:
        track.append(mido.MetaMessage("track_name", name=name, time=0))
    last_tick = 0
    for tick, message in sorted(events, key=lambda item: item[0]):
        message = message.copy(time=tick - last_tick)
        track.append(message)
        last_tick = tick
    return track


def write_midi(path, tracks, ppq=480, midi_type=1):
    midi = mido.MidiFile(type=midi_type, ticks_per_beat=ppq)
    for track in tracks:
        midi.tracks.append(track)
    midi.save(str(path))
    return path


def note_on(channel, pitch, velocity=100):
    return mido.Message("note_on", channel=channel, note=pitch, velocity=velocity)


def note_off(channel, pitch):
    return mido.Message("note_off", channel=channel, note=pitch, velocity=0)


def simple_note_track(channel, program, notes, name=None):
    """notes: list of (start_tick, end_tick, pitch)."""
    events = []
    if program is not None:
        events.append((0, mido.Message("program_change", channel=channel, program=program)))
    for start_tick, end_tick, pitch in notes:
        events.append((start_tick, note_on(channel, pitch)))
        events.append((end_tick, note_off(channel, pitch)))
    return make_track(events, name=name)


class CompareMidiTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def path(self, name):
        return self.tmp / name

    # -- timing -----------------------------------------------------------------------

    def test_tempo_change_and_ppq_yield_equivalent_seconds(self):
        # 480 PPQ, flat tempo: note at tick 960 == 1.0 s.
        file_a = self.path("a.mid")
        write_midi(file_a, [simple_note_track(0, 24, [(960, 1440, 60)])], ppq=480)

        # 960 PPQ, flat tempo: note at tick 1920 == 1.0 s.
        file_b = self.path("b.mid")
        write_midi(file_b, [simple_note_track(0, 24, [(1920, 2880, 60)])], ppq=960)

        # 480 PPQ with a tempo change at tick 480 (0.5 s): the note at 1440 is 1.0 s.
        file_c = self.path("c.mid")
        track_c = make_track(
            [
                (0, mido.Message("program_change", channel=0, program=24)),
                (0, mido.MetaMessage("set_tempo", tempo=DEFAULT_TEMPO, time=0)),
                (480, mido.MetaMessage("set_tempo", tempo=250_000, time=0)),
                (1440, note_on(0, 60)),
                (1920, note_off(0, 60)),
            ]
        )
        write_midi(file_c, [track_c], ppq=480)

        parsed_a = cm.parse_midi(file_a)
        parsed_b = cm.parse_midi(file_b)
        parsed_c = cm.parse_midi(file_c)

        self.assertAlmostEqual(parsed_a.notes[0].start, 1.0, places=6)
        self.assertAlmostEqual(parsed_b.notes[0].start, 1.0, places=6)
        self.assertAlmostEqual(parsed_c.notes[0].start, 1.0, places=6)

        comparison = cm.compare_files(parsed_a, parsed_c, onset_tolerance=0.03, top_n=5)
        self.assertEqual(comparison["counts"]["sameGroupMatches"], 1)
        self.assertEqual(comparison["counts"]["referenceOnly"], 0)
        self.assertEqual(comparison["counts"]["candidateOnly"], 0)

    def test_leading_silence_is_preserved_not_trimmed(self):
        file = self.path("silence.mid")
        ppq = 480
        start = ticks_for(5.0, ppq)
        write_midi(file, [simple_note_track(0, 24, [(start, start + 480, 60)])], ppq=ppq)

        parsed = cm.parse_midi(file)
        summary = cm.summarize_file(parsed)
        self.assertAlmostEqual(summary["firstOnsetSeconds"], 5.0, places=6)
        self.assertAlmostEqual(parsed.notes[0].start, 5.0, places=6)

    # -- note pairing -----------------------------------------------------------------

    def test_zero_velocity_note_on_normalises_to_note_off(self):
        file = self.path("zerovel.mid")
        track = make_track(
            [
                (0, mido.Message("program_change", channel=0, program=24)),
                (0, mido.Message("note_on", channel=0, note=60, velocity=90)),
                (480, mido.Message("note_on", channel=0, note=60, velocity=0)),
            ]
        )
        write_midi(file, [track], ppq=480)

        parsed = cm.parse_midi(file)
        self.assertEqual(len(parsed.notes), 1)
        self.assertAlmostEqual(parsed.notes[0].duration(), 0.5, places=6)
        self.assertEqual(parsed.warnings, [])

    def test_chord_counts_every_pitch(self):
        file = self.path("chord.mid")
        ppq = 480
        track = make_track(
            [
                (0, mido.Message("program_change", channel=0, program=24)),
                (0, note_on(0, 60)),
                (0, note_on(0, 64)),
                (0, note_on(0, 67)),
                (480, note_off(0, 60)),
                (480, note_off(0, 64)),
                (480, note_off(0, 67)),
            ]
        )
        write_midi(file, [track], ppq=ppq)

        parsed = cm.parse_midi(file)
        self.assertEqual(len(parsed.notes), 3)
        self.assertEqual({n.pitch for n in parsed.notes}, {60, 64, 67})

    # -- matching ---------------------------------------------------------------------

    def test_one_to_one_matching_does_not_reuse_a_note(self):
        reference = self.path("ref.mid")
        candidate = self.path("cand.mid")
        ppq = 480
        write_midi(reference, [simple_note_track(0, 24, [(960, 1440, 60)])], ppq=ppq)
        # Two candidate notes within tolerance of the single reference note.
        write_midi(
            candidate,
            [simple_note_track(0, 24, [(960, 1440, 60), (963, 1443, 60)])],
            ppq=ppq,
        )

        parsed_reference = cm.parse_midi(reference)
        parsed_candidate = cm.parse_midi(candidate)
        comparison = cm.compare_files(parsed_reference, parsed_candidate, onset_tolerance=0.03, top_n=5)

        self.assertEqual(comparison["counts"]["sameGroupMatches"], 1)
        self.assertEqual(comparison["counts"]["candidateOnly"], 1)
        self.assertEqual(comparison["counts"]["referenceOnly"], 0)

    def test_repeated_sustained_notes_match_one_to_one(self):
        reference = self.path("ref.mid")
        candidate = self.path("cand.mid")
        ppq = 480
        notes = [(0, 480, 60), (480, 960, 60), (960, 1920, 60)]
        write_midi(reference, [simple_note_track(0, 24, notes)], ppq=ppq)
        write_midi(candidate, [simple_note_track(0, 24, notes)], ppq=ppq)

        comparison = cm.compare_files(cm.parse_midi(reference), cm.parse_midi(candidate), 0.03, 5)
        self.assertEqual(comparison["counts"]["sameGroupMatches"], 3)
        self.assertEqual(comparison["counts"]["referenceOnly"], 0)
        self.assertEqual(comparison["counts"]["candidateOnly"], 0)

    def test_octave_mismatch_is_diagnosed_not_matched(self):
        reference = self.path("ref.mid")
        candidate = self.path("cand.mid")
        ppq = 480
        write_midi(reference, [simple_note_track(0, 24, [(960, 1440, 60)])], ppq=ppq)
        write_midi(candidate, [simple_note_track(0, 24, [(960, 1440, 72)])], ppq=ppq)

        comparison = cm.compare_files(cm.parse_midi(reference), cm.parse_midi(candidate), 0.03, 5)
        self.assertEqual(comparison["counts"]["sameGroupMatches"], 0)
        self.assertEqual(comparison["counts"]["referenceOnly"], 1)
        self.assertEqual(comparison["counts"]["candidateOnly"], 1)
        self.assertEqual(comparison["octaveMismatchCandidates"]["count"], 1)

    # -- groups and drums -------------------------------------------------------------

    def test_drums_are_identified_by_channel_not_name(self):
        file = self.path("drums.mid")
        ppq = 480
        # Program 0, channel 10 (index 9): must be drums even though program 0 maps to piano.
        track = simple_note_track(9, 0, [(0, 240, 36), (480, 720, 38)], name="Piano-ish")
        melodic = simple_note_track(0, 24, [(0, 480, 60)], name="not acoustic guitar really")
        write_midi(file, [track, melodic], ppq=ppq)

        parsed = cm.parse_midi(file)
        drums = [n for n in parsed.notes if n.group == "drums"]
        guitars = [n for n in parsed.notes if n.group == "acoustic_guitar"]
        self.assertEqual(len(drums), 2)
        self.assertEqual(len(guitars), 1)
        self.assertTrue(all(n.is_drum for n in drums))
        self.assertFalse(guitars[0].is_drum)

    def test_program_128_and_96_are_drums(self):
        self.assertEqual(cm.group_label_for(cm.DRUM_PROGRAM, 0), "drums")
        self.assertEqual(cm.group_label_for(96, 0), "drums")
        self.assertEqual(cm.group_label_for(33, 0), "electric_bass")

    def test_group_override_by_channel(self):
        file = self.path("override.mid")
        write_midi(file, [simple_note_track(0, 24, [(0, 480, 60)])], ppq=480)
        parsed = cm.parse_midi(file, side="reference", raw_overrides=["reference:channel:0=bass_guitar"])
        self.assertEqual(parsed.notes[0].group, "bass_guitar")

    # -- near-unisons -----------------------------------------------------------------

    def test_same_group_unison_is_not_flagged(self):
        file = self.path("unison.mid")
        ppq = 480
        track = make_track(
            [
                (0, mido.Message("program_change", channel=0, program=24)),
                (0, note_on(0, 60)),
                (0, note_on(0, 60)),
                (480, note_off(0, 60)),
                (480, note_off(0, 60)),
            ]
        )
        write_midi(file, [track], ppq=ppq)
        parsed = cm.parse_midi(file)
        self.assertEqual(len(parsed.notes), 2)
        result = cm.find_near_unisons(parsed, onset_tolerance=0.03, overlap_fraction=0.5)
        self.assertEqual(result["count"], 0)

    def test_cross_group_near_unison_is_flagged(self):
        file = self.path("crossunison.mid")
        ppq = 480
        acoustic = simple_note_track(0, 24, [(0, 480, 60)])
        electric = simple_note_track(1, 26, [(5, 480, 60)])  # 5 ticks later, same pitch
        write_midi(file, [acoustic, electric], ppq=ppq)
        parsed = cm.parse_midi(file)

        result = cm.find_near_unisons(parsed, onset_tolerance=0.03, overlap_fraction=0.5)
        self.assertEqual(result["count"], 1)
        pair = result["examples"][0]
        self.assertEqual(pair["pitch"], 60)
        self.assertNotEqual(pair["first"]["group"], pair["second"]["group"])

    def test_short_overlap_is_not_a_near_unison(self):
        file = self.path("shortoverlap.mid")
        ppq = 480
        # Onsets are within tolerance (28 ticks = 0.029 s at 480 PPQ / 120 BPM), but the
        # shorter note (40 ticks) only overlaps 12 ticks of the longer one -> 0.3 of the
        # shorter, below the 0.5 threshold.
        acoustic = simple_note_track(0, 24, [(0, 40, 60)])
        electric = simple_note_track(1, 26, [(28, 480, 60)])
        write_midi(file, [acoustic, electric], ppq=ppq)
        parsed = cm.parse_midi(file)
        result = cm.find_near_unisons(parsed, onset_tolerance=0.03, overlap_fraction=0.5)
        self.assertEqual(result["count"], 0)

    # -- windows ----------------------------------------------------------------------

    def test_window_boundary_rule_is_half_open(self):
        file = self.path("windows.mid")
        ppq = 480
        # Note A: exactly fills [1.0, 2.0). Note B: starts exactly at 2.0.
        note_a = (ticks_for(1.0, ppq), ticks_for(2.0, ppq), 60)
        note_b = (ticks_for(2.0, ppq), ticks_for(3.0, ppq), 62)
        write_midi(file, [simple_note_track(0, 24, [note_a, note_b])], ppq=ppq)
        parsed = cm.parse_midi(file)

        report = cm.window_report(parsed, [{"name": "w", "startSeconds": 1.0, "endSeconds": 2.0}])
        self.assertEqual(report[0]["noteCount"], 1)
        self.assertEqual(report[0]["byGroup"], {"acoustic_guitar": 1})

    def test_zero_length_note_counts_at_its_onset(self):
        file = self.path("zerolen.mid")
        ppq = 480
        tick = ticks_for(1.5, ppq)
        write_midi(file, [simple_note_track(0, 24, [(tick, tick, 60)])], ppq=ppq)
        parsed = cm.parse_midi(file)
        self.assertEqual(len(parsed.notes), 1)
        inside = cm.window_report(parsed, [{"name": "w", "startSeconds": 1.0, "endSeconds": 2.0}])
        outside = cm.window_report(parsed, [{"name": "w2", "startSeconds": 2.0, "endSeconds": 3.0}])
        self.assertEqual(inside[0]["noteCount"], 1)
        self.assertEqual(outside[0]["noteCount"], 0)

    # -- empty / partial / malformed --------------------------------------------------

    def test_conductor_track_is_excluded_from_note_counts(self):
        file = self.path("conductor.mid")
        ppq = 480
        conductor = make_track(
            [
                (0, mido.MetaMessage("set_tempo", tempo=DEFAULT_TEMPO, time=0)),
                (ppq, mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0)),
            ],
            name="Conductor",
        )
        melodic = simple_note_track(0, 24, [(0, 480, 60)], name="Guitar")
        write_midi(file, [conductor, melodic], ppq=ppq)

        parsed = cm.parse_midi(file)
        self.assertEqual(len(parsed.notes), 1)
        conductor_info = parsed.tracks[0]
        self.assertTrue(conductor_info.is_conductor)
        self.assertEqual(conductor_info.note_count, 0)

    def test_empty_files_compare_without_error(self):
        file = self.path("empty.mid")
        write_midi(file, [make_track([], name="Conductor")], ppq=480)
        parsed = cm.parse_midi(file)
        self.assertEqual(len(parsed.notes), 0)
        comparison = cm.compare_files(parsed, parsed, 0.03, 5)
        self.assertEqual(comparison["counts"]["referenceNotes"], 0)
        self.assertEqual(comparison["counts"]["sameGroupMatches"], 0)

    def test_unmatched_note_pairs_produce_warnings(self):
        file = self.path("unmatched.mid")
        ppq = 480
        track = make_track(
            [
                (0, mido.Message("program_change", channel=0, program=24)),
                (0, note_on(0, 60)),  # never closed
                (480, note_off(0, 62)),  # never opened
            ]
        )
        write_midi(file, [track], ppq=ppq)
        parsed = cm.parse_midi(file)
        joined = " | ".join(parsed.warnings)
        self.assertIn("never closed", joined)
        self.assertIn("no matching note-on", joined)

    def test_multi_group_track_is_flagged_ambiguous(self):
        file = self.path("ambiguous.mid")
        ppq = 480
        track = make_track(
            [
                (0, mido.Message("program_change", channel=0, program=24)),
                (0, note_on(0, 60)),
                (480, note_off(0, 60)),
                (480, mido.Message("program_change", channel=0, program=26)),
                (480, note_on(0, 64)),
                (960, note_off(0, 64)),
            ]
        )
        write_midi(file, [track], ppq=ppq)
        parsed = cm.parse_midi(file)
        self.assertTrue(any("ambiguous" in warning for warning in parsed.warnings))

    def test_type_two_file_is_warned(self):
        file = self.path("type2.mid")
        write_midi(file, [simple_note_track(0, 24, [(0, 480, 60)])], ppq=480, midi_type=2)
        parsed = cm.parse_midi(file)
        self.assertTrue(any("type 2" in warning.lower() for warning in parsed.warnings))

    def test_unreadable_file_raises_value_error(self):
        bad = self.path("bad.mid")
        bad.write_bytes(b"not a midi file at all")
        with self.assertRaises(ValueError):
            cm.parse_midi(bad)

    # -- drums are never matched to melodic notes -------------------------------------

    def test_kick_is_not_matched_to_melodic_note_at_the_same_pitch(self):
        reference = self.path("ref.mid")
        candidate = self.path("cand.mid")
        ppq = 480
        # Channel 10 (index 9) = drums; pitch 36 is the kick.
        write_midi(reference, [simple_note_track(9, None, [(960, 1440, 36)])], ppq=ppq)
        # Melodic bass at the very same pitch number.
        write_midi(candidate, [simple_note_track(0, 33, [(960, 1440, 36)])], ppq=ppq)

        comparison = cm.compare_files(cm.parse_midi(reference), cm.parse_midi(candidate), 0.03, 5)
        self.assertEqual(comparison["counts"]["sameGroupMatches"], 0)
        self.assertEqual(comparison["counts"]["referenceOnly"], 1)
        self.assertEqual(comparison["counts"]["candidateOnly"], 1)

    def test_drum_hits_match_drum_hits(self):
        reference = self.path("ref.mid")
        candidate = self.path("cand.mid")
        ppq = 480
        write_midi(reference, [simple_note_track(9, None, [(960, 1440, 36)])], ppq=ppq)
        write_midi(candidate, [simple_note_track(9, None, [(964, 1444, 36)])], ppq=ppq)

        comparison = cm.compare_files(cm.parse_midi(reference), cm.parse_midi(candidate), 0.03, 5)
        self.assertEqual(comparison["counts"]["sameGroupMatches"], 1)
        self.assertEqual(comparison["counts"]["referenceOnly"], 0)
        self.assertEqual(comparison["counts"]["candidateOnly"], 0)

    def test_melodic_cross_group_reassignment_still_detected(self):
        reference = self.path("ref.mid")
        candidate = self.path("cand.mid")
        ppq = 480
        write_midi(reference, [simple_note_track(0, 24, [(960, 1440, 60)])], ppq=ppq)
        write_midi(candidate, [simple_note_track(0, 26, [(960, 1440, 60)])], ppq=ppq)

        comparison = cm.compare_files(cm.parse_midi(reference), cm.parse_midi(candidate), 0.03, 5)
        self.assertEqual(comparison["counts"]["crossGroupReassignments"], 1)
        self.assertEqual(comparison["counts"]["referenceOnly"], 0)
        self.assertEqual(comparison["counts"]["candidateOnly"], 0)

    def test_drum_and_melodic_unison_not_flagged_as_near_unison(self):
        file = self.path("drumnmelodic.mid")
        ppq = 480
        write_midi(
            file,
            [
                simple_note_track(9, None, [(0, 480, 36)]),  # drum channel
                simple_note_track(0, 33, [(0, 480, 36)]),  # melodic, same pitch
            ],
            ppq=ppq,
        )
        parsed = cm.parse_midi(file)
        result = cm.find_near_unisons(parsed, onset_tolerance=0.03, overlap_fraction=0.5)
        self.assertEqual(result["count"], 0)

    def test_octave_check_ignores_percussion(self):
        reference = self.path("ref.mid")
        candidate = self.path("cand.mid")
        ppq = 480
        write_midi(reference, [simple_note_track(9, None, [(960, 1440, 36)])], ppq=ppq)
        write_midi(candidate, [simple_note_track(0, 33, [(960, 1440, 48)])], ppq=ppq)

        comparison = cm.compare_files(cm.parse_midi(reference), cm.parse_midi(candidate), 0.03, 5)
        self.assertEqual(comparison["octaveMismatchCandidates"]["count"], 0)

    # -- source-time alignment --------------------------------------------------------

    def test_excerpt_offset_aligns_with_full_export(self):
        reference = self.path("full.mid")
        candidate = self.path("excerpt.mid")
        ppq = 480
        write_midi(reference, [simple_note_track(0, 24, [(ticks_for(220.0, ppq), ticks_for(221.0, ppq), 60)])], ppq=ppq)
        # The excerpt is a crop that starts at source time 220 s, so its own file time is 0 s.
        write_midi(candidate, [simple_note_track(0, 24, [(0, ticks_for(1.0, ppq), 60)])], ppq=ppq)

        report = cm.build_report(
            cm.parse_midi(reference),
            cm.parse_midi(candidate),
            onset_tolerance=0.03,
            near_unison_onset=0.03,
            near_unison_overlap=0.5,
            top_n=5,
            windows=[],
            manifest=None,
            include_full_events=False,
            reference_alignment={"kind": "full", "origin": cm.ORIGIN_FILE, "offsetSeconds": 0.0},
            candidate_alignment={"kind": "excerpt", "origin": cm.ORIGIN_FILE, "offsetSeconds": 220.0},
        )
        counts = report["comparison"]["counts"]
        self.assertEqual(counts["sameGroupMatches"], 1)
        self.assertEqual(counts["referenceOnly"], 0)
        self.assertEqual(counts["candidateOnly"], 0)

    def test_window_report_uses_source_relative_times(self):
        reference = self.path("full.mid")
        candidate = self.path("excerpt.mid")
        ppq = 480
        write_midi(reference, [simple_note_track(0, 24, [(ticks_for(220.0, ppq), ticks_for(221.0, ppq), 60)])], ppq=ppq)
        write_midi(candidate, [simple_note_track(0, 24, [(0, ticks_for(1.0, ppq), 60)])], ppq=ppq)

        report = cm.build_report(
            cm.parse_midi(reference),
            cm.parse_midi(candidate),
            onset_tolerance=0.03,
            near_unison_onset=0.03,
            near_unison_overlap=0.5,
            top_n=5,
            windows=[{"name": "distorted", "startSeconds": 220.0, "endSeconds": 280.0}],
            manifest=None,
            include_full_events=False,
            reference_alignment={"kind": "full", "origin": cm.ORIGIN_FILE, "offsetSeconds": 0.0},
            candidate_alignment={"kind": "excerpt", "origin": cm.ORIGIN_FILE, "offsetSeconds": 220.0},
        )
        self.assertEqual(report["windows"]["reference"][0]["noteCount"], 1)
        self.assertEqual(report["windows"]["candidate"][0]["noteCount"], 1)

    def test_normalize_applies_offset_once_and_keeps_provenance(self):
        file = self.path("excerpt.mid")
        write_midi(file, [simple_note_track(0, 24, [(0, 480, 60)])], ppq=480)
        parsed = cm.parse_midi(file)
        before = [(n.start, n.end) for n in parsed.notes]

        normalized = cm.normalize_to_source(parsed, 220.0, cm.ORIGIN_FILE)
        self.assertAlmostEqual(normalized.notes[0].start, 220.0, places=6)
        self.assertAlmostEqual(normalized.notes[0].file_start, before[0][0], places=6)
        # The original is untouched.
        self.assertEqual([(n.start, n.end) for n in parsed.notes], before)

        # origin="source" never adds the offset a second time.
        already_source = cm.normalize_to_source(normalized, 0.0, cm.ORIGIN_SOURCE)
        self.assertAlmostEqual(already_source.notes[0].start, 220.0, places=6)

    def test_origin_source_with_nonzero_offset_is_refused(self):
        with self.assertRaises(SystemExit):
            cm.resolve_alignment("candidate", "excerpt", cm.ORIGIN_SOURCE, 220.0, None, "x.mid")

    def test_excerpt_without_alignment_is_refused(self):
        with self.assertRaises(SystemExit):
            cm.resolve_alignment("candidate", "excerpt", None, None, None, "x.mid")

    def test_full_export_without_offset_defaults_to_zero(self):
        alignment = cm.resolve_alignment("reference", "full", None, None, None, "x.mid")
        self.assertEqual(alignment["origin"], cm.ORIGIN_FILE)
        self.assertEqual(alignment["offsetSeconds"], 0.0)

    def test_manifest_source_offset_is_used(self):
        manifest = {
            "runs": [
                {
                    "runId": "r1",
                    "sourceOffsetSeconds": 220.0,
                    "outputs": [{"path": "candidate.mid"}],
                }
            ]
        }
        alignment = cm.resolve_alignment("candidate", "excerpt", None, None, manifest, "candidate.mid")
        self.assertEqual(alignment["offsetSeconds"], 220.0)
        self.assertEqual(alignment["offsetSource"], "manifest")

    def test_cli_offset_overrides_manifest(self):
        manifest = {
            "runs": [
                {
                    "runId": "r1",
                    "sourceOffsetSeconds": 220.0,
                    "outputs": [{"path": "candidate.mid"}],
                }
            ]
        }
        alignment = cm.resolve_alignment("candidate", "excerpt", None, 300.0, manifest, "candidate.mid")
        self.assertEqual(alignment["offsetSeconds"], 300.0)
        self.assertEqual(alignment["offsetSource"], "cli")

    def test_non_finite_cli_offset_is_refused(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(SystemExit):
                cm.resolve_alignment("candidate", "excerpt", None, bad, None, "x.mid")

    def test_non_finite_manifest_offset_is_refused(self):
        # Python's json.loads accepts NaN/Infinity, so a manifest can carry one; it must be refused.
        manifest_path = self.path("manifest.json")
        manifest_path.write_text('{"runs": [{"runId": "r", "sourceOffsetSeconds": NaN, "outputs": [{"path": "c.mid"}]}]}')
        manifest = cm.load_manifest(manifest_path)

        for bad in (float("nan"), float("inf"), float("-inf")):
            manifest["runs"][0]["sourceOffsetSeconds"] = bad
            with self.assertRaises(SystemExit):
                cm.resolve_alignment("candidate", "excerpt", None, None, manifest, "c.mid")

    def test_non_finite_alignment_passed_to_build_report_is_refused(self):
        reference = self.path("a.mid")
        candidate = self.path("b.mid")
        write_midi(reference, [simple_note_track(0, 24, [(0, 480, 60)])], ppq=480)
        write_midi(candidate, [simple_note_track(0, 24, [(0, 480, 60)])], ppq=480)

        with self.assertRaises(SystemExit):
            cm.build_report(
                cm.parse_midi(reference),
                cm.parse_midi(candidate),
                onset_tolerance=0.03,
                near_unison_onset=0.03,
                near_unison_overlap=0.5,
                top_n=5,
                windows=[],
                manifest=None,
                include_full_events=False,
                candidate_alignment={
                    "kind": "excerpt",
                    "path": str(candidate),
                    "origin": cm.ORIGIN_FILE,
                    "offsetSeconds": float("nan"),
                    "offsetSource": "cli",
                },
            )

    # -- read-only guarantee ----------------------------------------------------------

    def test_inputs_are_never_modified(self):
        reference = self.path("ref.mid")
        candidate = self.path("cand.mid")
        write_midi(reference, [simple_note_track(0, 24, [(0, 480, 60)])], ppq=480)
        write_midi(candidate, [simple_note_track(0, 26, [(0, 480, 60)])], ppq=480)
        before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (reference, candidate)}

        report = cm.build_report(
            cm.parse_midi(reference),
            cm.parse_midi(candidate),
            onset_tolerance=0.03,
            near_unison_onset=0.03,
            near_unison_overlap=0.5,
            top_n=5,
            windows=[],
            manifest=None,
            include_full_events=True,
        )
        cm.render_markdown(report)

        after = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (reference, candidate)}
        self.assertEqual(before, after)

    def test_markdown_renders_without_errors(self):
        reference = self.path("ref.mid")
        candidate = self.path("cand.mid")
        write_midi(reference, [simple_note_track(0, 24, [(0, 480, 60)])], ppq=480)
        write_midi(candidate, [simple_note_track(0, 26, [(0, 480, 60)])], ppq=480)
        report = cm.build_report(
            cm.parse_midi(reference),
            cm.parse_midi(candidate),
            onset_tolerance=0.03,
            near_unison_onset=0.03,
            near_unison_overlap=0.5,
            top_n=5,
            windows=[{"name": "w", "startSeconds": 0.0, "endSeconds": 1.0}],
            manifest=None,
            include_full_events=False,
        )
        markdown = cm.render_markdown(report)
        self.assertIn("# MIDI comparison report", markdown)
        self.assertIn("acoustic_guitar", markdown)


if __name__ == "__main__":
    unittest.main(verbosity=2)
