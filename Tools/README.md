# Offline analysis tools

These are host-side helpers for reviewing NeuralNote output. They are never part of the
plugin's inference path and never modify their inputs.

## `compare_midi.py`

Read-only comparison of two MIDI files (reference vs candidate), with per-group counts and
grouping/duplication diagnostics. It resolves delta ticks to absolute seconds through each
file's full tempo map, preserves track/channel/program identity, treats velocity-0 note-ons as
note-offs, identifies drums by channel/program convention, and matches notes one-to-one within a
documented onset tolerance, **partitioned by percussion/melodic and pitch**: a percussion hit is
never matched to a melodic note that happens to share its pitch number, and vice versa.

The result is a **matching heuristic, not ground truth**. Same-group matches, cross-group
reassignment candidates, reference-only and candidate-only events are reported as
*differences*; they are only "missed"/"false" notes when a manually checked reference says so.
Near-unisons inside one file are flagged, never deleted; a percussion hit and a melodic note at
the same pitch are never treated as a duplicate or a near-unison.

Requires `mido` (`python3 -m pip install mido`). No PyTorch, no other dependency.

### Basic comparison

```sh
python3 Tools/compare_midi.py \
    --reference /path/to/automatic2.mid \
    --candidate /path/to/conditioned2.mid \
    --json-out  report-automatic-vs-conditioned.json \
    --markdown-out report-automatic-vs-conditioned.md
```

`--json-out` is the machine-readable report; `--markdown-out` is the readable summary. Either
may be omitted. With no output flags the Markdown summary is printed to stdout.

### Reporting the song's decisive windows (absolute source seconds)

Windows are reported separately from the full-export totals:

```sh
python3 Tools/compare_midi.py \
    --reference automatic2.mid --candidate conditioned2.mid \
    --window distorted-entry:220:280 \
    --window clean-passage:300:380 \
    --markdown-out report.md
```

### Using an experiment manifest

A manifest (schema version, run id, source hash, groups, range) supplies context and can define
default windows, so the same windows are used for every run of an experiment:

```sh
python3 Tools/compare_midi.py --reference a.mid --candidate b.mid \
    --manifest /path/to/experiment-manifest.json \
    --json-out report.json --markdown-out report.md
```

### Excerpt vs full export

Label partial runs so a summary is never read as a full-song one:

```sh
python3 Tools/compare_midi.py --reference full.mid --candidate excerpt.mid \
    --candidate-kind excerpt --markdown-out report.md
```

A cropped excerpt MIDI usually starts at file time 0, so it must be aligned into the source
timeline before it is compared. Times are made source-relative with:

```
sourceSeconds = fileSeconds + sourceOffsetSeconds
```

Pass the excerpt's offset into the full source with `--reference-offset` / `--candidate-offset`
(seconds). A full export defaults to offset 0; an excerpt with no offset information is refused
rather than silently assumed to start at source zero:

```sh
python3 Tools/compare_midi.py --reference full.mid --candidate excerpt.mid \
    --candidate-kind excerpt --candidate-offset 220 \
    --window distorted-entry:220:280 --markdown-out report.md
```

If a file already stores source-relative times (for example a full-length export that keeps the
excerpt's leading silence), declare `--reference-origin source` / `--candidate-origin source`
instead. Combining `origin source` with a non-zero offset is an error, so an offset is never
applied twice. A manifest's run-level `sourceOffsetSeconds` (and optional `timeOrigin`) supplies
the same information automatically; an explicit CLI flag overrides it.

Every offset (CLI or manifest) must be a **finite** number of seconds. `NaN`, `inf` and `-inf` are
refused, since they would silently poison every derived timestamp and window count.

### Group overrides when track metadata is missing

Map a track or channel to a group explicitly (repeatable):

```sh
python3 Tools/compare_midi.py --reference a.mid --candidate b.mid \
    --map-candidate channel:9=drums \
    --map-reference track:2=electric_bass \
    --markdown-out report.md
```

`side` is `reference`, `candidate` or `both`; the selector is `track:<index>` or
`channel:<0-15>`. `--map-reference` / `--map-candidate` are shorthands for one side.

### Thresholds and report size

- `--onset-tolerance` (default 0.03 s) — one-to-one percussion/melodic+pitch matching window.
- `--near-unison-onset` (default 0.03 s) and `--near-unison-overlap` (default 0.5) — the
  cross-group near-unison flag (onset within the window and at least this fraction of the
  shorter positive-duration note overlapping). Melodic notes only.
- `--reference-offset` / `--candidate-offset` — source offset in seconds (see above); must be
  finite (`nan`/`inf` are refused).
- `--reference-origin` / `--candidate-origin` — `file` (offset added) or `source` (already
  source-relative, offset must be 0).
- `--top-n` (default 20) — examples kept per section.
- `--full-events` — include every matched/only event in the JSON (large).

See `python3 Tools/compare_midi.py --help` for the full list.

## Tests

```sh
python3 -m unittest Tools/tests/test_compare_midi.py
```

Synthetic tests cover tempo changes and differing PPQ with equivalent seconds, leading silence,
zero-velocity note-off, chords, genuine unisons, one-to-one matching, octave mismatch,
repeated/sustained notes, boundary windows, drum identification, empty/partial tracks and
malformed/ambiguous files producing warnings. They also cover the percussion/melodic partition
(a kick is not matched to a melodic note at the same pitch, and an equivalent drum hit is) and
source-time alignment (an excerpt with a 220 s offset aligns to a full export, the offset is
applied exactly once, `origin source` with a non-zero offset is refused, an excerpt with no
offset information is refused, and a non-finite offset from the CLI or a manifest is refused).
They establish report correctness, not model quality.
