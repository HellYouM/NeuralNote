# Timing refinement across the crop origin

## Problem

Timing refinement converts overlapping baseline notes to crop-local time. A sustained note that
starts before the crop origin, but still sounds inside the crop, gets a negative local start. The
old source-time validator rejected it, so the whole refinement failed without reaching review.

## Fix

- `Lib/Transcription/RegionRetry.h/.cpp` — added `areValidCropLocalNoteEvents(notes, originSeconds)`.
  It keeps the note-count limit, finite/range checks and unchanged note values. A negative start is
  accepted only when `start >= -originSeconds` and `end > 0`; with `originSeconds == 0` the strict
  nonnegative-start rule still applies. `areValidNoteEvents` is unchanged.
- `Lib/Transcription/TimingRefinement.h/.cpp` — `refine()` takes a final
  `double inOriginSeconds = 0.0` and uses the crop-local validator for baseline notes. Eligibility
  is unchanged, so a note crossing the origin stays context-only and keeps its values.
- `NeuralNote/Source/TranscriptionManager.cpp` — `startTimingRefinement()` keeps overlapping notes
  (including negative local starts) and passes `inCrop.originSeconds` to `refine()`. It excludes a
  note whose end equals the effective context start (`endTime <= start`): that note no longer
  sounds inside the crop, and including it would produce a local end of exactly 0. The crop-local
  validator still requires `end > 0` for a negative start. The existing single crop-local-to-source
  offset and composition against the source-time baseline are unchanged.
- `NeuralNote/Source/RegionRetryController.cpp` — one timing-path change: the candidate check uses
  `areValidCropLocalNoteEvents` with the crop origin so a crossing context note is not rejected at
  review.
- `Tests/IntegrationTests.cpp` — two registered regressions. `testTimingRefinementCrossesCropStart()`
  covers a sustained note still sounding across the origin: selection `[2.0, 3.0]`, 1 s context
  (origin 1.0), crossing note `[0.9, 2.2]` (`[-0.1, 1.2]` locally), eligible note at 2.5 with a
  synthetic attack at 2.45, review and accept, moved onset with unchanged release, exact crossing
  note, and exact undo. `testTimingRefinementNoteEndsExactlyAtCropStart()` covers the exact
  boundary: note `[0.5, 1.0]` ends exactly at origin 1.0 and must be excluded from analysis, while
  the late note still refines and undo restores every baseline field.

## Verification

The integration regressions cover a sustained note that crosses the crop origin
and a note that ends exactly at it. They verify candidate review, preserved
note endings, and undo. Real-recording listening validation remains open.
