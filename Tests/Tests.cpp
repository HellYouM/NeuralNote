// Modified by HellYouM for the NeuralNote fork.

#include <JuceHeader.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <limits>
#include <map>
#include <mutex>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "BatchJob.h"
#include "BatchOutputs.h"
#include "BatchQueueStore.h"
#include "DynamicsEstimator.h"
#include "InstrumentInfo.h"
#include "InstrumentPreset.h"
#include "InstrumentPresetSettings.h"
#include "InstrumentPresetState.h"
#include "InstrumentProfile.h"
#include "InstrumentProfileStore.h"
#include "InstrumentSelection.h"
#include "MidiFileWriter.h"
#include "NoteEvent.h"
#include "NoteRangeFilter.h"
#include "NoteScheduler.h"
#include "RegionRetry.h"
#include "RegionRetryController.h"
#include "RegionRetryState.h"
#include "StemSet.h"
#include "GuitarSplit.h"
#include "TimingRefinement.h"
#include "TranscriptionResult.h"
#include "NnId.h"
#include "PianoRollRange.h"
#include "SynthEvent.h"
#include "TranscriptionConstants.h"
#include "WaveformBars.h"
#include "WaveformPeaks.h"

// NoteScheduler is the one place that decides when a note stops, for the synth and for the plugin's
// MIDI output alike, and it does so while the note list is replaced under it every few seconds by a
// streaming transcription. Its invariant -- every note-on is followed by a matching note-off -- is
// what these check, by driving it block by block and tracking what a consumer would be holding.
//
// The rest of the plugin still has no coverage; see the workspace's todo.

namespace
{

constexpr double SAMPLE_RATE = 48000.0;
constexpr int BLOCK_SIZE = 512;
constexpr double BLOCK_SECONDS = BLOCK_SIZE / SAMPLE_RATE;

int gFailures = 0;

void check(bool inCondition, const std::string& inWhat)
{
    if (!inCondition) {
        gFailures += 1;
        std::printf("FAIL: %s\n", inWhat.c_str());
    }
}

NoteEvent makeNote(double inStart, double inEnd, int inPitch, int inProgram = 0)
{
    NoteEvent note;
    note.startTime = inStart;
    note.endTime = inEnd;
    note.pitch = inPitch;
    note.amplitude = 100.0 / 127.0;
    note.program = inProgram;
    return note;
}

/**
 * Field-by-field note-vector comparison. Not NoteEvent's defaulted operator==, which warns under
 * -Wfloat-equal; exactlyEqual says the same thing without the warning.
 */
bool sameNotes(const std::vector<NoteEvent>& inA, const std::vector<NoteEvent>& inB)
{
    if (inA.size() != inB.size()) {
        return false;
    }

    for (std::size_t i = 0; i < inA.size(); ++i) {
        if (inA[i].pitch != inB[i].pitch || inA[i].program != inB[i].program
            || !juce::exactlyEqual(inA[i].startTime, inB[i].startTime)
            || !juce::exactlyEqual(inA[i].endTime, inB[i].endTime)
            || !juce::exactlyEqual(inA[i].amplitude, inB[i].amplitude)) {
            return false;
        }
    }

    return true;
}

// Two arbitrary distinct melodic instruments, and drums, for the multi-instrument tests.
constexpr int PIANO = 0;
constexpr int BASS = 33;
constexpr int DRUMS = msl::DRUM_PROGRAM;

/** What a synth or a host would be holding, rebuilt from the buffers the scheduler produced. */
class SoundingNotes
{
public:
    void consume(const MidiBuffer& inBuffer)
    {
        for (const auto& metadata: inBuffer) {
            const MidiMessage message = metadata.getMessage();

            if (message.isNoteOn()) {
                mCounts[message.getNoteNumber()] += 1;
                check(mCounts[message.getNoteNumber()] <= 1,
                      "note " + std::to_string(message.getNoteNumber()) + " started twice without stopping");
            } else if (message.isNoteOff()) {
                mCounts[message.getNoteNumber()] -= 1;
                check(mCounts[message.getNoteNumber()] >= 0,
                      "note " + std::to_string(message.getNoteNumber()) + " stopped without starting");
            }
        }
    }

    int total() const
    {
        int sum = 0;

        for (const auto& [pitch, count]: mCounts) {
            sum += count;
        }

        return sum;
    }

private:
    std::map<int, int> mCounts;
};

/**
 * The same, for the synth's side of the output. Keyed on the instrument as well as the pitch,
 * because that is what the synth can tell apart and the MidiBuffer cannot.
 */
class SoundingVoices
{
public:
    void consume(std::span<const SynthEvent> inEvents)
    {
        int previous_offset = 0;

        for (const SynthEvent& event: inEvents) {
            check(event.sampleOffset >= previous_offset, "synth events are in sample order");
            previous_offset = event.sampleOffset;

            const auto key = std::make_pair(event.program, event.pitch);

            if (event.isNoteOn) {
                mCounts[key] += 1;
                check(mCounts[key] <= 1, "voice started twice without stopping");
            } else {
                mCounts[key] -= 1;
                check(mCounts[key] >= 0, "voice stopped without starting");
            }
        }
    }

    int total() const
    {
        int sum = 0;

        for (const auto& [key, count]: mCounts) {
            sum += count;
        }

        return sum;
    }

    int countFor(int inProgram) const
    {
        int sum = 0;

        for (const auto& [key, count]: mCounts) {
            if (key.first == inProgram) {
                sum += count;
            }
        }

        return sum;
    }

private:
    std::map<std::pair<int, int>, int> mCounts;
};

/** Runs blocks until inSeconds of transport time has passed, feeding everything to ioSounding. */
void runFor(NoteScheduler& ioScheduler,
            SoundingNotes& ioSounding,
            double inSeconds,
            bool inIsPlaying = true,
            SoundingVoices* ioVoices = nullptr)
{
    MidiBuffer buffer;

    for (int i = 0; i < static_cast<int>(std::ceil(inSeconds / BLOCK_SECONDS)); ++i) {
        buffer.clear();
        ioScheduler.renderNextBlock(buffer, BLOCK_SIZE, inIsPlaying);
        ioSounding.consume(buffer);

        if (ioVoices != nullptr) {
            ioVoices->consume(ioScheduler.getSynthEvents());
        }
    }
}

void setUp(NoteScheduler& ioScheduler, std::vector<NoteEvent> inNotes)
{
    ioScheduler.setSampleRate(SAMPLE_RATE);
    ioScheduler.setNotes(inNotes);
}

void testNotesStartAndStop()
{
    NoteScheduler scheduler;
    setUp(scheduler, {makeNote(0.1, 0.5, 60), makeNote(0.2, 0.3, 64)});
    SoundingNotes sounding;

    runFor(scheduler, sounding, 0.25);
    check(sounding.total() == 2, "both notes sounding mid-flight");

    runFor(scheduler, sounding, 0.5);
    check(sounding.total() == 0, "everything released once the notes are over");
    check(scheduler.getNumActiveNotes() == 0, "scheduler holds nothing after the notes are over");
}

void testShortNoteDoesNotSpanTwoBlocks()
{
    // A drum hit is 10 ms, shorter than the 10.67 ms block used here. One that fits entirely
    // inside a block has to start and stop within it, or every hit would be stretched to a block.
    NoteScheduler scheduler;
    setUp(scheduler, {makeNote(0.001, 0.009, 38)});

    MidiBuffer buffer;
    scheduler.renderNextBlock(buffer, BLOCK_SIZE, true);

    SoundingNotes sounding;
    sounding.consume(buffer);

    check(sounding.total() == 0, "a 10 ms note is over within one block");
}

void testSwapKeepsHeldNoteAndStopsRemovedOne()
{
    // What a streaming transcription does ~48 times a song: replace the list under a running
    // playhead. A note the new list still has must not be re-articulated; one it dropped must stop.
    NoteScheduler scheduler;
    setUp(scheduler, {makeNote(0.1, 10.0, 60), makeNote(0.1, 10.0, 67)});
    SoundingNotes sounding;

    runFor(scheduler, sounding, 0.3);
    check(sounding.total() == 2, "both long notes sounding before the swap");

    std::vector<NoteEvent> replacement = {makeNote(0.1, 10.0, 60)};
    scheduler.setNotes(replacement);

    runFor(scheduler, sounding, 0.05);
    check(sounding.total() == 1, "the dropped note stopped, the surviving one did not restart");

    runFor(scheduler, sounding, 10.0);
    check(sounding.total() == 0, "the survivor still stops at its own end time");
}

void testSwapToEmptyListStopsEverything()
{
    // The cancel and clear path: the transcription is thrown away while notes are sounding.
    NoteScheduler scheduler;
    setUp(scheduler, {makeNote(0.1, 30.0, 60), makeNote(0.1, 30.0, 64)});
    SoundingNotes sounding;

    runFor(scheduler, sounding, 0.3);
    check(sounding.total() == 2, "notes sounding before the list is dropped");

    std::vector<NoteEvent> nothing;
    scheduler.setNotes(nothing);

    runFor(scheduler, sounding, 0.05);
    check(sounding.total() == 0, "dropping the note list releases everything");
}

void testStopAndSeekRelease()
{
    NoteScheduler scheduler;
    setUp(scheduler, {makeNote(0.1, 30.0, 60)});
    SoundingNotes sounding;

    runFor(scheduler, sounding, 0.3);
    check(sounding.total() == 1, "note sounding before the transport stops");

    scheduler.stopAllNotes();
    runFor(scheduler, sounding, BLOCK_SECONDS, false);
    check(sounding.total() == 0, "stopping the transport releases what was sounding");

    runFor(scheduler, sounding, 0.3);
    check(sounding.total() == 1, "and it sounds again once playing resumes");

    scheduler.setTimeSeconds(20.0);
    runFor(scheduler, sounding, 0.05);
    check(sounding.total() == 1, "a seek inside the note re-articulates rather than doubling it");

    scheduler.setTimeSeconds(29.99);
    runFor(scheduler, sounding, 0.5);
    check(sounding.total() == 0, "and the note still ends where it ends");
}

void testResetReleases()
{
    NoteScheduler scheduler;
    setUp(scheduler, {makeNote(0.1, 30.0, 60)});
    SoundingNotes sounding;

    runFor(scheduler, sounding, 0.3);
    check(sounding.total() == 1, "note sounding before reset");

    scheduler.reset();
    runFor(scheduler, sounding, BLOCK_SECONDS, false);
    check(sounding.total() == 0, "reset releases what was sounding");
    check(scheduler.getTimeSeconds() == 0.0, "reset rewinds");
}

void testRetriggerReleasesFirst()
{
    // Back-to-back notes on one pitch. Without an explicit release the second note-on and the first
    // note-off would cancel out, and the pitch would be left sounding.
    NoteScheduler scheduler;
    setUp(scheduler, {makeNote(0.1, 0.2, 60), makeNote(0.2, 0.3, 60)});
    SoundingNotes sounding;

    runFor(scheduler, sounding, 0.25);
    check(sounding.total() == 1, "exactly one instance of the pitch sounding across the retrigger");

    runFor(scheduler, sounding, 0.2);
    check(sounding.total() == 0, "and it is released at the end");
}

void testPolyphonyCeilingStealsRatherThanLeaks()
{
    // More simultaneous notes than the table holds. Stealing has to emit the note-off it is
    // replacing, or the ceiling itself becomes a source of hanging notes.
    std::vector<NoteEvent> notes;

    for (std::size_t i = 0; i < NoteScheduler::MAX_ACTIVE_NOTES + 32; ++i) {
        notes.push_back(makeNote(0.1, 30.0, static_cast<int>(i % 128)));
    }

    NoteScheduler scheduler;
    setUp(scheduler, notes);
    SoundingNotes sounding;

    runFor(scheduler, sounding, 0.3);
    check(sounding.total() <= static_cast<int>(NoteScheduler::MAX_ACTIVE_NOTES),
          "never more sounding than the table can track");

    scheduler.stopAllNotes();
    runFor(scheduler, sounding, BLOCK_SECONDS, false);
    check(sounding.total() == 0, "and all of them can still be released");
}

void testStreamingSwapsNeverLeaveANoteSounding()
{
    // The whole feature end to end: a note list that grows a chunk at a time under a running
    // playhead, then stops. Nothing may be left sounding.
    std::vector<NoteEvent> notes;
    NoteScheduler scheduler;
    setUp(scheduler, {});
    SoundingNotes sounding;

    for (int chunk = 0; chunk < 12; ++chunk) {
        for (int i = 0; i < 20; ++i) {
            const double start = chunk * 5.0 + i * 0.25;
            // A mix of short hits and notes running across the next chunk boundary.
            notes.push_back(makeNote(start, start + (i % 3 == 0 ? 0.01 : 6.0), 40 + (i * 7) % 48));
        }

        std::vector<NoteEvent> copy = notes;
        scheduler.setNotes(copy);
        runFor(scheduler, sounding, 5.0);
    }

    scheduler.stopAllNotes();
    runFor(scheduler, sounding, BLOCK_SECONDS, false);

    check(sounding.total() == 0, "nothing left sounding after a full streaming run");
    check(scheduler.getNumActiveNotes() == 0, "and the scheduler agrees");
}

void testTwoInstrumentsShareAPitch()
{
    // Two instruments on the same note is ordinary music. Keyed on pitch alone -- as this was
    // before instruments existed -- the second note-on would release the first.
    NoteScheduler scheduler;
    setUp(scheduler, {makeNote(0.1, 1.0, 60, PIANO), makeNote(0.2, 1.0, 60, BASS)});
    SoundingNotes sounding;
    SoundingVoices voices;

    runFor(scheduler, sounding, 0.5, true, &voices);
    check(voices.total() == 2, "both instruments sounding the shared pitch");
    check(voices.countFor(PIANO) == 1, "the piano note survived the bass starting on its pitch");

    // The MidiBuffer has one channel, where a pitch is simply on or off, so it can only report the
    // pitch as open once. What it must not do is report it twice and then close it early --
    // SoundingNotes checks exactly that as it consumes.
    check(sounding.total() == 1, "flattened MIDI holds the shared pitch open once");

    runFor(scheduler, sounding, 1.0, true, &voices);
    check(voices.total() == 0, "both released");
    check(sounding.total() == 0, "and the MIDI pitch closed");
}

void testRetriggerOnlyReleasesTheSameInstrument()
{
    // A retrigger must release the previous note on that instrument, and only there.
    NoteScheduler scheduler;
    setUp(scheduler, {makeNote(0.1, 5.0, 60, BASS), makeNote(0.1, 0.2, 60, PIANO), makeNote(0.2, 0.4, 60, PIANO)});
    SoundingNotes sounding;
    SoundingVoices voices;

    runFor(scheduler, sounding, 0.3, true, &voices);
    check(voices.countFor(PIANO) == 1, "one piano note across the retrigger");
    check(voices.countFor(BASS) == 1, "the bass note is untouched by the piano retriggering");

    scheduler.stopAllNotes();
    runFor(scheduler, sounding, BLOCK_SECONDS, false, &voices);
    check(voices.total() == 0, "everything released");
    check(sounding.total() == 0, "on both outputs");
}

void testSwapReAnchorsPerInstrument()
{
    // Re-anchoring after a list swap looks up the note covering the playhead. Keyed on pitch alone
    // it could match the other instrument's note and keep a dropped one sounding.
    NoteScheduler scheduler;
    setUp(scheduler, {makeNote(0.0, 10.0, 60, PIANO), makeNote(0.0, 10.0, 60, BASS)});
    SoundingNotes sounding;
    SoundingVoices voices;

    runFor(scheduler, sounding, 0.5, true, &voices);
    check(voices.total() == 2, "both sounding before the swap");

    // The bass note is gone from the new list; the piano's is not.
    std::vector<NoteEvent> without_bass = {makeNote(0.0, 10.0, 60, PIANO)};
    scheduler.setNotes(without_bass);

    runFor(scheduler, sounding, 0.1, true, &voices);
    check(voices.countFor(BASS) == 0, "the dropped instrument's note stopped");
    check(voices.countFor(PIANO) == 1, "the surviving one kept playing");
    check(sounding.total() == 1, "and the pitch stays open on the wire, because one voice still has it");

    scheduler.stopAllNotes();
    runFor(scheduler, sounding, BLOCK_SECONDS, false, &voices);
    check(voices.total() == 0, "everything released at the end");
    check(sounding.total() == 0, "on both outputs");
}

void testStopReleasesEveryInstrument()
{
    NoteScheduler scheduler;
    setUp(scheduler, {makeNote(0.1, 30.0, 60, PIANO), makeNote(0.1, 30.0, 40, BASS), makeNote(0.1, 0.11, 36, DRUMS)});
    SoundingNotes sounding;
    SoundingVoices voices;

    runFor(scheduler, sounding, 0.5, true, &voices);
    check(voices.total() == 2, "the two sustained instruments are sounding, the drum hit is over");

    scheduler.stopAllNotes();
    runFor(scheduler, sounding, BLOCK_SECONDS, false, &voices);
    check(voices.total() == 0, "a stop releases every instrument");
    check(sounding.total() == 0, "and the MIDI output too");
}

void testMergeKeepsInstrumentsApart()
{
    std::vector<NoteEvent> notes = {makeNote(0.0, 1.0, 60, PIANO), makeNote(0.5, 1.5, 60, BASS)};
    NoteEvent::mergeOverlappingNotesWithSamePitch(notes);
    check(notes.size() == 2, "overlapping notes of different instruments are not merged");

    notes = {makeNote(0.0, 1.0, 60, PIANO), makeNote(0.5, 1.5, 60, PIANO)};
    NoteEvent::mergeOverlappingNotesWithSamePitch(notes);
    check(notes.size() == 1, "overlapping notes of the same instrument still are");
    check(notes.front().endTime == 1.5, "and the merged note runs to the later end");
}

// The piano roll's note range. Two rules that can pull against each other: it must cover every
// transcribed note, and it must be long enough to fill the column it is drawn in. The second is
// what decides how far past the notes it opens, and getting it wrong either crops notes or leaves
// the keyboard floating in a gap.

void testDisplayRangeFillsTheComponentWhenEmpty()
{
    using namespace PianoRollRange;

    // The real geometry: an 11 px key in the ~528 px column the 800 px window leaves.
    const DisplayRange range = computeDisplayRange(0, 0, false, 528.0f, 11.0f);

    check(keyboardLength(range, 11.0f) >= 528.0f, "an empty roll still fills its column");
    check(range.lowNote % 12 == 0, "and starts on a C");
    check(range.highNote % 12 == 11, "and ends on a B");
    check(range.lowNote <= 12 && range.highNote >= 83, "covering at least the default C0-B5");
}

void testDisplayRangeCoversEveryNote()
{
    using namespace PianoRollRange;

    // A bass part: nothing above the second octave.
    const DisplayRange bass = computeDisplayRange(28, 55, true, 528.0f, 11.0f);

    check(bass.lowNote <= 28 && bass.highNote >= 55, "the range covers the notes it was given");
    check(keyboardLength(bass, 11.0f) >= 528.0f, "and still fills the column");

    // Backwards arguments are the caller's mistake, not a crop.
    const DisplayRange swapped = computeDisplayRange(55, 28, true, 528.0f, 11.0f);
    check(swapped == bass, "low and high given the wrong way round give the same range");
}

void testDisplayRangeIsNotCroppedWhenItCannotFill()
{
    using namespace PianoRollRange;

    // Taller than 128 keys can fill: the answer is everything, not a crop.
    const DisplayRange range = computeDisplayRange(60, 62, true, 5000.0f, 11.0f);

    check(range.lowNote == MIN_MIDI_NOTE, "an over-tall column opens down to the bottom of MIDI");
    check(range.highNote == MAX_MIDI_NOTE, "and up to the top");
}

void testDisplayRangeStaysWithinMidi()
{
    using namespace PianoRollRange;

    const DisplayRange low = computeDisplayRange(0, 2, true, 528.0f, 11.0f);
    check(low.lowNote == MIN_MIDI_NOTE, "notes at the bottom of MIDI do not push the range below it");
    check(low.highNote <= MAX_MIDI_NOTE, "and the top end stays in range");

    const DisplayRange high = computeDisplayRange(125, 127, true, 528.0f, 11.0f);
    check(high.highNote == MAX_MIDI_NOTE, "notes at the top do not push the range above it");
    check(high.lowNote >= MIN_MIDI_NOTE, "and the bottom end stays in range");
    check(high.lowNote <= 125 && high.highNote >= 127, "while still covering the notes");
}

void testDisplayRangeOnlyGrowsWhileTranscribing()
{
    using namespace PianoRollRange;

    const DisplayRange first = computeDisplayRange(48, 60, true, 528.0f, 11.0f);
    const DisplayRange second = computeDisplayRange(24, 30, true, 528.0f, 11.0f);
    const DisplayRange merged = unionOf(first, second);

    check(merged.lowNote <= std::min(first.lowNote, second.lowNote), "a later chunk cannot raise the floor");
    check(merged.highNote >= std::max(first.highNote, second.highNote), "or lower the ceiling");
}

void testDisplayRangeSurvivesAZeroSizedComponent()
{
    using namespace PianoRollRange;

    // Before the first resize the column has no height, and a key can have no width either.
    check(computeDisplayRange(0, 0, false, 0.0f, 11.0f).lowNote % 12 == 0, "a zero-height column gives a whole octave");
    check(computeDisplayRange(0, 0, false, 528.0f, 0.0f).lowNote % 12 == 0, "and so does a zero-width key");
}

// WaveformPeaks answers "what are the peaks over this slice" for every bar the waveform draws, at
// any zoom, from a pyramid rather than the samples. Erring wide is fine -- erring narrow drops a
// transient, which is what looks broken -- so these pin down that a query always contains the
// truth, and never by more than a bin.

std::vector<float> makeSignal(int inNumSamples, int inSeed)
{
    juce::Random random(inSeed);
    std::vector<float> samples(static_cast<size_t>(inNumSamples));

    for (int i = 0; i < inNumSamples; ++i) {
        // Mostly quiet with occasional isolated spikes, so a query that loses a bin loses a peak.
        const float spike = random.nextInt(97) == 0 ? 1.0f : 0.15f;
        samples[static_cast<size_t>(i)] = (random.nextFloat() * 2.0f - 1.0f) * spike;
    }

    return samples;
}

WaveformMinMax bruteForce(const std::vector<float>& inSamples, int64_t inStart, int64_t inEnd)
{
    const int64_t start = std::max<int64_t>(0, inStart);
    const int64_t end = std::min(inEnd, static_cast<int64_t>(inSamples.size()));

    WaveformMinMax result = WaveformMinMax::empty();

    for (int64_t i = start; i < end; ++i) {
        const float sample = inSamples[static_cast<size_t>(i)];
        result.unionWith({sample, sample});
    }

    return result;
}

void testPeaksCoverTheWholeSignal()
{
    const auto samples = makeSignal(200000, 1);
    const auto truth = bruteForce(samples, 0, static_cast<int64_t>(samples.size()));

    WaveformPeaks peaks;
    peaks.buildFrom(samples);

    const WaveformPeaks::Reader reader(peaks);
    const auto whole = reader.query(0, static_cast<int64_t>(samples.size()));

    check(reader.getNumSamples() == static_cast<int64_t>(samples.size()), "peaks span every sample given");
    check(juce::exactlyEqual(whole.min, truth.min), "the full range gives the true minimum");
    check(juce::exactlyEqual(whole.max, truth.max), "the full range gives the true maximum");
}

void testPeaksQueryNeverLosesAPeak()
{
    const auto samples = makeSignal(300000, 2);

    WaveformPeaks peaks;
    peaks.buildFrom(samples);

    const WaveformPeaks::Reader reader(peaks);
    juce::Random random(3);

    for (int i = 0; i < 2000; ++i) {
        const int64_t start = random.nextInt(static_cast<int>(samples.size()));
        // Span the whole range the UI asks for, from a bar at max zoom to one at minimum zoom.
        const int64_t span = 1 + random.nextInt(static_cast<int>(samples.size()) - static_cast<int>(start));
        const auto got = reader.query(start, start + span);
        const auto truth = bruteForce(samples, start, start + span);

        check(got.min <= truth.min, "a query never reports a minimum above the truth");
        check(got.max >= truth.max, "a query never reports a maximum below the truth");
    }
}

void testPeaksQueryStaysCloseToTheTruth()
{
    const auto samples = makeSignal(300000, 4);

    WaveformPeaks peaks;
    peaks.buildFrom(samples);

    const WaveformPeaks::Reader reader(peaks);
    juce::Random random(5);

    for (int i = 0; i < 2000; ++i) {
        const int64_t start = random.nextInt(static_cast<int>(samples.size()));
        const int64_t span = 1 + random.nextInt(static_cast<int>(samples.size()) - static_cast<int>(start));
        const auto got = reader.query(start, start + span);

        // Bins are included whole, and the level is chosen so a bin is at most span/MIN_BINS wide,
        // so the answer cannot reach further than one bin past either end.
        const int64_t slack =
            std::max<int64_t>(span / WaveformPeaks::MIN_BINS_PER_QUERY, WaveformPeaks::LEVEL0_BIN_SAMPLES);
        const auto widened = bruteForce(samples, start - slack, start + span + slack);

        check(got.min >= widened.min, "a query does not reach more than a bin below the range");
        check(got.max <= widened.max, "a query does not reach more than a bin above the range");
    }
}

void testPeaksAppendedInChunksMatchOneAppend()
{
    const auto samples = makeSignal(150000, 6);

    WaveformPeaks whole;
    whole.append(samples);

    // The awkward case is a chunk ending mid-bin: the bin it stopped part-way through has to be
    // unioned into by the next chunk, not overwritten, and every level above it recomputed.
    WaveformPeaks chunked;
    juce::Random random(7);

    for (int64_t offset = 0; offset < static_cast<int64_t>(samples.size());) {
        const int64_t remaining = static_cast<int64_t>(samples.size()) - offset;
        const int64_t chunk = std::min<int64_t>(remaining, 1 + random.nextInt(700));
        chunked.append(
            std::span<const float>(samples).subspan(static_cast<size_t>(offset), static_cast<size_t>(chunk)));
        offset += chunk;
    }

    check(whole.getNumSamples() == chunked.getNumSamples(), "chunked appends cover the same samples");

    const WaveformPeaks::Reader whole_reader(whole);
    const WaveformPeaks::Reader chunked_reader(chunked);

    for (int i = 0; i < 2000; ++i) {
        const int64_t start = random.nextInt(static_cast<int>(samples.size()));
        const int64_t span = 1 + random.nextInt(static_cast<int>(samples.size()) - static_cast<int>(start));
        const auto from_whole = whole_reader.query(start, start + span);
        const auto from_chunks = chunked_reader.query(start, start + span);

        check(juce::exactlyEqual(from_whole.min, from_chunks.min), "chunked appends give the same minimum");
        check(juce::exactlyEqual(from_whole.max, from_chunks.max), "chunked appends give the same maximum");
    }
}

void testPeaksAppendMatchesBuildFrom()
{
    const auto samples = makeSignal(150000, 8);

    WaveformPeaks built;
    built.buildFrom(samples);

    WaveformPeaks appended;
    appended.append(samples);

    const WaveformPeaks::Reader built_reader(built);
    const WaveformPeaks::Reader appended_reader(appended);
    juce::Random random(9);

    for (int i = 0; i < 1000; ++i) {
        const int64_t start = random.nextInt(static_cast<int>(samples.size()));
        // Past the raw-scan threshold at both ends, so both readers take the pyramid: buildFrom
        // keeps the samples and answers short queries exactly, which append cannot.
        const int64_t span = WaveformPeaks::RAW_SCAN_MAX_SAMPLES + 1
                             + random.nextInt(static_cast<int>(samples.size()) - static_cast<int>(start));
        const auto from_built = built_reader.query(start, start + span);
        const auto from_appended = appended_reader.query(start, start + span);

        check(juce::exactlyEqual(from_built.min, from_appended.min), "append builds the same pyramid as buildFrom");
        check(juce::exactlyEqual(from_built.max, from_appended.max), "append builds the same pyramid as buildFrom");
    }
}

void testPeaksAreExactWhenZoomedIn()
{
    const auto samples = makeSignal(50000, 10);

    WaveformPeaks peaks;
    peaks.buildFrom(samples);

    const WaveformPeaks::Reader reader(peaks);
    juce::Random random(11);

    // A bar at full zoom is around 128 samples, well inside the raw-scan threshold, so what the
    // waveform draws when zoomed all the way in is the signal itself rather than an approximation.
    for (int i = 0; i < 500; ++i) {
        const int64_t start = random.nextInt(static_cast<int>(samples.size()) - 200);
        const auto got = reader.query(start, start + 128);
        const auto truth = bruteForce(samples, start, start + 128);

        check(juce::exactlyEqual(got.min, truth.min), "a zoomed-in query is exact");
        check(juce::exactlyEqual(got.max, truth.max), "a zoomed-in query is exact");
    }
}

void testPeaksSurviveDegenerateInput()
{
    WaveformPeaks empty;
    check(empty.getNumSamples() == 0, "a fresh store holds nothing");
    check(WaveformPeaks::Reader(empty).query(0, 1000).isEmpty(), "querying nothing gives nothing");

    empty.buildFrom({});
    check(empty.getNumSamples() == 0, "building from nothing holds nothing");

    const std::vector<float> one {0.5f};
    WaveformPeaks single;
    single.buildFrom(one);

    {
        const WaveformPeaks::Reader reader(single);
        check(juce::exactlyEqual(reader.query(0, 1).max, 0.5f), "a single sample is its own peak");
        check(reader.query(5, 10).isEmpty(), "a range past the end gives nothing");
        check(reader.query(-10, 0).isEmpty(), "a range before the start gives nothing");
        check(juce::exactlyEqual(reader.query(-10, 900).max, 0.5f), "an over-wide range is clamped");
    }

    // Shorter than one bin, so level 0 never fills and there is no level above it.
    const auto few = makeSignal(20, 12);
    WaveformPeaks partial;
    partial.buildFrom(few);

    const auto truth = bruteForce(few, 0, 20);
    const auto got = WaveformPeaks::Reader(partial).query(0, 20);
    check(juce::exactlyEqual(got.min, truth.min), "a signal shorter than one bin still reads back");
    check(juce::exactlyEqual(got.max, truth.max), "a signal shorter than one bin still reads back");

    single.clear();
    check(single.getNumSamples() == 0, "clearing drops everything");
}

// The waveform's bars are anchored to absolute content pixels so that scrolling reveals them
// rather than re-slicing them. These pin down that the slices tile the audio without gaps at every
// zoom the UI offers, and that where a bar starts does not depend on where the view is.

constexpr double BAR_PITCH = 4.0;
constexpr double WAVE_SAMPLE_RATE = 16000.0;

void testBarsTileTheAudioWithoutGaps()
{
    using namespace WaveformBars;

    // 0.1 and 5.0 are the zoom limits, against a base of 100 px/s.
    for (const double pixels_per_second: {10.0, 37.5, 100.0, 213.0, 500.0}) {
        int64_t previous = barStartSample(0, BAR_PITCH, pixels_per_second, WAVE_SAMPLE_RATE);
        check(previous == 0, "the first bar starts at the first sample");

        for (int64_t bar = 1; bar < 20000; ++bar) {
            const int64_t start = barStartSample(bar, BAR_PITCH, pixels_per_second, WAVE_SAMPLE_RATE);

            // A bar covers [start(i), start(i + 1)), so the slices tile the audio as long as the
            // starts advance. Going backwards would make a bar cover nothing and drop its audio.
            check(start >= previous, "bar starts never go backwards");
            previous = start;
        }
    }
}

void testBarStartsDoNotDependOnScroll()
{
    using namespace WaveformBars;

    const int64_t num_samples = 4 * 60 * static_cast<int64_t>(WAVE_SAMPLE_RATE);
    const auto whole = visibleBars(0.0f, 24000.0f, BAR_PITCH, num_samples, 100.0, WAVE_SAMPLE_RATE);

    // Scrolling by a pixel at a time must not shift which bar a given content pixel belongs to.
    // If it did -- if bars were laid out from the left edge of the view -- every bar would cover
    // slightly different audio each frame and the waveform would crawl.
    for (const float scroll: {0.0f, 1.0f, 2.0f, 3.0f, 971.0f, 12345.0f}) {
        const auto view = visibleBars(scroll, scroll + 972.0f, BAR_PITCH, num_samples, 100.0, WAVE_SAMPLE_RATE);

        check(!view.isEmpty(), "a scrolled view still has bars in it");
        check(view.firstBar == static_cast<int64_t>(std::floor(scroll / BAR_PITCH)),
              "the leftmost bar is the one the scroll position falls inside");
        check(view.firstBar >= whole.firstBar && view.lastBar <= whole.lastBar,
              "a scrolled view is a window onto the same bars, not a new set of them");
    }
}

void testVisibleBarsCoverTheClipAndStopAtTheAudio()
{
    using namespace WaveformBars;

    const int64_t num_samples = 10 * static_cast<int64_t>(WAVE_SAMPLE_RATE);

    const auto range = visibleBars(100.0f, 200.0f, BAR_PITCH, num_samples, 100.0, WAVE_SAMPLE_RATE);
    check(range.firstBar == 25, "the first bar is the one the clip starts inside");
    check(static_cast<double>(range.lastBar) * BAR_PITCH < 200.0, "bars past the clip are not drawn");
    check(static_cast<double>(range.lastBar + 1) * BAR_PITCH >= 200.0, "the clip is covered to its right edge");

    // Ten seconds at 100 px/s is 1000 px, so the audio runs out at bar 250.
    const auto past_end = visibleBars(0.0f, 4000.0f, BAR_PITCH, num_samples, 100.0, WAVE_SAMPLE_RATE);
    check(barStartSample(past_end.lastBar, BAR_PITCH, 100.0, WAVE_SAMPLE_RATE) < num_samples,
          "the last bar drawn has audio in it");
    check(barStartSample(past_end.lastBar + 1, BAR_PITCH, 100.0, WAVE_SAMPLE_RATE) >= num_samples,
          "and the one after it does not");

    check(visibleBars(0.0f, 972.0f, BAR_PITCH, 0, 100.0, WAVE_SAMPLE_RATE).isEmpty(), "no audio, no bars");
    check(visibleBars(500.0f, 100.0f, BAR_PITCH, num_samples, 100.0, WAVE_SAMPLE_RATE).isEmpty(),
          "an inverted clip gives nothing");
    check(visibleBars(0.0f, 972.0f, BAR_PITCH, num_samples, 0.0, WAVE_SAMPLE_RATE).isEmpty(),
          "a zero zoom gives nothing rather than dividing by it");
}

// Instrument presets are a shortcut onto the model's real instrument groups, plus the versioned
// settings that remember the choice. Batch B has no range filter or selector yet, so what is pinned
// here is the catalog mapping, the JSON boundary, identity reconciliation, and the restore rule
// that an older session cannot inherit the instance's preset.

void testPresetCatalogMapsToSupportedGroups()
{
    using namespace InstrumentPreset;

    const std::span<const Definition> presets = all();

    check(presets.size() >= 8, "the catalog lists the built-ins plus automatic and custom");

    for (std::size_t i = 0; i < presets.size(); ++i) {
        check(!presets[i].id.empty(), "every preset has an id");
        check(!presets[i].label.empty(), "every preset has a label");

        for (std::size_t j = i + 1; j < presets.size(); ++j) {
            check(presets[i].id != presets[j].id, "preset ids are unique");
        }
    }

    check(groupForId(AUTOMATIC_ID) == std::nullopt, "automatic selects no group");
    check(groupForId(CUSTOM_ID) == std::nullopt, "custom selects no group");
    check(find("no_such_preset") == nullptr, "an unknown id is not a preset");
    check(!isBuiltInId(AUTOMATIC_ID) && !isBuiltInId(CUSTOM_ID), "automatic and custom are not group-backed");

    struct Expected {
        std::string_view id;
        msl::InstrumentGroup group;
    };

    const Expected expected[] = {
        {"electric_bass", msl::InstrumentGroup::ElectricBass},
        {"clean_electric_guitar", msl::InstrumentGroup::CleanElectricGuitar},
        {"distorted_electric_guitar", msl::InstrumentGroup::DistortedElectricGuitar},
        {"acoustic_guitar", msl::InstrumentGroup::AcousticGuitar},
        {"acoustic_piano", msl::InstrumentGroup::AcousticPiano},
        {"drums", msl::InstrumentGroup::Drums},
    };

    const std::span<const msl::InstrumentGroup> known = msl::allInstrumentGroups();

    for (const Expected& candidate: expected) {
        check(groupForId(candidate.id) == candidate.group, "a built-in maps to its supported group");
        check(idForGroup(candidate.group) == candidate.id, "and the group maps back to that preset");
        check(isBuiltInId(candidate.id), "and it counts as a built-in");
        check(msl::programFor(candidate.group) >= 0, "the group resolves to a real program");
        check(std::find(known.begin(), known.end(), candidate.group) != known.end(),
              "and is a group the library actually names");
    }
}

void testPresetSettingsRoundTrip()
{
    using namespace InstrumentPresetSettings;

    const Settings automatic = defaults();
    check(automatic.presetId == std::string(InstrumentPreset::AUTOMATIC_ID), "the default preset is automatic");
    check(!automatic.range.enabled && automatic.range.minimum == 0 && automatic.range.maximum == 127,
          "with the whole keyboard as a disabled range");

    const std::optional<Settings> from_literal = parse(DEFAULT_SERIALIZED);
    check(from_literal.has_value() && *from_literal == automatic,
          "the literal registered as the state default parses to defaults");
    check(serialize(automatic) == DEFAULT_SERIALIZED, "and serializing defaults reproduces that literal");

    Settings bass;
    bass.presetId = "electric_bass";
    bass.range = {true, 28, 55};

    const std::optional<Settings> reparsed = parse(serialize(bass));
    check(reparsed.has_value() && *reparsed == bass, "a preset and its range survive a round trip");

    // Integral-valued doubles are integers; fractions are not.
    const auto integral = parse(
        R"({"schemaVersion":1,"presetId":"electric_bass","rangeEnabled":true,"minMidi":28.0,"maxMidi":55.0})");
    check(integral.has_value() && integral->range.minimum == 28 && integral->range.maximum == 55,
          "an integrally-valued bound is accepted");
}

void testPresetSettingsRejectBadInput()
{
    using namespace InstrumentPresetSettings;

    const char* rejected[] = {
        "",
        "not json",
        "[]",
        "{}",
        R"({"schemaVersion":2,"presetId":"automatic","rangeEnabled":false,"minMidi":0,"maxMidi":127})",
        R"({"schemaVersion":"1","presetId":"automatic","rangeEnabled":false,"minMidi":0,"maxMidi":127})",
        R"({"schemaVersion":1,"presetId":"no_such_preset","rangeEnabled":false,"minMidi":0,"maxMidi":127})",
        R"({"schemaVersion":1,"presetId":"electric_bass","rangeEnabled":"no","minMidi":0,"maxMidi":127})",
        R"({"schemaVersion":1,"presetId":"electric_bass","rangeEnabled":true,"minMidi":0.5,"maxMidi":127})",
        R"({"schemaVersion":1,"presetId":"electric_bass","rangeEnabled":true,"minMidi":-1,"maxMidi":127})",
        R"({"schemaVersion":1,"presetId":"electric_bass","rangeEnabled":true,"minMidi":0,"maxMidi":128})",
        R"({"schemaVersion":1,"presetId":"electric_bass","rangeEnabled":true,"minMidi":60,"maxMidi":40})",
        R"({"schemaVersion":1,"presetId":"electric_bass","rangeEnabled":true,"minMidi":0})",
    };

    const std::vector<msl::InstrumentGroup> no_groups;

    for (const char* json: rejected) {
        check(!parse(json).has_value(), "malformed settings are rejected outright");

        const Settings fallback = normalizedForRestore(json, no_groups);
        check(!fallback.range.enabled, "and a rejected setting cannot leave a range enabled");
        check(fallback.presetId == std::string(InstrumentPreset::AUTOMATIC_ID),
              "falling back to automatic when no groups are selected");
    }
}

void testPresetSettingsRejectOversizedIntegers()
{
    using namespace InstrumentPresetSettings;

    // 2^32 + 1 and 2^32 + 28 used to narrow to 1 and 28 under a 32-bit cast and pass their checks.
    // Every field is covered, positive and negative.
    const char* rejected[] = {
        R"({"schemaVersion":4294967297,"presetId":"automatic","rangeEnabled":false,"minMidi":0,"maxMidi":127})",
        R"({"schemaVersion":4294967324,"presetId":"automatic","rangeEnabled":false,"minMidi":0,"maxMidi":127})",
        R"({"schemaVersion":-4294967295,"presetId":"automatic","rangeEnabled":false,"minMidi":0,"maxMidi":127})",
        R"({"schemaVersion":1,"presetId":"electric_bass","rangeEnabled":true,"minMidi":4294967297,"maxMidi":127})",
        R"({"schemaVersion":1,"presetId":"electric_bass","rangeEnabled":true,"minMidi":4294967324,"maxMidi":127})",
        R"({"schemaVersion":1,"presetId":"electric_bass","rangeEnabled":true,"minMidi":-4294967295,"maxMidi":127})",
        R"({"schemaVersion":1,"presetId":"electric_bass","rangeEnabled":true,"minMidi":0,"maxMidi":4294967297})",
        R"({"schemaVersion":1,"presetId":"electric_bass","rangeEnabled":true,"minMidi":0,"maxMidi":4294967324})",
        R"({"schemaVersion":1,"presetId":"electric_bass","rangeEnabled":true,"minMidi":0,"maxMidi":-4294967295})",
    };

    const std::vector<msl::InstrumentGroup> no_groups;

    for (const char* json: rejected) {
        check(!parse(json).has_value(), "an oversized integer is rejected rather than narrowed");
        check(!normalizedForRestore(json, no_groups).range.enabled, "and cannot enable a range");
    }

    // One past the int64 sign point on the low side, and the largest that still fits an int.
    check(!parse(R"({"schemaVersion":1,"presetId":"electric_bass","rangeEnabled":true,"minMidi":2147483648,"maxMidi":127})")
               .has_value(),
          "an out-of-int bound is rejected");
    check(parse(
              R"({"schemaVersion":1,"presetId":"electric_bass","rangeEnabled":true,"minMidi":0,"maxMidi":127})")
              .has_value(),
          "an in-int bound is still accepted");
}

void testPresetIdentityReconciliation()
{
    using namespace InstrumentPreset;

    const std::vector<msl::InstrumentGroup> empty;
    const std::vector<msl::InstrumentGroup> bass = {msl::InstrumentGroup::ElectricBass};
    const std::vector<msl::InstrumentGroup> piano = {msl::InstrumentGroup::AcousticPiano};
    const std::vector<msl::InstrumentGroup> bass_and_drums = {msl::InstrumentGroup::ElectricBass,
                                                              msl::InstrumentGroup::Drums};

    check(reconcileId("electric_bass", empty) == AUTOMATIC_ID, "empty groups display automatic");
    check(reconcileId("custom", empty) == AUTOMATIC_ID, "even when custom was saved");
    check(reconcileId("electric_bass", bass) == "electric_bass", "a matching built-in keeps its id");
    check(reconcileId("acoustic_piano", bass) == CUSTOM_ID, "an id that disagrees with the groups becomes custom");
    check(reconcileId("custom", bass) == CUSTOM_ID, "a manual selection stays custom");
    check(reconcileId("automatic", bass) == CUSTOM_ID, "automatic with a group selected is custom");
    check(reconcileId("electric_bass", bass_and_drums) == CUSTOM_ID, "a multi-group selection is custom");

    check(deriveIdFromGroups(empty) == AUTOMATIC_ID, "no groups derive automatic");
    check(deriveIdFromGroups(bass) == "electric_bass", "one built-in group derives its preset");
    check(deriveIdFromGroups(piano) == "acoustic_piano", "a different group derives its own preset");
    check(deriveIdFromGroups(bass_and_drums) == CUSTOM_ID, "more than one group derives custom");
}

void testRestoreDerivesPresetSettingsFromGroups()
{
    using namespace InstrumentPresetSettings;

    // What the instance happened to have selected before an older session is loaded.
    Settings restrictive;
    restrictive.presetId = "distorted_electric_guitar";
    restrictive.range = {true, 40, 60};

    const std::vector<msl::InstrumentGroup> old_session_groups = {msl::InstrumentGroup::AcousticPiano};

    // An older session saved groups but no preset settings.
    const Settings migrated = normalizedForRestore("", old_session_groups);
    check(migrated.presetId == "acoustic_piano", "an old session derives its preset from the restored groups");
    check(!migrated.range.enabled, "and cannot inherit the instance's enabled range");
    check(migrated.range != restrictive.range, "so the instance's range is not carried over at all");

    // A new session's own settings come back untouched when they agree with its groups.
    Settings saved;
    saved.presetId = "electric_bass";
    saved.range = {true, 28, 55};
    const Settings restored = normalizedForRestore(serialize(saved), std::vector {msl::InstrumentGroup::ElectricBass});
    check(restored == saved, "a matching new session restores its preset and range");

    // A saved preset that disagrees with its restored groups shows custom, keeps its valid range.
    const std::vector<msl::InstrumentGroup> mismatched = {msl::InstrumentGroup::AcousticGuitar};
    const Settings reconciled = normalizedForRestore(serialize(saved), mismatched);
    check(reconciled.presetId == "custom", "a saved id that disagrees with the groups becomes custom");
    check(reconciled.range == saved.range, "while the validated range is kept");
}

// The rest of the restore is integration: it runs the same InstrumentPresetState::applyRestoredState
// the plugin's _updateValueTree calls, on two real ValueTrees, and checks the final groups and
// preset settings rather than re-deriving what the restore is supposed to do.

juce::ValueTree makeDefaultStateTree()
{
    juce::ValueTree tree(NnId::NeuralNoteStateId);

    for (const auto& [id, default_value]: NnId::OrderedStatePropertiesWithDefault) {
        tree.setProperty(id, default_value, nullptr);
    }

    return tree;
}

/** Records every value a watched property takes, so a test can see intermediate publications. */
class PropertyChangeRecorder final : public juce::ValueTree::Listener
{
public:
    explicit PropertyChangeRecorder(juce::Identifier inWatched)
        : mWatched(std::move(inWatched))
    {
    }

    void valueTreePropertyChanged(juce::ValueTree& inTree, const juce::Identifier& inProperty) override
    {
        if (inProperty == mWatched) {
            mValues.push_back(inTree.getProperty(inProperty).toString().toStdString());
        }
    }

    const std::vector<std::string>& values() const { return mValues; }

private:
    juce::Identifier mWatched;
    std::vector<std::string> mValues;
};

InstrumentPresetSettings::Settings savedPresetSettings(std::string inPresetId,
                                                       InstrumentPresetSettings::NoteRangeSettings inRange)
{
    InstrumentPresetSettings::Settings settings;
    settings.presetId = std::move(inPresetId);
    settings.range = inRange;
    return settings;
}

void testRestoreAppliesGroupsAndSettingsTogether()
{
    using namespace InstrumentPresetSettings;

    // 1. Missing groups and missing preset settings: the instance's old selection must not survive.
    {
        juce::ValueTree target = makeDefaultStateTree();
        Settings restrictive = savedPresetSettings("electric_bass", {true, 40, 60});
        target.setProperty(NnId::SelectedInstrumentGroupsId,
                           juce::String(static_cast<int>(msl::InstrumentGroup::ElectricBass)),
                           nullptr);
        target.setProperty(NnId::InstrumentPresetSettingsId, juce::String(serialize(restrictive)), nullptr);

        const juce::ValueTree restored(NnId::NeuralNoteStateId);
        InstrumentPresetState::applyRestoredState(target, restored);

        check(InstrumentSelection::get(target).empty(),
              "a session with no group property restores as an empty selection");
        const std::optional<Settings> applied =
            parse(target.getProperty(NnId::InstrumentPresetSettingsId).toString().toStdString());
        check(applied.has_value() && applied->presetId == std::string(InstrumentPreset::AUTOMATIC_ID),
              "with an Automatic preset");
        check(applied.has_value() && !applied->range.enabled, "and a disabled range");
    }

    // 2. Saved groups without preset settings: groups kept, preset derived, range disabled.
    {
        juce::ValueTree target = makeDefaultStateTree();

        juce::ValueTree restored(NnId::NeuralNoteStateId);
        restored.setProperty(NnId::SelectedInstrumentGroupsId,
                             juce::String(static_cast<int>(msl::InstrumentGroup::AcousticPiano)),
                             nullptr);

        InstrumentPresetState::applyRestoredState(target, restored);

        const std::vector<msl::InstrumentGroup> groups = InstrumentSelection::get(target);
        check(groups.size() == 1 && groups.front() == msl::InstrumentGroup::AcousticPiano,
              "the saved group is retained");
        const std::optional<Settings> applied =
            parse(target.getProperty(NnId::InstrumentPresetSettingsId).toString().toStdString());
        check(applied.has_value() && applied->presetId == "acoustic_piano",
              "and the preset is derived from the restored group");
        check(applied.has_value() && !applied->range.enabled, "with no inherited range");
    }

    // 3. Valid new settings: groups and settings both preserved.
    {
        juce::ValueTree target = makeDefaultStateTree();

        juce::ValueTree restored(NnId::NeuralNoteStateId);
        restored.setProperty(NnId::SelectedInstrumentGroupsId,
                             juce::String(static_cast<int>(msl::InstrumentGroup::ElectricBass)),
                             nullptr);
        const Settings saved = savedPresetSettings("electric_bass", {true, 28, 55});
        restored.setProperty(NnId::InstrumentPresetSettingsId, juce::String(serialize(saved)), nullptr);

        InstrumentPresetState::applyRestoredState(target, restored);

        const std::vector<msl::InstrumentGroup> groups = InstrumentSelection::get(target);
        check(groups.size() == 1 && groups.front() == msl::InstrumentGroup::ElectricBass,
              "the saved group is restored");
        const std::optional<Settings> applied =
            parse(target.getProperty(NnId::InstrumentPresetSettingsId).toString().toStdString());
        check(applied.has_value() && *applied == saved, "and the valid preset and range are preserved");
    }

    // 4. Mismatched preset identity and groups: Custom, groups retained, valid range kept.
    {
        juce::ValueTree target = makeDefaultStateTree();

        juce::ValueTree restored(NnId::NeuralNoteStateId);
        restored.setProperty(NnId::SelectedInstrumentGroupsId,
                             juce::String(static_cast<int>(msl::InstrumentGroup::AcousticGuitar)),
                             nullptr);
        const Settings saved = savedPresetSettings("electric_bass", {true, 40, 80});
        restored.setProperty(NnId::InstrumentPresetSettingsId, juce::String(serialize(saved)), nullptr);

        InstrumentPresetState::applyRestoredState(target, restored);

        const std::vector<msl::InstrumentGroup> groups = InstrumentSelection::get(target);
        check(groups.size() == 1 && groups.front() == msl::InstrumentGroup::AcousticGuitar,
              "the saved group is retained, not overwritten by the preset id");
        const std::optional<Settings> applied =
            parse(target.getProperty(NnId::InstrumentPresetSettingsId).toString().toStdString());
        check(applied.has_value() && applied->presetId == "custom", "a mismatched identity becomes Custom");
        check(applied.has_value() && applied->range == saved.range, "while the valid range is kept");
    }
}

void testRestorePublishesPresetSettingsOnce()
{
    using namespace InstrumentPresetSettings;

    juce::ValueTree target = makeDefaultStateTree();

    // The instance holds a restrictive preset; the session has a different group but no settings.
    const Settings restrictive = savedPresetSettings("electric_bass", {true, 40, 60});
    target.setProperty(NnId::InstrumentPresetSettingsId, juce::String(serialize(restrictive)), nullptr);

    juce::ValueTree restored(NnId::NeuralNoteStateId);
    restored.setProperty(NnId::SelectedInstrumentGroupsId,
                         juce::String(static_cast<int>(msl::InstrumentGroup::AcousticPiano)),
                         nullptr);

    PropertyChangeRecorder recorder(NnId::InstrumentPresetSettingsId);
    target.addListener(&recorder);

    InstrumentPresetState::applyRestoredState(target, restored);

    target.removeListener(&recorder);

    check(recorder.values().size() == 1, "preset settings are published exactly once during restore");

    if (!recorder.values().empty()) {
        const std::optional<Settings> published = parse(recorder.values().front());
        check(published.has_value() && !published->range.enabled,
              "and the one published value is already normalized, never the raw saved preset");
    }
}

// Saved instrument profiles: the user's own reusable multi-instrument selections, on top of the
// built-in single-instrument presets. The store is a small versioned JSON file; the pure layer is
// covered directly, the file layer through temporary locations (never the real user settings).

InstrumentProfile::Profile makeProfile(std::string inId,
                                      std::string inName,
                                      std::vector<msl::InstrumentGroup> inGroups)
{
    return InstrumentProfile::Profile {std::move(inId), std::move(inName), std::move(inGroups), false};
}

/** A clean temporary directory per test, so a profile file and its .corrupt backups are isolated. */
juce::File makeProfileTestDir(const juce::String& inName)
{
    const juce::File dir =
        juce::File::getSpecialLocation(juce::File::tempDirectory).getChildFile("nn_profile_tests").getChildFile(inName);
    dir.deleteRecursively();
    dir.createDirectory();
    return dir;
}

void testProfileCatalogNamesAndIds()
{
    using namespace InstrumentProfile;

    const std::span<const Profile> factory = factoryProfiles();
    check(!factory.empty(), "there is at least one factory profile");

    const Profile* song = find(factory, "factory_electric_guitars_bass_drums");
    check(song != nullptr, "the current-song factory profile is present");
    check(song != nullptr
              && song->groups == std::vector {msl::InstrumentGroup::CleanElectricGuitar,
                                              msl::InstrumentGroup::DistortedElectricGuitar,
                                              msl::InstrumentGroup::ElectricBass,
                                              msl::InstrumentGroup::Drums},
          "and contains exactly the clean/distorted guitars, bass and drums");
    check(song != nullptr && find(InstrumentProfile::Store {}, song->id) == nullptr,
          "factory profiles are not part of the user store");

    check(!normalizeName("").has_value(), "an empty name is rejected");
    check(!normalizeName("   \t\n").has_value(), "a whitespace-only name is rejected");
    check(normalizeName("  My   Bass  ") == std::optional<std::string>("My Bass"),
          "a name is trimmed and its inner whitespace collapsed");
    check(normalizeName("Bass") == std::optional<std::string>("Bass"), "a plain name is unchanged");
    const std::optional<std::string> bounded = normalizeName(std::string(200, 'x'));
    check(bounded.has_value() && bounded->size() == MAX_NAME_LENGTH, "a long name is bounded");

    const std::vector<msl::InstrumentGroup> messy = {msl::InstrumentGroup::Drums,
                                                     msl::InstrumentGroup::Drums,
                                                     msl::InstrumentGroup::ElectricBass,
                                                     static_cast<msl::InstrumentGroup>(999)};
    check(normalizeGroups(messy) == std::vector {msl::InstrumentGroup::ElectricBass, msl::InstrumentGroup::Drums},
          "duplicates are removed, unsupported groups dropped and the rest sorted");

    const std::vector<Profile> existing = {makeProfile("user_1", "a", {msl::InstrumentGroup::Drums})};
    check(generateId(existing) == "user_2", "a generated id continues the sequence");
    check(generateId(std::span<const Profile> {}) == "user_1", "and starts at one on an empty store");

    // A stored id is opaque: a suffix this build cannot represent must be left alone, never parsed
    // in a way that throws, overflows or invents a number.
    const std::vector<Profile> enormous = {
        makeProfile("user_99999999999999999999999999", "huge", {msl::InstrumentGroup::Drums})};
    check(generateId(enormous) == "user_1", "a suffix too large to represent is ignored, not parsed");

    const std::vector<Profile> maxSuffix = {
        makeProfile("user_18446744073709551615", "max", {msl::InstrumentGroup::Drums})};
    check(generateId(maxSuffix) == "user_1", "an overflowing suffix is ignored");

    const std::vector<Profile> atCap = {
        makeProfile("user_1000000000000000000", "cap", {msl::InstrumentGroup::Drums})};
    check(generateId(atCap) == "user_1", "a suffix at the cap is ignored rather than incremented");

    const std::vector<Profile> belowCap = {
        makeProfile("user_999999999999999999", "near", {msl::InstrumentGroup::Drums})};
    check(generateId(belowCap) == "user_1000000000000000000", "a suffix just below the cap still increments");

    const std::vector<Profile> nonNumeric = {makeProfile("user_abc", "x", {msl::InstrumentGroup::Drums})};
    check(generateId(nonNumeric) == "user_1", "a non-numeric suffix is ignored");

    const std::vector<Profile> foreign = {makeProfile("factory_elsewhere", "x", {msl::InstrumentGroup::Drums})};
    check(generateId(foreign) == "user_1", "an id from another namespace is ignored");

    // A hand-written id that collides with a generated spelling must not be handed out twice.
    const std::vector<Profile> collide = {makeProfile("user_1", "a", {msl::InstrumentGroup::Drums}),
                                          makeProfile("user_01", "b", {msl::InstrumentGroup::Drums})};
    check(generateId(collide) == "user_2", "an id that collides under another spelling is skipped");
}

void testProfileStoreParseRetainsValidEntries()
{
    using namespace InstrumentProfile;

    const Store store {CURRENT_SCHEMA_VERSION,
                       {makeProfile("user_1",
                                    "Rock",
                                    {msl::InstrumentGroup::CleanElectricGuitar, msl::InstrumentGroup::ElectricBass}),
                        makeProfile("user_2", "Kit", {msl::InstrumentGroup::Drums})}};
    const std::optional<Store> round_tripped = parseStore(serializeStore(store));
    check(round_tripped.has_value() && *round_tripped == store, "a store survives a JSON round trip");

    const char* rejected[] = {"",
                              "not json",
                              "[]",
                              "{}",
                              R"({"schemaVersion":1.5,"profiles":[]})",
                              R"({"schemaVersion":2,"profiles":[]})",
                              R"({"schemaVersion":"1","profiles":[]})",
                              R"({"schemaVersion":0,"profiles":[]})",
                              R"({"schemaVersion":1,"profiles":{}})",
                              "{\"schemaVersion\":1,\"profiles\":[]"};

    for (const char* text: rejected) {
        check(!parseStore(text).has_value(), "an unreadable or future store is rejected rather than guessed");
    }

    const std::optional<Store> no_list = parseStore(R"({"schemaVersion":1})");
    check(no_list.has_value() && no_list->profiles.empty(), "a versioned file with no list is an empty store");

    const int bass = static_cast<int>(msl::InstrumentGroup::ElectricBass);
    const int acoustic = static_cast<int>(msl::InstrumentGroup::AcousticGuitar);

    const std::string mixed =
        juce::String("{\"schemaVersion\":1,\"profiles\":["
                     "{\"id\":\"user_1\",\"name\":\"  Good  \",\"groups\":[")
            .toStdString()
        + std::to_string(bass) + "," + std::to_string(acoustic) + "," + std::to_string(bass)
        + "]},"
          "{\"id\":\"\",\"name\":\"NoId\",\"groups\":["
        + std::to_string(bass)
        + "]},"
          "{\"id\":\"user_2\",\"name\":\"NoGroups\",\"groups\":[]},"
          "{\"id\":\"user_3\",\"name\":\"UnsupportedOnly\",\"groups\":[999]},"
          "{\"id\":\"factory_electric_guitars_bass_drums\",\"name\":\"Shadow\",\"groups\":["
        + std::to_string(bass)
        + "]},"
          "{\"id\":\"user_1\",\"name\":\"Duplicate\",\"groups\":["
        + std::to_string(bass)
        + "]},"
          "{\"id\":\"user_4\",\"name\":\"BadGroups\",\"groups\":["
        + std::to_string(bass) + ",\"x\"]},"
                             "\"not an object\""
                             "]}";

    const std::optional<Store> parsed = parseStore(mixed);
    check(parsed.has_value() && parsed->profiles.size() == 1, "only the well-formed entries are kept");
    check(parsed.has_value() && parsed->profiles.front().id == "user_1"
              && parsed->profiles.front().name == "Good",
          "with their id and normalized name");
    check(parsed.has_value()
              && parsed->profiles.front().groups
                     == normalizeGroups(std::vector {msl::InstrumentGroup::AcousticGuitar,
                                                     msl::InstrumentGroup::ElectricBass}),
          "and their groups validated, deduplicated and sorted");
}

void testProfileStoreFileOperations()
{
    using namespace InstrumentProfile;

    const juce::File dir = makeProfileTestDir("file_ops");
    const juce::File file = dir.getChildFile("instrument_profiles.json");

    const InstrumentProfileStore::LoadResult missing = InstrumentProfileStore::load(file);
    check(!missing.existed && missing.readable && missing.store.profiles.empty(),
          "a missing file loads as an empty, readable store");

    const InstrumentProfileStore::MutationResult added = InstrumentProfileStore::mutate(file, [](Store& ioStore) {
        ioStore.profiles.push_back(makeProfile(
            "user_1", "Bass and drums", {msl::InstrumentGroup::ElectricBass, msl::InstrumentGroup::Drums}));
        return true;
    });
    check(added.ok, "a first save succeeds");

    // A second writer reads fresh inside the lock and appends, rather than overwriting the first.
    const InstrumentProfileStore::MutationResult appended = InstrumentProfileStore::mutate(file, [](Store& ioStore) {
        ioStore.profiles.push_back(makeProfile(generateId(ioStore.profiles), "Guitars", {msl::InstrumentGroup::CleanElectricGuitar}));
        return true;
    });
    check(appended.ok, "a concurrent second save succeeds");

    const InstrumentProfileStore::LoadResult reloaded = InstrumentProfileStore::load(file);
    check(reloaded.readable && reloaded.store.profiles.size() == 2, "both profiles survive the second writer");

    const InstrumentProfileStore::MutationResult renamed = InstrumentProfileStore::mutate(file, [](Store& ioStore) {
        for (Profile& profile: ioStore.profiles) {
            if (profile.id == "user_1") {
                profile.name = "Low end";
                return true;
            }
        }
        return false;
    });
    check(renamed.ok, "a rename writes");
    check(InstrumentProfileStore::load(file).store.profiles.front().name == "Low end", "and the new name is stored");

    const InstrumentProfileStore::MutationResult noop = InstrumentProfileStore::mutate(file, [](Store&) { return false; });
    check(noop.ok && InstrumentProfileStore::load(file).store.profiles.size() == 2, "a mutator that changes nothing succeeds without a write");

    // A corrupt file is reported unreadable and is never rewritten merely by loading it.
    file.replaceWithText("{ this is not valid json");
    const InstrumentProfileStore::LoadResult corrupt = InstrumentProfileStore::load(file);
    check(corrupt.existed && !corrupt.readable, "a corrupt file is reported unreadable");
    check(file.loadFileAsString().startsWith("{ this is not valid"), "and merely loading leaves it untouched");

    const InstrumentProfileStore::MutationResult resurrected =
        InstrumentProfileStore::mutate(file, [](Store& ioStore) {
            ioStore.profiles.push_back(makeProfile("user_9", "Fresh", {msl::InstrumentGroup::Drums}));
            return true;
        });
    check(resurrected.ok, "a save over a corrupt file succeeds");
    check(InstrumentProfileStore::load(file).readable, "and writes a readable store again");
    check(dir.findChildFiles(juce::File::findFiles, false, "*.corrupt*").size() >= 1,
          "after copying the unreadable file aside");

    dir.deleteRecursively();
}

void testProfileStoreFilesystemErrorIsReported()
{
    using namespace InstrumentProfile;
    using namespace InstrumentProfileStore;

    const juce::File dir = makeProfileTestDir("lock_fs_error");

    // A regular file where the store's parent directory should be: creating the lock file beside the
    // store is impossible, so acquisition must fail deterministically on any filesystem.
    const juce::File blocker = dir.getChildFile("blocker");
    blocker.replaceWithText("not a directory");
    const juce::File file = blocker.getChildFile("instrument_profiles.json");

    const LoadResult blocked_load = load(file);
    check(!blocked_load.lockAcquired, "a filesystem error is reported as a failed acquisition by load");
    check(blocked_load.error.isNotEmpty(), "and carries an actionable error");
    check(blocked_load.store.profiles.empty(), "and nothing is read");

    bool mutator_ran = false;
    const MutationResult blocked_mutate = mutate(file, [&](Store&) {
        mutator_ran = true;
        return true;
    });
    check(!blocked_mutate.ok, "a filesystem error fails a mutation");
    check(!mutator_ran, "and the mutator is never run, so nothing is written");
    check(blocked_mutate.error.isNotEmpty(), "and the mutation carries an actionable error");
    check(!file.existsAsFile(), "and no store file was created on the unusable path");

    dir.deleteRecursively();
}

void testProfileStoreLockContentionAcrossProcesses()
{
    using namespace InstrumentProfile;
    using namespace InstrumentProfileStore;

    const juce::File dir = makeProfileTestDir("lock_contention");
    const juce::File file = dir.getChildFile("instrument_profiles.json");
    const juce::File marker = dir.getChildFile("held.marker");

    // Seed the file so we can prove it survives the blocked attempt.
    const MutationResult seeded = mutate(file, [](Store& ioStore) {
        ioStore.profiles.push_back(makeProfile("user_1", "Rock", {msl::InstrumentGroup::Drums}));
        return true;
    });
    check(seeded.ok, "a profile is written before the competing process starts");

    // A second process of this same binary takes the lock and holds it (by sleeping inside the
    // mutator), writing a marker once it holds it. This is real cross-process contention, not a
    // simulated failure: POSIX record locks do not conflict within one process, so it cannot be
    // reproduced in-process.
    juce::StringArray command;
    command.add(juce::File::getSpecialLocation(juce::File::currentExecutableFile).getFullPathName());
    command.add("--hold-profile-lock");
    command.add(file.getFullPathName());
    command.add("4000");
    command.add(marker.getFullPathName());

    juce::ChildProcess child;
    check(child.start(command), "the lock-holder helper process starts");

    bool held = false;
    for (int attempt = 0; attempt < 500 && !held; ++attempt) {
        if (marker.existsAsFile()) {
            held = true;
        } else {
            juce::Thread::sleep(20);
        }
    }
    check(held, "the helper process reports that it holds the lock");

    const MutationResult blocked = mutate(file, [](Store&) { return true; });
    check(!blocked.ok, "a real competing process makes the mutation fail after the timeout");
    check(blocked.error.isNotEmpty(), "with an actionable error");

    child.waitForProcessToFinish(8000);
    marker.deleteFile();

    const LoadResult after = load(file);
    check(after.lockAcquired && after.store.profiles.size() == 1, "the store is unchanged by the blocked attempt");

    const MutationResult recovered = mutate(file, [](Store& ioStore) {
        ioStore.profiles.push_back(makeProfile("user_2", "Kit", {msl::InstrumentGroup::Drums}));
        return true;
    });
    check(recovered.ok, "normal writes work again once the helper exits");
    check(load(file).store.profiles.size() == 2, "and the later write landed");

    dir.deleteRecursively();
}

void testApplyProfilePreservesRangeAndRecordsIdentity()
{
    juce::ValueTree tree(NnId::NeuralNoteStateId);

    InstrumentPresetState::EditPermissions editable;
    editable.selectionEditable = true;
    editable.rangeEditable = true;

    InstrumentPresetState::applyRange(tree, {true, 40, 60});

    const std::vector<InstrumentProfile::Profile> available = {
        makeProfile("user_1",
                    "Song kit",
                    {msl::InstrumentGroup::CleanElectricGuitar,
                     msl::InstrumentGroup::DistortedElectricGuitar,
                     msl::InstrumentGroup::ElectricBass,
                     msl::InstrumentGroup::Drums})};

    check(InstrumentPresetState::tryApplyProfile(tree, "user_1", available, editable),
          "an editable selection accepts a profile");

    const InstrumentPresetSettings::Settings settings = InstrumentPresetState::getSettings(tree);
    check(InstrumentSelection::get(tree) == available.front().groups,
          "the profile's groups become the canonical selection");
    check(settings.presetId == std::string(InstrumentPreset::CUSTOM_ID), "shown as Custom");
    check(settings.profileId == "user_1" && settings.profileLabel == "Song kit", "with the identity remembered");
    check(settings.range.enabled && settings.range.minimum == 40 && settings.range.maximum == 60,
          "and the range left exactly as it was");

    // A locked selection refuses; nothing changes.
    InstrumentPresetState::applyPreset(tree, "electric_bass");
    const InstrumentPresetSettings::Settings before = InstrumentPresetState::getSettings(tree);
    const InstrumentPresetState::EditPermissions locked;
    check(!InstrumentPresetState::tryApplyProfile(tree, "user_1", available, locked), "a locked selection refuses a profile");
    check(InstrumentPresetState::getSettings(tree) == before, "leaving the settings untouched");
    check(InstrumentSelection::get(tree) == std::vector {msl::InstrumentGroup::ElectricBass}, "and the groups untouched");

    check(!InstrumentPresetState::tryApplyProfile(tree, "no_such_profile", available, editable),
          "an unknown profile id is refused");
}

void testReconcileProfileIdentity()
{
    juce::ValueTree tree(NnId::NeuralNoteStateId);

    InstrumentPresetState::EditPermissions editable;
    editable.selectionEditable = true;
    editable.rangeEditable = true;

    const std::vector<InstrumentProfile::Profile> available = {
        makeProfile("user_1", "Song kit", {msl::InstrumentGroup::CleanElectricGuitar, msl::InstrumentGroup::ElectricBass})};

    InstrumentPresetState::tryApplyProfile(tree, "user_1", available, editable);

    // Renamed elsewhere: the id stays, the label follows.
    const std::vector<InstrumentProfile::Profile> renamed = {
        makeProfile("user_1", "Live kit", {msl::InstrumentGroup::CleanElectricGuitar, msl::InstrumentGroup::ElectricBass})};
    check(InstrumentPresetState::reconcileProfileIdentity(tree, renamed, true), "a rename is reconciled");
    check(InstrumentPresetState::getSettings(tree).profileLabel == "Live kit", "and the stored label follows");
    check(InstrumentPresetState::getSettings(tree).profileId == "user_1", "while the id is kept");

    // The profile's groups changed under the session: fall back to Custom, keep the saved groups.
    const std::vector<InstrumentProfile::Profile> edited = {makeProfile("user_1", "Live kit", {msl::InstrumentGroup::Drums})};
    check(InstrumentPresetState::reconcileProfileIdentity(tree, edited, true), "an edit that no longer matches is reconciled");
    check(InstrumentPresetState::getSettings(tree).profileId.empty()
              && InstrumentPresetState::getSettings(tree).profileLabel.empty(),
          "clearing the identity to Custom");
    check(InstrumentPresetState::getSettings(tree).presetId == std::string(InstrumentPreset::CUSTOM_ID), "still shown as Custom");
    check(InstrumentSelection::get(tree)
              == std::vector {msl::InstrumentGroup::CleanElectricGuitar, msl::InstrumentGroup::ElectricBass},
          "with the saved groups untouched");

    // A manual picker change produces Custom.
    InstrumentPresetState::tryApplyProfile(tree, "user_1", available, editable);
    InstrumentSelection::set(tree, {msl::InstrumentGroup::AcousticPiano});
    check(InstrumentPresetState::reconcileProfileIdentity(tree, available, true), "a manual picker change is reconciled");
    check(InstrumentPresetState::getSettings(tree).profileId.empty(), "so a manual change shows Custom");
    check(InstrumentSelection::get(tree) == std::vector {msl::InstrumentGroup::AcousticPiano}, "and the manual groups win");

    // A store that is present but unreadable must not be mistaken for deletion.
    InstrumentPresetState::tryApplyProfile(tree, "user_1", available, editable);
    const InstrumentPresetSettings::Settings kept = InstrumentPresetState::getSettings(tree);
    check(!InstrumentPresetState::reconcileProfileIdentity(tree, std::span<const InstrumentProfile::Profile> {}, false),
          "an unreadable store leaves the identity alone");
    check(InstrumentPresetState::getSettings(tree) == kept, "and changes nothing");
}

void testSaveRenameDeleteProfilesThroughState()
{
    const juce::File dir = makeProfileTestDir("state_ops");
    const juce::File file = dir.getChildFile("instrument_profiles.json");

    juce::ValueTree tree(NnId::NeuralNoteStateId);

    const InstrumentPresetState::ProfileMutation empty =
        InstrumentPresetState::saveSelectionAsProfile(tree, "Nothing", file);
    check(!empty.ok && !file.existsAsFile(), "saving an empty selection is refused and writes nothing");

    InstrumentSelection::set(tree, {msl::InstrumentGroup::ElectricBass, msl::InstrumentGroup::Drums});

    const InstrumentPresetState::ProfileMutation unnamed =
        InstrumentPresetState::saveSelectionAsProfile(tree, "   ", file);
    check(!unnamed.ok && !file.existsAsFile(), "saving without a name is refused");

    const InstrumentPresetState::ProfileMutation saved =
        InstrumentPresetState::saveSelectionAsProfile(tree, "  My   Song ", file);
    check(saved.ok && saved.profileId == "user_1", "a valid selection saves with a generated id");
    check(InstrumentPresetState::getSettings(tree).profileId == "user_1"
              && InstrumentPresetState::getSettings(tree).profileLabel == "My Song",
          "and the state records the normalized identity");
    check(InstrumentPresetState::getSettings(tree).presetId == std::string(InstrumentPreset::CUSTOM_ID), "shown as Custom");

    // A second, same-named profile gets a distinct id rather than colliding.
    InstrumentSelection::set(tree, {msl::InstrumentGroup::Drums});
    const InstrumentPresetState::ProfileMutation second =
        InstrumentPresetState::saveSelectionAsProfile(tree, "My Song", file);
    check(second.ok && second.profileId != saved.profileId, "a duplicate name is allowed with a distinct id");

    const InstrumentPresetState::ProfileMutation renamed =
        InstrumentPresetState::renameProfile(saved.profileId, "Lead", file);
    check(renamed.ok, "a user profile renames");
    const InstrumentProfileStore::LoadResult stored = InstrumentProfileStore::load(file);
    const InstrumentProfile::Profile* lead = InstrumentProfile::find(stored.store, saved.profileId);
    check(lead != nullptr && lead->name == "Lead", "the new name is stored under the same id");
    check(lead != nullptr
              && lead->groups == std::vector {msl::InstrumentGroup::ElectricBass, msl::InstrumentGroup::Drums},
          "and the groups are untouched");

    check(!InstrumentPresetState::renameProfile("factory_electric_guitars_bass_drums", "Nope", file).ok,
          "a factory profile cannot be renamed");
    check(!InstrumentPresetState::deleteProfile("factory_electric_guitars_bass_drums", file).ok,
          "or deleted");

    // Delete the active profile; a session still naming it reconciles to Custom.
    check(InstrumentPresetState::deleteProfile(second.profileId, file).ok, "a user profile deletes");
    const InstrumentPresetState::AvailableProfiles available = InstrumentPresetState::availableProfiles(file);
    check(!available.profiles.empty() && available.storeReadable, "the store still loads");
    check(InstrumentPresetState::reconcileProfileIdentity(tree, available.profiles, available.storeReadable),
          "a session naming the deleted profile reconciles");
    check(InstrumentPresetState::getSettings(tree).profileId.empty(), "to Custom");

    dir.deleteRecursively();
}

void testProfileIdentitySessionRoundTrip()
{
    using namespace InstrumentPresetSettings;

    Settings settings;
    settings.presetId = std::string(InstrumentPreset::CUSTOM_ID);
    settings.range = {true, 40, 80};
    settings.profileId = "user_1";
    settings.profileLabel = "Song kit";
    const std::vector<msl::InstrumentGroup> groups = {msl::InstrumentGroup::CleanElectricGuitar,
                                                      msl::InstrumentGroup::ElectricBass};

    const Settings restored = normalizedForRestore(serialize(settings), groups);
    check(restored == settings, "a Custom session with a profile identity round-trips intact");

    // An older session that predates profiles has no identity fields, and is still readable.
    const std::optional<Settings> old_session =
        parse(R"({"schemaVersion":1,"presetId":"custom","rangeEnabled":true,"minMidi":40,"maxMidi":80})");
    check(old_session.has_value() && old_session->profileId.empty() && old_session->range.enabled,
          "an older session without identity fields still loads and keeps its range");

    // An identity on a non-Custom selection (or an empty one) is dropped on restore.
    Settings inconsistent;
    inconsistent.presetId = "electric_bass";
    inconsistent.profileId = "user_1";
    inconsistent.profileLabel = "Song kit";
    const Settings cleaned = normalizedForRestore(serialize(inconsistent), std::vector {msl::InstrumentGroup::ElectricBass});
    check(cleaned.profileId.empty() && cleaned.profileLabel.empty(),
          "an identity on a non-Custom selection is dropped on restore");
    check(cleaned.presetId == "electric_bass", "while the built-in id is kept");

    const Settings automatic = normalizedForRestore(serialize(settings), std::span<const msl::InstrumentGroup> {});
    check(automatic.presetId == std::string(InstrumentPreset::AUTOMATIC_ID) && automatic.profileId.empty(),
          "an empty selection restores as Automatic with no identity");
}

// The output-range filter. It is an output filter, not a model constraint, so what matters is that
// it is exactly reversible, inclusive, order- and field-preserving, and blind to drums.

void testRangeFilterDisabledIsAPassThrough()
{
    const std::vector<NoteEvent> notes = {makeNote(0.1, 0.5, 40, PIANO), makeNote(0.2, 0.6, 80, BASS)};
    const std::vector<NoteEvent> before = notes;

    const InstrumentPresetSettings::NoteRangeSettings disabled;
    const NoteRangeFilter::NoteRangeResult result = NoteRangeFilter::apply(notes, disabled);

    check(sameNotes(result.notes, notes), "a disabled range returns the same events");
    check(result.excludedCount == 0, "and excludes nothing");
    check(sameNotes(notes, before), "and does not touch the input");
}

void testRangeFilterIsInclusiveAndPreservesFieldsAndOrder()
{
    std::vector<NoteEvent> notes = {
        makeNote(0.10, 0.20, 59, PIANO),
        makeNote(0.15, 0.25, 60, PIANO),
        makeNote(0.30, 0.40, 72, BASS),
        makeNote(0.35, 0.45, 73, BASS),
    };
    notes[1].amplitude = 0.42; // Not the fixed default, so field preservation is observable.
    const std::vector<NoteEvent> before = notes;

    const InstrumentPresetSettings::NoteRangeSettings range {true, 60, 72};
    const NoteRangeFilter::NoteRangeResult result = NoteRangeFilter::apply(notes, range);

    check(result.notes.size() == 2, "only the in-range notes remain");
    check(result.excludedCount == 2, "the two out-of-range notes are counted");
    check(result.notes.front().pitch == 60, "the lower endpoint is inclusive");
    check(result.notes.back().pitch == 72, "the upper endpoint is inclusive");
    check(juce::exactlyEqual(result.notes.front().amplitude, 0.42), "retained fields are unchanged");
    check(juce::exactlyEqual(result.notes.front().startTime, 0.15)
              && juce::exactlyEqual(result.notes.front().endTime, 0.25),
          "times are unchanged");
    check(result.notes.front().program == PIANO, "program is unchanged");
    check(sameNotes(notes, before), "the input list is untouched");
    check(result.notes.front().startTime <= result.notes.back().startTime, "chronological order is retained");
}

void testRangeFilterNeverExcludesDrums()
{
    const std::vector<NoteEvent> notes = {
        makeNote(0.1, 0.11, 38, DRUMS),
        makeNote(0.2, 0.3, 30, PIANO),
    };

    const InstrumentPresetSettings::NoteRangeSettings range {true, 60, 72};
    const NoteRangeFilter::NoteRangeResult result = NoteRangeFilter::apply(notes, range);

    check(result.notes.size() == 1, "the drum survives, the out-of-range melodic note does not");
    check(result.notes.front().isDrum(), "and it is the drum");
    check(result.excludedCount == 1, "only the melodic note is counted");
}

void testRangeFilterHandlesAllExcludedAndIsDeterministic()
{
    const std::vector<NoteEvent> notes = {makeNote(0.1, 0.2, 40, PIANO), makeNote(0.3, 0.4, 50, BASS)};
    const InstrumentPresetSettings::NoteRangeSettings range {true, 60, 72};

    const NoteRangeFilter::NoteRangeResult first = NoteRangeFilter::apply(notes, range);
    check(first.notes.empty(), "a range covering nothing yields no notes");
    check(first.excludedCount == notes.size(), "and counts every note as excluded");

    const NoteRangeFilter::NoteRangeResult second = NoteRangeFilter::apply(notes, range);
    check(sameNotes(second.notes, first.notes) && second.excludedCount == first.excludedCount,
          "reprocessing the same input is deterministic");

    const NoteRangeFilter::NoteRangeResult restored =
        NoteRangeFilter::apply(notes, InstrumentPresetSettings::NoteRangeSettings {});
    check(sameNotes(restored.notes, notes), "disabling the range restores every note without inference");
    check(restored.excludedCount == 0, "with nothing excluded");
}

void testRangeSettingsReadFromState()
{
    juce::ValueTree tree(NnId::NeuralNoteStateId);

    check(!InstrumentPresetState::getRangeSettings(tree).enabled, "an absent property reads as disabled");

    InstrumentPresetSettings::Settings settings;
    settings.presetId = "electric_bass";
    settings.range = {true, 40, 80};
    tree.setProperty(NnId::InstrumentPresetSettingsId,
                     juce::String(InstrumentPresetSettings::serialize(settings)),
                     nullptr);

    const InstrumentPresetSettings::NoteRangeSettings range = InstrumentPresetState::getRangeSettings(tree);
    check(range.enabled && range.minimum == 40 && range.maximum == 80, "the stored range is read back");

    tree.setProperty(NnId::InstrumentPresetSettingsId, juce::String("garbage"), nullptr);
    check(!InstrumentPresetState::getRangeSettings(tree).enabled, "an unreadable property reads as disabled");
}

// The selector's controller. Every edit goes through SelectedInstrumentGroupsId, so these check the
// canonical groups alongside the remembered identity and range.

void testApplyPresetWritesGroupAndResetsRange()
{
    juce::ValueTree tree(NnId::NeuralNoteStateId);

    // A restrictive range is already set, as if the user had chosen it for another instrument.
    InstrumentPresetState::applyRange(tree, {true, 40, 60});

    InstrumentPresetState::applyPreset(tree, "electric_bass");

    check(InstrumentSelection::get(tree) == std::vector {msl::InstrumentGroup::ElectricBass},
          "the preset writes the canonical group it names");

    const InstrumentPresetSettings::Settings settings = InstrumentPresetState::getSettings(tree);
    check(settings.presetId == "electric_bass", "and remembers the preset id");
    check(!settings.range.enabled && settings.range.minimum == 0 && settings.range.maximum == 127,
          "and resets the range to the catalog default rather than cropping the new instrument");
}

void testApplyPresetAutomaticClearsGroups()
{
    juce::ValueTree tree(NnId::NeuralNoteStateId);
    InstrumentSelection::set(tree, {msl::InstrumentGroup::AcousticPiano});

    InstrumentPresetState::applyPreset(tree, std::string(InstrumentPreset::AUTOMATIC_ID));

    check(InstrumentSelection::get(tree).empty(), "automatic clears the group selection");

    const InstrumentPresetSettings::Settings settings = InstrumentPresetState::getSettings(tree);
    check(settings.presetId == std::string(InstrumentPreset::AUTOMATIC_ID) && !settings.range.enabled,
          "and reads back as automatic with the range off");
}

void testApplyPresetCustomKeepsGroupsAndRange()
{
    juce::ValueTree tree(NnId::NeuralNoteStateId);
    InstrumentSelection::set(tree, {msl::InstrumentGroup::AcousticPiano});
    InstrumentPresetState::applyRange(tree, {true, 50, 70});

    InstrumentPresetState::applyPreset(tree, std::string(InstrumentPreset::CUSTOM_ID));

    check(InstrumentSelection::get(tree) == std::vector {msl::InstrumentGroup::AcousticPiano},
          "custom leaves the manual selection alone");

    const InstrumentPresetSettings::Settings settings = InstrumentPresetState::getSettings(tree);
    check(settings.presetId == std::string(InstrumentPreset::CUSTOM_ID), "and shows as custom");
    check(settings.range.enabled && settings.range.minimum == 50 && settings.range.maximum == 70,
          "and keeps the range the user set");
}

void testApplyRangeKeepsPresetIdentity()
{
    juce::ValueTree tree(NnId::NeuralNoteStateId);
    InstrumentPresetState::applyPreset(tree, "electric_bass");

    InstrumentPresetState::applyRange(tree, {true, 36, 60});

    const InstrumentPresetSettings::Settings settings = InstrumentPresetState::getSettings(tree);
    check(settings.presetId == "electric_bass", "a range edit keeps the preset identity");
    check(settings.range.enabled && settings.range.minimum == 36 && settings.range.maximum == 60,
          "and writes the new bounds");
    check(InstrumentSelection::get(tree) == std::vector {msl::InstrumentGroup::ElectricBass},
          "and does not touch the groups");
}

void testGetSettingsReconcilesMismatchToCustom()
{
    juce::ValueTree tree(NnId::NeuralNoteStateId);
    InstrumentSelection::set(tree, {msl::InstrumentGroup::AcousticPiano, msl::InstrumentGroup::Drums});

    InstrumentPresetSettings::Settings saved;
    saved.presetId = "electric_bass";
    saved.range = {true, 40, 80};
    tree.setProperty(NnId::InstrumentPresetSettingsId,
                     juce::String(InstrumentPresetSettings::serialize(saved)),
                     nullptr);

    const InstrumentPresetSettings::Settings settings = InstrumentPresetState::getSettings(tree);
    check(settings.presetId == std::string(InstrumentPreset::CUSTOM_ID),
          "a saved id that disagrees with the groups reads as custom");
    check(settings.range.enabled && settings.range.minimum == 40 && settings.range.maximum == 80,
          "and the range is kept for display");
}

void testApplyPresetIgnoresUnknownId()
{
    juce::ValueTree tree(NnId::NeuralNoteStateId);
    InstrumentSelection::set(tree, {msl::InstrumentGroup::ElectricBass});
    InstrumentPresetState::applyRange(tree, {true, 40, 60});

    InstrumentPresetState::applyPreset(tree, "no_such_preset");

    const InstrumentPresetSettings::Settings settings = InstrumentPresetState::getSettings(tree);
    check(InstrumentSelection::get(tree) == std::vector {msl::InstrumentGroup::ElectricBass},
          "an unknown preset id leaves the groups alone");
    check(settings.range.enabled && settings.range.minimum == 40 && settings.range.maximum == 60,
          "and leaves the range alone");
}

// The mutation policy the panel samples immediately before a write. A menu choice or a field commit
// is delivered asynchronously, so it can arrive after the state locked: these are the refusals.

void testTryApplyPresetRefusesWhenSelectionLocked()
{
    juce::ValueTree tree(NnId::NeuralNoteStateId);

    InstrumentPresetState::EditPermissions editable;
    editable.selectionEditable = true;
    editable.rangeEditable = true;

    check(InstrumentPresetState::tryApplyPreset(tree, "electric_bass", editable),
          "an editable selection accepts a preset");
    check(InstrumentPresetState::getSettings(tree).presetId == "electric_bass", "and remembers it");

    // The choice is delivered after a transcription started, which locked the selection.
    const InstrumentPresetState::EditPermissions locked;

    check(!InstrumentPresetState::tryApplyPreset(tree, "acoustic_piano", locked),
          "a locked selection refuses the delivered choice");

    const InstrumentPresetSettings::Settings settings = InstrumentPresetState::getSettings(tree);
    check(settings.presetId == "electric_bass", "the refused choice leaves the preset unchanged");
    check(InstrumentSelection::get(tree) == std::vector {msl::InstrumentGroup::ElectricBass},
          "and the groups unchanged");
}

void testTryApplyRangeRefusesWhenLockedDrumsOnlyOrInvalid()
{
    juce::ValueTree tree(NnId::NeuralNoteStateId);

    InstrumentPresetState::EditPermissions editable;
    editable.selectionEditable = true;
    editable.rangeEditable = true;

    const InstrumentPresetState::EditPermissions locked;

    check(!InstrumentPresetState::tryApplyRange(tree, {true, 40, 60}, locked), "a locked range refuses the edit");
    check(!InstrumentPresetState::getRangeSettings(tree).enabled, "and nothing is written");

    // A drums-only selection has no melodic output to filter.
    InstrumentSelection::set(tree, {msl::InstrumentGroup::Drums});
    check(!InstrumentPresetState::tryApplyRange(tree, {true, 40, 60}, editable),
          "a drums-only selection refuses the range");
    check(InstrumentSelection::get(tree) == std::vector {msl::InstrumentGroup::Drums},
          "and is left untouched");

    // Bounds that are not a sane inclusive range.
    InstrumentSelection::set(tree, {msl::InstrumentGroup::ElectricBass});
    check(!InstrumentPresetState::tryApplyRange(tree, {true, 90, 40}, editable), "a reversed pair is refused");
    check(!InstrumentPresetState::tryApplyRange(tree, {true, -1, 60}, editable), "a below-zero bound is refused");
    check(!InstrumentPresetState::tryApplyRange(tree, {true, 40, 200}, editable), "an above-127 bound is refused");
    check(!InstrumentPresetState::getRangeSettings(tree).enabled, "and none of the rejected edits is written");

    check(InstrumentPresetState::tryApplyRange(tree, {true, 40, 60}, editable), "a valid edit is still accepted");
    check(InstrumentPresetState::getRangeSettings(tree).enabled, "and written");
}

// A restore has to win over an edit that is typed but not yet committed; otherwise a later focus
// loss would put the stale text back and overwrite the restored session.

void testRangeFieldModelRestoreDiscardsPendingEdit()
{
    InstrumentPresetState::RangeFieldModel model;
    model.syncFromCommitted({false, 0, 127});

    model.noteEdit(40, 60);
    check(model.dirty && model.minimum == 40 && model.maximum == 60, "a typed edit is pending");

    // The session is restored while the field still shows the uncommitted edit.
    model.syncFromCommitted({true, 50, 70});

    check(model.minimum == 50 && model.maximum == 70, "the restored bounds replace the shown ones");
    check(!model.dirty, "and the pending edit is discarded, so a later focus loss cannot overwrite it");

    model.noteEdit(30, 35);
    model.commitSucceeded();
    check(!model.dirty, "a committed edit clears the pending flag");
}

void testUnchangedSettingsRestoreNotifiesAndDiscardsPendingEdit()
{
    juce::ValueTree target = makeDefaultStateTree();
    InstrumentPresetState::applyPreset(target, "acoustic_piano");
    InstrumentPresetState::applyRange(target, {true, 50, 70});
    const juce::ValueTree restored = target.createCopy();

    struct FieldRestoreListener final : juce::ValueTree::Listener {
        InstrumentPresetState::RangeFieldModel fields;
        int notifications = 0;

        void valueTreePropertyChanged(juce::ValueTree& tree, const juce::Identifier& property) override
        {
            if (property == NnId::InstrumentPresetSettingsId) {
                ++notifications;
                fields.syncFromCommitted(InstrumentPresetState::getRangeSettings(tree));
            }
        }
    } listener;

    listener.fields.syncFromCommitted(InstrumentPresetState::getRangeSettings(target));
    target.addListener(&listener);
    for (int restore = 0; restore < 2; ++restore) {
        listener.fields.noteEdit(55, 70);
        InstrumentPresetState::applyRestoredState(target, restored);
        check(listener.notifications == restore + 1, "each unchanged-settings restore notifies exactly once");
        check(!listener.fields.dirty && listener.fields.minimum == 50 && listener.fields.maximum == 70,
              "the restore notification discards pending bounds even when committed settings are unchanged");
        check(target.isEquivalentTo(restored), "the restore notification does not mutate unchanged saved state");
    }
    target.removeListener(&listener);
}

void testFilteredUpdateReleasesRemovedSoundingNote()
{
    // Two sustained notes sounding; a range update drops one. The scheduler must release the
    // dropped note and leave the surviving one playing, exactly as a streaming swap does.
    NoteScheduler scheduler;
    setUp(scheduler, {makeNote(0.1, 30.0, 40, PIANO), makeNote(0.1, 30.0, 70, BASS)});
    SoundingNotes sounding;
    SoundingVoices voices;

    runFor(scheduler, sounding, 0.3, true, &voices);
    check(voices.total() == 2, "both notes sounding before the range is enabled");

    const std::vector<NoteEvent> notes = {makeNote(0.1, 30.0, 40, PIANO), makeNote(0.1, 30.0, 70, BASS)};
    const InstrumentPresetSettings::NoteRangeSettings range {true, 60, 80};
    NoteRangeFilter::NoteRangeResult filtered = NoteRangeFilter::apply(notes, range);
    check(filtered.notes.size() == 1, "the range keeps only the higher note");

    scheduler.setNotes(filtered.notes);

    runFor(scheduler, sounding, 0.1, true, &voices);
    check(voices.countFor(PIANO) == 0, "the excluded note was released");
    check(voices.countFor(BASS) == 1, "the surviving note kept playing without restarting");
}

// What a DAW actually receives. The exporter reads the processed note vector, not the raw model
// output, so a range edit has to reach the file; and the leading silence and the fixed phase-1
// velocity have to survive the seconds-to-ticks conversion.

void testExportedMidiUsesFilteredNotesAndKeepsTiming()
{
    std::vector<NoteEvent> notes;
    notes.push_back(makeNote(1.5, 2.5, 60, PIANO));
    notes.push_back(makeNote(4.0, 5.0, 72, PIANO));

    const double leading_silence = 0.5;
    const double export_bpm = 120.0;

    const juce::File out = juce::File::getSpecialLocation(juce::File::tempDirectory)
                               .getNonexistentChildFile("nn_midi_export_test", ".mid", false);

    MidiFileWriter writer;

    // The processed result: the range keeps the low note and drops the high one.
    const NoteRangeFilter::NoteRangeResult filtered =
        NoteRangeFilter::apply(notes, {true, 0, 64});
    check(filtered.notes.size() == 1, "the range keeps only the in-range note");

    check(writer.writeMidiFile(filtered.notes, out, export_bpm, leading_silence, MidiOverflowMode::ReuseChannels),
          "the filtered result exports");

    juce::MidiFile midi;
    {
        juce::FileInputStream in(out);
        check(in.openedOk(), "the exported file opens");
        check(midi.readFrom(in), "the exported file parses");
    }

    const double ticks_per_second = export_bpm / 60.0 * static_cast<double>(midi.getTimeFormat());
    const double tick_tolerance = 2.0;

    int note_ons = 0;
    int note_offs = 0;

    for (int track_index = 0; track_index < midi.getNumTracks(); ++track_index) {
        const juce::MidiMessageSequence* track = midi.getTrack(track_index);

        for (int i = 0; i < track->getNumEvents(); ++i) {
            const juce::MidiMessage message = track->getEventPointer(i)->message;

            if (message.isNoteOn()) {
                ++note_ons;
                check(message.getNoteNumber() == 60, "only the in-range pitch is exported");
                check(std::abs(message.getFloatVelocity() - notes[0].amplitude) < 1.0f / 127.0f,
                      "the exported velocity is the note's fixed one");

                const double expected = (notes[0].startTime + leading_silence) * ticks_per_second;
                check(std::abs(message.getTimeStamp() - expected) <= tick_tolerance,
                      "the onset keeps elapsed timing and the leading silence");
            } else if (message.isNoteOff()) {
                ++note_offs;
                const double expected = (notes[0].endTime + leading_silence) * ticks_per_second;
                check(std::abs(message.getTimeStamp() - expected) <= tick_tolerance,
                      "the release keeps elapsed timing and the leading silence");
            }
        }
    }

    check(note_ons == 1 && note_offs == 1, "exactly the filtered note, once, is exported");

    // Disabling the range must bring the dropped note back into the export, not just the view.
    const NoteRangeFilter::NoteRangeResult all_notes =
        NoteRangeFilter::apply(notes, {false, 0, 127});
    check(writer.writeMidiFile(all_notes.notes, out, export_bpm, leading_silence, MidiOverflowMode::ReuseChannels),
          "the recovered result exports");

    juce::MidiFile midi_all;
    {
        juce::FileInputStream in(out);
        check(midi_all.readFrom(in), "the recovered export parses");
    }

    int recovered_ons = 0;
    for (int track_index = 0; track_index < midi_all.getNumTracks(); ++track_index) {
        const juce::MidiMessageSequence* track = midi_all.getTrack(track_index);
        for (int i = 0; i < track->getNumEvents(); ++i) {
            if (track->getEventPointer(i)->message.isNoteOn()) {
                ++recovered_ons;
            }
        }
    }
    check(recovered_ons == 2, "disabling the range puts the excluded note back in the export");

    out.deleteFile();
}

// What a full-mix import into REAPER has to receive: one named track per instrument, in ascending
// program order with drums last (matching the sidebar), every track keeping the file's absolute
// origin so leading silence and elapsed starts line up across parts, and drums routed to the GM
// drum channel with the standard kit so a DAW does not play them melodically.

void testExportedMidiKeepsInstrumentTracksAndSharedOrigin()
{
    std::vector<NoteEvent> notes;
    notes.push_back(makeNote(2.0, 3.0, 60, PIANO));
    notes.push_back(makeNote(9.5, 10.0, 48, BASS));
    notes.push_back(makeNote(3.25, 3.5, 38, DRUMS));

    const double leading_silence = 0.25;
    const double export_bpm = 120.0;

    const juce::File out = juce::File::getSpecialLocation(juce::File::tempDirectory)
                               .getNonexistentChildFile("nn_midi_multitrack_test", ".mid", false);

    MidiFileWriter writer;
    check(writer.writeMidiFile(notes, out, export_bpm, leading_silence, MidiOverflowMode::ReuseChannels),
          "the multi-instrument result exports");

    juce::MidiFile midi;
    {
        juce::FileInputStream in(out);
        check(midi.readFrom(in), "the exported multi-track file parses");
    }

    check(midi.getNumTracks() == 4, "a conductor track plus one track per instrument");

    const double ticks_per_second = export_bpm / 60.0 * static_cast<double>(midi.getTimeFormat());
    const double tolerance = 2.0;

    const auto expected_ticks = [&](double inSeconds) { return (inSeconds + leading_silence) * ticks_per_second; };

    const juce::MidiMessageSequence* conductor = midi.getTrack(0);
    int conductor_notes = 0;
    bool conductor_has_tempo = false;

    for (int i = 0; i < conductor->getNumEvents(); ++i) {
        const juce::MidiMessage message = conductor->getEventPointer(i)->message;
        conductor_notes += message.isNoteOn() || message.isNoteOff() ? 1 : 0;
        conductor_has_tempo = conductor_has_tempo || message.isTempoMetaEvent();
    }

    check(conductor_notes == 0 && conductor_has_tempo, "the conductor track carries tempo but no notes");

    // Track order after the conductor is ascending program: piano 0, bass 33, drums 128.
    struct ExpectedTrack {
        int index;
        juce::String name;
        int channel;
        int program_change;
        int pitch;
        double on_ticks;
        double off_ticks;
    };

    const std::array<ExpectedTrack, 3> expected = {
        ExpectedTrack {1, "Piano", 1, PIANO, 60, expected_ticks(2.0), expected_ticks(3.0)},
        ExpectedTrack {2, "Bass", 2, BASS, 48, expected_ticks(9.5), expected_ticks(10.0)},
        // Channel 10, where the note number selects the drum rather than the pitch; program 0 is
        // the standard kit, not the instrument's own program number.
        ExpectedTrack {3, "Drums", 10, 0, 38, expected_ticks(3.25), expected_ticks(3.5)},
    };

    for (const ExpectedTrack& want: expected) {
        const juce::MidiMessageSequence* track = midi.getTrack(want.index);
        juce::String name;
        int program = -1;
        int program_channel = 0;
        int ons = 0;
        int offs = 0;

        for (int i = 0; i < track->getNumEvents(); ++i) {
            const juce::MidiMessage message = track->getEventPointer(i)->message;

            if (message.isTrackNameEvent()) {
                name = message.getTextFromTextMetaEvent();
            } else if (message.isProgramChange()) {
                program = message.getProgramChangeNumber();
                program_channel = message.getChannel();
            } else if (message.isNoteOn()) {
                ++ons;
                check(message.getNoteNumber() == want.pitch, "the track carries its instrument's pitch");
                check(message.getChannel() == want.channel, "the note uses the instrument's channel");
                check(std::abs(message.getTimeStamp() - want.on_ticks) <= tolerance,
                      "the onset is absolute: leading silence and elapsed time are kept");
            } else if (message.isNoteOff()) {
                ++offs;
                check(std::abs(message.getTimeStamp() - want.off_ticks) <= tolerance,
                      "the release is absolute, not trimmed to the part's first note");
            }
        }

        check(name == want.name, "the track is named for its instrument");
        check(program == want.program_change && program_channel == want.channel,
              "the program change selects the instrument on its channel");
        check(ons == 1 && offs == 1, "exactly one note pair per instrument track");
    }

    out.deleteFile();
}

// The live status line's real production connection: TranscriptionManager publishes the
// post-processed result through TranscriptionResult on every decoded chunk, on restore, on
// completion and on a finished-result range edit, and InstrumentPresetPanel listens to that same
// object to refresh its exclusion count. The count changes while the processor stays in Processing,
// when no value-tree property and no mixer entry changes, so the result's change notification is
// the only path that can carry it -- a locally recomputed filter result proves nothing about it.
//
// What runs here is the real publisher: the real TranscriptionResult, the same updateFromRawNotes
// call _updatePostProcessing makes, the same asynchronous ChangeBroadcaster delivery the panel's
// listener runs on, and the same accessors the panel reads. What cannot run here (and is not
// claimed) is the manager's call sites and the panel's own listener, which need the full processor
// and GUI stack this console target does not build; those are covered by the manual checklist in
// the acceptance record.

class RecordingResultListener final : public juce::ChangeListener
{
public:
    struct Snapshot {
        std::size_t excludedCount = 0;
        std::size_t visibleNotes = 0;
        bool allExcluded = false;
    };

    explicit RecordingResultListener(TranscriptionResult& inResult)
        : mResult(inResult)
    {
    }

    void changeListenerCallback(juce::ChangeBroadcaster* inSource) override
    {
        check(inSource == &mResult, "the delivery comes from the published result");
        ++mDeliveries;
        mLast = {mResult.getExcludedCount(), mResult.getNotes().size(), mResult.isAllExcluded()};
    }

    int deliveries() const { return mDeliveries; }

    const Snapshot& last() const { return mLast; }

private:
    TranscriptionResult& mResult;
    int mDeliveries = 0;
    Snapshot mLast;
};

/** Delivers queued asynchronous callbacks. The app's main loop does this; a console test has none. */
void pumpMessageQueue()
{
    juce::MessageManager::getInstance()->runDispatchLoopUntil(50);
}

void testTranscriptionResultNotification()
{
    TranscriptionResult result;
    RecordingResultListener listener(result);
    result.addChangeListener(&listener);

    check(listener.deliveries() == 0, "nothing is delivered before anything is published");

    // Processing, chunk one: one out-of-range melodic note; the drum and the in-range note stay.
    const std::vector<NoteEvent> chunk = {
        makeNote(0.1, 0.2, 40, PIANO), makeNote(0.3, 0.4, 70, PIANO), makeNote(0.5, 0.51, 38, DRUMS)};
    result.updateFromRawNotes(chunk, {true, 60, 127});

    check(result.getExcludedCount() == 1, "the published result counts the excluded melodic note");
    check(result.getNotes().size() == 2, "the in-range note and the drum stay published");
    check(!result.isAllExcluded(), "a result with notes left is not all-excluded");
    check(listener.deliveries() == 0, "the notification is asynchronous, not delivered inside the update");

    pumpMessageQueue();
    check(listener.deliveries() == 1, "the queued notification reaches the listener on the message thread");
    check(listener.last().excludedCount == 1 && listener.last().visibleNotes == 2 && !listener.last().allExcluded,
          "the listener reads back the published status");

    // The case neither the value tree nor the mixer can report: every melodic note is excluded and
    // the visible note list stays empty, but the notification still fires.
    result.updateFromRawNotes({makeNote(0.1, 0.2, 40, PIANO), makeNote(0.3, 0.4, 50, BASS)}, {true, 60, 127});
    pumpMessageQueue();
    check(listener.deliveries() == 2, "an all-excluded update notifies too");
    check(listener.last().allExcluded && listener.last().visibleNotes == 0,
          "the listener sees all-excluded even with an empty visible list");

    result.updateFromRawNotes({makeNote(0.1, 0.2, 40, PIANO), makeNote(0.3, 0.4, 50, BASS),
                               makeNote(0.5, 0.6, 45, PIANO)}, {true, 60, 127});
    check(listener.deliveries() == 2, "a consecutive all-excluded chunk still notifies asynchronously");
    pumpMessageQueue();
    check(listener.deliveries() == 3, "another all-excluded chunk notifies with no visible-list change");
    check(listener.last().excludedCount == 3 && listener.last().visibleNotes == 0 && listener.last().allExcluded,
          "the listener receives the new exclusion count while the visible result stays empty");

    // A disabled range resets the count and brings the excluded notes back without inference.
    result.updateFromRawNotes({makeNote(0.1, 0.2, 40, PIANO), makeNote(0.3, 0.4, 50, BASS)}, {false, 0, 127});
    pumpMessageQueue();
    check(result.getExcludedCount() == 0 && result.getNotes().size() == 2 && !result.isAllExcluded(),
          "a disabled range resets the status and republishes every note");

    // Two raw tokens that merge into one out-of-range note count as one exclusion: the merge is
    // part of the published derivation, not something the test reproduces.
    result.updateFromRawNotes({makeNote(0.1, 0.4, 40, PIANO), makeNote(0.2, 0.3, 40, PIANO)}, {true, 60, 127});
    pumpMessageQueue();
    check(result.getExcludedCount() == 1, "exclusions are counted after the merge, not per raw token");

    // Clear, the state a dropped transcription leaves: the status resets and notifies.
    result.clear();
    pumpMessageQueue();
    check(listener.deliveries() == 6, "clear notifies");
    check(result.getNotes().empty() && result.getExcludedCount() == 0 && !listener.last().allExcluded,
          "clear resets the published status");

    // Republishing after a clear -- a restore, or transcribing again -- derives the same status
    // from the same raw notes, because every update re-derives from raw.
    result.updateFromRawNotes(chunk, {true, 60, 127});
    pumpMessageQueue();
    check(listener.last().excludedCount == 1 && listener.last().visibleNotes == 2,
          "republishing derives the same status from the raw notes");

    result.removeChangeListener(&listener);
}

void testRetryCropPlanIsSampleAccurateAndOriginMatched()
{
    constexpr double rate = 16000.0;
    const int total = static_cast<int>(rate * 240.0);

    const RegionRetry::SourceInterval selection {220.0006, 230.0006};
    const RegionRetry::CropPlan plan = RegionRetry::planCrop(selection, 5.0, rate, total);

    check(plan.valid && plan.error.empty(), "a plain selection plans a valid crop");
    check(std::abs(plan.requestedContext.start - 215.0006) < 1e-9
              && std::abs(plan.requestedContext.end - 235.0006) < 1e-9,
          "the requested context is the selection plus the context on both sides");
    check(plan.firstSample == 3440009 && plan.lastSampleExclusive == 3760010,
          "the crop maps the requested context to floor/ceil samples");
    check(plan.numSamples == plan.lastSampleExclusive - plan.firstSample, "the crop has the rounded sample count");
    check(std::abs(plan.originSeconds - plan.firstSample / rate) < 1e-12,
          "the origin is the first sample, not the requested context start");
    check(std::abs(plan.effectiveContext.start - plan.originSeconds) < 1e-12
              && std::abs(plan.effectiveContext.end - plan.lastSampleExclusive / rate) < 1e-12,
          "the effective context is exactly the sample-derived interval");
    check(std::abs(plan.originSeconds + 10.0 - 225.0005625) < 1e-9,
          "a crop-local note reaches source time with a single origin offset");

    const RegionRetry::CropPlan clamped_start = RegionRetry::planCrop({0.25, 1.0}, 5.0, rate, static_cast<int>(rate * 6));
    check(clamped_start.valid && clamped_start.firstSample == 0
              && std::abs(clamped_start.effectiveContext.start) < 1e-12,
          "a context wider than the audio starts at the first sample");

    const RegionRetry::CropPlan clamped_end = RegionRetry::planCrop({1.5, 1.9}, 0.5, rate, static_cast<int>(rate * 2));
    check(clamped_end.valid && clamped_end.lastSampleExclusive == static_cast<int>(rate * 2)
              && std::abs(clamped_end.effectiveContext.end - 2.0) < 1e-12,
          "a context past the audio ends at the last sample");
    check(std::abs(clamped_end.effectiveContext.end - clamped_end.originSeconds - clamped_end.numSamples / rate)
              < 1e-12,
          "the effective interval and the sample count agree");

    const RegionRetry::CropPlan no_context = RegionRetry::planCrop({2.0, 3.0}, 0.0, rate, static_cast<int>(rate * 6));
    check(no_context.valid && std::abs(no_context.requestedContext.start - 2.0) < 1e-12
              && std::abs(no_context.requestedContext.end - 3.0) < 1e-12,
          "zero context crops exactly the selection");

    check(!RegionRetry::planCrop({2.0, 2.0}, 5.0, rate, total).valid, "an empty selection has no crop");
    check(!RegionRetry::planCrop({2.0, 1.0}, 5.0, rate, total).valid, "a reversed selection has no crop");
    check(!RegionRetry::planCrop({-1.0, 1.0}, 5.0, rate, total).valid, "a negative selection start is rejected");
    check(!RegionRetry::planCrop({0.0, 240.5}, 0.0, rate, total).valid,
          "a selection past the audio is rejected");
    check(!RegionRetry::planCrop({std::numeric_limits<double>::quiet_NaN(), 1.0}, 5.0, rate, total).valid,
          "a non-finite selection is rejected");
    check(!RegionRetry::planCrop({2.0, 3.0}, -1.0, rate, total).valid, "negative context is rejected");
    check(!RegionRetry::planCrop({2.0, 3.0}, 5.0, 0.0, total).valid, "a zero sample rate is rejected");
    check(!RegionRetry::planCrop({2.0, 3.0}, 5.0, rate, 0).valid, "an empty source is rejected");

    const RegionRetry::CropPlan at_end = RegionRetry::planCrop({239.0, 240.0}, 0.0, rate, total);
    check(at_end.valid && at_end.lastSampleExclusive == total,
          "a selection ending exactly at the audio duration is valid");
}

void testRetryEligibilityIsConservativeAtBothEdges()
{
    const RegionRetry::SourceInterval selection {10.0, 15.0};

    check(!RegionRetry::isEligibleForReplacement(makeNote(9.0, 10.0, 60), selection),
          "a note ending at the selection start is protected, not replaced");
    check(RegionRetry::isEligibleForReplacement(makeNote(10.0, 10.5, 60), selection),
          "a note starting at the selection start is replaceable");
    check(RegionRetry::isEligibleForReplacement(makeNote(14.5, 15.0, 60), selection),
          "a note ending at the selection end is replaceable");
    check(!RegionRetry::isEligibleForReplacement(makeNote(15.0, 15.5, 60), selection),
          "a note starting at the selection end is protected");
    check(!RegionRetry::isEligibleForReplacement(makeNote(9.5, 10.5, 60), selection),
          "a note crossing the left edge is protected");
    check(!RegionRetry::isEligibleForReplacement(makeNote(14.5, 15.5, 60), selection),
          "a note crossing the right edge is protected");
    check(!RegionRetry::isEligibleForReplacement(makeNote(9.0, 16.0, 60), selection),
          "a note crossing both edges is protected");
    check(!RegionRetry::isEligibleForReplacement(makeNote(11.0, 12.0, 60), {10.0, 10.5}),
          "a note beyond a narrow selection is protected");
}

void testRetryCompositionOwnsTheBoundaries()
{
    const RegionRetry::SourceInterval selection {10.0, 15.0};
    constexpr double duration = 30.0;

    const std::vector<NoteEvent> baseline = {
        makeNote(9.0, 10.0, 60, PIANO), // ends exactly at the start: protected
        makeNote(9.2, 9.8, 60, PIANO), // protected unison with the note above
        makeNote(9.5, 10.5, 62, PIANO), // crosses the start: protected
        makeNote(9.1, 9.9, 65, PIANO), // protected pitch also played by the candidate on bass
        makeNote(10.0, 10.5, 64, PIANO), // inside: removed
        makeNote(12.0, 13.0, 65, PIANO), // inside: removed
        makeNote(12.5, 13.2, 65, PIANO), // overlapping same-pitch unison: removed too
        makeNote(11.0, 12.0, 40, BASS), // another instrument inside: removed
        makeNote(15.0, 15.5, 67, PIANO), // starts at the end: protected
        makeNote(14.5, 15.5, 69, PIANO), // crosses the end: protected
        makeNote(9.0, 16.0, 71, PIANO), // crosses both edges: protected
    };

    std::vector<NoteEvent> candidate = {
        makeNote(10.5, 11.0, 72, PIANO), // inserted
        makeNote(10.6, 11.0, 65, BASS), // same pitch as a protected piano note: allowed
        makeNote(13.0, 13.5, 38, DRUMS), // drum inside: inserted
        makeNote(9.8, 10.2, 74, PIANO), // context only: crosses the start
        makeNote(14.8, 15.2, 75, PIANO), // context only: crosses the end
        makeNote(15.0, 15.4, 76, PIANO), // context only: starts at the end
        makeNote(14.9, 15.1, 77, PIANO), // context only: ends past the end
    };

    const RegionRetry::Composition composition =
        RegionRetry::compose(baseline, candidate, selection, {}, duration);
    check(composition.valid, "the candidate replaces only the selected material: " + composition.error);
    check(composition.boundaryConflicts.empty(), "a same-pitch note on another instrument is not a conflict");
    check(composition.contextOnlyNotes.size() == 4, "notes crossing either edge stay diagnostic context");
    check(composition.insertedNotes.size() == 3, "only contained candidate notes are inserted");
    check(composition.removedNotes.size() == 4, "only contained baseline notes are removed");
    check(composition.protectedNotes.size() == 7, "every boundary note is protected");

    std::vector<NoteEvent> expected_protected = {
        makeNote(9.0, 10.0, 60, PIANO),
        makeNote(9.2, 9.8, 60, PIANO),
        makeNote(9.5, 10.5, 62, PIANO),
        makeNote(9.1, 9.9, 65, PIANO),
        makeNote(15.0, 15.5, 67, PIANO),
        makeNote(14.5, 15.5, 69, PIANO),
        makeNote(9.0, 16.0, 71, PIANO),
    };
    NoteEvent::sortEvents(expected_protected);
    check(sameNotes(composition.protectedNotes, expected_protected),
          "protected notes keep their exact values whatever the candidate contains");

    std::vector<NoteEvent> expected_removed = {
        makeNote(10.0, 10.5, 64, PIANO),
        makeNote(12.0, 13.0, 65, PIANO),
        makeNote(12.5, 13.2, 65, PIANO),
        makeNote(11.0, 12.0, 40, BASS),
    };
    NoteEvent::sortEvents(expected_removed);
    check(sameNotes(composition.removedNotes, expected_removed), "every contained baseline note is replaced");

    std::vector<NoteEvent> expected_inserted = {
        makeNote(10.5, 11.0, 72, PIANO),
        makeNote(10.6, 11.0, 65, BASS),
        makeNote(13.0, 13.5, 38, DRUMS),
    };
    NoteEvent::sortEvents(expected_inserted);
    check(sameNotes(composition.insertedNotes, expected_inserted), "every contained candidate note is inserted");

    std::vector<NoteEvent> expected_proposed = composition.protectedNotes;
    expected_proposed.insert(expected_proposed.end(), expected_inserted.begin(), expected_inserted.end());
    NoteEvent::sortEvents(expected_proposed);
    check(sameNotes(composition.proposedRawNotes, expected_proposed),
          "the proposal is protected notes plus inserted notes, in production order");

    for (const NoteEvent& note: composition.contextOnlyNotes) {
        const bool in_proposal = std::any_of(composition.proposedRawNotes.begin(),
                                             composition.proposedRawNotes.end(),
                                             [&note](const NoteEvent& inProposed) {
                                                 return inProposed.pitch == note.pitch
                                                        && juce::exactlyEqual(inProposed.startTime, note.startTime);
                                             });
        check(!in_proposal, "context-only candidate notes never enter the proposal");
    }

    check(composition.groupChanges.size() == 3, "group changes cover every affected instrument");
    check(composition.groupChanges[0].program == PIANO && composition.groupChanges[0].removed == 3
              && composition.groupChanges[0].inserted == 1,
          "piano counts its removed and inserted notes");
    check(composition.groupChanges[1].program == BASS && composition.groupChanges[1].removed == 1
              && composition.groupChanges[1].inserted == 1,
          "bass counts its removed and inserted notes");
    check(composition.groupChanges[2].program == DRUMS && composition.groupChanges[2].removed == 0
              && composition.groupChanges[2].inserted == 1,
          "drums count an inserted hit without being merged into a melodic group");

    const RegionRetry::Composition again = RegionRetry::compose(baseline, candidate, selection, {}, duration);
    check(sameNotes(again.proposedRawNotes, composition.proposedRawNotes)
              && sameNotes(again.derivedNotes, composition.derivedNotes),
          "composition is deterministic for the same input");
}

void testRetryCompositionRejectsBoundaryConflicts()
{
    const RegionRetry::SourceInterval selection {10.0, 15.0};
    constexpr double duration = 30.0;

    const std::vector<NoteEvent> baseline = {
        makeNote(9.5, 10.5, 60, PIANO),
        makeNote(11.0, 12.0, 62, PIANO),
    };

    const RegionRetry::Composition conflict =
        RegionRetry::compose(baseline, {makeNote(10.2, 10.8, 60, PIANO)}, selection, {}, duration);
    check(!conflict.valid, "an inserted note overlapping a protected same-pitch note is rejected");
    check(conflict.boundaryConflicts.size() == 1, "the conflicting candidate note is identified");
    check(conflict.proposedRawNotes.size() == 2,
          "the rejected proposal still carries the protected and inserted notes for inspection");
    check(conflict.error.find("boundary") != std::string::npos, "the rejection names the boundary");

    const RegionRetry::Composition other_program =
        RegionRetry::compose(baseline, {makeNote(10.2, 10.8, 60, BASS)}, selection, {}, duration);
    check(other_program.valid, "the same pitch on another instrument does not collide");
    check(other_program.groupChanges.size() == 2 && other_program.groupChanges[0].removed == 1,
          "the other instrument's insertion is counted without touching the protected note");

    const RegionRetry::Composition other_pitch =
        RegionRetry::compose(baseline, {makeNote(10.2, 10.8, 61, PIANO)}, selection, {}, duration);
    check(other_pitch.valid, "a different pitch does not collide with the protected note");
}

void testRetryCompositionRejectsMergeSeams()
{
    const RegionRetry::SourceInterval selection {10.0, 15.0};
    constexpr double duration = 30.0;

    // The protected note crosses the start and overlaps a selected same-pitch note. Removing the
    // selected note shortens the merged duration, so accepting would alter protected material.
    const std::vector<NoteEvent> seam_baseline = {
        makeNote(9.0, 10.2, 60, PIANO),
        makeNote(10.0, 10.5, 60, PIANO),
        makeNote(11.0, 12.0, 64, PIANO),
    };

    const RegionRetry::Composition seam = RegionRetry::compose(
        seam_baseline, {makeNote(11.0, 12.0, 66, PIANO)}, selection, {}, duration);
    check(!seam.valid, "a merge that would shorten protected material is rejected");
    check(seam.error.find("merge") != std::string::npos, "the rejection names the merge");
    check(seam.protectedNotes.size() == 1 && seam.removedNotes.size() == 2,
          "the seam composition still classifies the baseline notes");

    // Touching notes do not merge: a note that ends exactly at the selection start stays protected
    // and the selected note beside it can be replaced cleanly.
    const std::vector<NoteEvent> touching_baseline = {
        makeNote(9.0, 10.0, 60, PIANO),
        makeNote(10.0, 10.5, 60, PIANO),
    };
    const RegionRetry::Composition touching = RegionRetry::compose(
        touching_baseline, {makeNote(10.0, 10.4, 62, PIANO)}, selection, {}, duration);
    check(touching.valid, "a note ending exactly at the selection start does not create a merge seam");
    check(touching.protectedNotes.size() == 1 && touching.removedNotes.size() == 1,
          "the boundary note and the selected note are classified separately");
}

void testRetryCompositionHandlesEmptyAndInvalidCandidates()
{
    const RegionRetry::SourceInterval selection {10.0, 15.0};
    constexpr double duration = 30.0;

    const RegionRetry::Composition empty_candidate =
        RegionRetry::compose({makeNote(11.0, 12.0, 60, PIANO)}, {}, selection, {}, duration);
    check(empty_candidate.valid && empty_candidate.requiresEmptyRemovalConfirmation,
          "an empty candidate is valid but asks for a second confirmation");
    check(empty_candidate.removedNotes.size() == 1 && empty_candidate.insertedNotes.empty(),
          "the empty candidate removes the selected notes");
    check(empty_candidate.derivedNotes.empty(), "the derived result is empty");

    const RegionRetry::Composition empty_everything = RegionRetry::compose({}, {}, selection, {}, duration);
    check(empty_everything.valid && !empty_everything.requiresEmptyRemovalConfirmation,
          "an empty selection with an empty candidate needs no confirmation");

    NoteEvent not_finite = makeNote(11.0, 12.0, 60, PIANO);
    not_finite.startTime = std::numeric_limits<double>::quiet_NaN();
    check(!RegionRetry::isValidNoteEvent(not_finite), "a non-finite note is invalid");
    const RegionRetry::Composition invalid =
        RegionRetry::compose({}, {not_finite}, selection, {}, duration);
    check(!invalid.valid && invalid.error.find("invalid") != std::string::npos,
          "a malformed candidate note rejects the composition");

    NoteEvent bad_amplitude = makeNote(11.0, 12.0, 60, PIANO);
    bad_amplitude.amplitude = 1.5;
    check(!RegionRetry::isValidNoteEvent(bad_amplitude), "an out-of-range amplitude is invalid");

    NoteEvent bad_program = makeNote(11.0, 12.0, 60, NUM_INSTRUMENT_IDS);
    check(!RegionRetry::isValidNoteEvent(bad_program), "a program outside the instrument range is invalid");

    NoteEvent reversed = makeNote(12.0, 11.0, 60, PIANO);
    check(!RegionRetry::isValidNoteEvent(reversed), "a note ending before it starts is invalid");
}

void testRetryCompositionAppliesTheRangeAndKeepsDrums()
{
    const RegionRetry::SourceInterval selection {10.0, 15.0};
    constexpr double duration = 30.0;

    InstrumentPresetSettings::NoteRangeSettings range;
    range.enabled = true;
    range.minimum = 60;
    range.maximum = 64;

    const std::vector<NoteEvent> baseline = {
        makeNote(11.0, 12.0, 40, PIANO),
        makeNote(15.0, 16.0, 38, DRUMS),
    };
    const std::vector<NoteEvent> candidate = {
        makeNote(11.5, 12.5, 72, PIANO),
        makeNote(12.5, 13.5, 62, PIANO),
        makeNote(13.5, 14.0, 40, DRUMS),
    };

    const RegionRetry::Composition composition =
        RegionRetry::compose(baseline, candidate, selection, range, duration);
    check(composition.valid, "the range does not make a composition invalid: " + composition.error);
    check(composition.derivedExcludedCount == 1, "the out-of-range inserted note is counted as excluded");
    check(composition.derivedNotes.size() == 3, "the in-range note and both drums survive the range");
    check(std::any_of(composition.derivedNotes.begin(), composition.derivedNotes.end(), [](const NoteEvent& note) {
              return note.program == DRUMS && note.pitch == 40;
          }),
          "the inserted drum keeps its drum program and is never range-filtered");
}

const RegionRetry::ScopeGroupReport* findScopeReport(
    const std::vector<RegionRetry::ScopeGroupReport>& inReports, const std::optional<msl::InstrumentGroup> inGroup)
{
    if (!inGroup.has_value()) {
        return nullptr;
    }

    for (const RegionRetry::ScopeGroupReport& report: inReports) {
        if (report.group == *inGroup) {
            return &report;
        }
    }

    return nullptr;
}

void testReplacementScopeValidatesItsGroups()
{
    std::string error;
    check(!RegionRetry::ReplacementScope::selected({}, &error).has_value() && !error.empty(),
          "an empty replacement scope is refused");

    check(!RegionRetry::ReplacementScope::selected(
              {msl::instrumentGroupFor(PIANO).value(), static_cast<msl::InstrumentGroup>(999)}, &error)
              .has_value()
              && error.find("unknown") != std::string::npos,
          "an unknown replacement group is refused");

    auto deduped = RegionRetry::ReplacementScope::selected(
        {msl::instrumentGroupFor(PIANO).value(), msl::instrumentGroupFor(PIANO).value()});
    check(deduped.has_value() && deduped->mode == RegionRetry::ReplacementScope::Mode::SelectedInstruments
              && deduped->groups.size() == 1,
          "a repeated group is deduplicated");

    const RegionRetry::ReplacementScope all;
    check(all.mode == RegionRetry::ReplacementScope::Mode::AllInstruments
              && all.containsProgram(PIANO) && all.containsProgram(BASS) && all.containsProgram(DRUMS),
          "the default scope contains every program");

    auto piano_scope = RegionRetry::ReplacementScope::selected({msl::instrumentGroupFor(PIANO).value()});
    check(piano_scope.has_value()
              && piano_scope->containsProgram(PIANO)
              && !piano_scope->containsProgram(BASS)
              && !piano_scope->containsProgram(DRUMS),
          "a selected scope contains only its own groups");

    check(!msl::instrumentGroupFor(1).has_value(), "the fixture relies on program 1 having no named group");
    check(!piano_scope->containsProgram(1), "a program without a named group is out of scope");
}

void testReplacementGroupToggleKeepsAtLeastOne()
{
    std::vector<msl::InstrumentGroup> groups;

    check(RegionRetry::toggleReplacementGroup(groups, msl::InstrumentGroup::AcousticPiano),
          "adding a group to the empty All notes selection changes it");
    check(groups.size() == 1 && groups[0] == msl::InstrumentGroup::AcousticPiano,
          "the first selected group becomes the replacement subset");

    const auto first_scope = RegionRetry::ReplacementScope::selected(groups);
    check(first_scope.has_value()
              && first_scope->mode == RegionRetry::ReplacementScope::Mode::SelectedInstruments,
          "selecting from All notes creates a selected-group scope");

    check(RegionRetry::toggleReplacementGroup(groups, msl::InstrumentGroup::ElectricBass),
          "a second group can be added");
    check(groups.size() == 2 && groups[0] == msl::InstrumentGroup::AcousticPiano
              && groups[1] == msl::InstrumentGroup::ElectricBass,
          "the replacement subset stays sorted");

    check(RegionRetry::toggleReplacementGroup(groups, msl::InstrumentGroup::AcousticPiano),
          "a non-final group can be removed");
    check(groups.size() == 1 && groups[0] == msl::InstrumentGroup::ElectricBass,
          "the remaining group is preserved");

    check(!RegionRetry::toggleReplacementGroup(groups, msl::InstrumentGroup::ElectricBass),
          "removing the final group is refused");
    check(groups.size() == 1 && groups[0] == msl::InstrumentGroup::ElectricBass,
          "the final group is left selected instead of widening to All notes");
}

void testFinalToggleAttemptDoesNotBroadenComposition()
{
    const RegionRetry::SourceInterval selection {10.0, 15.0};
    constexpr double duration = 30.0;

    const std::vector<NoteEvent> baseline = {
        makeNote(10.5, 11.0, 60, PIANO),
        makeNote(11.0, 12.0, 55, BASS),
        makeNote(12.0, 13.0, 36, DRUMS),
    };

    std::vector<msl::InstrumentGroup> groups;
    check(RegionRetry::toggleReplacementGroup(groups, msl::InstrumentGroup::AcousticPiano),
          "the piano is selected for replacement");
    check(!RegionRetry::toggleReplacementGroup(groups, msl::InstrumentGroup::AcousticPiano),
          "the final-group toggle is refused");

    const auto scope = RegionRetry::ReplacementScope::selected(groups);
    check(scope.has_value(), "the retained group still forms a scoped replacement");

    const RegionRetry::Composition composition =
        RegionRetry::compose(baseline, {}, selection, {}, duration, *scope);

    check(composition.valid, "the scoped empty candidate is valid: " + composition.error);
    check(composition.scope.mode == RegionRetry::ReplacementScope::Mode::SelectedInstruments,
          "the refused toggle never becomes an all-instrument replacement");
    check(composition.removedNotes.size() == 1 && composition.removedNotes[0].program == PIANO,
          "only the retained piano is replaced");
    check(!composition.protectedNotes.empty()
              && std::any_of(composition.protectedNotes.begin(), composition.protectedNotes.end(),
                             [](const NoteEvent& note) { return note.program == BASS; })
              && std::any_of(composition.protectedNotes.begin(), composition.protectedNotes.end(),
                             [](const NoteEvent& note) { return note.program == DRUMS; }),
          "the out-of-scope bass and drums stay protected");

    const auto* piano_report =
        findScopeReport(composition.scopeGroupReports, msl::instrumentGroupFor(PIANO));
    check(piano_report != nullptr && piano_report->wouldEmpty,
          "the retained piano is the only emptied selected group");
}

void testEmptyRemovalMessageNamesOnlyEmptiedGroups()
{
    const RegionRetry::SourceInterval selection {10.0, 15.0};
    constexpr double duration = 30.0;

    auto piano_bass_scope = RegionRetry::ReplacementScope::selected(
        {msl::instrumentGroupFor(PIANO).value(), msl::instrumentGroupFor(BASS).value()});
    check(piano_bass_scope.has_value(), "the two-group message scope is valid");

    const std::vector<NoteEvent> partly_empty_baseline = {
        makeNote(10.5, 11.0, 60, PIANO),
        makeNote(11.0, 12.0, 55, BASS),
    };
    const std::vector<NoteEvent> bass_candidate = {makeNote(11.2, 12.2, 45, BASS)};
    const RegionRetry::Composition partly_empty = RegionRetry::compose(
        partly_empty_baseline, bass_candidate, selection, {}, duration, *piano_bass_scope);

    check(partly_empty.valid && partly_empty.requiresEmptyRemovalConfirmation,
          "the partially emptied composition asks for confirmation");

    const juce::String piano_message = regionRetryEmptyRemovalMessage(partly_empty);
    check(piano_message.containsIgnoreCase("Piano"),
          "the confirmation names the emptied piano");
    check(!piano_message.containsIgnoreCase("Bass"),
          "the confirmation does not name the bass that keeps its replacement");
    check(piano_message.containsIgnoreCase("Confirm"),
          "the confirmation keeps the explicit second-step wording");

    const RegionRetry::Composition both_empty = RegionRetry::compose(
        partly_empty_baseline, {}, selection, {}, duration, *piano_bass_scope);
    const juce::String both_message = regionRetryEmptyRemovalMessage(both_empty);
    check(both_message.containsIgnoreCase("Piano") && both_message.containsIgnoreCase("Bass"),
          "the confirmation names every emptied selected group");

    const RegionRetry::Composition whole_selection =
        RegionRetry::compose(partly_empty_baseline, {}, selection, {}, duration);
    check(whole_selection.removedNotes.size() == partly_empty_baseline.size()
              && whole_selection.insertedNotes.empty(),
          "the explicit All notes scope still replaces every eligible note");
    check(regionRetryEmptyRemovalMessage(whole_selection)
              == "This candidate removes every note in the selection. Confirm the empty result to accept it.",
          "the All notes mode keeps the historic whole-selection warning");
}

void testScopedCompositionProtectsOutOfScopeNotes()
{
    const RegionRetry::SourceInterval selection {10.0, 15.0};
    constexpr double duration = 30.0;

    const std::vector<NoteEvent> baseline = {
        makeNote(10.5, 11.0, 60, PIANO), // inside piano: removed
        makeNote(11.0, 12.0, 55, BASS), // inside bass: out of scope, protected
        makeNote(12.0, 13.0, 36, DRUMS), // inside drums: out of scope, protected
        makeNote(9.0, 10.5, 62, PIANO), // crosses the start: protected anyway
    };

    const std::vector<NoteEvent> candidate = {
        makeNote(10.5, 11.5, 64, PIANO), // in scope: inserted
        makeNote(11.5, 12.5, 45, BASS), // out of scope: ignored
        makeNote(12.5, 13.5, 38, DRUMS), // out of scope: ignored
        makeNote(14.0, 14.5, 30, BASS), // out of scope: ignored
    };

    auto piano_scope = RegionRetry::ReplacementScope::selected({msl::instrumentGroupFor(PIANO).value()});
    check(piano_scope.has_value(), "the piano scope is valid");

    const RegionRetry::Composition composition =
        RegionRetry::compose(baseline, candidate, selection, {}, duration, *piano_scope);

    check(composition.valid, "the scoped composition is valid: " + composition.error);

    const std::vector<NoteEvent> expected_removed = {makeNote(10.5, 11.0, 60, PIANO)};
    check(sameNotes(composition.removedNotes, expected_removed), "only the in-scope baseline note is removed");

    std::vector<NoteEvent> expected_protected = {
        makeNote(11.0, 12.0, 55, BASS),
        makeNote(12.0, 13.0, 36, DRUMS),
        makeNote(9.0, 10.5, 62, PIANO),
    };
    NoteEvent::sortEvents(expected_protected);
    check(sameNotes(composition.protectedNotes, expected_protected),
          "out-of-scope and boundary baseline notes are protected in full");

    const std::vector<NoteEvent> expected_inserted = {makeNote(10.5, 11.5, 64, PIANO)};
    check(sameNotes(composition.insertedNotes, expected_inserted), "only the in-scope candidate is inserted");

    std::vector<NoteEvent> expected_ignored = {
        makeNote(11.5, 12.5, 45, BASS),
        makeNote(12.5, 13.5, 38, DRUMS),
        makeNote(14.0, 14.5, 30, BASS),
    };
    NoteEvent::sortEvents(expected_ignored);
    check(sameNotes(composition.ignoredByScopeNotes, expected_ignored),
          "out-of-scope candidate notes stay diagnostic and never enter the proposal");

    check(composition.contextOnlyNotes.empty(), "nothing crosses the edges here");

    check(composition.groupChanges.size() == 1 && composition.groupChanges[0].program == PIANO
              && composition.groupChanges[0].removed == 1 && composition.groupChanges[0].inserted == 1,
          "the group changes cover the piano only");

    const auto* piano_report =
        findScopeReport(composition.scopeGroupReports, msl::instrumentGroupFor(PIANO));
    const auto* bass_report =
        findScopeReport(composition.scopeGroupReports, msl::instrumentGroupFor(BASS));
    const auto* drums_report =
        findScopeReport(composition.scopeGroupReports, msl::instrumentGroupFor(DRUMS));

    check(piano_report != nullptr && piano_report->replaceableCount == 1 && piano_report->removedCount == 1
              && piano_report->insertedCount == 1 && piano_report->ignoredCandidateCount == 0
              && !piano_report->wouldEmpty && !piano_report->zeroResult,
          "the piano report shows a full replacement");
    check(bass_report != nullptr && bass_report->replaceableCount == 1 && bass_report->removedCount == 0
              && bass_report->insertedCount == 0 && bass_report->ignoredCandidateCount == 2
              && bass_report->zeroResult && !bass_report->wouldEmpty,
          "the bass report shows its notes ignored by the scope");
    check(drums_report != nullptr && drums_report->ignoredCandidateCount == 1 && drums_report->zeroResult,
          "the drums report shows its ignored candidate");

    check(!composition.requiresEmptyRemovalConfirmation,
          "a scoped composition that replaces every selected group needs no empty-removal confirmation");

    const RegionRetry::Composition unscoped =
        RegionRetry::compose(baseline, candidate, selection, {}, duration);
    check(unscoped.valid && unscoped.removedNotes.size() == 3 && unscoped.insertedNotes.size() == 4
              && unscoped.ignoredByScopeNotes.empty(),
          "the same candidate without a scope replaces the passage as every earlier phase did");
}

void testScopedCompositionAsksPerGroupForEmptyRemoval()
{
    const RegionRetry::SourceInterval selection {10.0, 15.0};
    constexpr double duration = 30.0;

    auto piano_bass_scope = RegionRetry::ReplacementScope::selected(
        {msl::instrumentGroupFor(PIANO).value(), msl::instrumentGroupFor(BASS).value()});
    check(piano_bass_scope.has_value(), "the two-group scope is valid");

    // Both selected instruments are in scope, so the bass note is replaced too and the piano
    // alone is emptied outright: the destructive outcome is the piano and the confirmation is
    // asked for it.
    const std::vector<NoteEvent> baseline = {
        makeNote(10.5, 11.0, 60, PIANO),
        makeNote(11.0, 12.0, 55, BASS),
    };
    const std::vector<NoteEvent> candidate = {makeNote(11.2, 12.2, 45, BASS)};

    const RegionRetry::Composition composition =
        RegionRetry::compose(baseline, candidate, selection, {}, duration, *piano_bass_scope);

    check(composition.valid, "the partially emptied composition is valid: " + composition.error);
    check(composition.removedNotes.size() == 2 && composition.insertedNotes.size() == 1,
          "both selected groups contributed material");
    check(composition.requiresEmptyRemovalConfirmation,
          "a scoped retry that empties one selected group asks for the empty-removal confirmation");

    const auto* piano_report =
        findScopeReport(composition.scopeGroupReports, msl::instrumentGroupFor(PIANO));
    const auto* bass_report =
        findScopeReport(composition.scopeGroupReports, msl::instrumentGroupFor(BASS));
    check(piano_report != nullptr && piano_report->wouldEmpty && !piano_report->zeroResult,
          "the emptied piano asks for the confirmation");
    check(bass_report != nullptr && !bass_report->wouldEmpty && !bass_report->zeroResult,
          "the repopulated bass needs no confirmation");

    const RegionRetry::Composition unscoped =
        RegionRetry::compose(baseline, candidate, selection, {}, duration);
    check(!unscoped.requiresEmptyRemovalConfirmation,
          "the whole-selection rule unchanged: the passage keeps its material");

    // A selected group with neither baseline nor candidate material is a visible zero result.
    const std::vector<NoteEvent> piano_only_baseline = {makeNote(10.5, 11.0, 60, PIANO)};
    const std::vector<NoteEvent> piano_only_candidate = {makeNote(10.5, 11.5, 64, PIANO)};
    const RegionRetry::Composition empty_bass = RegionRetry::compose(
        piano_only_baseline, piano_only_candidate, selection, {}, duration, *piano_bass_scope);

    check(empty_bass.valid, "the scope with an absent bass group is valid: " + empty_bass.error);
    const auto* absent_bass_report =
        findScopeReport(empty_bass.scopeGroupReports, msl::instrumentGroupFor(BASS));
    check(absent_bass_report != nullptr && absent_bass_report->zeroResult
              && absent_bass_report->replaceableCount == 0 && absent_bass_report->removedCount == 0
              && absent_bass_report->insertedCount == 0,
          "the absent group is reported as a zero result");
    check(!empty_bass.requiresEmptyRemovalConfirmation,
          "an emptied piano keeps its replacement, so no empty-removal confirmation is needed");
}

void testRetryHistoryKeepsOneUndoLevel()
{
    const std::vector<NoteEvent> original = {makeNote(0.0, 1.0, 60, PIANO)};
    const std::vector<NoteEvent> first = {makeNote(0.0, 1.0, 62, PIANO)};
    const std::vector<NoteEvent> second = {makeNote(0.0, 1.0, 64, PIANO)};

    RegionRetry::History history;
    history.reset(original);
    check(sameNotes(history.getOriginal(), original) && sameNotes(history.getWorking(), original),
          "reset makes the original and the working result the same");
    check(history.getRevision() == 0 && !history.canUndo(), "a fresh transcription has no undo level");

    history.commitAccepted(first);
    check(sameNotes(history.getWorking(), first) && sameNotes(history.getOriginal(), original),
          "accepting changes the working result and leaves the original untouched");
    check(history.getRevision() == 1 && history.canUndo(), "accepting adds one revision and one undo level");

    history.commitAccepted(second);
    check(sameNotes(history.getWorking(), second) && history.getRevision() == 2, "the next accept replaces the working result");
    check(history.canUndo() && sameNotes(history.getUndo()->notes, first) && history.getUndo()->revision == 1,
          "the undo level is the immediately previous accepted result, not the original");

    check(history.undo(), "undo succeeds when a level exists");
    check(sameNotes(history.getWorking(), first) && history.getRevision() == 3,
          "undo restores the previous result and advances the revision");
    check(!history.canUndo() && sameNotes(history.getOriginal(), original), "a second undo has nothing to restore");

    history.restore(original, second, RegionRetry::UndoSnapshot {first, 1}, 9);
    check(sameNotes(history.getOriginal(), original) && sameNotes(history.getWorking(), second)
              && history.getRevision() == 9,
          "a restored session keeps its distinct original, working result and revision");
    check(history.canUndo() && sameNotes(history.getUndo()->notes, first),
          "a restored session keeps its undo level");

    history.clear();
    check(history.getOriginal().empty() && history.getWorking().empty() && !history.canUndo()
              && history.getRevision() == 0,
          "clear resets the history");
}

void testRetryStateRoundTripsNotesAndProvenance()
{
    std::vector<NoteEvent> notes = {
        makeNote(0.125, 0.5, 60, PIANO),
        makeNote(1.25, 2.5, 38, DRUMS),
        makeNote(3.125, 3.5, 61, BASS),
    };
    notes[0].amplitude = 0.5;
    notes[1].amplitude = 0.75;
    notes[2].amplitude = 0.25;

    const std::optional<std::vector<NoteEvent>> parsed =
        RegionRetryState::parseNotes(RegionRetryState::notesToJson(notes), 10.0);
    check(parsed.has_value() && sameNotes(*parsed, notes), "the amplitude-bearing notes round-trip exactly");

    check(RegionRetryState::parseNotes("[]", 10.0).has_value()
              && RegionRetryState::parseNotes("[]", 10.0)->empty(),
          "an empty notes array is a valid undo level");
    check(!RegionRetryState::parseNotes("[[0,1,60]]", 10.0).has_value(), "a short note entry is rejected");
    check(!RegionRetryState::parseNotes("[[0,1,60,0,2]]", 10.0).has_value(), "an invalid amplitude is rejected");
    check(!RegionRetryState::parseNotes("[[11,12,60,0,0.5]]", 10.0).has_value(),
          "a note starting past the audio is rejected");
    check(!RegionRetryState::parseNotes("not json", 10.0).has_value(), "malformed notes JSON is rejected");

    RegionRetryState::Provenance provenance;
    provenance.selectionStart = 10.5;
    provenance.selectionEnd = 20.5;
    provenance.requestedContextStart = 5.5;
    provenance.requestedContextEnd = 25.5;
    provenance.effectiveContextStart = 5.5;
    provenance.effectiveContextEnd = 25.5;
    provenance.originSeconds = 5.5;
    provenance.groups = {12, 33, msl::DRUM_PROGRAM};
    provenance.modelSize = "medium";
    provenance.device = "metal";
    provenance.profileLabel = "Piano and bass";
    provenance.sourceName = "mix.wav";
    provenance.codeVersion = "1.0.0";
    provenance.protectedCount = 4;
    provenance.removedCount = 7;
    provenance.insertedCount = 5;
    provenance.contextOnlyCount = 2;
    provenance.conflictCount = 0;
    provenance.derivedCount = 9;
    provenance.derivedExcludedCount = 1;
    provenance.acceptedRevision = 12;
    provenance.acceptedAtUnixMs = 1750000000000.0;

    const std::optional<RegionRetryState::Provenance> parsed_provenance =
        RegionRetryState::Provenance::parse(provenance.serialize());
    check(parsed_provenance.has_value(), "provenance JSON parses back");
    check(parsed_provenance->formatVersion == RegionRetryState::CURRENT_FORMAT_VERSION
              && std::abs(parsed_provenance->selectionStart - 10.5) < 1e-9
              && std::abs(parsed_provenance->originSeconds - 5.5) < 1e-9,
          "provenance keeps the interval and sample origin");
    check(parsed_provenance->groups == provenance.groups && parsed_provenance->removedCount == 7
              && parsed_provenance->insertedCount == 5 && parsed_provenance->acceptedRevision == 12,
          "provenance keeps groups, counts and the accepted revision");
    check(parsed_provenance->modelSize == "medium" && parsed_provenance->device == "metal"
              && parsed_provenance->sourceName == "mix.wav",
          "provenance keeps the model, device and source identity");

    // The replacement scope fields: a fresh default record stays "all", an explicit selected scope
    // round-trips with its groups and the ignored-by-scope count.
    check(parsed_provenance->replacementMode == "all" && parsed_provenance->replacementGroups.empty()
              && parsed_provenance->ignoredByScopeCount == 0,
          "a provenance without a scope records the whole-replacement default");

    RegionRetryState::Provenance scoped_provenance;
    scoped_provenance.selectionStart = 10.5;
    scoped_provenance.selectionEnd = 20.5;
    scoped_provenance.requestedContextStart = 5.5;
    scoped_provenance.requestedContextEnd = 25.5;
    scoped_provenance.effectiveContextStart = 5.5;
    scoped_provenance.effectiveContextEnd = 25.5;
    scoped_provenance.originSeconds = 5.5;
    scoped_provenance.groups = {12, static_cast<int>(msl::DRUM_PROGRAM)};
    scoped_provenance.modelSize = "medium";
    scoped_provenance.device = "metal";
    scoped_provenance.profileLabel = "Piano and bass";
    scoped_provenance.sourceName = "mix.wav";
    scoped_provenance.codeVersion = "1.0.0";
    scoped_provenance.replacementMode = "selected";
    scoped_provenance.replacementGroups = {12};
    scoped_provenance.ignoredByScopeCount = 3;

    const std::optional<RegionRetryState::Provenance> parsed_scoped =
        RegionRetryState::Provenance::parse(scoped_provenance.serialize());
    check(parsed_scoped.has_value() && parsed_scoped->replacementMode == "selected"
              && parsed_scoped->replacementGroups.size() == 1 && parsed_scoped->replacementGroups[0] == 12
              && parsed_scoped->groups.size() == 2 && parsed_scoped->ignoredByScopeCount == 3,
          "a selected replacement scope round-trips with its groups and ignored count");

    // A genuinely old record knows nothing about the scope: no replacementMode reads as "all",
    // no replacementGroups read as empty.
    const std::string old_session_json = R"({
        "formatVersion": 1,
        "selectionStart": 10.5,
        "selectionEnd": 20.5,
        "requestedContextStart": 5.5,
        "requestedContextEnd": 25.5,
        "effectiveContextStart": 5.5,
        "effectiveContextEnd": 25.5,
        "originSeconds": 5.5,
        "acceptedAtUnixMs": 1750000000000,
        "protectedCount": 4,
        "removedCount": 7,
        "insertedCount": 5,
        "contextOnlyCount": 2,
        "conflictCount": 0,
        "derivedCount": 9,
        "derivedExcludedCount": 1,
        "acceptedRevision": 12,
        "groups": [12]
    })";

    const std::optional<RegionRetryState::Provenance> legacy =
        RegionRetryState::Provenance::parse(old_session_json);
    check(legacy.has_value() && legacy->replacementMode == "all" && legacy->replacementGroups.empty()
              && legacy->ignoredByScopeCount == 0 && legacy->groups.size() == 1,
          "old provenance without the scope fields is readable and falls back to all");

    check(!RegionRetryState::Provenance::parse("not json").has_value(), "malformed provenance is ignored");
    check(!RegionRetryState::Provenance::parse(R"({"formatVersion":1})").has_value(),
          "provenance missing required fields is ignored");
}

void testRetrySavedSessionRestoresWorkingNotesAndUndo()
{
    std::vector<NoteEvent> original = {
        makeNote(0.25, 0.75, 60, PIANO),
        makeNote(0.5, 1.0, 48, BASS),
    };
    // Exactly representable at the six decimal places the saved format keeps.
    original[0].amplitude = 0.5;
    original[1].amplitude = 0.25;

    std::vector<NoteEvent> accepted = original;
    accepted.push_back(makeNote(1.5, 2.0, 64, PIANO));
    accepted.back().amplitude = 0.75;

    RegionRetry::History history;
    history.reset(original);
    history.commitAccepted(accepted);

    // What the manager writes: the working notes in the legacy NOTES field, the immutable original
    // and the optional undo level in the retry child.
    const std::string working_json = RegionRetryState::notesToJson(history.getWorking());
    const std::string original_json = RegionRetryState::notesToJson(history.getOriginal());
    const std::string undo_json = RegionRetryState::notesToJson(history.getUndo()->notes);
    const std::uint64_t undo_revision = history.getUndo()->revision;

    const auto parsed_working = RegionRetryState::parseNotes(working_json, 10.0);
    const auto parsed_original = RegionRetryState::parseNotes(original_json, 10.0);
    const auto parsed_undo = RegionRetryState::parseNotes(undo_json, 10.0);
    check(parsed_working.has_value() && parsed_original.has_value() && parsed_undo.has_value(),
          "the saved retry session parses back");

    RegionRetry::History restored;
    restored.restore(*parsed_original,
                     *parsed_working,
                     RegionRetry::UndoSnapshot {*parsed_undo, undo_revision},
                     history.getRevision());
    check(sameNotes(restored.getWorking(), accepted), "restore keeps the accepted working notes");
    check(restored.canUndo() && restored.getUndo()->notes.size() == original.size(),
          "restore keeps the one-level undo snapshot");
    check(restored.undo(), "the restored undo level applies");
    check(sameNotes(restored.getWorking(), original), "undo restores the exact pre-accept working notes");
    check(!restored.canUndo() && restored.getRevision() == 2, "undo consumes the one level and advances the revision");

    // An older session has no retry child: its saved notes are both original and working.
    RegionRetry::History old_session;
    old_session.restore(*parsed_working, *parsed_working, std::nullopt, 0);
    check(sameNotes(old_session.getWorking(), accepted) && !old_session.canUndo(),
          "an old session opens without retry history or undo");

    check(!RegionRetryState::parseNotes("not json", 10.0).has_value(),
          "a malformed optional undo level is rejected without touching the accepted notes");
}

/**
 * A runner that can be held open, so the tests control the window between start, cancel and
 * completion instead of racing a fast job.
 */
class RetryRunnerHarness
{
public:
    using RunStatus = RegionRetryController::RunStatus;

    std::mutex mutex;
    std::condition_variable condition;
    bool started = false;
    bool release = false;
    bool block = false;

    RegionRetry::CropPlan seenCrop;
    InstrumentPresetSettings::Settings seenSettings;
    std::vector<msl::InstrumentGroup> seenGroups;

    std::vector<NoteEvent> notesToReturn;
    RunStatus status = RunStatus::Succeeded;
    std::string error;

    RunStatus run(const RegionRetry::CropPlan& inCrop,
                  const InstrumentPresetSettings::Settings& inSettings,
                  const std::vector<msl::InstrumentGroup>& inGroups,
                  const std::atomic<bool>& inCancel,
                  std::vector<NoteEvent>& outNotes,
                  std::string& outError)
    {
        std::unique_lock<std::mutex> lock(mutex);
        seenCrop = inCrop;
        seenSettings = inSettings;
        seenGroups = inGroups;
        started = true;
        condition.notify_all();

        if (block) {
            condition.wait(lock, [this] { return release; });
        }

        lock.unlock();

        if (inCancel.load()) {
            return RunStatus::Cancelled;
        }

        outNotes = notesToReturn;
        outError = error;
        return status;
    }

    bool waitStarted(int inTimeoutMs = 3000)
    {
        std::unique_lock<std::mutex> lock(mutex);
        return condition.wait_for(
            lock, std::chrono::milliseconds(inTimeoutMs), [this] { return started; });
    }

    void releaseNow()
    {
        {
            const std::lock_guard<std::mutex> lock(mutex);
            release = true;
        }
        condition.notify_all();
    }
};

bool waitForRetryState(RegionRetryController& inController,
                       RegionRetryController::State inState,
                       int inTimeoutMs = 3000)
{
    const int attempts = std::max(1, inTimeoutMs / 2);

    for (int attempt = 0; attempt < attempts; ++attempt) {
        inController.poll();

        if (inController.getState() == inState) {
            return true;
        }

        juce::Thread::sleep(2);
    }

    inController.poll();
    return inController.getState() == inState;
}

bool waitForRetryWorker(RegionRetryController& inController, int inTimeoutMs = 3000)
{
    const int attempts = std::max(1, inTimeoutMs / 2);

    for (int attempt = 0; attempt < attempts; ++attempt) {
        inController.poll();

        if (!inController.isWorkerActive()) {
            return true;
        }

        juce::Thread::sleep(2);
    }

    inController.poll();
    return !inController.isWorkerActive();
}

RegionRetry::CropPlan makeRetryCrop()
{
    return RegionRetry::planCrop({220.0006, 230.0006}, 5.0, 16000.0, 16000 * 240);
}

void testRetryControllerPublishesOffsetCandidateOnce()
{
    RegionRetryController controller;
    RetryRunnerHarness harness;
    harness.notesToReturn = {makeNote(10.0, 11.0, 60, PIANO)};

    controller.setRunner(
        [&harness](const RegionRetry::CropPlan& inCrop,
                   const InstrumentPresetSettings::Settings& inSettings,
                   const std::vector<msl::InstrumentGroup>& inGroups,
                   const std::atomic<bool>& inCancel,
                   std::vector<NoteEvent>& outNotes,
                   std::string& outError) {
            return harness.run(inCrop, inSettings, inGroups, inCancel, outNotes, outError);
        });
    controller.setProgressProvider([] { return 0.42; });

    const RegionRetry::CropPlan crop = makeRetryCrop();
    check(crop.valid, "the test crop is valid");

    InstrumentPresetSettings::Settings settings;
    settings.range.enabled = true;
    settings.range.minimum = 40;
    settings.range.maximum = 70;

    std::string error;
    check(controller.start(crop, settings, {msl::InstrumentGroup::AcousticPiano},
                           RegionRetry::ReplacementScope {}, "Piano", 7, 3, &error),
          "a valid crop starts a retry: " + error);
    check(harness.waitStarted(), "the runner is invoked");
    check(waitForRetryState(controller, RegionRetryController::State::Reviewing),
          "a successful job publishes a candidate for review");
    check(controller.getOutcome() == RegionRetryController::Outcome::None,
          "a published candidate is not an acceptance or rejection");

    const std::vector<NoteEvent>& candidate = controller.getCandidateSourceNotes();
    check(candidate.size() == 1, "the candidate keeps the runner's notes");
    check(std::abs(candidate[0].startTime - (crop.originSeconds + 10.0)) < 1e-9
              && std::abs(candidate[0].endTime - (crop.originSeconds + 11.0)) < 1e-9,
          "crop-local candidate times are offset by the sample origin exactly once");
    check(controller.getAcceptedRevision() == 7 && controller.getSourceGeneration() == 3,
          "the job remembers the accepted revision and source generation it started from");
    check(controller.getSettings().range.enabled && controller.getGroups().size() == 1
              && controller.getGroups()[0] == msl::InstrumentGroup::AcousticPiano,
          "the job keeps the conditioning it was started with");
    check(controller.getProgress() > 0.999, "a reviewed candidate reports full progress");

    {
        const std::lock_guard<std::mutex> lock(harness.mutex);
        check(harness.seenCrop.firstSample == crop.firstSample
                  && std::abs(harness.seenCrop.originSeconds - crop.originSeconds) < 1e-12,
              "the runner sees the planned crop");
        check(harness.seenGroups.size() == 1 && harness.seenGroups[0] == msl::InstrumentGroup::AcousticPiano,
              "the runner sees the selected groups");
        check(harness.seenSettings.range.enabled, "the runner sees the current range settings");
    }

    controller.markAccepted();
    check(controller.getState() == RegionRetryController::State::Idle
              && controller.getOutcome() == RegionRetryController::Outcome::Accepted
              && controller.getCandidateSourceNotes().empty(),
          "accepting consumes the candidate");
}

void testRetryControllerCancelDiscardsTheCandidate()
{
    RegionRetryController controller;
    RetryRunnerHarness harness;
    harness.block = true;
    harness.notesToReturn = {makeNote(10.0, 11.0, 60, PIANO)};

    controller.setRunner(
        [&harness](const RegionRetry::CropPlan& inCrop,
                   const InstrumentPresetSettings::Settings& inSettings,
                   const std::vector<msl::InstrumentGroup>& inGroups,
                   const std::atomic<bool>& inCancel,
                   std::vector<NoteEvent>& outNotes,
                   std::string& outError) {
            return harness.run(inCrop, inSettings, inGroups, inCancel, outNotes, outError);
        });

    const RegionRetry::CropPlan crop = makeRetryCrop();
    check(controller.start(crop, {}, {msl::InstrumentGroup::AcousticPiano}, RegionRetry::ReplacementScope {}, "", 1, 1),
          "the gated retry starts");
    check(harness.waitStarted(), "the gated runner starts");

    controller.cancel();
    check(controller.isCancelling(), "cancelling a running job is visible");
    harness.releaseNow();
    check(waitForRetryState(controller, RegionRetryController::State::Idle),
          "a cancelled job settles back to idle");
    check(controller.getOutcome() == RegionRetryController::Outcome::Cancelled,
          "a cancelled job reports cancellation");
    check(controller.getCandidateSourceNotes().empty(), "a cancelled job never publishes a candidate");
    check(waitForRetryWorker(controller), "the cancelled worker is reaped");

    harness.block = false;

    check(controller.start(crop, {}, {msl::InstrumentGroup::AcousticPiano}, RegionRetry::ReplacementScope {}, "", 2, 1),
          "a retry can start after cancellation");
    check(waitForRetryState(controller, RegionRetryController::State::Reviewing),
          "the next retry reaches review");

    controller.cancel();
    check(controller.getState() == RegionRetryController::State::Idle
              && controller.getOutcome() == RegionRetryController::Outcome::Cancelled
              && controller.getCandidateSourceNotes().empty(),
          "cancelling a reviewed candidate discards it");
}

void testRetryControllerStaleCompletionIsIgnored()
{
    RegionRetryController controller;
    RetryRunnerHarness harness;
    harness.block = true;
    harness.notesToReturn = {makeNote(10.0, 11.0, 60, PIANO)};

    controller.setRunner(
        [&harness](const RegionRetry::CropPlan& inCrop,
                   const InstrumentPresetSettings::Settings& inSettings,
                   const std::vector<msl::InstrumentGroup>& inGroups,
                   const std::atomic<bool>& inCancel,
                   std::vector<NoteEvent>& outNotes,
                   std::string& outError) {
            return harness.run(inCrop, inSettings, inGroups, inCancel, outNotes, outError);
        });

    const RegionRetry::CropPlan crop = makeRetryCrop();
    check(controller.start(crop, {}, {msl::InstrumentGroup::AcousticPiano}, RegionRetry::ReplacementScope {}, "", 1, 1),
          "the stale-completion job starts");
    check(harness.waitStarted(), "the stale-completion runner starts");

    controller.clear();
    check(controller.getState() == RegionRetryController::State::Idle, "clear drops the running state");
    check(controller.isWorkerActive(), "clear still tracks the settling worker");

    std::string error;
    check(!controller.start(crop, {}, {msl::InstrumentGroup::AcousticPiano}, RegionRetry::ReplacementScope {}, "", 1, 1, &error),
          "a new job is refused while the cleared worker is still settling: " + error);

    harness.releaseNow();
    check(waitForRetryWorker(controller), "the stale worker is reaped");
    check(controller.getState() == RegionRetryController::State::Idle,
          "the stale worker settles without changing state");
    check(controller.getCandidateSourceNotes().empty(), "a stale completion never publishes a candidate");

    check(controller.start(crop, {}, {msl::InstrumentGroup::AcousticPiano}, RegionRetry::ReplacementScope {}, "", 1, 1),
          "a new job is allowed once the stale worker is gone");
    check(waitForRetryState(controller, RegionRetryController::State::Reviewing),
          "the new job is published normally");
    controller.reject();
    check(controller.getOutcome() == RegionRetryController::Outcome::Rejected,
          "rejecting a reviewed candidate is recorded");
}

void testRetryControllerRejectsInvalidJobsAndCandidates()
{
    RegionRetryController controller;
    RetryRunnerHarness harness;
    const RegionRetry::CropPlan crop = makeRetryCrop();

    std::string error;
    check(!controller.start(crop, {}, {}, RegionRetry::ReplacementScope {}, "", 0, 0, &error), "a retry without a runner is refused");

    controller.setRunner(
        [&harness](const RegionRetry::CropPlan& inCrop,
                   const InstrumentPresetSettings::Settings& inSettings,
                   const std::vector<msl::InstrumentGroup>& inGroups,
                   const std::atomic<bool>& inCancel,
                   std::vector<NoteEvent>& outNotes,
                   std::string& outError) {
            return harness.run(inCrop, inSettings, inGroups, inCancel, outNotes, outError);
        });

    RegionRetry::CropPlan invalid_crop;
    check(!controller.start(invalid_crop, {}, {}, RegionRetry::ReplacementScope {}, "", 0, 0, &error),
          "an invalid crop is refused");

    harness.block = true;
    check(controller.start(crop, {}, {}, RegionRetry::ReplacementScope {}, "", 0, 0, &error), "the first job starts");
    check(harness.waitStarted(), "the first runner starts");
    check(!controller.start(crop, {}, {}, RegionRetry::ReplacementScope {}, "", 0, 0, &error), "a second job is refused while one runs");
    check(error.find("still") != std::string::npos, "the refusal explains the active worker");
    harness.releaseNow();
    check(waitForRetryState(controller, RegionRetryController::State::Reviewing),
          "the first job still completes");
    controller.reject();

    harness.block = false;
    harness.notesToReturn = {};
    harness.status = RegionRetryController::RunStatus::Failed;
    harness.error = "model failed";
    check(controller.start(crop, {}, {}, RegionRetry::ReplacementScope {}, "", 0, 0, &error), "a failing job starts");
    check(waitForRetryState(controller, RegionRetryController::State::Idle),
          "a failing job settles back to idle");
    check(controller.getOutcome() == RegionRetryController::Outcome::Failed
              && controller.getError().find("model failed") != std::string::npos,
          "the runner's failure is reported");

    NoteEvent invalid_note = makeNote(10.0, 11.0, 60, PIANO);
    invalid_note.startTime = std::numeric_limits<double>::quiet_NaN();
    harness.status = RegionRetryController::RunStatus::Succeeded;
    harness.notesToReturn = {invalid_note};
    check(controller.start(crop, {}, {}, RegionRetry::ReplacementScope {}, "", 0, 0, &error), "an invalid candidate starts");
    check(waitForRetryState(controller, RegionRetryController::State::Idle),
          "an invalid candidate does not reach review");
    check(controller.getOutcome() == RegionRetryController::Outcome::Failed,
          "an invalid candidate is a failure");

    harness.notesToReturn = {makeNote(21.0, 22.0, 60, PIANO)};
    check(controller.start(crop, {}, {}, RegionRetry::ReplacementScope {}, "", 0, 0, &error), "an out-of-crop candidate starts");
    check(waitForRetryState(controller, RegionRetryController::State::Idle),
          "a candidate note outside the crop is refused");
    check(controller.getOutcome() == RegionRetryController::Outcome::Failed
              && controller.getError().find("outside") != std::string::npos,
          "the out-of-crop failure explains itself");

    harness.notesToReturn = {makeNote(10.0, 11.0, 60, PIANO)};
    check(controller.start(crop, {}, {}, RegionRetry::ReplacementScope {}, "", 0, 0, &error), "a valid retry starts again");
    check(waitForRetryState(controller, RegionRetryController::State::Reviewing),
          "a valid candidate reaches review");
    controller.fail("commit guard changed");
    check(controller.getState() == RegionRetryController::State::Idle
              && controller.getOutcome() == RegionRetryController::Outcome::Failed
              && controller.getError() == "commit guard changed",
          "a commit-time failure discards the candidate and keeps the reason");
}

// A retry changes only what is inside the selection. Everything REAPER receives has to be the same
// before and after: the protected notes byte-identical, the leading silence, the shared origin, the
// drum routing, the velocity, and the seconds-to-ticks conversion at 960 PPQ within a tick.
void testExportedMidiAfterRetryKeepsProtectedNotesAndTiming()
{
    const double leading_silence = 0.4;
    const double export_bpm = 120.0;
    const RegionRetry::SourceInterval selection {5.0, 6.0};

    std::vector<NoteEvent> baseline;
    baseline.push_back(makeNote(1.0, 1.5, 60, PIANO)); // protected, before the selection
    baseline.push_back(makeNote(4.7, 5.2, 64, PIANO)); // crosses the start: protected in full
    baseline.push_back(makeNote(5.1, 5.6, 67, PIANO)); // inside: replaced
    baseline.push_back(makeNote(6.3, 6.8, 72, BASS)); // protected, after the selection
    baseline.push_back(makeNote(5.05, 5.1, 38, DRUMS)); // inside: replaced by the candidate

    std::vector<NoteEvent> candidate;
    NoteEvent inserted = makeNote(5.2, 5.8, 69, PIANO);
    inserted.amplitude = 90.0 / 127.0; // a different velocity than makeNote's default
    candidate.push_back(inserted);
    candidate.push_back(makeNote(5.3, 5.35, 42, DRUMS));

    const RegionRetry::Composition composition =
        RegionRetry::compose(baseline, candidate, selection, {false, 0, 127}, 10.0);
    check(composition.valid, "the retry composition is valid");
    check(composition.protectedNotes.size() == 3, "three baseline notes stay protected");
    check(composition.removedNotes.size() == 2, "the two contained notes are replaced");

    RegionRetry::History history;
    history.reset(baseline);
    history.commitAccepted(composition.proposedRawNotes);

    const juce::File out = juce::File::getSpecialLocation(juce::File::tempDirectory)
                               .getNonexistentChildFile("nn_midi_retry_export_test", ".mid", false);

    MidiFileWriter writer;
    check(writer.writeMidiFile(history.getWorking(), out, export_bpm, leading_silence, MidiOverflowMode::ReuseChannels),
          "the accepted retry result exports");

    juce::MidiFile midi;
    {
        juce::FileInputStream in(out);
        check(in.openedOk(), "the retry export opens");
        check(midi.readFrom(in), "the retry export parses");
    }

    check(midi.getTimeFormat() == 960, "the export keeps 960 ticks per quarter note");

    const double ticks_per_second = export_bpm / 60.0 * 960.0;
    const auto expected_ticks = [&](double inSeconds) { return (inSeconds + leading_silence) * ticks_per_second; };
    const auto expected_velocity = [](double inAmplitude) { return static_cast<float>(inAmplitude); };

    struct SeenNote {
        int channel = -1;
        double start_ticks = 0.0;
        double end_ticks = 0.0;
        double velocity = 0.0;
    };
    std::map<int, SeenNote> onsets; // pitch -> note, so a pitch's absence is also visible

    for (int track_index = 0; track_index < midi.getNumTracks(); ++track_index) {
        const juce::MidiMessageSequence* track = midi.getTrack(track_index);
        for (int i = 0; i < track->getNumEvents(); ++i) {
            const juce::MidiMessage message = track->getEventPointer(i)->message;
            if (message.isNoteOn()) {
                onsets[message.getNoteNumber()] =
                    {message.getChannel(), message.getTimeStamp(), 0.0, message.getFloatVelocity()};
            } else if (message.isNoteOff()) {
                onsets[message.getNoteNumber()].end_ticks = message.getTimeStamp();
            }
        }
    }

    // Protected notes: exact onset/release within a tick and the unchanged velocity, on a melodic
    // channel. 60 and 72 were never inside the selection; 64 crosses its start and must not move.
    const auto check_protected = [&](int inPitch, int inProgram, double inStart, double inEnd) {
        const auto it = onsets.find(inPitch);
        check(it != onsets.end(), "a protected note is still exported");
        if (it == onsets.end()) {
            return;
        }

        check(std::abs(it->second.start_ticks - expected_ticks(inStart)) <= 1.0,
              "the protected onset keeps the shared origin within a tick");
        check(std::abs(it->second.end_ticks - expected_ticks(inEnd)) <= 1.0,
              "the protected release keeps the shared origin within a tick");
        check(std::abs(it->second.velocity - expected_velocity(100.0 / 127.0)) < 1.0f / 127.0f,
              "the protected velocity is unchanged");
        check(inProgram == DRUMS || it->second.channel >= 1, "melodic protected notes stay off the drum channel");
    };

    check_protected(60, PIANO, 1.0, 1.5);
    check_protected(64, PIANO, 4.7, 5.2);
    check_protected(72, BASS, 6.3, 6.8);

    // Replaced content: the baseline notes are gone, the candidate notes are in.
    check(onsets.find(67) == onsets.end(), "the replaced melodic note is not exported");
    check(onsets.find(38) == onsets.end(), "the replaced drum hit is not exported");

    const auto inserted_it = onsets.find(69);
    check(inserted_it != onsets.end(), "the candidate melodic note is exported");
    if (inserted_it != onsets.end()) {
        check(std::abs(inserted_it->second.start_ticks - expected_ticks(5.2)) <= 1.0,
              "the candidate onset keeps the shared origin within a tick");
        check(std::abs(inserted_it->second.velocity - expected_velocity(90.0 / 127.0)) < 1.0f / 127.0f,
              "the candidate velocity is exported, not the fixed 100");
    }

    const auto drum_it = onsets.find(42);
    check(drum_it != onsets.end(), "the candidate drum hit is exported");
    if (drum_it != onsets.end()) {
        check(drum_it->second.channel == 10, "the drum hit stays on the GM drum channel");
    }

    out.deleteFile();
}

// -------------------------------------------------------------------------------------------------
// Timing refinement. The fixtures are synthetic step attacks -- silence, then a constant amplitude
// -- so the "true" onset is exact and the detector's answer can be checked against it. None of this
// claims musical improvement; it checks the bounded, deterministic contract.

constexpr double TIMING_RATE = 16000.0;

std::vector<float> makeStepAttack(double inDurationSeconds, double inOnsetSeconds, float inAmplitude)
{
    const int num_samples = static_cast<int>(std::llround(TIMING_RATE * inDurationSeconds));
    const int onset_sample = static_cast<int>(std::llround(TIMING_RATE * inOnsetSeconds));

    std::vector<float> samples(static_cast<std::size_t>(std::max(0, num_samples)), 0.0f);

    for (int i = std::max(0, onset_sample); i < num_samples; ++i) {
        samples[static_cast<std::size_t>(i)] = inAmplitude;
    }

    return samples;
}

TimingRefinement::Parameters timingParameters(double inDisplacement = 0.100)
{
    TimingRefinement::Parameters parameters;
    parameters.enabled = true;
    parameters.maxDisplacementSeconds = inDisplacement;
    return parameters;
}

bool sameChanges(const std::vector<TimingRefinement::Change>& inA,
                 const std::vector<TimingRefinement::Change>& inB)
{
    if (inA.size() != inB.size()) {
        return false;
    }

    for (std::size_t i = 0; i < inA.size(); ++i) {
        if (!juce::exactlyEqual(inA[i].oldOnset, inB[i].oldOnset)
            || !juce::exactlyEqual(inA[i].newOnset, inB[i].newOnset) || inA[i].pitch != inB[i].pitch
            || inA[i].program != inB[i].program) {
            return false;
        }
    }

    return true;
}

void testTimingRefinementDisabledIsIdentity()
{
    const std::vector<float> samples = makeStepAttack(3.0, 1.0, 0.6f);
    const std::vector<NoteEvent> baseline {makeNote(1.05, 1.6, 60)};

    TimingRefinement::Parameters disabled;
    check(!disabled.enabled, "timing refinement is off by default");

    const auto proposal = TimingRefinement::refine(
        samples.data(), static_cast<int>(samples.size()), TIMING_RATE, {0.5, 2.0}, baseline, disabled);

    check(!proposal.valid, "a disabled timing refinement refuses to run");
    check(!proposal.error.empty(), "a disabled timing refinement explains why it did nothing");
    check(proposal.notes.empty(), "a refused timing refinement carries no notes to accept");
}

void testTimingRefinementRejectsInvalidParameters()
{
    std::string error;
    check(!TimingRefinement::areValidParameters(timingParameters(0.0), &error),
          "a zero displacement is rejected");
    check(!TimingRefinement::areValidParameters(timingParameters(10.0), &error),
          "a displacement past the hard cap is rejected");
    check(!TimingRefinement::areValidParameters(timingParameters(std::numeric_limits<double>::quiet_NaN()), &error),
          "a NaN displacement is rejected");

    TimingRefinement::Parameters bad_confidence = timingParameters();
    bad_confidence.minConfidence = 2.0;
    check(!TimingRefinement::areValidParameters(bad_confidence, &error), "an out-of-range confidence is rejected");

    const std::vector<float> samples = makeStepAttack(2.0, 1.0, 0.6f);
    const auto proposal = TimingRefinement::refine(
        samples.data(), static_cast<int>(samples.size()), TIMING_RATE, {0.5, 1.8}, {makeNote(1.0, 1.5, 60)}, timingParameters(10.0));
    check(!proposal.valid, "an invalid displacement fails the run instead of clamping silently");
}

void testTimingRefinementMovesALateOnset()
{
    const std::vector<float> samples = makeStepAttack(3.0, 1.000, 0.6f);
    const std::vector<NoteEvent> baseline {makeNote(1.050, 1.600, 60)}; // onset 50 ms late

    const auto proposal = TimingRefinement::refine(
        samples.data(), static_cast<int>(samples.size()), TIMING_RATE, {0.5, 2.0}, baseline, timingParameters());

    check(proposal.valid, "a valid timing refinement succeeds: " + proposal.error);
    check(proposal.eligibleCount == 1, "the single contained note is eligible");
    check(proposal.changedCount == 1, "a note 50 ms off a clear attack moves");
    check(std::abs(proposal.notes[0].startTime - 1.000) < 0.010, "the onset lands on the attack");
    check(juce::exactlyEqual(proposal.notes[0].endTime, 1.600), "the release is left exactly as it was");
    check(proposal.notes[0].pitch == 60 && proposal.notes[0].program == 0
              && juce::exactlyEqual(proposal.notes[0].amplitude, baseline[0].amplitude),
          "a moved onset keeps its pitch, program and amplitude");
    check(proposal.changes.size() == 1 && juce::exactlyEqual(proposal.changes[0].oldOnset, 1.050)
              && std::abs(proposal.changes[0].newOnset - 1.000) < 0.010,
          "the change reports the exact old and new onset");
}

void testTimingRefinementLeavesAnAlignedOnsetAlone()
{
    const std::vector<float> samples = makeStepAttack(3.0, 1.000, 0.6f);
    const std::vector<NoteEvent> baseline {makeNote(1.001, 1.600, 60)}; // within the jitter floor

    const auto proposal = TimingRefinement::refine(
        samples.data(), static_cast<int>(samples.size()), TIMING_RATE, {0.5, 2.0}, baseline, timingParameters());

    check(proposal.valid && proposal.eligibleCount == 1, "the aligned note is still eligible");
    check(proposal.changedCount == 0, "an already-aligned onset is not nudged");
    check(sameNotes(proposal.notes, baseline), "an unchanged proposal returns the baseline exactly");
}

void testTimingRefinementAbstainsWithoutEvidence()
{
    const std::vector<NoteEvent> baseline {makeNote(1.0, 1.5, 60)};

    const std::vector<float> silence(static_cast<std::size_t>(TIMING_RATE * 2.0), 0.0f);
    const auto on_silence = TimingRefinement::refine(
        silence.data(), static_cast<int>(silence.size()), TIMING_RATE, {0.5, 1.8}, baseline, timingParameters());
    check(on_silence.valid && on_silence.changedCount == 0 && on_silence.abstainedCount == 1,
          "silence is an abstention, not a move");

    const std::vector<float> flat(static_cast<std::size_t>(TIMING_RATE * 2.0), 0.5f);
    const auto on_flat = TimingRefinement::refine(
        flat.data(), static_cast<int>(flat.size()), TIMING_RATE, {0.5, 1.8}, baseline, timingParameters());
    check(on_flat.valid && on_flat.changedCount == 0 && on_flat.abstainedCount == 1,
          "a window with no attack is an abstention");
}

void testTimingRefinementAbstainsBeyondTheDisplacement()
{
    const std::vector<float> samples = makeStepAttack(3.0, 1.500, 0.6f); // attack 500 ms from the onset
    const std::vector<NoteEvent> baseline {makeNote(1.000, 1.900, 60)};

    const auto proposal = TimingRefinement::refine(
        samples.data(), static_cast<int>(samples.size()), TIMING_RATE, {0.5, 2.0}, baseline, timingParameters(0.050));

    check(proposal.valid && proposal.changedCount == 0, "an attack outside the search window is not chased");
    check(sameNotes(proposal.notes, baseline), "a note outside the search window comes back unchanged");
}

void testTimingRefinementAbstainsBetweenTwoAttacks()
{
    // Two comparable attacks inside the search window: the first is not confidently "the" onset.
    std::vector<float> samples(static_cast<std::size_t>(TIMING_RATE * 3.0), 0.0f);

    for (int i = static_cast<int>(TIMING_RATE * 1.10); i < static_cast<int>(samples.size()); ++i) {
        samples[static_cast<std::size_t>(i)] = 0.6f;
    }

    // A dip to zero between the two attacks, so there really are two edges.
    for (int i = static_cast<int>(TIMING_RATE * 1.19); i < static_cast<int>(TIMING_RATE * 1.30); ++i) {
        samples[static_cast<std::size_t>(i)] = 0.0f;
    }

    const std::vector<NoteEvent> baseline {makeNote(1.200, 1.700, 60)};
    const auto proposal = TimingRefinement::refine(
        samples.data(), static_cast<int>(samples.size()), TIMING_RATE, {0.5, 2.0}, baseline, timingParameters(0.200));

    check(proposal.valid && proposal.changedCount == 0, "two comparable attacks abstain rather than pick one");
}

void testTimingRefinementLeavesIneligibleNotesUntouched()
{
    const std::vector<float> samples = makeStepAttack(3.0, 1.400, 0.6f);
    // One note crossing the left edge (protected), one wholly before the selection, one inside.
    const std::vector<NoteEvent> baseline {
        makeNote(0.800, 1.200, 60), makeNote(0.200, 0.500, 62), makeNote(1.450, 1.900, 64)};

    const auto proposal = TimingRefinement::refine(
        samples.data(), static_cast<int>(samples.size()), TIMING_RATE, {1.0, 2.0}, baseline, timingParameters());

    check(proposal.valid && proposal.eligibleCount == 1, "only the contained note is eligible");
    check(sameNotes({proposal.notes[0]}, {baseline[0]}), "a note crossing the selection edge is protected");
    check(sameNotes({proposal.notes[1]}, {baseline[1]}), "a note before the selection is untouched");
    check(proposal.changedCount == 1 && std::abs(proposal.notes[2].startTime - 1.400) < 0.010,
          "the contained note moves to its attack");
}

void testTimingRefinementPreservesRepeatedAttacks()
{
    // A previous same-pitch note ending at 1.00 bounds the next note's onset from below: even a
    // clear attack before 1.00 cannot pull the onset across it, so the two notes cannot merge.
    std::vector<float> samples(static_cast<std::size_t>(TIMING_RATE * 3.0), 0.0f);

    for (int i = static_cast<int>(TIMING_RATE * 0.98); i < static_cast<int>(samples.size()); ++i) {
        samples[static_cast<std::size_t>(i)] = 0.6f;
    }

    const std::vector<NoteEvent> baseline {makeNote(0.600, 1.000, 60), makeNote(1.050, 1.500, 60)};

    const auto proposal = TimingRefinement::refine(
        samples.data(), static_cast<int>(samples.size()), TIMING_RATE, {0.5, 2.0}, baseline, timingParameters(0.200));

    check(proposal.valid, "the repeated-attack case runs: " + proposal.error);
    check(proposal.notes.size() == baseline.size(), "a refinement never changes the note count");
    check(sameNotes({proposal.notes[0]}, {baseline[0]}), "the earlier note is untouched");
    // The later note's onset may not cross the earlier note's release, so it stays put here.
    check(sameNotes({proposal.notes[1]}, {baseline[1]}),
          "an onset is not pulled across the previous same-pitch note");
}

void testTimingRefinementIsDeterministic()
{
    const std::vector<float> samples = makeStepAttack(3.0, 1.000, 0.6f);
    const std::vector<NoteEvent> baseline {makeNote(1.050, 1.600, 60), makeNote(2.100, 2.500, 64)};

    const auto first = TimingRefinement::refine(
        samples.data(), static_cast<int>(samples.size()), TIMING_RATE, {0.5, 2.8}, baseline, timingParameters());
    const auto second = TimingRefinement::refine(
        samples.data(), static_cast<int>(samples.size()), TIMING_RATE, {0.5, 2.8}, baseline, timingParameters());

    check(sameNotes(first.notes, second.notes), "the same input gives the same notes");
    check(first.changedCount == second.changedCount && sameChanges(first.changes, second.changes),
          "the same input gives the same change list");
}

} // namespace


/**
 * Child-process mode used by testProfileStoreLockContentionAcrossProcesses: takes the store's
 * inter-process lock and holds it while it sleeps, writing a marker file once the lock is held.
 * Invoked as `UnitTests --hold-profile-lock <storeFile> <holdMs> <markerFile>`. The mutator returns
 * false so the lock is held only and nothing is written.
 */
static int runProfileLockHolder(const juce::StringArray& inArgs)
{
    if (inArgs.size() < 3) {
        return 2;
    }

    const juce::ScopedJuceInitialiser_GUI juce_gui;

    const juce::File store(inArgs[0]);
    const int holdMs = inArgs[1].getIntValue();
    const juce::File marker(inArgs[2]);

    const InstrumentProfileStore::MutationResult result =
        InstrumentProfileStore::mutate(store, [&marker, holdMs](InstrumentProfile::Store&) {
            marker.replaceWithText("held");
            juce::Thread::sleep(holdMs);
            return false;
        });

    return result.ok ? 0 : 3;
}

// Dynamics estimation: deterministic synthetic audio, the pure estimator only. These state the
// contracts the manager will drive: relative evidence, a frozen per-instrument population,
// identity at zero strength and honest abstention.
namespace
{
constexpr double DYN_SR = 16000.0;
constexpr int DYN_PROGRAM = 42;
constexpr int DYN_OTHER_PROGRAM = 7;

std::vector<float> dynAudio(double inSeconds)
{
    return std::vector<float>(static_cast<std::size_t>(std::llround(inSeconds * DYN_SR)), 0.0f);
}

void dynAddTone(std::vector<float>& inOut, double inStart, double inEnd, double inAmplitude, double inFrequency = 100.0)
{
    for (std::size_t i = 0; i < inOut.size(); ++i) {
        const double t = static_cast<double>(i) / DYN_SR;

        if (t >= inStart && t < inEnd) {
            inOut[i] += static_cast<float>(inAmplitude
                                           * std::sin(juce::MathConstants<double>::twoPi * inFrequency * t));
        }
    }
}

NoteEvent dynNote(double inStart, double inEnd, int inPitch, int inProgram, double inAmplitude)
{
    NoteEvent note = makeNote(inStart, inEnd, inPitch, inProgram);
    note.amplitude = inAmplitude;
    return note;
}

DynamicsEstimator::Settings dynSettings(double inStrength = 1.0, int inMinVelocity = 20, int inMaxVelocity = 120)
{
    DynamicsEstimator::Settings settings;
    settings.strength = inStrength;
    settings.minVelocity = inMinVelocity;
    settings.maxVelocity = inMaxVelocity;
    return settings;
}

DynamicsEstimator::Result dynEstimate(const std::vector<float>& inAudio,
                                      const std::vector<NoteEvent>& inNotes,
                                      const RegionRetry::SourceInterval& inSelection,
                                      const DynamicsEstimator::Settings& inSettings = dynSettings())
{
    return DynamicsEstimator::estimate(inSettings,
                                       DynamicsEstimator::AudioView {std::span<const float>(inAudio), DYN_SR, 0.0},
                                       inNotes,
                                       inSelection);
}

int dynVelocity(const NoteEvent& inNote)
{
    return DynamicsEstimator::velocityFromAmplitude(inNote.amplitude);
}

bool dynSameTimesPitchProgram(const NoteEvent& inA, const NoteEvent& inB)
{
    return inA.pitch == inB.pitch && inA.program == inB.program
           && juce::exactlyEqual(inA.startTime, inB.startTime) && juce::exactlyEqual(inA.endTime, inB.endTime);
}
} // namespace

// Internal linkage, like the tests above.
namespace
{
void testDynamicsValidationRejectsBadInput()
{
    std::vector<float> audio = dynAudio(1.0);
    dynAddTone(audio, 0.0, 1.0, 0.5);

    const std::vector<NoteEvent> notes = {dynNote(0.0, 0.5, 60, DYN_PROGRAM, 0.5)};
    const RegionRetry::SourceInterval selection {0.0, 1.0};

    check(!dynEstimate(audio, notes, selection, dynSettings(1.5)).valid, "strength above one is rejected");

    DynamicsEstimator::Settings nan_strength = dynSettings();
    nan_strength.strength = std::numeric_limits<double>::quiet_NaN();
    check(!dynEstimate(audio, notes, selection, nan_strength).valid, "a non-finite strength is rejected");

    check(!dynEstimate(audio, notes, selection, dynSettings(1.0, 0, 120)).valid,
          "a zero minimum velocity is rejected");
    check(!dynEstimate(audio, notes, selection, dynSettings(1.0, 100, 50)).valid,
          "a minimum above the maximum is rejected");

    const DynamicsEstimator::AudioView zero_rate {std::span<const float>(audio), 0.0, 0.0};
    check(!DynamicsEstimator::estimate(dynSettings(), zero_rate, notes, selection).valid,
          "a non-positive sample rate is rejected");

    std::vector<NoteEvent> bad_notes = notes;
    bad_notes[0].amplitude = 1.5;
    const DynamicsEstimator::Result bad = dynEstimate(audio, bad_notes, selection);
    check(!bad.valid && !bad.error.empty() && bad.notes.empty(),
          "an invalid note rejects the call without producing a proposal");
}

void testDynamicsSilenceAbstainsWithoutChangingNotes()
{
    const std::vector<float> audio = dynAudio(1.0);
    const std::vector<NoteEvent> notes = {dynNote(0.0, 0.3, 60, DYN_PROGRAM, 0.5),
                                          dynNote(0.5, 0.8, 62, DYN_PROGRAM, 0.5)};

    const DynamicsEstimator::Result result = dynEstimate(audio, notes, RegionRetry::SourceInterval {0.0, 1.0});

    check(result.valid && result.estimatedCount == 0 && result.unsupportedCount == 2,
          "silent windows abstain instead of inventing accents");
    check(sameNotes(result.notes, notes), "silent audio leaves every note unchanged");
    check(result.outcomes[0].reason == DynamicsEstimator::Reason::Silent, "a silent window is reported as silent");
}

void testDynamicsStrengthZeroIsIdentity()
{
    std::vector<float> audio = dynAudio(1.0);
    dynAddTone(audio, 0.0, 0.3, 0.2);
    dynAddTone(audio, 0.5, 0.8, 0.9);

    // Baselines deliberately outside the estimate range, including an existing muted note.
    const std::vector<NoteEvent> notes = {dynNote(0.0, 0.3, 60, DYN_PROGRAM, 0.01),
                                          dynNote(0.5, 0.8, 62, DYN_PROGRAM, 1.0),
                                          dynNote(0.0, 0.3, 64, DYN_PROGRAM, 0.0)};

    const DynamicsEstimator::Result result =
        dynEstimate(audio, notes, RegionRetry::SourceInterval {0.0, 1.0}, dynSettings(0.0));

    check(result.valid && result.estimatedCount == 0 && result.unchangedCount == notes.size(),
          "strength zero changes nothing and reports no estimates");
    check(sameNotes(result.notes, notes), "strength zero is an exact identity, even outside the estimate range");
    check(result.outcomes[0].reason == DynamicsEstimator::Reason::Disabled, "strength zero is reported as disabled");
}

void testDynamicsNormalizationIsSelectionIndependent()
{
    std::vector<float> audio = dynAudio(1.0);
    dynAddTone(audio, 0.0, 0.3, 0.2);
    dynAddTone(audio, 0.5, 0.8, 0.9);
    const std::vector<NoteEvent> notes = {dynNote(0.0, 0.3, 60, DYN_PROGRAM, 0.5),
                                          dynNote(0.5, 0.8, 62, DYN_PROGRAM, 0.5)};

    const DynamicsEstimator::Result quiet_only =
        dynEstimate(audio, notes, RegionRetry::SourceInterval {0.0, 0.4});
    const DynamicsEstimator::Result full = dynEstimate(audio, notes, RegionRetry::SourceInterval {0.0, 1.0});
    const DynamicsEstimator::Result loud_only =
        dynEstimate(audio, notes, RegionRetry::SourceInterval {0.45, 0.9});

    check(juce::exactlyEqual(quiet_only.notes[0].amplitude, full.notes[0].amplitude),
          "a quiet note gets the same velocity under a different selection");
    check(juce::exactlyEqual(loud_only.notes[1].amplitude, full.notes[1].amplitude),
          "a loud note gets the same velocity under a different selection");
    check(full.estimatedCount == 2, "both notes are estimated under the full selection");
}

void testDynamicsLoudnessStepsMapToBoundsAndPreserveIdentity()
{
    std::vector<float> audio = dynAudio(1.0);
    dynAddTone(audio, 0.0, 0.3, 0.2);
    dynAddTone(audio, 0.5, 0.8, 0.9);
    const std::vector<NoteEvent> notes = {dynNote(0.0, 0.3, 60, DYN_PROGRAM, 0.5),
                                          dynNote(0.5, 0.8, 62, DYN_PROGRAM, 0.5)};

    const DynamicsEstimator::Result result =
        dynEstimate(audio, notes, RegionRetry::SourceInterval {0.0, 1.0}, dynSettings(1.0, 25, 115));

    check(result.valid && result.estimatedCount == 2, "a clear loudness step estimates both notes");
    check(dynVelocity(result.notes[0]) == 25, "the quietest cluster takes the minimum velocity");
    check(dynVelocity(result.notes[1]) == 115, "the loudest cluster takes the maximum velocity");
    check(result.notes.size() == notes.size(), "no notes are added or removed");

    for (std::size_t i = 0; i < notes.size(); ++i) {
        check(dynSameTimesPitchProgram(result.notes[i], notes[i]), "timing, pitch and group are preserved");
        check(dynVelocity(result.notes[i]) >= 1, "an estimated sounding note keeps a positive velocity");
    }
}

void testDynamicsBlendAndDeterminism()
{
    std::vector<float> audio = dynAudio(1.0);
    dynAddTone(audio, 0.0, 0.3, 0.2);
    dynAddTone(audio, 0.5, 0.8, 0.9);
    const std::vector<NoteEvent> notes = {dynNote(0.0, 0.3, 60, DYN_PROGRAM, 0.5),
                                          dynNote(0.5, 0.8, 62, DYN_PROGRAM, 0.5)};
    const DynamicsEstimator::Settings settings = dynSettings(0.5, 25, 115);

    const DynamicsEstimator::Result first = dynEstimate(audio, notes, RegionRetry::SourceInterval {0.0, 1.0}, settings);
    const DynamicsEstimator::Result second = dynEstimate(audio, notes, RegionRetry::SourceInterval {0.0, 1.0}, settings);

    check(juce::exactlyEqual(first.notes[1].amplitude, second.notes[1].amplitude),
          "recomputing from the baseline is deterministic");

    const double estimate = 115.0 / 127.0;
    const double expected = 0.5 + 0.5 * (estimate - 0.5);
    check(std::abs(first.notes[1].amplitude - expected) < 1e-12,
          "the candidate is the baseline blended toward the estimate");
    check(std::abs(first.notes[1].amplitude - estimate) > 1e-3, "strength below one does not jump to the estimate");
}

void testDynamicsClippedAndNonFiniteWindowsAbstain()
{
    std::vector<float> audio = dynAudio(1.4);
    dynAddTone(audio, 0.0, 0.3, 0.2);
    dynAddTone(audio, 0.3, 0.6, 0.8);
    dynAddTone(audio, 0.6, 0.9, 0.5);
    dynAddTone(audio, 1.0, 1.3, 0.5);
    audio[static_cast<std::size_t>(std::llround(0.65 * DYN_SR))] = 1.0f;
    audio[static_cast<std::size_t>(std::llround(1.05 * DYN_SR))] = std::numeric_limits<float>::quiet_NaN();

    const std::vector<NoteEvent> notes = {dynNote(0.0, 0.3, 60, DYN_PROGRAM, 0.5),
                                          dynNote(0.3, 0.6, 62, DYN_PROGRAM, 0.5),
                                          dynNote(0.6, 0.9, 64, DYN_PROGRAM, 0.5),
                                          dynNote(1.0, 1.3, 65, DYN_PROGRAM, 0.5)};

    const DynamicsEstimator::Result result = dynEstimate(audio, notes, RegionRetry::SourceInterval {0.0, 1.4});

    check(result.valid, "clipped or non-finite samples do not invalidate the whole call");
    check(!result.outcomes[2].changed && result.outcomes[2].reason == DynamicsEstimator::Reason::Clipped,
          "a clipped window abstains");
    check(!result.outcomes[3].changed && result.outcomes[3].reason == DynamicsEstimator::Reason::NonFinite,
          "a non-finite sample abstains");
    check(result.outcomes[0].changed && result.outcomes[1].changed,
          "the remaining notes are still estimated from the intact population");
    check(juce::exactlyEqual(result.notes[2].amplitude, 0.5) && juce::exactlyEqual(result.notes[3].amplitude, 0.5),
          "abstained notes keep their exact baseline amplitude");
}

void testDynamicsChordSharesOneMeasurement()
{
    std::vector<float> audio = dynAudio(1.2);
    dynAddTone(audio, 0.0, 0.3, 0.2);
    dynAddTone(audio, 0.5, 1.0, 0.9);

    const std::vector<NoteEvent> notes = {dynNote(0.0, 0.3, 60, DYN_PROGRAM, 0.5),
                                          dynNote(0.5, 1.0, 60, DYN_PROGRAM, 0.5),
                                          dynNote(0.5, 1.0, 64, DYN_PROGRAM, 0.5),
                                          dynNote(0.5, 1.0, 67, DYN_PROGRAM, 0.5)};

    const DynamicsEstimator::Result result =
        dynEstimate(audio, notes, RegionRetry::SourceInterval {0.0, 1.2}, dynSettings(1.0, 20, 120));

    check(result.groups.size() == 1 && result.groups[0].clusterCount == 2,
          "the chord counts as one population cluster, not three");
    check(juce::exactlyEqual(result.notes[1].amplitude, result.notes[2].amplitude)
              && juce::exactlyEqual(result.notes[2].amplitude, result.notes[3].amplitude),
          "chord voices sharing one envelope share one velocity");
    check(dynVelocity(result.notes[1]) == 120 && dynVelocity(result.notes[0]) == 20,
          "the shared chord evidence maps to the top of the range");
}

void testDynamicsUnsupportedOverlapsDrumsAndMutedNotesAbstain()
{
    std::vector<float> audio = dynAudio(2.0);
    dynAddTone(audio, 0.0, 0.25, 0.2, 90.0);
    dynAddTone(audio, 0.3, 0.55, 0.9, 110.0);
    dynAddTone(audio, 1.0, 1.3, 0.5, 130.0);
    dynAddTone(audio, 1.1, 1.4, 0.5, 170.0);
    dynAddTone(audio, 1.6, 1.62, 0.9, 200.0);

    const std::vector<NoteEvent> notes = {dynNote(0.0, 0.25, 60, DYN_PROGRAM, 0.5),
                                          dynNote(0.3, 0.55, 62, DYN_PROGRAM, 0.5),
                                          dynNote(1.0, 1.3, 64, DYN_OTHER_PROGRAM, 0.5),
                                          dynNote(1.1, 1.4, 66, 60, 0.5),
                                          dynNote(1.6, 1.62, 40, msl::DRUM_PROGRAM, 0.5),
                                          dynNote(0.0, 0.25, 65, DYN_PROGRAM, 0.0)};

    const DynamicsEstimator::Result result = dynEstimate(audio, notes, RegionRetry::SourceInterval {0.0, 2.0});

    check(result.outcomes[0].changed && dynVelocity(result.notes[0]) == 20, "the quiet melodic note is estimated");
    check(result.outcomes[1].changed && dynVelocity(result.notes[1]) == 120, "the loud melodic note is estimated");
    check(!result.outcomes[2].changed && result.outcomes[2].reason == DynamicsEstimator::Reason::OverlappingInstruments
              && !result.outcomes[3].changed
              && result.outcomes[3].reason == DynamicsEstimator::Reason::OverlappingInstruments,
          "two overlapping instruments abstain rather than split one envelope");
    check(!result.outcomes[4].changed && result.outcomes[4].reason == DynamicsEstimator::Reason::UnsupportedGroup,
          "a drum hit is left unchanged");
    check(!result.outcomes[5].changed && result.outcomes[5].reason == DynamicsEstimator::Reason::ZeroAmplitude
              && juce::exactlyEqual(result.notes[5].amplitude, 0.0),
          "an existing muted note is preserved exactly");
}

void testDynamicsVeryShortNoteAbstains()
{
    std::vector<float> audio = dynAudio(1.2);
    dynAddTone(audio, 0.0, 0.3, 0.2);
    dynAddTone(audio, 0.4, 0.7, 0.9);
    dynAddTone(audio, 1.0, 1.0005, 0.5);

    const std::vector<NoteEvent> notes = {dynNote(0.0, 0.3, 60, DYN_PROGRAM, 0.5),
                                          dynNote(0.4, 0.7, 62, DYN_PROGRAM, 0.5),
                                          dynNote(1.0, 1.0005, 64, DYN_PROGRAM, 0.5)};

    const DynamicsEstimator::Result result = dynEstimate(audio, notes, RegionRetry::SourceInterval {0.0, 1.2});

    check(result.outcomes[2].reason == DynamicsEstimator::Reason::TooShort, "a note too short to measure abstains");
    check(result.outcomes[0].changed && result.outcomes[1].changed, "the measurable notes are still estimated");
}

// 5D -- a synthetic full-mix sweep. Several instruments and a kit share one audio buffer and the
// estimator never separates sources, so the sweep asserts only what the design promises: identity
// preservation, bounded estimates and honest abstention where attribution is unsupported.
namespace
{
struct DynMixture {
    const char* name;
    std::vector<float> audio;
    std::vector<NoteEvent> notes;
    RegionRetry::SourceInterval selection;
};

bool dynInsideSelection(const NoteEvent& inNote, const RegionRetry::SourceInterval& inSelection)
{
    return inNote.startTime >= inSelection.start && inNote.endTime <= inSelection.end;
}

bool dynOverlaps(const NoteEvent& inA, const NoteEvent& inB)
{
    return inA.startTime < inB.endTime && inB.startTime < inA.endTime;
}

std::vector<DynMixture> dynFullMixSweep()
{
    std::vector<DynMixture> mixtures;

    // Solo melodic steps: a clear two-cluster spread, both notes estimated.
    {
        std::vector<float> audio = dynAudio(1.0);
        dynAddTone(audio, 0.0, 0.3, 0.2);
        dynAddTone(audio, 0.5, 0.8, 0.9);
        mixtures.push_back({"solo",
                            std::move(audio),
                            {dynNote(0.0, 0.3, 60, DYN_PROGRAM, 0.5), dynNote(0.5, 0.8, 62, DYN_PROGRAM, 0.5)},
                            {0.0, 1.0}});
    }

    // A chord plus an isolated quiet note: the chord shares one measurement.
    {
        std::vector<float> audio = dynAudio(1.2);
        dynAddTone(audio, 0.0, 0.3, 0.2);
        dynAddTone(audio, 0.5, 1.0, 0.9);
        mixtures.push_back({"chord",
                            std::move(audio),
                            {dynNote(0.0, 0.3, 60, DYN_PROGRAM, 0.5),
                             dynNote(0.5, 1.0, 62, DYN_PROGRAM, 0.5),
                             dynNote(0.5, 1.0, 65, DYN_PROGRAM, 0.5),
                             dynNote(0.5, 1.0, 69, DYN_PROGRAM, 0.5)},
                            {0.0, 1.2}});
    }

    // Two instruments overlapping: the shared envelope is unsupported, both abstain.
    {
        std::vector<float> audio = dynAudio(1.2);
        dynAddTone(audio, 0.0, 0.3, 0.2);
        dynAddTone(audio, 0.5, 1.0, 0.9);
        mixtures.push_back({"cross-instrument",
                            std::move(audio),
                            {dynNote(0.0, 0.3, 60, DYN_PROGRAM, 0.5),
                             dynNote(0.5, 0.9, 62, DYN_PROGRAM, 0.5),
                             dynNote(0.6, 1.0, 67, DYN_OTHER_PROGRAM, 0.5)},
                            {0.0, 1.2}});
    }

    // A full kit: drums share the mix but carry no melodic evidence.
    {
        std::vector<float> audio = dynAudio(1.2);
        dynAddTone(audio, 0.0, 0.3, 0.2);
        dynAddTone(audio, 0.5, 1.0, 0.9);
        mixtures.push_back({"full-kit",
                            std::move(audio),
                            {dynNote(0.0, 0.3, 60, DYN_PROGRAM, 0.5),
                             dynNote(0.5, 0.9, 62, DYN_PROGRAM, 0.5),
                             dynNote(0.6, 0.8, 38, msl::DRUM_PROGRAM, 0.5),
                             dynNote(0.6, 0.8, 42, msl::DRUM_PROGRAM, 0.5)},
                            {0.0, 1.2}});
    }

    // A dense mix: piano, guitar and bass overlap, so only the standalone piano parts carry evidence.
    {
        std::vector<float> audio = dynAudio(2.0);
        dynAddTone(audio, 0.0, 0.3, 0.15, 90.0);
        dynAddTone(audio, 0.5, 0.9, 0.80, 110.0);
        dynAddTone(audio, 1.0, 1.6, 0.50, 130.0);
        dynAddTone(audio, 1.0, 1.6, 0.40, 160.0);
        dynAddTone(audio, 1.1, 1.5, 0.30, 200.0);
        mixtures.push_back({"dense-mix",
                            std::move(audio),
                            {dynNote(0.0, 0.3, 60, DYN_PROGRAM, 0.5),
                             dynNote(0.5, 0.9, 62, DYN_PROGRAM, 0.5),
                             dynNote(1.0, 1.6, 64, DYN_PROGRAM, 0.5),
                             dynNote(1.05, 1.55, 67, DYN_OTHER_PROGRAM, 0.5),
                             dynNote(1.1, 1.5, 45, 33, 0.5),
                             dynNote(1.2, 1.4, 38, msl::DRUM_PROGRAM, 0.5)},
                            {0.0, 2.0}});
    }

    return mixtures;
}
} // namespace

namespace
{
void testDynamicsFullMixSweepPreservesAndAbstains()
{
    const std::vector<DynMixture> mixtures = dynFullMixSweep();
    check(mixtures.size() >= 5, "the full-mix sweep covers several mixtures");

    for (const DynMixture& mixture: mixtures) {
        const std::string label = std::string(mixture.name) + ": ";
        const DynamicsEstimator::Result result = dynEstimate(mixture.audio, mixture.notes, mixture.selection);
        const DynamicsEstimator::Result again = dynEstimate(mixture.audio, mixture.notes, mixture.selection);

        check(result.valid, label + "the estimate runs");

        if (!result.valid) {
            continue;
        }

        check(result.notes.size() == mixture.notes.size(), label + "the note count is preserved");
        check(result.estimatedCount + result.unchangedCount + result.unsupportedCount == mixture.notes.size(),
              label + "every note lands in exactly one outcome bucket");

        for (std::size_t index = 0; index < mixture.notes.size(); ++index) {
            const NoteEvent& before = mixture.notes[index];
            const NoteEvent& after = result.notes[index];
            const DynamicsEstimator::NoteOutcome& outcome = result.outcomes[index];

            check(dynSameTimesPitchProgram(after, before), label + "timing, pitch and instrument are preserved");
            check(juce::exactlyEqual(after.amplitude, again.notes[index].amplitude),
                  label + "the estimate is deterministic");

            if (after.isDrum()) {
                check(!outcome.changed && juce::exactlyEqual(after.amplitude, before.amplitude),
                      label + "a drum keeps its velocity");
                continue;
            }

            if (!outcome.changed) {
                check(juce::exactlyEqual(after.amplitude, before.amplitude),
                      label + "an unchanged note keeps its exact velocity");
            } else {
                check(dynVelocity(after) >= 20 && dynVelocity(after) <= 120,
                      label + "an estimate stays inside the bounds");
            }

            // The only attribution rule the design promises: inside the selection, a melodic note
            // that shares a cluster with a different instrument abstains rather than claim the mix.
            if (dynInsideSelection(before, mixture.selection)) {
                for (const NoteEvent& other: mixture.notes) {
                    if (other.program != before.program && !other.isDrum()
                        && DynamicsEstimator::velocityFromAmplitude(other.amplitude) > 0
                        && dynOverlaps(other, before)) {
                        check(!outcome.changed && outcome.reason == DynamicsEstimator::Reason::OverlappingInstruments,
                              label + "an overlapping different instrument abstains");
                        break;
                    }
                }
            }
        }

        for (std::size_t index = 0; index < mixture.notes.size(); ++index) {
            if (mixture.notes[index].isDrum() && dynInsideSelection(mixture.notes[index], mixture.selection)) {
                check(!result.outcomes[index].changed, label + "a drum in the selection is never estimated");
            }
        }
    }
}

void testDynamicsFullMixAttributionAbstains()
{
    std::vector<float> audio = dynAudio(2.0);
    dynAddTone(audio, 0.0, 0.3, 0.15, 90.0);
    dynAddTone(audio, 0.5, 0.9, 0.80, 110.0);
    dynAddTone(audio, 1.0, 1.6, 0.50, 130.0);
    dynAddTone(audio, 1.0, 1.6, 0.40, 160.0);
    dynAddTone(audio, 1.1, 1.5, 0.30, 200.0);

    const std::vector<NoteEvent> notes = {dynNote(0.0, 0.3, 60, DYN_PROGRAM, 0.5),
                                          dynNote(0.5, 0.9, 62, DYN_PROGRAM, 0.5),
                                          dynNote(1.0, 1.6, 64, DYN_PROGRAM, 0.5),
                                          dynNote(1.05, 1.55, 67, DYN_OTHER_PROGRAM, 0.5),
                                          dynNote(1.1, 1.5, 45, 33, 0.5),
                                          dynNote(1.2, 1.4, 38, msl::DRUM_PROGRAM, 0.5)};

    const DynamicsEstimator::Result result = dynEstimate(audio, notes, RegionRetry::SourceInterval {0.0, 2.0});

    check(result.valid && result.estimatedCount == 2 && result.unsupportedCount == 4 && result.unchangedCount == 0,
          "a dense mix estimates only the standalone parts");
    check(result.outcomes[0].changed && result.outcomes[1].changed, "the two standalone notes are estimated");
    check(dynVelocity(result.notes[0]) == 20 && dynVelocity(result.notes[1]) == 120,
          "the standalone spread still maps to the full range");
    check(!result.outcomes[2].changed && result.outcomes[2].reason == DynamicsEstimator::Reason::OverlappingInstruments
              && !result.outcomes[3].changed
              && result.outcomes[3].reason == DynamicsEstimator::Reason::OverlappingInstruments
              && !result.outcomes[4].changed
              && result.outcomes[4].reason == DynamicsEstimator::Reason::OverlappingInstruments,
          "three overlapping instruments abstain rather than split one envelope");
    check(!result.outcomes[5].changed && result.outcomes[5].reason == DynamicsEstimator::Reason::UnsupportedGroup,
          "the drum in the mix is unsupported");

    for (const int index: {2, 3, 4, 5}) {
        check(juce::exactlyEqual(result.notes[static_cast<std::size_t>(index)].amplitude, 0.5),
              "an abstained note keeps its exact baseline");
    }
}
} // namespace

void testAmplitudePersistencePreservesZeroAndFullVelocity()
{
    // The five-field snapshot is the amplitude-bearing store the manager writes beside NOTES.
    const std::vector<NoteEvent> notes = {dynNote(0.0, 0.5, 60, 0, 0.0), dynNote(0.25, 0.75, 61, 33, 1.0)};
    const std::optional<std::vector<NoteEvent>> parsed =
        RegionRetryState::parseNotes(RegionRetryState::notesToJson(notes), 10.0);

    check(parsed.has_value() && sameNotes(*parsed, notes),
          "zero and full amplitude survive the amplitude-bearing snapshot round-trip");
    check(!RegionRetryState::parseNotes("[[0,1,60,0,1.5]]", 10.0).has_value(), "an amplitude above one is rejected");
    check(!RegionRetryState::parseNotes("[[0,1,60,0,-0.25]]", 10.0).has_value(), "a negative amplitude is rejected");

    // What an older reader without the extension loads: the established fixed default, velocity 100.
    check(juce::exactlyEqual(FIXED_NOTE_AMPLITUDE, 100.0 / 127.0), "the fixed default amplitude is unchanged");
    check(DynamicsEstimator::velocityFromAmplitude(FIXED_NOTE_AMPLITUDE) == 100,
          "the fixed default still rounds to MIDI velocity 100");
}

// ---------------------------------------------------------------------------------------------
// Phase 6 batch schema, durable store and output transaction (pure layer).

juce::File makeBatchTempDir()
{
    const juce::File dir =
        juce::File::getSpecialLocation(juce::File::tempDirectory)
            .getChildFile("nn_batch_" + juce::String(juce::Random::getSystemRandom().nextInt64()));
    dir.createDirectory();
    return dir;
}

BatchJob::Job makeTestBatchJob(const std::string& inId)
{
    BatchJob::Job job;
    job.id = inId;
    job.attemptCount = 1;
    job.attemptId = BatchJob::makeAttemptId(inId, 1);
    job.configurationRevision = 3;
    job.source.path = "/tmp/nn_batch_source.wav";
    job.source.sizeBytes = 4096;
    job.source.modificationMs = 1234567;
    job.source.contentHash = std::string(64, 'a');
    job.source.durationSeconds = 12.5;
    job.source.sampleRate = 44100.0;
    job.configuration.workflow = BatchJob::Workflow::Mixed;
    job.configuration.automatic = false;
    job.configuration.groups = {0, 33};
    job.configuration.profileId = "profile-1";
    job.configuration.profileName = "Rock Band";
    job.configuration.range.enabled = true;
    job.configuration.range.minPitch = 28;
    job.configuration.range.maxPitch = 96;
    job.configuration.processing.mode = BatchJob::ProcessingMode::Off;
    job.configuration.exportSettings.destinationDirectory = "/tmp/nn_batch_out";
    job.configuration.exportSettings.baseName = "mix-one";
    job.configuration.exportSettings.overflowMode = 1;
    job.configuration.exportSettings.useSourceTempo = false;
    job.configuration.exportSettings.exportTempo = 128.0;
    job.configuration.inference.modelSize = ModelSize::Large;
    job.configuration.inference.requestedDevice = "cpu";
    job.state = BatchJob::State::Queued;
    job.progress.phase = "queued";
    job.progress.fraction = -1.0;
    job.enqueuedAtUnixMs = 1000.0;
    return job;
}

void testBatchJobRoundTripsAndFingerprints()
{
    const BatchJob::Job job = makeTestBatchJob("jobA");

    std::string error;
    check(job.valid(&error), "a well-formed job validates: " + error);

    const std::string json = BatchJob::serialize(job);
    const auto parsed = BatchJob::parse(json, &error);
    check(parsed.has_value(), "a serialized job parses back: " + error);

    if (parsed.has_value()) {
        check(parsed->id == job.id, "the job id round-trips");
        check(parsed->configuration == job.configuration, "the configuration round-trips whole");
        check(parsed->configuration.groups == job.configuration.groups, "the conditioning groups round-trip in order");
        check(parsed->source == job.source, "the source fingerprint round-trips");
        check(parsed->configuration.inference.modelSize == ModelSize::Large, "the model size round-trips");
        check(parsed->configuration.processing.mode == BatchJob::ProcessingMode::Off,
              "processing stays off through a round-trip");
        check(parsed->state == BatchJob::State::Queued && parsed->attemptCount == 1, "the lifecycle fields round-trip");
    }

    // The fingerprint covers what changes the model output or the export, not where the file lands.
    const std::string base = job.configuration.fingerprint();
    check(!base.empty(), "the configuration fingerprint is not empty");
    check(base.size() == 64, "the fingerprint is a SHA-256 hex digest");

    BatchJob::Job moved = makeTestBatchJob("jobA");
    moved.configuration.exportSettings.baseName = "another-name";
    moved.configuration.exportSettings.destinationDirectory = "/tmp/different";
    moved.configuration.profileId = "profile-2";
    moved.configuration.profileName = "Other";
    check(moved.configuration.fingerprint() == base,
          "destination, base name and profile provenance do not change the fingerprint");

    BatchJob::Job conditioned = makeTestBatchJob("jobA");
    conditioned.configuration.groups = {0, 1, 33};
    check(conditioned.configuration.fingerprint() != base, "a changed conditioning set changes the fingerprint");

    BatchJob::Job timing = makeTestBatchJob("jobA");
    timing.configuration.processing = BatchJob::Processing::onsetTiming();
    check(timing.configuration.fingerprint() != base, "enabling a proposal changes the fingerprint");

    BatchJob::Job automatic = makeTestBatchJob("jobA");
    automatic.configuration.automatic = true;
    automatic.configuration.groups.clear();
    check(automatic.configuration.fingerprint() != base, "an automatic selection fingerprints differently");
}

void testBatchJobValidationRejectsBadRecords()
{
    const auto rejects = [](BatchJob::Job inJob, const std::string& inWhat) {
        std::string error;
        check(!inJob.valid(&error) && !error.empty(), inWhat);
    };

    BatchJob::Job relative_source = makeTestBatchJob("jobA");
    relative_source.source.path = "relative/source.wav";
    rejects(relative_source, "a relative source path is rejected");

    BatchJob::Job no_hash = makeTestBatchJob("jobA");
    no_hash.source.contentHash = "abc";
    rejects(no_hash, "a truncated content hash is rejected");

    BatchJob::Job traversal = makeTestBatchJob("jobA");
    traversal.configuration.exportSettings.baseName = "../escape";
    rejects(traversal, "a base name with a traversal component is rejected");

    BatchJob::Job separator = makeTestBatchJob("jobA");
    separator.configuration.exportSettings.baseName = "sub/mix";
    rejects(separator, "a base name with a separator is rejected");

    BatchJob::Job relative_destination = makeTestBatchJob("jobA");
    relative_destination.configuration.exportSettings.destinationDirectory = "out";
    rejects(relative_destination, "a relative destination is rejected");

    BatchJob::Job bad_range = makeTestBatchJob("jobA");
    bad_range.configuration.range.minPitch = 100;
    bad_range.configuration.range.maxPitch = 40;
    rejects(bad_range, "an inverted melodic range is rejected");

    BatchJob::Job automatic_with_groups = makeTestBatchJob("jobA");
    automatic_with_groups.configuration.automatic = true;
    rejects(automatic_with_groups, "an automatic configuration with explicit groups is rejected");

    BatchJob::Job too_many_groups = makeTestBatchJob("jobA");
    too_many_groups.configuration.groups.assign(BatchJob::MAX_GROUPS + 1, 0);
    rejects(too_many_groups, "more instrument groups than the ceiling is rejected");

    BatchJob::Job out_of_range_group = makeTestBatchJob("jobA");
    out_of_range_group.configuration.groups = {msl::DRUM_PROGRAM + 1};
    rejects(out_of_range_group, "an out-of-range instrument group is rejected");

    BatchJob::Job bad_tempo = makeTestBatchJob("jobA");
    bad_tempo.configuration.exportSettings.useSourceTempo = false;
    bad_tempo.configuration.exportSettings.exportTempo = 0.0;
    rejects(bad_tempo, "a non-positive explicit export tempo is rejected");

    BatchJob::Job bad_dynamics = makeTestBatchJob("jobA");
    bad_dynamics.configuration.processing = BatchJob::Processing::dynamics();
    bad_dynamics.configuration.processing.minVelocity = 90;
    bad_dynamics.configuration.processing.maxVelocity = 30;
    rejects(bad_dynamics, "inverted velocity bounds are rejected");

    BatchJob::Job bad_schema = makeTestBatchJob("jobA");
    bad_schema.schemaVersion = BatchJob::CURRENT_SCHEMA_VERSION + 1;
    rejects(bad_schema, "a future job schema version is rejected");

    check(BatchJob::isSupportedSchemaVersion(1), "schema version 1 is supported");
    check(!BatchJob::isSupportedSchemaVersion(0), "schema version 0 is rejected");
    check(!BatchJob::isSupportedSchemaVersion(BatchJob::CURRENT_SCHEMA_VERSION + 1),
          "an unknown future schema version is rejected");

    check(BatchJob::isSafeBaseName("mix-one"), "a plain stem is a safe base name");
    check(!BatchJob::isSafeBaseName(""), "an empty base name is unsafe");
    check(!BatchJob::isSafeBaseName(".."), "a parent reference is an unsafe base name");
    check(!BatchJob::isSafeBaseName("a/b"), "a separator makes a base name unsafe");
    check(BatchJob::isSafeRelativeName("part/track.mid"), "a nested relative name is safe");
    check(!BatchJob::isSafeRelativeName("/etc/passwd"), "an absolute relative name is unsafe");
    check(!BatchJob::isSafeRelativeName("a/../../b"), "a traversal relative name is unsafe");
    check(!BatchJob::isSafeRelativeName("C:/x"), "a drive-letter relative name is unsafe");

    check(BatchJob::stateFromString("needs-attention") == BatchJob::State::NeedsAttention,
          "the needs-attention state round-trips by name");
    check(!BatchJob::stateFromString("made-up").has_value(), "an unknown state name is rejected");
    check(BatchJob::isActiveState(BatchJob::State::Transcribing), "transcribing is an active state");
    check(BatchJob::isTerminalState(BatchJob::State::Completed), "completed is a terminal state");
    check(!BatchJob::isTerminalState(BatchJob::State::Queued), "queued is not a terminal state");
    check(!BatchJob::isActiveState(BatchJob::State::NeedsAttention), "needs-attention is not an active state");
}

void testBatchQueueStoreSaveLoadAndRecovery()
{
    const juce::File dir = makeBatchTempDir();
    const juce::File queue_file = dir.getChildFile("batch_queue.json");

    BatchQueueStore::Document document;
    document.schemaVersion = BatchQueueStore::CURRENT_DOCUMENT_VERSION;
    document.queueRevision = 5;
    document.dispatch = BatchQueueStore::Dispatch::Running;
    document.jobs.push_back(makeTestBatchJob("jobA"));
    document.jobs.push_back(makeTestBatchJob("jobB"));

    const auto save_result = BatchQueueStore::save(queue_file, document);
    check(save_result.ok, "a valid document saves: " + save_result.error.toStdString());

    const auto loaded = BatchQueueStore::load(queue_file);
    check(loaded.existed && loaded.readable, "the saved queue loads back");
    check(!loaded.recoveredFromBackup, "a clean load is not a backup recovery");
    check(loaded.document.schemaVersion == BatchQueueStore::CURRENT_DOCUMENT_VERSION, "the document version round-trips");
    check(loaded.document.queueRevision == 5, "the queue revision round-trips");
    check(loaded.document.dispatch == BatchQueueStore::Dispatch::Running, "the dispatch state round-trips");
    check(loaded.document.jobs.size() == 2, "both jobs round-trip");
    check(!loaded.document.jobs.empty() && loaded.document.jobs[0].id == "jobA", "the first job's id round-trips");

    const auto missing = BatchQueueStore::load(dir.getChildFile("does_not_exist.json"));
    check(!missing.existed && missing.readable, "a missing queue file is a valid empty queue");
    check(missing.document.jobs.empty(), "a missing queue file yields no jobs");

    // A second save keeps the previous readable file as a backup, so an interrupted write is recoverable.
    BatchQueueStore::Document second = document;
    second.queueRevision = 6;
    const auto second_save = BatchQueueStore::save(queue_file, second);
    check(second_save.ok, "a second save succeeds");
    check(BatchQueueStore::backupFileFor(queue_file).existsAsFile(), "the previous queue is retained as a backup");

    // Corrupt the main file; the backup should be recovered from and the corrupt file left in place.
    queue_file.replaceWithText("{ this is not valid json", false, false);
    const auto recovered = BatchQueueStore::load(queue_file);
    check(recovered.readable && recovered.recoveredFromBackup, "a corrupt main file recovers from the backup");
    check(recovered.document.jobs.size() == 2, "the recovered queue still holds the jobs");
    check(queue_file.existsAsFile(), "the corrupt main file is preserved for inspection");

    // A corrupt file with no usable backup is readable=false, and still not deleted.
    const juce::File lone = dir.getChildFile("lone.json");
    lone.replaceWithText("garbage", false, false);
    const auto broken = BatchQueueStore::load(lone);
    check(!broken.readable && !broken.error.isEmpty(), "a corrupt file with no backup reports unreadable");
    check(lone.existsAsFile(), "an unrecoverable queue file is not deleted");

    // Invalid documents are refused before anything is written.
    BatchQueueStore::Document duplicates;
    duplicates.jobs.push_back(makeTestBatchJob("same"));
    duplicates.jobs.push_back(makeTestBatchJob("same"));
    const auto refused = BatchQueueStore::save(dir.getChildFile("never.json"), duplicates);
    check(!refused.ok && !refused.error.isEmpty(), "a document with duplicate job ids is refused");

    dir.deleteRecursively();
}

void testBatchQueueStoreLockIsExclusive()
{
    const juce::File dir = makeBatchTempDir();
    const juce::File queue_file = dir.getChildFile("batch_queue.json");

    BatchQueueStore::QueueLock lock;

    juce::String error;
    check(lock.tryAcquire(queue_file, 500, error), "the queue lock can be acquired: " + error.toStdString());
    check(lock.isHeld(), "the queue lock reports held after acquisition");
    check(BatchQueueStore::lockFileFor(queue_file).existsAsFile(), "acquiring the lock creates its lock file");

    lock.release();
    check(!lock.isHeld(), "the queue lock reports released after release");

    dir.deleteRecursively();
}

void testBatchOutputsValidateReserveAndManifest()
{
    const juce::File dir = makeBatchTempDir();

    const std::vector<NoteEvent> notes = {
        {0.0, 0.5, 60, 0.8, 0},
        {0.5, 1.0, 64, 0.8, 0},
        {0.25, 0.75, 36, 1.0, msl::DRUM_PROGRAM},
    };

    const juce::File midi = dir.getChildFile("mix-one-abc.mid");
    MidiFileWriter writer;
    check(writer.writeMidiFile(notes, midi, 120.0, 0.0, MidiOverflowMode::ReuseChannels), "the writer produces a MIDI file");

    const auto summary = BatchOutputs::validateMidiFile(midi);
    check(summary.valid, "a freshly written MIDI file validates: " + summary.error);
    check(summary.noteCount == 3, "the validated file reports all three notes");
    check(summary.maxEndSeconds > 0.0, "the validated file reports a last-note end time");

    // A truncated file must fail validation, since the writer reopening is the whole point of it.
    const juce::File truncated = dir.getChildFile("truncated.mid");
    juce::MemoryBlock bytes;
    midi.loadFileAsData(bytes);
    truncated.replaceWithData(bytes.getData(), bytes.getSize() / 2);
    const auto truncated_summary = BatchOutputs::validateMidiFile(truncated);
    check(!truncated_summary.valid, "a truncated MIDI file fails validation");

    const auto absent_summary = BatchOutputs::validateMidiFile(dir.getChildFile("missing.mid"));
    check(!absent_summary.valid, "a missing MIDI file fails validation");

    // Naming never returns an existing path, so an output is never silently overwritten.
    const auto first = BatchOutputs::reserveUniqueName(dir, "mix-one", "abc", ".mid");
    check(first.ok && !first.file.existsAsFile(), "the first reserved name does not already exist");
    first.file.replaceWithText("placeholder");
    const auto second = BatchOutputs::reserveUniqueName(dir, "mix-one", "abc", ".mid");
    check(second.ok && second.file != first.file && !second.file.existsAsFile(),
          "a second reservation avoids the first, so nothing is overwritten");
    const auto unsafe = BatchOutputs::reserveUniqueName(dir, "../escape", "abc", ".mid");
    check(!unsafe.ok, "an unsafe base name cannot be reserved");

    check(BatchOutputs::stageFileFor(midi).getFileName() == "mix-one-abc.mid.part",
          "the staging file carries the .part suffix");

    check(BatchOutputs::isInside(dir, midi), "a file in the directory is inside it");
    check(!BatchOutputs::isInside(dir, dir), "the directory is not inside itself");
    check(BatchOutputs::sameFile(midi, midi), "a file is the same file as itself");
    check(!BatchOutputs::sameFile(midi, truncated), "two different files are not the same file");

    bool digest_ok = false;
    const std::string digest = BatchOutputs::digestFile(midi, digest_ok);
    check(digest_ok && digest.size() == 64, "the artifact digest is a SHA-256 hex string");
    bool missing_digest_ok = true;
    BatchOutputs::digestFile(dir.getChildFile("missing.mid"), missing_digest_ok);
    check(!missing_digest_ok, "digesting a missing file reports failure");

    BatchOutputs::Manifest manifest;
    manifest.jobId = "jobA";
    manifest.attemptId = BatchJob::makeAttemptId("jobA", 1);
    manifest.sourcePath = "/tmp/nn_batch_source.wav";
    manifest.sourceContentHash = std::string(64, 'b');
    manifest.configurationFingerprint = makeTestBatchJob("jobA").configuration.fingerprint();
    manifest.baseMidiName = "mix-one-abc.mid";
    manifest.baseMidiDigest = digest;
    manifest.baseMidiBytes = midi.getSize();
    manifest.stateName = "fixture.state.xml";
    manifest.stateDigest = std::string(64, 'c');
    manifest.processingMode = "off";
    manifest.zeroNotes = false;

    const juce::File manifest_file = dir.getChildFile(BatchOutputs::manifestNameFor(manifest.baseMidiName));
    std::string manifest_error;
    check(BatchOutputs::writeManifest(manifest_file, manifest, &manifest_error),
          "the completion manifest writes: " + manifest_error);

    const auto read_back = BatchOutputs::readManifest(manifest_file, &manifest_error);
    check(read_back.has_value(), "the manifest reads back: " + manifest_error);

    if (read_back.has_value()) {
        check(read_back->jobId == manifest.jobId && read_back->attemptId == manifest.attemptId,
              "the manifest identity round-trips");
        check(read_back->baseMidiName == manifest.baseMidiName && read_back->baseMidiDigest == manifest.baseMidiDigest,
              "the base artifact identity round-trips");
        check(read_back->zeroNotes == manifest.zeroNotes, "the zero-notes flag round-trips");
    }

    BatchOutputs::Manifest bad_manifest = manifest;
    bad_manifest.baseMidiName = "../escape.mid";
    check(!BatchOutputs::writeManifest(dir.getChildFile("bad.json"), bad_manifest, &manifest_error),
          "a manifest with an unsafe artifact name is refused");

    // An interrupted attempt leaves only a .part file; it is detected by prefix, not mistaken for output.
    dir.getChildFile("mix-one-abc.mid.part").replaceWithText("partial");
    const auto staged = BatchOutputs::stagedArtifacts(dir, "mix-one-abc");
    check(staged.size() == 1 && staged[0].getFileName() == "mix-one-abc.mid.part",
          "an interrupted attempt's staging file is detected by prefix");

    dir.deleteRecursively();
}

StemSet::Manifest makeTestStemManifest()
{
    StemSet::Manifest manifest;
    manifest.setId = "set-1700000000000-abc";
    manifest.createdAtUnixMs = 1.7e12;
    manifest.source.path = "/tmp/nn_stem_source.wav";
    manifest.source.contentHash = std::string(64, 'a');
    manifest.source.sizeBytes = 4096;
    manifest.source.sampleRate = 44100.0;
    manifest.source.channels = 2;
    manifest.source.frames = 44100;
    manifest.source.durationSeconds = 1.0;
    manifest.model.name = "htdemucs_6s";
    manifest.model.repo = "adefossez/HTDemucs-6s";
    manifest.model.revision = "3c5ee475be622df764938de97e4281a7b07ffa58";
    manifest.model.checkpoints.push_back({"htdemucs_6s.safetensors", std::string(64, 'b'), 54885744});
    manifest.runtime.pythonVersion = "3.13.1";
    manifest.runtime.demucsVersion = "4.1.0";
    manifest.runtime.torchVersion = "2.14.1";
    manifest.stems.push_back({"drums", "Drums", "drums.wav", std::string(64, 'c'), 88200, 44100.0, 2, 44100});
    return manifest;
}

juce::File makeTestWav(const juce::File& inFile, double inSeconds, int inChannels)
{
    inFile.deleteFile();
    juce::WavAudioFormat format;
    std::unique_ptr<juce::OutputStream> stream = std::make_unique<juce::FileOutputStream>(inFile);
    auto writer = format.createWriterFor(stream,
                                         juce::AudioFormatWriterOptions()
                                             .withSampleRate(44100.0)
                                             .withNumChannels(inChannels)
                                             .withBitsPerSample(16));

    if (writer == nullptr) {
        return {};
    }

    const int frames = static_cast<int>(std::llround(44100.0 * inSeconds));
    juce::AudioBuffer<float> buffer(inChannels, frames);
    buffer.clear();
    writer->writeFromAudioSampleBuffer(buffer, 0, frames);
    writer.reset();
    return inFile;
}

void testStemSetManifestRoundTripsAndRejectsBadRecords()
{
    const StemSet::Manifest manifest = makeTestStemManifest();
    std::string error;
    check(manifest.valid(&error), "a well-formed stem-set manifest validates: " + error);

    const auto parsed = StemSet::manifestFromVar(StemSet::toVar(manifest), &error);
    check(parsed.has_value(), "a serialized stem-set manifest parses back: " + error);

    if (parsed.has_value()) {
        check(parsed->setId == manifest.setId, "the set id round-trips");
        check(parsed->model == manifest.model, "the model identity round-trips");
        check(parsed->source == manifest.source, "the source identity round-trips");
        check(parsed->stems.size() == 1 && parsed->stems[0] == manifest.stems[0], "the stem record round-trips");
        check(parsed->reuseIdentity() == manifest.reuseIdentity(), "the reuse identity is stable");
        check(parsed->findStem("drums") != nullptr && parsed->findStem("bass") == nullptr,
              "a stem is found by id only");
    }

    const auto rejects = [](StemSet::Manifest inManifest, const std::string& inWhat) {
        std::string reason;
        check(!inManifest.valid(&reason) && !reason.empty(), inWhat);
    };

    StemSet::Manifest traversal = makeTestStemManifest();
    traversal.stems[0].relativePath = "../escape.wav";
    rejects(traversal, "a stem path with traversal is rejected");

    StemSet::Manifest duplicate = makeTestStemManifest();
    duplicate.stems.push_back(duplicate.stems[0]);
    rejects(duplicate, "two stems with the same id and path are rejected");

    StemSet::Manifest future = makeTestStemManifest();
    future.schemaVersion = StemSet::CURRENT_SCHEMA_VERSION + 1;
    rejects(future, "a future stem-set schema version is rejected");

    StemSet::Manifest no_checkpoint = makeTestStemManifest();
    no_checkpoint.model.checkpoints.clear();
    rejects(no_checkpoint, "a model with no checkpoint is rejected");

    check(StemSet::makeSetDirectoryName("My Song!", "set-1") == "My-Song-set-1",
          "a directory name is derived safely from the recording");
    check(!StemSet::makeSetDirectoryName("", "set-1").isEmpty(), "the directory name is never empty");
}

void testStemSetStoreAndStemValidation()
{
    const juce::File dir = makeBatchTempDir();
    const juce::File set_dir = dir.getChildFile("recording-1234");
    set_dir.createDirectory();

    StemSet::Manifest manifest = makeTestStemManifest();
    const juce::File drums = set_dir.getChildFile("drums.wav");
    check(makeTestWav(drums, 1.0, 2).existsAsFile(), "a synthetic stereo stem is written");

    double sample_rate = 0.0;
    int channels = 0;
    std::int64_t frames = 0;
    std::string error;
    check(StemSet::probeWav(drums, sample_rate, channels, frames, &error),
          "the synthetic stem has a readable WAV header: " + error);
    manifest.stems[0].sizeBytes = drums.getSize();
    manifest.stems[0].contentHash = StemSet::digestFile(drums, &error);
    manifest.stems[0].sampleRate = sample_rate;
    manifest.stems[0].channels = channels;
    manifest.stems[0].frames = frames;

    manifest.stems.push_back(
        {"bass", "Bass", "bass.wav", std::string(64, 'd'), 88200, 44100.0, 2, 44100});
    check(manifest.valid(&error), "the manifest with a real stem validates: " + error);
    check(StemSet::writeManifest(StemSet::manifestFileFor(set_dir), manifest, &error),
          "the manifest writes atomically: " + error);

    const auto read = StemSet::readManifest(StemSet::manifestFileFor(set_dir), &error);
    check(read.has_value(), "the written manifest reads back: " + error);

    const auto statuses = StemSet::validateStemFiles(set_dir, manifest, true);
    check(statuses.size() == 2, "every stem gets a status");
    check(!statuses.empty() && statuses[0].valid && statuses[0].present, "the intact stem is valid");
    check(statuses.size() > 1 && !statuses[1].valid && !statuses[1].present && statuses[1].error == "missing",
          "a missing stem is reported, not treated as usable");

    const juce::File staging = dir.getChildFile(".recording-1234.staging");
    staging.createDirectory();
    check(StemSet::readManifest(StemSet::manifestFileFor(staging), &error) == std::nullopt,
          "an unpublished staging directory cannot be opened as a set");
    check(StemSet::writeManifest(StemSet::manifestFileFor(staging), manifest, &error),
          "a staging manifest can be written");
    const auto sets = StemSet::findSetDirectories(dir);
    check(sets.size() == 1 && sets[0] == set_dir, "set discovery ignores hidden staging directories");

    drums.replaceWithText("not audio");
    const auto damaged = StemSet::validateStemFiles(set_dir, manifest, true);
    check(!damaged.empty() && !damaged[0].valid, "a damaged stem is reported invalid");

    dir.deleteRecursively();
}

void testStemProvenanceRoundTripsAndIsOptional()
{
    BatchJob::Job job = makeTestBatchJob("stem-job");
    job.stemProvenance = BatchJob::StemProvenance {
        .setId = "set-1700000000000-abc",
        .stemId = "vocals",
        .originalSourceHash = std::string(64, 'a'),
        .stemContentHash = std::string(64, 'b'),
        .sourceOffsetSeconds = 0.0,
    };

    std::string error;
    check(job.valid(&error), "a job with saved-stem provenance validates: " + error);

    const auto parsed = BatchJob::parse(BatchJob::serialize(job), &error);
    check(parsed.has_value() && parsed->stemProvenance == job.stemProvenance,
          "the saved-stem provenance round-trips with the job");

    BatchJob::Job bad_set = job;
    bad_set.stemProvenance->setId = "../escape";
    check(!bad_set.valid(&error), "a traversal set id is rejected");

    BatchJob::Job bad_offset = job;
    bad_offset.stemProvenance->sourceOffsetSeconds = -1.0;
    check(!bad_offset.valid(&error), "a negative source offset is rejected");

    BatchJob::Job plain = makeTestBatchJob("plain-job");
    check(!plain.stemProvenance.has_value(), "an ordinary job carries no saved-stem provenance");
    const auto plain_parsed = BatchJob::parse(BatchJob::serialize(plain), &error);
    check(plain_parsed.has_value() && !plain_parsed->stemProvenance.has_value(),
          "an ordinary job round-trips without provenance");

    BatchOutputs::Manifest manifest;
    manifest.jobId = "stem-job";
    manifest.attemptId = "stem-job-1";
    manifest.sourcePath = "/tmp/stems/vocals.wav";
    manifest.sourceContentHash = std::string(64, 'a');
    manifest.configurationFingerprint = std::string(64, 'b');
    manifest.configurationJson = "{}";
    manifest.codeFingerprint = std::string(64, 'c');
    manifest.baseMidiName = "vocals";
    manifest.baseMidiDigest = std::string(64, 'd');
    manifest.baseMidiBytes = 128;
    manifest.stateName = "vocals-state";
    manifest.stateDigest = std::string(64, 'e');
    manifest.createdAtUnixMs = 1.0;
    manifest.stemProvenance = job.stemProvenance;

    check(manifest.valid(&error), "a completion manifest with provenance validates: " + error);
    const auto manifest_parsed = BatchOutputs::manifestFromVar(BatchOutputs::toVar(manifest), &error);
    check(manifest_parsed.has_value() && manifest_parsed->stemProvenance == manifest.stemProvenance,
          "the completion manifest's provenance round-trips");
}
} // namespace

void testStereoGuitarSplitPreservesPartsAndMixture()
{
    const auto directory = makeBatchTempDir();
    const auto cleanup = juce::ScopeGuard([&] { directory.deleteRecursively(); });
    constexpr double rate = 16000.0;
    constexpr int frames = 16137; // Deliberately not a multiple of the FFT hop.
    const auto write = [&](const char* name, bool centered, float amplitude) {
        const auto file = directory.getChildFile(name);
        juce::WavAudioFormat format;
        std::unique_ptr<juce::OutputStream> stream = file.createOutputStream();
        auto writer = format.createWriterFor(stream,
            juce::AudioFormatWriterOptions().withSampleRate(rate).withNumChannels(2).withBitsPerSample(24));
        juce::AudioBuffer<float> audio(2, frames);
        audio.clear();
        for (int i = 1600; i < frames; ++i) {
            const double lowFrequency = !centered && i >= 10000 ? 329.0 : 277.0;
            const double highFrequency = !centered && i >= 10000 ? 554.0 : 659.0;
            const float low = static_cast<float>(std::sin(juce::MathConstants<double>::twoPi * lowFrequency * i / rate));
            const float high = static_cast<float>(std::sin(juce::MathConstants<double>::twoPi * highFrequency * i / rate));
            audio.setSample(0, i, amplitude * (centered ? low : low + 0.08f * high));
            audio.setSample(1, i, amplitude * (centered ? low : 0.08f * low + high));
        }
        check(writer && writer->writeFromAudioSampleBuffer(audio, 0, frames), "write synthetic stereo guitars");
        writer.reset();
        return file;
    };
    const auto read = [&](const juce::File& file) {
        juce::WavAudioFormat format;
        auto input = file.createInputStream();
        std::unique_ptr<juce::AudioFormatReader> reader(format.createReaderFor(input.release(), true));
        check(reader && reader->numChannels == 2 && reader->lengthInSamples == frames && reader->sampleRate == rate,
              "derived stereo WAV keeps source frames, channels and rate");
        juce::AudioBuffer<float> audio(2, frames);
        audio.clear();
        if (reader) check(reader->read(&audio, 0, frames, 0, true, true), "read derived guitar WAV");
        return audio;
    };
    const auto guitar = write("guitar.wav", false, 0.3f);
    const auto other = write("other.wav", true, 0.0f);
    const auto piano = write("piano.wav", true, 0.0f);
    const auto vocals = write("vocals.wav", true, 0.0f);
    const std::vector<juce::File> sources {guitar, other, piano, vocals};
    std::string error;
    const auto beforeHash = StemSet::digestFile(guitar, &error);
    const auto out = directory.getChildFile("panned"); out.createDirectory();
    const auto result = GuitarSplit::createEstimates(sources, out);
    check(result.succeeded, "panned synthetic guitar split succeeds: " + result.error);
    if (!result.succeeded) return;
    const auto one = read(out.getChildFile("guitar_1.wav"));
    const auto two = read(out.getChildFile("guitar_2.wav"));
    const auto original = read(guitar);
    float maxError = 0.0f;
    for (int ch = 0; ch < 2; ++ch)
        for (int i = 0; i < frames; ++i)
            maxError = std::max(maxError, std::abs(one.getSample(ch, i) + two.getSample(ch, i)
                                                  - original.getSample(ch, i) * static_cast<float>(result.commonGain)));
    check(maxError < 1.0e-6f, "both estimates reconstruct the combined audio at their common gain");
    check(one.getMagnitude(0, 0, 1600) < 1.0e-7f && two.getMagnitude(0, 0, 1600) < 1.0e-7f,
          "initial silence is preserved rather than trimming or creating an early note");
    const auto component = [&](const juce::AudioBuffer<float>& audio, double frequency, int begin = 5000, int end = 9000) {
        double real = 0.0, imaginary = 0.0;
        for (int i = begin; i < end; ++i) {
            const double phase = juce::MathConstants<double>::twoPi * frequency * i / rate;
            const double sample = audio.getSample(0, i) + audio.getSample(1, i);
            real += sample * std::cos(phase); imaginary += sample * std::sin(phase);
        }
        return std::hypot(real, imaginary);
    };
    check(component(one, 277) > 4 * component(one, 659), "left estimate favors the left-panned performance");
    check(component(two, 659) > 4 * component(two, 277), "right estimate favors the right-panned performance");
    check(component(one, 329, 12000, 15500) > 4 * component(one, 554, 12000, 15500)
          && component(two, 554, 12000, 15500) > 4 * component(two, 329, 12000, 15500),
          "both changing parts retain their stereo source assignment across the passage");
    check(!GuitarSplit::createEstimates(sources, out).succeeded, "existing guitar estimates are never overwritten");
    check(beforeHash == StemSet::digestFile(guitar, &error), "native stem audio remains unchanged");

    const auto centered = write("centered.wav", true, 0.75f);
    const auto centeredOut = directory.getChildFile("centered"); centeredOut.createDirectory();
    const auto shared = GuitarSplit::createEstimates({centered, centered, centered, centered}, centeredOut);
    check(shared.succeeded && shared.commonGain > 0.0 && shared.commonGain < 1.0,
          "shared material uses a common anti-clipping gain");
    if (shared.succeeded) {
        const auto left = read(centeredOut.getChildFile("guitar_1.wav"));
        const auto right = read(centeredOut.getChildFile("guitar_2.wav"));
        check(left.getMagnitude(0, frames) > 0.9f && right.getMagnitude(0, frames) > 0.9f,
              "centered/unison material remains in both source estimates");
        float difference = 0;
        for (int i = 0; i < frames; ++i) difference = std::max(difference, std::abs(left.getSample(0, i) - right.getSample(0, i)));
        check(difference < 1.0e-6f, "centered material is shared equally without asymmetric clipping");
        check(left.getMagnitude(0, frames) < 1.0f && right.getMagnitude(0, frames) < 1.0f, "derived parts do not clip");
    }
    const auto cancelOut = directory.getChildFile("cancelled"); cancelOut.createDirectory();
    int calls = 0;
    check(!GuitarSplit::createEstimates(sources, cancelOut, [&] { return ++calls > 4; }).succeeded,
          "cancellation interrupts guitar splitting");
    check(cancelOut.getNumberOfChildFiles(juce::File::findFiles) == 0,
          "cancellation removes unpublished estimates and the temporary spool");
    const auto mono = makeTestWav(directory.getChildFile("mono.wav"), 1.0, 1);
    check(!GuitarSplit::createEstimates({mono, other, piano, vocals}, cancelOut).succeeded,
          "mono input is not presented as stereo guitar separation");
}

void testTwoGuitarStemSetRoundTripsAndReusesNativeAudio()
{
    auto manifest = makeTestStemManifest();
    manifest.schemaVersion = 1;
    auto old = StemSet::toVar(manifest);
    old.getDynamicObject()->removeProperty("guitarSplitGain");
    old["settings"].getDynamicObject()->removeProperty("guitarSplitMode");
    std::string error;
    const auto legacy = StemSet::manifestFromVar(old, &error);
    check(legacy && legacy->settings.guitarSplitMode == "none", "old six-stem manifests load with splitting disabled");
    const auto directory = makeBatchTempDir();
    const auto cleanup = juce::ScopeGuard([&] { directory.deleteRecursively(); });
    manifest.stems.clear();
    for (const auto* id : {"drums", "bass", "other", "vocals", "guitar", "piano"}) {
        const auto file = makeTestWav(directory.getChildFile(juce::String(id) + ".wav"), 1.0, 2);
        StemSet::Stem stem;
        stem.id = id; stem.displayName = id; stem.relativePath = file.getFileName().toStdString();
        stem.sizeBytes = file.getSize(); stem.sampleRate = 44100; stem.channels = 2; stem.frames = 44100;
        stem.contentHash = StemSet::digestFile(file, &error); manifest.stems.push_back(stem);
    }
    const auto identity = manifest.reuseIdentity();
    check(StemSet::addGuitarEstimates(directory, manifest, {}, &error), "saved native stems can produce guitar estimates without Python: " + error);
    check(manifest.stems.size() == 8 && identity != manifest.reuseIdentity(), "derived sets retain six native stems and get a distinct recipe identity");
    check(StemSet::writeManifest(StemSet::manifestFileFor(directory), manifest, &error), "derived manifest writes");
    const auto restored = StemSet::readManifest(StemSet::manifestFileFor(directory), &error);
    check(restored && restored->settings.guitarSplitMode == GuitarSplit::ALGORITHM
          && restored->guitarSplitGain == manifest.guitarSplitGain, "guitar method and common gain persist");
    std::vector<std::string> selected;
    for (const auto& stem : manifest.stems) if (StemSet::selectByDefault(manifest, stem)) selected.push_back(stem.id);
    check(selected == std::vector<std::string>({"drums", "bass", "guitar_1", "guitar_2"}),
          "default queue selects two guitars/bass/drums instead of also adding the combined guitar");
    const auto statuses = StemSet::validateStemFiles(directory, manifest, true);
    check(statuses.size() == 8 && std::all_of(statuses.begin(), statuses.end(), [](const auto& s) { return s.valid; }),
          "all eight saved audio sources remain aligned and hash-valid");
    auto bad = StemSet::toVar(manifest);
    bad["settings"].getDynamicObject()->setProperty("guitarSplitFftSize", 512);
    check(!StemSet::manifestFromVar(bad, &error), "unsupported recipe parameters are rejected");
}

int main(int argc, char** argv)
{
    // Bounded DSP verification on already-separated audio. This path never loads a model.
    if (argc == 4 && juce::String(argv[1]) == "--verify-guitar-split") {
        const juce::File input(argv[2]), output(argv[3]);
        if (output.exists() || output.createDirectory().failed()) {
            std::cerr << "Choose a new output directory; existing files will not be overwritten.\n";
            return 1;
        }
        std::vector<juce::File> sources;
        for (const auto* id : {"guitar", "other", "piano", "vocals"})
            sources.push_back(input.getChildFile(juce::String(id) + ".wav"));
        const auto result = GuitarSplit::createEstimates(sources, output);
        if (!result.succeeded) { std::cerr << result.error << std::endl; return 1; }
        auto* record = new juce::DynamicObject();
        record->setProperty("algorithm", GuitarSplit::ALGORITHM);
        record->setProperty("fftSize", GuitarSplit::FFT_SIZE);
        record->setProperty("hopSize", GuitarSplit::HOP_SIZE);
        record->setProperty("maskPower", GuitarSplit::MASK_POWER);
        record->setProperty("commonGain", result.commonGain);
        const auto json = juce::JSON::toString(juce::var(record), false, 15);
        output.getChildFile("verification-recipe.json").replaceWithText(json);
        std::cout << json << std::endl;
        return 0;
    }
    if (argc >= 2 && juce::String(argv[1]) == "--hold-profile-lock") {
        juce::StringArray args;
        for (int index = 2; index < argc; ++index) {
            args.add(argv[index]);
        }
        return runProfileLockHolder(args);
    }

    // The result notification is asynchronous through JUCE's message queue, so this console test
    // needs a message manager -- and pumpMessageQueue needs the dispatch loop it creates.
    const juce::ScopedJuceInitialiser_GUI juce_gui;

    testNotesStartAndStop();
    testShortNoteDoesNotSpanTwoBlocks();
    testSwapKeepsHeldNoteAndStopsRemovedOne();
    testSwapToEmptyListStopsEverything();
    testStopAndSeekRelease();
    testResetReleases();
    testRetriggerReleasesFirst();
    testPolyphonyCeilingStealsRatherThanLeaks();
    testStreamingSwapsNeverLeaveANoteSounding();

    testTwoInstrumentsShareAPitch();
    testRetriggerOnlyReleasesTheSameInstrument();
    testSwapReAnchorsPerInstrument();
    testStopReleasesEveryInstrument();
    testMergeKeepsInstrumentsApart();

    testDisplayRangeFillsTheComponentWhenEmpty();
    testDisplayRangeCoversEveryNote();
    testDisplayRangeIsNotCroppedWhenItCannotFill();
    testDisplayRangeStaysWithinMidi();
    testDisplayRangeOnlyGrowsWhileTranscribing();
    testDisplayRangeSurvivesAZeroSizedComponent();

    testPeaksCoverTheWholeSignal();
    testPeaksQueryNeverLosesAPeak();
    testPeaksQueryStaysCloseToTheTruth();
    testPeaksAppendedInChunksMatchOneAppend();
    testPeaksAppendMatchesBuildFrom();
    testPeaksAreExactWhenZoomedIn();
    testPeaksSurviveDegenerateInput();

    testBarsTileTheAudioWithoutGaps();
    testBarStartsDoNotDependOnScroll();
    testVisibleBarsCoverTheClipAndStopAtTheAudio();

    testPresetCatalogMapsToSupportedGroups();
    testPresetSettingsRoundTrip();
    testPresetSettingsRejectBadInput();
    testPresetSettingsRejectOversizedIntegers();
    testPresetIdentityReconciliation();
    testRestoreDerivesPresetSettingsFromGroups();
    testRestoreAppliesGroupsAndSettingsTogether();
    testRestorePublishesPresetSettingsOnce();

    testProfileCatalogNamesAndIds();
    testProfileStoreParseRetainsValidEntries();
    testProfileStoreFileOperations();
    testProfileStoreFilesystemErrorIsReported();
    testProfileStoreLockContentionAcrossProcesses();
    testApplyProfilePreservesRangeAndRecordsIdentity();
    testReconcileProfileIdentity();
    testSaveRenameDeleteProfilesThroughState();
    testProfileIdentitySessionRoundTrip();

    testRangeFilterDisabledIsAPassThrough();
    testRangeFilterIsInclusiveAndPreservesFieldsAndOrder();
    testRangeFilterNeverExcludesDrums();
    testRangeFilterHandlesAllExcludedAndIsDeterministic();
    testRangeSettingsReadFromState();
    testApplyPresetWritesGroupAndResetsRange();
    testApplyPresetAutomaticClearsGroups();
    testApplyPresetCustomKeepsGroupsAndRange();
    testApplyRangeKeepsPresetIdentity();
    testGetSettingsReconcilesMismatchToCustom();
    testApplyPresetIgnoresUnknownId();
    testTryApplyPresetRefusesWhenSelectionLocked();
    testTryApplyRangeRefusesWhenLockedDrumsOnlyOrInvalid();
    testRangeFieldModelRestoreDiscardsPendingEdit();
    testUnchangedSettingsRestoreNotifiesAndDiscardsPendingEdit();
    testFilteredUpdateReleasesRemovedSoundingNote();
    testExportedMidiUsesFilteredNotesAndKeepsTiming();
    testExportedMidiKeepsInstrumentTracksAndSharedOrigin();
    testTranscriptionResultNotification();

    testRetryCropPlanIsSampleAccurateAndOriginMatched();
    testRetryEligibilityIsConservativeAtBothEdges();
    testRetryCompositionOwnsTheBoundaries();
    testRetryCompositionRejectsBoundaryConflicts();
    testRetryCompositionRejectsMergeSeams();
    testRetryCompositionHandlesEmptyAndInvalidCandidates();
    testRetryCompositionAppliesTheRangeAndKeepsDrums();
    testReplacementScopeValidatesItsGroups();
    testReplacementGroupToggleKeepsAtLeastOne();
    testFinalToggleAttemptDoesNotBroadenComposition();
    testEmptyRemovalMessageNamesOnlyEmptiedGroups();
    testScopedCompositionProtectsOutOfScopeNotes();
    testScopedCompositionAsksPerGroupForEmptyRemoval();
    testRetryHistoryKeepsOneUndoLevel();
    testRetryStateRoundTripsNotesAndProvenance();
    testRetrySavedSessionRestoresWorkingNotesAndUndo();

    testRetryControllerPublishesOffsetCandidateOnce();
    testRetryControllerCancelDiscardsTheCandidate();
    testRetryControllerStaleCompletionIsIgnored();
    testRetryControllerRejectsInvalidJobsAndCandidates();
    testExportedMidiAfterRetryKeepsProtectedNotesAndTiming();

    testTimingRefinementDisabledIsIdentity();
    testTimingRefinementRejectsInvalidParameters();
    testTimingRefinementMovesALateOnset();
    testTimingRefinementLeavesAnAlignedOnsetAlone();
    testTimingRefinementAbstainsWithoutEvidence();
    testTimingRefinementAbstainsBeyondTheDisplacement();
    testTimingRefinementAbstainsBetweenTwoAttacks();
    testTimingRefinementLeavesIneligibleNotesUntouched();
    testTimingRefinementPreservesRepeatedAttacks();
    testTimingRefinementIsDeterministic();

    testDynamicsValidationRejectsBadInput();
    testDynamicsSilenceAbstainsWithoutChangingNotes();
    testDynamicsStrengthZeroIsIdentity();
    testDynamicsNormalizationIsSelectionIndependent();
    testDynamicsLoudnessStepsMapToBoundsAndPreserveIdentity();
    testDynamicsBlendAndDeterminism();
    testDynamicsClippedAndNonFiniteWindowsAbstain();
    testDynamicsChordSharesOneMeasurement();
    testDynamicsUnsupportedOverlapsDrumsAndMutedNotesAbstain();
    testDynamicsVeryShortNoteAbstains();
    testDynamicsFullMixSweepPreservesAndAbstains();
    testDynamicsFullMixAttributionAbstains();
    testAmplitudePersistencePreservesZeroAndFullVelocity();

    testBatchJobRoundTripsAndFingerprints();
    testBatchJobValidationRejectsBadRecords();
    testBatchQueueStoreSaveLoadAndRecovery();
    testBatchQueueStoreLockIsExclusive();
    testBatchOutputsValidateReserveAndManifest();
    testStemSetManifestRoundTripsAndRejectsBadRecords();
    testStemSetStoreAndStemValidation();
    testStemProvenanceRoundTripsAndIsOptional();
    testStereoGuitarSplitPreservesPartsAndMixture();
    testTwoGuitarStemSetRoundTripsAndReusesNativeAudio();

    if (gFailures > 0) {
        std::printf("%d check(s) failed\n", gFailures);
        return 1;
    }

    std::printf("All checks passed\n");
    return 0;
}
