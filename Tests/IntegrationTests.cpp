// Headless integration tests: a real NeuralNoteAudioProcessor, a real TranscriptionManager, a real
// RegionRetryController and the real MIDI exporter, driven without the model and without a JUCE
// message loop. UnitTests covers the pure rules; these tests close the manager/processor gap that
// Phase 3 left open -- restore -> start refinement -> review -> preview -> accept -> undo ->
// save/restore -> export, on synthetic audio with a known onset.
//
// The audio is a synthetic step (silence, then a constant amplitude) written as a 16 kHz mono WAV
// and dropped in, so the transcription-rate buffer is exactly what the test wrote and the "true"
// onset is exact. Nothing here claims transcription accuracy or musical correctness.
//

#include <JuceHeader.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "PluginProcessor.h"
#include "NnId.h"
#include "SourceAudioManager.h"
#include "TranscriptionManager.h"
#include "BatchJob.h"
#include "BatchOutputs.h"
#include "BatchQueueController.h"
#include "BatchTranscriptionAdapter.h"
#include "InstrumentPresetState.h"
#include "InstrumentSelection.h"
#include "DynamicsEstimator.h"
#include "RegionRetry.h"
#include "RegionRetryController.h"
#include "RegionRetryState.h"
#include "TimingRefinement.h"
#include "TranscriptionConstants.h"
#include "NoteEvent.h"
#include "MidiFileWriter.h"

namespace
{
int gFailures = 0;

void check(bool inCondition, const std::string& inMessage)
{
    if (!inCondition) {
        std::cout << "FAIL: " << inMessage << std::endl;
        ++gFailures;
    }
}

constexpr int PIANO = 0;
constexpr int GUITAR = 1;
constexpr int BASS = 33;
constexpr int DRUMS = msl::DRUM_PROGRAM;
constexpr double SAMPLE_RATE = 16000.0;
constexpr double AUDIO_SECONDS = 4.0;
constexpr double TRUE_ONSET_SECONDS = 1.450;

NoteEvent makeNote(double inStart, double inEnd, int inPitch, int inProgram = PIANO)
{
    NoteEvent note;
    note.startTime = inStart;
    note.endTime = inEnd;
    note.pitch = inPitch;
    note.amplitude = FIXED_NOTE_AMPLITUDE;
    note.program = inProgram;
    return note;
}

/** Silence up to inOnsetSeconds, then a constant amplitude. The detector only reads |x|, so this is
    an exact, unambiguous step for the envelope to find. */
std::vector<float> makeStepAudio(double inOnsetSeconds, float inAmplitude = 0.5f)
{
    const int num_samples = static_cast<int>(std::llround(SAMPLE_RATE * AUDIO_SECONDS));
    const int onset = static_cast<int>(std::llround(SAMPLE_RATE * inOnsetSeconds));

    std::vector<float> samples(static_cast<std::size_t>(num_samples), 0.0f);

    for (int i = std::max(0, onset); i < num_samples; ++i) {
        samples[static_cast<std::size_t>(i)] = inAmplitude;
    }

    return samples;
}

/** Piecewise-constant audio for the dynamics test: each same-instrument onset sees a different
    amplitude, so the note clusters have a spread to normalize against. */
std::vector<float> makeDynamicsAudio()
{
    const int num_samples = static_cast<int>(std::llround(SAMPLE_RATE * AUDIO_SECONDS));
    std::vector<float> samples(static_cast<std::size_t>(num_samples), 0.0f);

    const auto fill = [&samples](double inFrom, double inTo, float inAmplitude) {
        const int from = std::max(0, static_cast<int>(std::llround(SAMPLE_RATE * inFrom)));
        const int to =
            std::min(static_cast<int>(samples.size()), static_cast<int>(std::llround(SAMPLE_RATE * inTo)));

        for (int index = from; index < to; ++index) {
            samples[static_cast<std::size_t>(index)] = inAmplitude;
        }
    };

    // Note 62 (0.20) hears 0.1, note 60 (0.90) hears 0.3, note 64 (1.50) hears 0.5.
    fill(0.0, 0.9, 0.1f);
    fill(0.9, 1.5, 0.3f);
    fill(1.5, AUDIO_SECONDS, 0.5f);

    return samples;
}

void fillConstant(std::vector<float>& inOut, double inFrom, double inTo, float inAmplitude)
{
    const int from = std::max(0, static_cast<int>(std::llround(SAMPLE_RATE * inFrom)));
    const int to =
        std::min(static_cast<int>(inOut.size()), static_cast<int>(std::llround(SAMPLE_RATE * inTo)));

    for (int index = from; index < to; ++index) {
        inOut[static_cast<std::size_t>(index)] = inAmplitude;
    }
}

/** Combined audio for the Phase 4-5 composition tests: a quiet early cluster, a silent middle and a
    late silence->loud step at 1.450, so the timing refinement has one real attack to move onto and
    the dynamics estimator has a two-cluster spread to normalize against. */
std::vector<float> makeCombinedAudio()
{
    std::vector<float> samples(static_cast<std::size_t>(std::llround(SAMPLE_RATE * AUDIO_SECONDS)), 0.0f);
    fillConstant(samples, 0.2, 0.5, 0.15f);
    fillConstant(samples, 1.45, AUDIO_SECONDS, 0.6f);
    return samples;
}

/** A small full mix: two standalone melodic clusters a left-edge-crossing protected note, a
    piano/guitar overlap and a drum hit, so attribution must abstain across the overlap while still
    estimating the standalone parts and leaving the kit alone. */
std::vector<float> makeFullMixAudio()
{
    std::vector<float> samples(static_cast<std::size_t>(std::llround(SAMPLE_RATE * AUDIO_SECONDS)), 0.0f);
    fillConstant(samples, 0.0, 0.5, 0.15f);
    fillConstant(samples, 0.5, 1.2, 0.30f);
    fillConstant(samples, 1.2, 1.55, 0.60f);
    fillConstant(samples, 1.55, AUDIO_SECONDS, 0.40f);
    return samples;
}

juce::File writeMonoWav(const juce::String& inName, const std::vector<float>& inSamples)
{
    const juce::File file =
        juce::File::getSpecialLocation(juce::File::tempDirectory).getChildFile(inName);
    file.deleteFile();

    juce::WavAudioFormat format;
    std::unique_ptr<juce::OutputStream> stream = std::make_unique<juce::FileOutputStream>(file);
    auto writer = format.createWriterFor(stream,
                                         juce::AudioFormatWriterOptions()
                                             .withSampleRate(SAMPLE_RATE)
                                             .withNumChannels(1)
                                             .withBitsPerSample(16));

    if (writer == nullptr) {
        return {};
    }

    juce::AudioBuffer<float> buffer(1, static_cast<int>(inSamples.size()));
    std::copy(inSamples.begin(), inSamples.end(), buffer.getWritePointer(0));
    writer->writeFromAudioSampleBuffer(buffer, 0, buffer.getNumSamples());
    writer.reset(); // flush and close

    return file;
}

/** The four synthetic baseline notes: one protected at the selection's left edge, one eligible with
    a true onset 50 ms before it claims, one before the selection, one eligible drum hit. */
std::vector<NoteEvent> baselineNotes()
{
    return {makeNote(0.900, 1.300, 60), makeNote(0.200, 0.500, 62),
            makeNote(1.500, 1.900, 64), makeNote(1.700, 1.900, 38, DRUMS)};
}

juce::String baselineNotesJson()
{
    // [onset_sec, offset_sec, pitch, program]; amplitude is always fixed by the reader.
    return "[[0.900000,1.300000,60,0],[0.200000,0.500000,62,0],"
           "[1.500000,1.900000,64,0],[1.700000,1.900000,38,128]]";
}

juce::ValueTree finishedTranscriptionStateWith(const juce::String& inNotesJson)
{
    juce::ValueTree full(NnId::FullStateId);
    juce::ValueTree transcription(NnId::TranscriptionId);
    transcription.setProperty(NnId::TranscriptionFormatVersionId, 1, nullptr);
    transcription.setProperty(NnId::TranscriptionModelSizeId, "medium", nullptr);
    transcription.setProperty(NnId::TranscriptionNotesId, inNotesJson, nullptr);
    full.appendChild(transcription, nullptr);
    return full;
}

juce::ValueTree finishedTranscriptionState()
{
    return finishedTranscriptionStateWith(baselineNotesJson());
}

/** A small full mix. [onset_sec, offset_sec, pitch, program]; amplitude is fixed by the reader.
    Pitch 64 is a standalone contained note, 65/67 overlap across two instruments, 38 is a drum,
    62 crosses the left edge and 60 is before the selection. */
juce::String fullMixNotesJson()
{
    return "[[0.200000,0.500000,60,0],[0.900000,1.200000,62,0],[1.250000,1.550000,64,0],"
           "[1.600000,1.900000,65,0],[1.620000,1.920000,67,1],[1.650000,1.900000,38,128]]";
}

const NoteEvent* findNote(const std::vector<NoteEvent>& inNotes, int inPitch)
{
    for (const NoteEvent& note: inNotes) {
        if (note.pitch == inPitch) {
            return &note;
        }
    }

    return nullptr;
}

bool sameNoteFields(const std::vector<NoteEvent>& inA, const std::vector<NoteEvent>& inB)
{
    if (inA.size() != inB.size()) {
        return false;
    }

    for (std::size_t index = 0; index < inA.size(); index++) {
        if (inA[index].pitch != inB[index].pitch || inA[index].program != inB[index].program
            || !juce::exactlyEqual(inA[index].startTime, inB[index].startTime)
            || !juce::exactlyEqual(inA[index].endTime, inB[index].endTime)
            || !juce::exactlyEqual(inA[index].amplitude, inB[index].amplitude)) {
            return false;
        }
    }

    return true;
}

const RegionRetry::ScopeGroupReport* findScopeReport(
    const std::vector<RegionRetry::ScopeGroupReport>& inReports, std::optional<msl::InstrumentGroup> inGroup)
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

/** Loads the step audio and restores the synthetic transcription, leaving the processor populated. */
void loadAndPopulateWith(NeuralNoteAudioProcessor& inProcessor,
                         const juce::File& inAudioFile,
                         const juce::String& inNotesJson)
{
    inProcessor.prepareToPlay(48000.0, 512);
    check(inProcessor.getSourceAudioManager()->onFileDrop(inAudioFile), "the synthetic audio loads");
    check(std::abs(inProcessor.getSourceAudioManager()->getAudioSampleDuration() - AUDIO_SECONDS) < 1e-6,
          "the dropped audio has the expected duration");

    inProcessor.getTranscriptionManager()->restoreFromStateTree(finishedTranscriptionStateWith(inNotesJson));
    check(inProcessor.getState() == PopulatedAudioAndMidiRegions,
          "restoring a finished transcription populates the processor");
}

void loadAndPopulate(NeuralNoteAudioProcessor& inProcessor, const juce::File& inAudioFile)
{
    loadAndPopulateWith(inProcessor, inAudioFile, baselineNotesJson());
}

/** Pumps the manager's timer until the retry controller is reviewing, or the attempt budget runs out. */
bool waitForReviewing(TranscriptionManager& inManager)
{
    for (int attempt = 0; attempt < 3000; ++attempt) {
        inManager.timerCallback();

        if (inManager.getRegionRetryController().isReviewing()) {
            return true;
        }

        juce::Thread::sleep(2);
    }

    inManager.timerCallback();
    return inManager.getRegionRetryController().isReviewing();
}

TimingRefinement::Parameters enabledParameters()
{
    TimingRefinement::Parameters parameters;
    parameters.enabled = true;
    return parameters;
}

struct MidiNote
{
    double startTicks = 0.0;
    double endTicks = 0.0;
    int channel = 0;
    float velocity = 0.0f;
};

std::map<int, MidiNote> readMidiNotes(const juce::File& inFile)
{
    std::map<int, MidiNote> notes;

    juce::MidiFile midi;
    juce::FileInputStream stream(inFile);

    if (!stream.openedOk() || !midi.readFrom(stream)) {
        return notes;
    }

    for (int track_index = 0; track_index < midi.getNumTracks(); ++track_index) {
        const juce::MidiMessageSequence* track = midi.getTrack(track_index);

        for (int event_index = 0; event_index < track->getNumEvents(); ++event_index) {
            const juce::MidiMessage& message = track->getEventPointer(event_index)->message;

            if (message.isNoteOn()) {
                MidiNote note;
                note.startTicks = message.getTimeStamp();
                note.channel = message.getChannel();
                note.velocity = message.getFloatVelocity();
                notes[message.getNoteNumber()] = note;
            } else if (message.isNoteOff()) {
                const auto it = notes.find(message.getNoteNumber());

                if (it != notes.end()) {
                    it->second.endTicks = message.getTimeStamp();
                }
            }
        }
    }

    return notes;
}

double expectedTicks(double inSeconds, double inBpm)
{
    return inSeconds * (inBpm / 60.0) * 960.0;
}
} // namespace

void testTimingRefinementRejectsInvalidRequests()
{
    NeuralNoteAudioProcessor processor;
    processor.prepareToPlay(48000.0, 512);

    TranscriptionManager* manager = processor.getTranscriptionManager();
    std::string error;

    // Audio loaded but no finished transcription yet.
    const juce::File audio = writeMonoWav("nn_timing_precondition.wav", makeStepAudio(TRUE_ONSET_SECONDS));
    processor.getSourceAudioManager()->onFileDrop(audio);
    check(processor.getState() == AudioLoaded, "a dropped file lands in AudioLoaded");

    check(!manager->startTimingRefinement({1.0, 2.0}, RegionRetry::DEFAULT_CONTEXT_SECONDS, enabledParameters(), &error),
          "timing refinement is refused before a finished transcription");
    check(!error.empty(), "the refusal explains why");

    // Disabled parameters are refused even on a populated project.
    manager->restoreFromStateTree(finishedTranscriptionState());
    check(processor.getState() == PopulatedAudioAndMidiRegions, "the project is populated");

    TimingRefinement::Parameters disabled;
    check(!manager->startTimingRefinement({1.0, 2.0}, RegionRetry::DEFAULT_CONTEXT_SECONDS, disabled, &error),
          "a disabled timing refinement is refused");
    check(error == "Timing refinement is disabled.", "the disabled refusal is explicit");

    audio.deleteFile();
}

void testTimingRefinementTransaction()
{
    const juce::File audio = writeMonoWav("nn_timing_transaction.wav", makeStepAudio(TRUE_ONSET_SECONDS));

    NeuralNoteAudioProcessor processor;
    loadAndPopulate(processor, audio);

    TranscriptionManager* manager = processor.getTranscriptionManager();
    std::string error;

    check(manager->getNoteEventVector().size() == 4, "the restored transcription has four notes");

    check(manager->startTimingRefinement({1.0, 2.0}, RegionRetry::DEFAULT_CONTEXT_SECONDS, enabledParameters(), &error),
          "the timing refinement starts: " + error);

    check(waitForReviewing(*manager), "the timing refinement reaches review");
    check(manager->getRegionRetryOperation() == TranscriptionManager::RetryOperation::TimingRefinement,
          "the operation is recorded as a timing refinement");

    const TimingRefinement::Proposal& proposal = manager->getTimingRefinementProposal();
    check(proposal.eligibleCount == 2, "the two contained notes are eligible");
    check(proposal.changedCount == 1, "exactly one onset moved");
    check(proposal.abstainedCount == 1, "the drum window with no attack abstained");
    check(proposal.notes.size() == 4, "a refinement never changes the note count");

    const RegionRetry::Composition& composition = manager->getRegionRetryComposition();
    check(composition.valid, "the reviewed candidate composes: " + composition.error);
    // Every baseline note the candidate does not replace is protected: the note crossing the left
    // edge, and the one wholly before the selection. The two contained notes are replaced.
    check(composition.protectedNotes.size() == 2, "the notes outside the replacement are protected");
    check(findNote(composition.protectedNotes, 60) != nullptr, "the note crossing the left edge is protected");
    check(composition.removedNotes.size() == 2, "the two contained notes are replaced");
    check(composition.insertedNotes.size() == 2, "the two candidate notes are inserted");
    check(composition.boundaryConflicts.empty(), "there is no boundary conflict");

    // Preview must not publish or commit anything.
    manager->setRegionRetryPreview(true);
    check(manager->isRegionRetryPreviewCandidate(), "candidate preview is on");
    manager->setRegionRetryPreview(false);
    check(!manager->isRegionRetryPreviewCandidate(), "candidate preview is off");
    check(findNote(manager->getNoteEventVector(), 64)->startTime == 1.500,
          "previewing leaves the accepted notes untouched");

    check(manager->acceptRegionRetry(false, &error), "the candidate is accepted: " + error);
    check(manager->getRegionRetryOperation() == TranscriptionManager::RetryOperation::TimingRefinement,
          "the accepted transaction stays a timing refinement");

    const std::vector<NoteEvent> accepted = manager->getNoteEventVector();
    check(accepted.size() == 4, "the accepted transcription still has four notes");

    const NoteEvent* moved = findNote(accepted, 64);
    check(moved != nullptr && std::abs(moved->startTime - TRUE_ONSET_SECONDS) < 1.0 / SAMPLE_RATE,
          "the late onset moved onto the true attack");
    check(moved != nullptr && moved->endTime == 1.900, "the moved note keeps its release");
    if (moved != nullptr) {
        check(moved->amplitude == FIXED_NOTE_AMPLITUDE && moved->program == PIANO,
              "the moved note keeps its amplitude and program");
    }

    const NoteEvent* protected_note = findNote(accepted, 60);
    check(protected_note != nullptr && protected_note->startTime == 0.900 && protected_note->endTime == 1.300,
          "the protected note is byte-identical");
    check(findNote(accepted, 62)->startTime == 0.200, "a note before the selection is untouched");
    check(findNote(accepted, 38)->startTime == 1.700, "the drum hit is untouched");

    // Provenance is read back from the state tree the session would be saved from.
    const juce::ValueTree state = manager->createStateTree();
    const juce::ValueTree retry_tree = state.getChildWithName(NnId::RegionRetryStateId);
    check(retry_tree.isValid(), "the accepted timing refinement saved a retry child");

    const auto provenance =
        RegionRetryState::Provenance::parse(retry_tree.getProperty(NnId::RegionRetryProvenanceId).toString().toStdString());
    check(provenance.has_value(), "the provenance parses");
    if (provenance.has_value()) {
        check(provenance->operation == "timing-onset", "the provenance records a timing refinement");
        check(provenance->device == "timing", "the provenance device is timing");
        check(provenance->modelSize.empty(), "no model size is recorded for a timing refinement");
        check(provenance->algorithmVersion == TimingRefinement::CURRENT_ALGORITHM_VERSION,
              "the algorithm version is recorded");
        check(provenance->maxDisplacementSeconds == TimingRefinement::DEFAULT_MAX_DISPLACEMENT_SECONDS,
              "the displacement cap is recorded");
        check(provenance->minConfidence == TimingRefinement::DEFAULT_MIN_CONFIDENCE,
              "the confidence floor is recorded");
        check(provenance->timingChangedCount == 1, "the moved-onset count is recorded");
    }

    // Save/restore into a second processor: the accepted notes and the undo level come back.
    // createStateTree returns the TRANSCRIPTION node itself, so it is wrapped in a full-state root,
    // exactly as the host saves it.
    juce::ValueTree saved_full(NnId::FullStateId);
    saved_full.appendChild(manager->createStateTree(), nullptr);

    NeuralNoteAudioProcessor restored_processor;
    loadAndPopulate(restored_processor, audio);
    restored_processor.getTranscriptionManager()->restoreFromStateTree(saved_full);

    const std::vector<NoteEvent> restored = restored_processor.getTranscriptionManager()->getNoteEventVector();
    check(restored.size() == 4 && std::abs(findNote(restored, 64)->startTime - TRUE_ONSET_SECONDS) < 1.0 / SAMPLE_RATE,
          "the restored session keeps the refined onset");
    check(restored_processor.getTranscriptionManager()->canUndoRegionRetry(),
          "the restored session keeps its undo level");

    // Export the accepted arrangement and verify timing, channels and preservation.
    const juce::File midi_file =
        juce::File::getSpecialLocation(juce::File::tempDirectory).getNonexistentChildFile("nn_timing_export", ".mid", false);
    MidiFileWriter writer;
    check(writer.writeMidiFile(accepted, midi_file, 120.0, 0.0, MidiOverflowMode::ReuseChannels),
          "the accepted arrangement exports to MIDI");

    const std::map<int, MidiNote> midi = readMidiNotes(midi_file);
    check(midi.size() == 4, "all four notes are exported");

    const auto moved_it = midi.find(64);
    check(moved_it != midi.end()
              && std::abs(moved_it->second.startTicks - expectedTicks(TRUE_ONSET_SECONDS, 120.0)) <= 1.0,
          "the exported onset is within one tick of the true attack");

    const auto protected_it = midi.find(60);
    check(protected_it != midi.end()
              && std::abs(protected_it->second.startTicks - expectedTicks(0.900, 120.0)) <= 1.0
              && std::abs(protected_it->second.endTicks - expectedTicks(1.300, 120.0)) <= 1.0,
          "the protected note keeps its onset and release within one tick");

    const auto drum_it = midi.find(38);
    check(drum_it != midi.end() && drum_it->second.channel == 10, "the drum hit stays on the GM drum channel");

    if (moved_it != midi.end()) {
        check(moved_it->second.channel >= 1 && moved_it->second.channel != 10,
              "a melodic note stays off the drum channel");
    }

    // Undo restores the pre-refinement result exactly.
    check(manager->canUndoRegionRetry(), "the accepted refinement offers one undo level");
    check(manager->undoRegionRetry(&error), "the refinement undoes: " + error);
    const std::vector<NoteEvent> undone = manager->getNoteEventVector();
    check(findNote(undone, 64)->startTime == 1.500, "undo restores the original onset");
    check(!manager->canUndoRegionRetry(), "undo consumes the one level");

    midi_file.deleteFile();
    audio.deleteFile();
}

void testTimingRefinementCancelAndReject()
{
    const juce::File audio = writeMonoWav("nn_timing_cancel.wav", makeStepAudio(TRUE_ONSET_SECONDS));

    NeuralNoteAudioProcessor processor;
    loadAndPopulate(processor, audio);

    TranscriptionManager* manager = processor.getTranscriptionManager();
    std::string error;

    const std::vector<NoteEvent> baseline = manager->getNoteEventVector();

    // Cancel while reviewing: the accepted notes are untouched and the transaction closes.
    check(manager->startTimingRefinement({1.0, 2.0}, RegionRetry::DEFAULT_CONTEXT_SECONDS, enabledParameters(), &error),
          "the timing refinement starts for cancel: " + error);
    check(waitForReviewing(*manager), "the refinement reaches review before cancelling");
    manager->cancelRegionRetry();
    check(!manager->isRegionRetryActive(), "cancelling ends the transaction");
    check(manager->getNoteEventVector().size() == baseline.size()
              && findNote(manager->getNoteEventVector(), 64)->startTime == 1.500,
          "cancelling leaves the accepted notes untouched");
    check(!manager->canUndoRegionRetry(), "cancelling creates no undo level");

    // Reject while reviewing: same outcome.
    check(manager->startTimingRefinement({1.0, 2.0}, RegionRetry::DEFAULT_CONTEXT_SECONDS, enabledParameters(), &error),
          "the timing refinement starts for reject: " + error);
    check(waitForReviewing(*manager), "the refinement reaches review before rejecting");
    manager->rejectRegionRetry();
    check(!manager->isRegionRetryActive(), "rejecting ends the transaction");
    check(findNote(manager->getNoteEventVector(), 64)->startTime == 1.500,
          "rejecting leaves the accepted notes untouched");

    audio.deleteFile();
}

/** Regression for the crop-origin failure: a sustained baseline note crossing the crop start keeps
    a negative crop-local onset, and the refinement must treat it as context and not reject the
    whole attempt. The audio is constant 0.5 over the crossing note, then silence, then a step at
    2.450 that the eligible note's late claimed onset (2.500) can move onto. Selection [2.0, 3.0]
    with 1 s context puts the crop origin at 1.0, so the crossing note [0.900, 2.200] lands at
    [-0.1, 1.2] in crop-local time. */
void testTimingRefinementCrossesCropStart()
{
    const juce::File audio = writeMonoWav("nn_timing_crop_start.wav", [] {
        std::vector<float> samples(static_cast<std::size_t>(std::llround(SAMPLE_RATE * AUDIO_SECONDS)), 0.0f);
        fillConstant(samples, 0.0, 2.2, 0.5f);
        fillConstant(samples, 2.45, AUDIO_SECONDS, 0.6f);
        return samples;
    }());

    NeuralNoteAudioProcessor processor;
    loadAndPopulateWith(processor, audio, "[[0.900000,2.200000,60,0],[2.500000,2.800000,64,0]]");

    TranscriptionManager* manager = processor.getTranscriptionManager();
    std::string error;

    const std::vector<NoteEvent> baseline = manager->getNoteEventVector();
    check(baseline.size() == 2, "the restored transcription has the crossing and eligible notes");

    check(manager->startTimingRefinement({2.0, 3.0}, 1.0, enabledParameters(), &error),
          "the timing refinement starts with a crossed crop origin: " + error);

    check(waitForReviewing(*manager), "the refinement reaches review with a crossed crop origin: " + error);

    const TimingRefinement::Proposal& proposal = manager->getTimingRefinementProposal();
    check(proposal.eligibleCount == 1, "only the contained note is eligible");
    check(proposal.changedCount == 1, "the late onset moved despite the crossing context note");
    check(proposal.abstainedCount == 0, "nothing abstained");
    check(proposal.notes.size() == 2, "the crossing context note stays in the proposal");
    check(proposal.notes[0].startTime < 0.0, "the crossing note keeps its negative local start");

    const RegionRetry::Composition& composition = manager->getRegionRetryComposition();
    check(composition.valid, "the crossed candidate composes: " + composition.error);
    check(composition.protectedNotes.size() == 1, "only the crossing note is protected");
    check(findNote(composition.protectedNotes, 60) != nullptr, "the crossing note is the protected one");
    check(composition.removedNotes.size() == 1 && composition.insertedNotes.size() == 1,
          "the contained note is replaced");
    check(composition.contextOnlyNotes.size() == 1,
          "the crossed candidate's copy of the crossing note is diagnostic only");
    check(composition.boundaryConflicts.empty(), "there is no boundary conflict across the origin");

    check(manager->acceptRegionRetry(false, &error), "the candidate is accepted: " + error);

    const std::vector<NoteEvent> accepted = manager->getNoteEventVector();
    check(accepted.size() == 2, "the accepted transcription still has two notes");

    const NoteEvent* moved = findNote(accepted, 64);
    check(moved != nullptr && std::abs(moved->startTime - 2.450) < 1.0 / SAMPLE_RATE,
          "the late onset moved onto the true attack across the origin");
    check(moved != nullptr && moved->endTime == 2.800, "the moved note keeps its release");

    const NoteEvent* crossing = findNote(accepted, 60);
    check(crossing != nullptr && crossing->startTime == 0.900 && crossing->endTime == 2.200,
          "the crossing note keeps its exact original source-time values");

    check(manager->undoRegionRetry(&error), "the accepted refinement offers undo: " + error);
    const std::vector<NoteEvent> undone = manager->getNoteEventVector();
    check(findNote(undone, 60)->startTime == 0.900 && findNote(undone, 60)->endTime == 2.200
              && findNote(undone, 64)->startTime == 2.500,
          "undo restores the exact baseline");

    audio.deleteFile();
}

void testTimingRefinementNoteEndsExactlyAtCropStart()
{
    const juce::File audio = writeMonoWav(
        "nn_timing_ends_at_crop_start.wav",
        makeStepAudio(2.45));

    NeuralNoteAudioProcessor processor;
    loadAndPopulateWith(
        processor,
        audio,
        "[[0.500000,1.000000,60,0],[2.500000,2.800000,64,0]]");

    TranscriptionManager* manager = processor.getTranscriptionManager();
    const std::vector<NoteEvent> baseline = manager->getNoteEventVector();
    check(baseline.size() == 2, "the baseline contains both notes");

    std::string error;

    // Selection [2,3] with 1 s context gives a crop origin of 1.
    // The earlier note ends exactly there and must stay outside analysis.
    const bool started = manager->startTimingRefinement(
        {2.0, 3.0}, 1.0, enabledParameters(), &error);
    check(started, "timing refinement starts: " + error);

    const bool reviewing = started && waitForReviewing(*manager);
    check(reviewing,
          "timing reaches review when a note ends at the crop origin: "
              + manager->getRegionRetryController().getError());

    if (!reviewing) {
        audio.deleteFile();
        return;
    }

    const TimingRefinement::Proposal& proposal =
        manager->getTimingRefinementProposal();

    check(proposal.notes.size() == 1,
          "the note ending at the crop origin is excluded from analysis");
    check(proposal.eligibleCount == 1 && proposal.changedCount == 1,
          "only the eligible late onset is corrected");

    const bool accepted = manager->acceptRegionRetry(false, &error);
    check(accepted, "the timing candidate is accepted: " + error);

    if (!accepted) {
        audio.deleteFile();
        return;
    }

    const std::vector<NoteEvent> result = manager->getNoteEventVector();
    check(result.size() == baseline.size(), "accept preserves note count");

    const NoteEvent* earlier = findNote(result, 60);
    check(earlier != nullptr
              && earlier->startTime == 0.500
              && earlier->endTime == 1.000,
          "the earlier note retains its exact source-time boundaries");

    const NoteEvent* moved = findNote(result, 64);
    check(moved != nullptr
              && std::abs(moved->startTime - 2.450) < 1.0 / SAMPLE_RATE
              && moved->endTime == 2.800,
          "the eligible onset moves to the attack without changing release");

    check(manager->undoRegionRetry(&error),
          "the accepted correction can be undone: " + error);

    const std::vector<NoteEvent> undone = manager->getNoteEventVector();
    check(undone.size() == baseline.size(), "undo restores note count");

    for (std::size_t i = 0; i < std::min(undone.size(), baseline.size()); ++i) {
        const NoteEvent& actual = undone[i];
        const NoteEvent& expected = baseline[i];
        check(actual.startTime == expected.startTime
                  && actual.endTime == expected.endTime
                  && actual.pitch == expected.pitch
                  && actual.program == expected.program
                  && actual.amplitude == expected.amplitude,
              "undo restores every original note field exactly");
    }

    audio.deleteFile();
}

void testScopedRegionRetryTransaction()
{
    const juce::File audio = writeMonoWav("nn_scoped_retry_transaction.wav", makeStepAudio(0.5));

    NeuralNoteAudioProcessor processor;
    loadAndPopulateWith(processor,
                        audio,
                        "[[0.600000,0.900000,60,0],[0.900000,1.200000,40,33],"
                        "[1.500000,1.700000,38,128],[0.100000,0.300000,62,0]]");

    TranscriptionManager* manager = processor.getTranscriptionManager();
    auto* source = processor.getSourceAudioManager();
    std::string error;

    const std::vector<NoteEvent> baseline = manager->getNoteEventVector();
    check(baseline.size() == 4, "the scoped baseline has four notes");
    check(!manager->canUndoRegionRetry(), "the scoped baseline has no undo level");

    const auto scope = RegionRetry::ReplacementScope::selected(
        {msl::InstrumentGroup::AcousticPiano, msl::InstrumentGroup::ElectricBass});
    check(scope.has_value(), "the scoped retry has a valid replacement subset");

    const RegionRetry::CropPlan crop =
        RegionRetry::planCrop({0.5, 2.0},
                              RegionRetry::DEFAULT_CONTEXT_SECONDS,
                              TRANSCRIPTION_SAMPLE_RATE,
                              source->getNumSamplesDownAcquired());
    check(crop.valid, "the scoped retry crop is valid: " + crop.error);

    RegionRetryController& controller = manager->getRegionRetryController();
    controller.setRunner(
        [](const RegionRetry::CropPlan&,
           const InstrumentPresetSettings::Settings&,
           const std::vector<msl::InstrumentGroup>&,
           const std::atomic<bool>&,
           std::vector<NoteEvent>& outNotes,
           std::string&) {
            // Crop-local candidate: the bass keeps its replacement, the piano receives no note.
            outNotes = {makeNote(0.9, 1.2, 40, BASS)};
            return RegionRetryController::RunStatus::Succeeded;
        });

    check(controller.start(crop,
                           {},
                           {msl::InstrumentGroup::AcousticPiano, msl::InstrumentGroup::ElectricBass},
                           *scope,
                           "",
                           0,
                           source->getSourceGeneration(),
                           &error),
          "the scoped retry starts through the injected runner: " + error);

    const bool reviewing = waitForReviewing(*manager);
    check(reviewing, "the scoped candidate reaches review");

    if (!reviewing) {
        audio.deleteFile();
        return;
    }

    const RegionRetry::Composition& composition = manager->getRegionRetryComposition();
    check(composition.valid, "the scoped candidate composes: " + composition.error);
    check(composition.requiresEmptyRemovalConfirmation,
          "the scoped candidate asks for the per-group empty-removal confirmation");
    check(composition.removedNotes.size() == 2 && composition.insertedNotes.size() == 1,
          "the composition removes piano and bass and inserts the bass replacement");

    const auto* piano_report = findScopeReport(composition.scopeGroupReports,
                                               msl::instrumentGroupFor(PIANO));
    const auto* bass_report = findScopeReport(composition.scopeGroupReports,
                                              msl::instrumentGroupFor(BASS));
    check(piano_report != nullptr && piano_report->wouldEmpty,
          "the piano report asks for the confirmation");
    check(bass_report != nullptr && !bass_report->wouldEmpty,
          "the repopulated bass does not ask for the confirmation");

    check(!manager->acceptRegionRetry(false, &error),
          "unconfirmed acceptance is refused for the emptied piano");
    check(error.find("Piano") != std::string::npos,
          "the refusal names the emptied piano");
    check(error.find("Bass") == std::string::npos,
          "the refusal does not name the retained bass");
    check(error.find("every note in the selection") == std::string::npos,
          "the scoped refusal does not claim the whole selection is empty");
    check(sameNoteFields(manager->getNoteEventVector(), baseline),
          "the unconfirmed refusal leaves the accepted notes unchanged");

    check(manager->acceptRegionRetry(true, &error),
          "the confirmed scoped acceptance succeeds: " + error);

    const std::vector<NoteEvent> accepted = manager->getNoteEventVector();
    check(accepted.size() == 3, "the accepted scoped result keeps the protected material");
    check(findNote(accepted, 60) == nullptr, "the emptied piano is gone");
    check(findNote(accepted, 40) != nullptr && findNote(accepted, 40)->program == BASS,
          "the bass keeps its replacement");
    check(findNote(accepted, 38) != nullptr
              && findNote(accepted, 38)->startTime == 1.500
              && findNote(accepted, 38)->endTime == 1.700
              && findNote(accepted, 38)->program == DRUMS,
          "the out-of-scope drums stay byte-identical");
    check(findNote(accepted, 62) != nullptr
              && findNote(accepted, 62)->startTime == 0.100
              && findNote(accepted, 62)->endTime == 0.300,
          "the note before the selection stays byte-identical");

    check(manager->undoRegionRetry(&error),
          "the accepted scoped retry can be undone: " + error);
    check(sameNoteFields(manager->getNoteEventVector(), baseline),
          "undo restores every baseline note field exactly");

    audio.deleteFile();
}

void testDynamicsRejectsInvalidRequests()
{
    NeuralNoteAudioProcessor processor;
    processor.prepareToPlay(48000.0, 512);

    TranscriptionManager* manager = processor.getTranscriptionManager();
    std::string error;

    const juce::File audio = writeMonoWav("nn_dynamics_precondition.wav", makeDynamicsAudio());
    processor.getSourceAudioManager()->onFileDrop(audio);
    check(processor.getState() == AudioLoaded, "a dropped file lands in AudioLoaded");

    DynamicsEstimator::Settings settings;

    check(!manager->startDynamics({1.0, 2.0}, settings, &error),
          "dynamics is refused before a finished transcription");
    check(!error.empty(), "the refusal explains why");

    manager->restoreFromStateTree(finishedTranscriptionState());
    check(processor.getState() == PopulatedAudioAndMidiRegions, "the project is populated");

    DynamicsEstimator::Settings bad_strength;
    bad_strength.strength = 1.5;
    check(!manager->startDynamics({1.0, 2.0}, bad_strength, &error),
          "an out-of-range strength is refused");
    check(!error.empty(), "the strength refusal explains why");

    DynamicsEstimator::Settings bad_bounds;
    bad_bounds.minVelocity = 100;
    bad_bounds.maxVelocity = 40;
    check(!manager->startDynamics({1.0, 2.0}, bad_bounds, &error),
          "a minimum above the maximum is refused");

    audio.deleteFile();
}

void testDynamicsTransaction()
{
    const juce::File audio = writeMonoWav("nn_dynamics_transaction.wav", makeDynamicsAudio());

    NeuralNoteAudioProcessor processor;
    loadAndPopulate(processor, audio);

    TranscriptionManager* manager = processor.getTranscriptionManager();
    std::string error;

    check(manager->getNoteEventVector().size() == 4, "the restored transcription has four notes");

    DynamicsEstimator::Settings settings;
    check(manager->startDynamics({1.0, 2.0}, settings, &error),
          "the dynamics estimate starts: " + error);

    check(waitForReviewing(*manager), "the dynamics estimate reaches review");
    check(manager->getRegionRetryOperation() == TranscriptionManager::RetryOperation::Dynamics,
          "the operation is recorded as dynamics");

    const DynamicsEstimator::Result& result = manager->getDynamicsResult();
    check(result.valid, "the estimate is valid");
    check(result.estimatedCount == 1, "exactly one velocity is estimated");
    check(result.unchangedCount == 2, "the two notes outside the selection are unchanged");
    check(result.unsupportedCount == 1, "the drum hit is unsupported");
    check(result.notes.size() == 4, "an estimate never changes the note count");

    const RegionRetry::Composition& composition = manager->getRegionRetryComposition();
    check(composition.valid, "the reviewed candidate composes: " + composition.error);
    // Every baseline note the candidate does not replace is protected: the note crossing the left
    // edge, and the one wholly before the selection. The two contained notes are replaced.
    check(composition.protectedNotes.size() == 2, "the notes outside the selection are protected");
    check(findNote(composition.protectedNotes, 60) != nullptr, "the note crossing the left edge is protected");
    check(composition.removedNotes.size() == 2, "the two contained notes are replaced");
    check(composition.insertedNotes.size() == 2, "the two candidate notes are inserted");
    check(composition.contextOnlyNotes.empty(), "no candidate note falls outside the selection");
    check(composition.boundaryConflicts.empty(), "there is no boundary conflict");
    check(!composition.requiresEmptyRemovalConfirmation, "the candidate keeps the selection non-empty");

    // Preview must not commit.
    manager->setRegionRetryPreview(true);
    check(manager->isRegionRetryPreviewCandidate(), "candidate preview is on");
    manager->setRegionRetryPreview(false);
    check(!manager->isRegionRetryPreviewCandidate(), "candidate preview is off");
    check(std::abs(findNote(manager->getNoteEventVector(), 64)->amplitude - FIXED_NOTE_AMPLITUDE) < 1e-9,
          "previewing leaves the accepted velocities untouched");

    check(manager->acceptRegionRetry(false, &error), "the dynamics candidate is accepted: " + error);
    check(manager->getRegionRetryOperation() == TranscriptionManager::RetryOperation::Dynamics,
          "the accepted transaction stays a dynamics estimate");

    const std::vector<NoteEvent> accepted = manager->getNoteEventVector();
    check(accepted.size() == 4, "the accepted transcription still has four notes");

    const double loud_velocity = 120.0 / 127.0;
    const NoteEvent* loud = findNote(accepted, 64);
    check(loud != nullptr && std::abs(loud->amplitude - loud_velocity) < 1e-9,
          "the loudest note takes the top of the velocity range");
    if (loud != nullptr) {
        check(loud->startTime == 1.500 && loud->endTime == 1.900 && loud->program == PIANO,
              "the estimated note keeps its timing and program");
    }

    const NoteEvent* protected_note = findNote(accepted, 60);
    check(protected_note != nullptr && std::abs(protected_note->amplitude - FIXED_NOTE_AMPLITUDE) < 1e-9
              && protected_note->startTime == 0.900 && protected_note->endTime == 1.300,
          "the protected note keeps its amplitude and timing byte-identically");
    check(std::abs(findNote(accepted, 62)->amplitude - FIXED_NOTE_AMPLITUDE) < 1e-9,
          "a note before the selection keeps its velocity");
    check(std::abs(findNote(accepted, 38)->amplitude - FIXED_NOTE_AMPLITUDE) < 1e-9,
          "the drum hit keeps its velocity");

    // Provenance is read back from the state tree the session would be saved from.
    const juce::ValueTree state = manager->createStateTree();
    const juce::ValueTree retry_tree = state.getChildWithName(NnId::RegionRetryStateId);
    check(retry_tree.isValid(), "the accepted dynamics estimate saved a retry child");

    const auto provenance =
        RegionRetryState::Provenance::parse(retry_tree.getProperty(NnId::RegionRetryProvenanceId).toString().toStdString());
    check(provenance.has_value(), "the provenance parses");
    if (provenance.has_value()) {
        check(provenance->operation == "dynamics", "the provenance records a dynamics estimate");
        check(provenance->device == "dynamics", "the provenance device is dynamics");
        check(provenance->modelSize.empty(), "no model size is recorded for a dynamics estimate");
        check(provenance->estimatorVersion == DynamicsEstimator::ESTIMATOR_VERSION,
              "the estimator version is recorded");
        check(provenance->strength == 1.0, "the strength is recorded");
        check(provenance->minVelocity == 20 && provenance->maxVelocity == 120,
              "the velocity bounds are recorded");
        check(provenance->estimatedCount == 1, "the estimated count is recorded");
        check(provenance->unchangedCount == 2, "the unchanged count is recorded");
        check(provenance->unsupportedCount == 1, "the unsupported count is recorded");
    }

    // Save/restore into a second processor: the exact velocities and the undo level come back.
    juce::ValueTree saved_full(NnId::FullStateId);
    saved_full.appendChild(manager->createStateTree(), nullptr);

    NeuralNoteAudioProcessor restored_processor;
    loadAndPopulate(restored_processor, audio);
    restored_processor.getTranscriptionManager()->restoreFromStateTree(saved_full);

    const std::vector<NoteEvent> restored = restored_processor.getTranscriptionManager()->getNoteEventVector();
    check(restored.size() == 4 && std::abs(findNote(restored, 64)->amplitude - loud_velocity) < 1e-6,
          "the restored session keeps the estimated velocity");
    check(restored_processor.getTranscriptionManager()->canUndoRegionRetry(),
          "the restored session keeps its undo level");

    // Export the accepted arrangement and verify the velocity survives to MIDI.
    const juce::File midi_file = juce::File::getSpecialLocation(juce::File::tempDirectory)
                                     .getNonexistentChildFile("nn_dynamics_export", ".mid", false);
    MidiFileWriter writer;
    check(writer.writeMidiFile(accepted, midi_file, 120.0, 0.0, MidiOverflowMode::ReuseChannels),
          "the accepted arrangement exports to MIDI");

    const std::map<int, MidiNote> midi = readMidiNotes(midi_file);
    check(midi.size() == 4, "all four notes are exported");

    const auto loud_it = midi.find(64);
    check(loud_it != midi.end()
              && std::abs(loud_it->second.velocity - static_cast<float>(loud_velocity)) <= 1.0f / 127.0f,
          "the exported velocity matches the estimate");

    const auto drum_it = midi.find(38);
    check(drum_it != midi.end() && drum_it->second.channel == 10, "the drum hit stays on the GM drum channel");

    // Undo restores the pre-estimate result exactly.
    check(manager->canUndoRegionRetry(), "the accepted estimate offers one undo level");
    check(manager->undoRegionRetry(&error), "the dynamics estimate undoes: " + error);
    check(std::abs(findNote(manager->getNoteEventVector(), 64)->amplitude - FIXED_NOTE_AMPLITUDE) < 1e-9,
          "undo restores the original velocities");
    check(!manager->canUndoRegionRetry(), "undo consumes the one level");

    midi_file.deleteFile();
    audio.deleteFile();
}

void testDynamicsCancelAndReject()
{
    const juce::File audio = writeMonoWav("nn_dynamics_cancel.wav", makeDynamicsAudio());

    NeuralNoteAudioProcessor processor;
    loadAndPopulate(processor, audio);

    TranscriptionManager* manager = processor.getTranscriptionManager();
    std::string error;

    const std::vector<NoteEvent> baseline = manager->getNoteEventVector();

    // Cancel while reviewing: the accepted notes are untouched and the transaction closes.
    DynamicsEstimator::Settings settings;
    check(manager->startDynamics({1.0, 2.0}, settings, &error), "the dynamics estimate starts for cancel: " + error);
    check(waitForReviewing(*manager), "the estimate reaches review before cancelling");
    manager->cancelRegionRetry();
    check(!manager->isRegionRetryActive(), "cancelling ends the transaction");
    check(manager->getNoteEventVector().size() == baseline.size()
              && std::abs(findNote(manager->getNoteEventVector(), 64)->amplitude - FIXED_NOTE_AMPLITUDE) < 1e-9,
          "cancelling leaves the accepted velocities untouched");
    check(!manager->canUndoRegionRetry(), "cancelling creates no undo level");

    // Reject while reviewing: same outcome.
    check(manager->startDynamics({1.0, 2.0}, settings, &error), "the dynamics estimate starts for reject: " + error);
    check(waitForReviewing(*manager), "the estimate reaches review before rejecting");
    manager->rejectRegionRetry();
    check(!manager->isRegionRetryActive(), "rejecting ends the transaction");
    check(std::abs(findNote(manager->getNoteEventVector(), 64)->amplitude - FIXED_NOTE_AMPLITUDE) < 1e-9,
          "rejecting leaves the accepted velocities untouched");

    audio.deleteFile();
}

// 5D -- a synthetic full mix through the whole product flow. The estimator never separates sources,
// so the test asks only for preservation and honest abstention: the standalone contained note takes
// a velocity, the piano/guitar overlap and the drum keep theirs, and protected/outside notes are
// byte-identical through accept, export and reopen.
void testDynamicsFullMixTransaction()
{
    const juce::File audio = writeMonoWav("nn_dynamics_fullmix.wav", makeFullMixAudio());

    NeuralNoteAudioProcessor processor;
    loadAndPopulateWith(processor, audio, fullMixNotesJson());

    TranscriptionManager* manager = processor.getTranscriptionManager();
    std::string error;

    check(manager->getNoteEventVector().size() == 6, "the full mix restores six notes");

    DynamicsEstimator::Settings settings;
    check(manager->startDynamics({1.0, 2.0}, settings, &error), "the full-mix estimate starts: " + error);
    check(waitForReviewing(*manager), "the full-mix estimate reaches review");

    const DynamicsEstimator::Result& result = manager->getDynamicsResult();
    check(result.valid, "the full-mix estimate is valid");
    check(result.estimatedCount == 1, "only the standalone contained note is estimated");
    check(result.unsupportedCount == 3, "the overlap pair and the drum are unsupported");
    check(result.unchangedCount == 2, "the protected and the pre-selection notes are unchanged");

    const RegionRetry::Composition& composition = manager->getRegionRetryComposition();
    check(composition.valid, "the full-mix candidate composes: " + composition.error);
    check(composition.protectedNotes.size() == 2, "the protected and pre-selection notes are protected");
    check(findNote(composition.protectedNotes, 60) != nullptr
              && findNote(composition.protectedNotes, 62) != nullptr,
          "the left-edge and pre-selection notes are protected");
    check(composition.removedNotes.size() == 4 && composition.insertedNotes.size() == 4,
          "the four contained notes are replaced by the four candidate notes");
    check(composition.contextOnlyNotes.empty() && composition.boundaryConflicts.empty(),
          "no candidate note falls outside the selection and there is no boundary conflict");

    check(manager->acceptRegionRetry(false, &error), "the full-mix candidate is accepted: " + error);

    const std::vector<NoteEvent> accepted = manager->getNoteEventVector();
    check(accepted.size() == 6, "the accepted full mix still has six notes");

    const NoteEvent* estimated = findNote(accepted, 64);
    check(estimated != nullptr && std::abs(estimated->amplitude - 120.0 / 127.0) < 1e-9,
          "the standalone note takes the top of the range");
    if (estimated != nullptr) {
        check(estimated->startTime == 1.250 && estimated->endTime == 1.550 && estimated->program == PIANO,
              "the estimated note keeps its timing and instrument");
    }

    for (const int quiet_pitch: {60, 62, 65, 67, 38}) {
        const NoteEvent* note = findNote(accepted, quiet_pitch);
        check(note != nullptr && std::abs(note->amplitude - FIXED_NOTE_AMPLITUDE) < 1e-9,
              "an abstained or protected note keeps its velocity (pitch " + std::to_string(quiet_pitch) + ")");
    }

    const NoteEvent* protected_note = findNote(accepted, 62);
    check(protected_note != nullptr && protected_note->startTime == 0.900 && protected_note->endTime == 1.200,
          "the left-edge note is byte-identical");
    check(findNote(accepted, 67)->program == GUITAR, "the guitar part keeps its instrument");

    // Export: only the estimated velocity changes; the drum stays on the GM channel.
    const juce::File midi_file = juce::File::getSpecialLocation(juce::File::tempDirectory)
                                     .getNonexistentChildFile("nn_fullmix_export", ".mid", false);
    MidiFileWriter writer;
    check(writer.writeMidiFile(accepted, midi_file, 120.0, 0.0, MidiOverflowMode::ReuseChannels),
          "the full-mix arrangement exports to MIDI");

    const std::map<int, MidiNote> midi = readMidiNotes(midi_file);
    const auto estimated_it = midi.find(64);
    check(estimated_it != midi.end()
              && std::abs(estimated_it->second.velocity - static_cast<float>(120.0 / 127.0)) <= 1.0f / 127.0f,
          "the exported estimate matches");
    const auto drum_it = midi.find(38);
    check(drum_it != midi.end() && drum_it->second.channel == 10, "the drum stays on the GM drum channel");

    check(manager->canUndoRegionRetry(), "the accepted full-mix estimate offers one undo level");
    check(manager->undoRegionRetry(&error), "the full-mix estimate undoes: " + error);
    check(std::abs(findNote(manager->getNoteEventVector(), 64)->amplitude - FIXED_NOTE_AMPLITUDE) < 1e-9,
          "undo restores the full mix exactly");

    midi_file.deleteFile();
    audio.deleteFile();
}

// 5E -- Phase 4 timing and Phase 5 dynamics composed through the real accepted transaction. The
// combined audio carries both a movable attack and a two-cluster loudness spread, so each order of
// operations is exercised with a real result, and undo must retain the earlier operation.
void testTimingThenDynamicsComposition()
{
    const juce::File audio = writeMonoWav("nn_combo_timing_then_dynamics.wav", makeCombinedAudio());

    NeuralNoteAudioProcessor processor;
    loadAndPopulate(processor, audio);

    TranscriptionManager* manager = processor.getTranscriptionManager();
    std::string error;

    check(manager->startTimingRefinement({1.0, 2.0}, RegionRetry::DEFAULT_CONTEXT_SECONDS, enabledParameters(), &error),
          "the timing refinement starts: " + error);
    check(waitForReviewing(*manager), "the timing refinement reaches review");
    check(manager->acceptRegionRetry(false, &error), "the timing refinement is accepted: " + error);
    check(std::abs(findNote(manager->getNoteEventVector(), 64)->startTime - TRUE_ONSET_SECONDS) < 1.0 / SAMPLE_RATE,
          "the late onset moved onto the true attack");

    DynamicsEstimator::Settings settings;
    check(manager->startDynamics({1.0, 2.0}, settings, &error), "the dynamics estimate starts after timing: " + error);
    check(waitForReviewing(*manager), "the dynamics estimate reaches review");
    check(!manager->startTimingRefinement({1.0, 2.0}, RegionRetry::DEFAULT_CONTEXT_SECONDS, enabledParameters(), &error),
          "a timing refinement cannot start while a candidate is being reviewed");
    check(manager->getDynamicsResult().estimatedCount == 1, "the isolated late note is the only estimate");
    check(manager->acceptRegionRetry(false, &error), "the dynamics estimate is accepted: " + error);

    const std::vector<NoteEvent> combined = manager->getNoteEventVector();
    check(combined.size() == 4, "the combined result still has four notes");

    const NoteEvent* late = findNote(combined, 64);
    check(late != nullptr && std::abs(late->startTime - TRUE_ONSET_SECONDS) < 1.0 / SAMPLE_RATE,
          "the accepted timing survives the later dynamics estimate");
    check(late != nullptr && std::abs(late->amplitude - 120.0 / 127.0) < 1e-9,
          "the later estimate changes the velocity");

    const NoteEvent* protected_note = findNote(combined, 60);
    check(protected_note != nullptr && std::abs(protected_note->amplitude - FIXED_NOTE_AMPLITUDE) < 1e-9
              && protected_note->startTime == 0.900,
          "the protected note keeps its velocity and timing");
    check(std::abs(findNote(combined, 62)->amplitude - FIXED_NOTE_AMPLITUDE) < 1e-9
              && std::abs(findNote(combined, 38)->amplitude - FIXED_NOTE_AMPLITUDE) < 1e-9,
          "the pre-selection note and the drum keep their velocities");

    // Save/reopen keeps both operations; reopening never re-applies dynamics.
    juce::ValueTree saved_full(NnId::FullStateId);
    saved_full.appendChild(manager->createStateTree(), nullptr);

    NeuralNoteAudioProcessor restored_processor;
    loadAndPopulate(restored_processor, audio);
    restored_processor.getTranscriptionManager()->restoreFromStateTree(saved_full);

    const std::vector<NoteEvent> restored = restored_processor.getTranscriptionManager()->getNoteEventVector();
    check(restored.size() == 4 && std::abs(findNote(restored, 64)->startTime - TRUE_ONSET_SECONDS) < 1e-6
              && std::abs(findNote(restored, 64)->amplitude - 120.0 / 127.0) < 1e-6,
          "save/reopen keeps both the refined onset and the estimated velocity");
    check(restored_processor.getTranscriptionManager()->canUndoRegionRetry(),
          "the restored session keeps its undo level");

    // Undo the estimate: the accepted timing stays.
    check(manager->undoRegionRetry(&error), "the estimate undoes: " + error);
    const NoteEvent* after_undo = findNote(manager->getNoteEventVector(), 64);
    check(after_undo != nullptr && std::abs(after_undo->amplitude - FIXED_NOTE_AMPLITUDE) < 1e-9,
          "undo restores the pre-estimate velocity");
    check(after_undo != nullptr && std::abs(after_undo->startTime - TRUE_ONSET_SECONDS) < 1.0 / SAMPLE_RATE,
          "undo keeps the accepted timing refinement");

    audio.deleteFile();
}

void testDynamicsThenTimingComposition()
{
    const juce::File audio = writeMonoWav("nn_combo_dynamics_then_timing.wav", makeCombinedAudio());

    NeuralNoteAudioProcessor processor;
    loadAndPopulate(processor, audio);

    TranscriptionManager* manager = processor.getTranscriptionManager();
    std::string error;

    DynamicsEstimator::Settings settings;
    check(manager->startDynamics({1.0, 2.0}, settings, &error), "the dynamics estimate starts: " + error);
    check(waitForReviewing(*manager), "the dynamics estimate reaches review");
    check(manager->acceptRegionRetry(false, &error), "the dynamics estimate is accepted: " + error);
    check(std::abs(findNote(manager->getNoteEventVector(), 64)->amplitude - 120.0 / 127.0) < 1e-9,
          "the estimate changes the velocity");

    check(manager->startTimingRefinement({1.0, 2.0}, RegionRetry::DEFAULT_CONTEXT_SECONDS, enabledParameters(), &error),
          "the timing refinement starts after dynamics: " + error);
    check(waitForReviewing(*manager), "the timing refinement reaches review");
    check(manager->acceptRegionRetry(false, &error), "the timing refinement is accepted: " + error);

    const std::vector<NoteEvent> combined = manager->getNoteEventVector();
    const NoteEvent* late = findNote(combined, 64);
    check(late != nullptr && std::abs(late->startTime - TRUE_ONSET_SECONDS) < 1.0 / SAMPLE_RATE,
          "the later timing refinement moves the onset");
    check(late != nullptr && std::abs(late->amplitude - 120.0 / 127.0) < 1e-9,
          "the later timing refinement keeps the estimated velocity");
    check(std::abs(findNote(combined, 60)->amplitude - FIXED_NOTE_AMPLITUDE) < 1e-9
              && std::abs(findNote(combined, 62)->amplitude - FIXED_NOTE_AMPLITUDE) < 1e-9
              && std::abs(findNote(combined, 38)->amplitude - FIXED_NOTE_AMPLITUDE) < 1e-9,
          "the protected, pre-selection and drum notes keep their velocities");

    // Save/reopen keeps the later timing refinement over the estimated velocity.
    juce::ValueTree saved_full(NnId::FullStateId);
    saved_full.appendChild(manager->createStateTree(), nullptr);

    NeuralNoteAudioProcessor restored_processor;
    loadAndPopulate(restored_processor, audio);
    restored_processor.getTranscriptionManager()->restoreFromStateTree(saved_full);

    const std::vector<NoteEvent> restored = restored_processor.getTranscriptionManager()->getNoteEventVector();
    check(restored.size() == 4 && std::abs(findNote(restored, 64)->startTime - TRUE_ONSET_SECONDS) < 1e-6
              && std::abs(findNote(restored, 64)->amplitude - 120.0 / 127.0) < 1e-6,
          "save/reopen keeps both the estimated velocity and the refined onset");

    // Undo the timing: the accepted estimate stays.
    check(manager->undoRegionRetry(&error), "the timing refinement undoes: " + error);
    const NoteEvent* after_undo = findNote(manager->getNoteEventVector(), 64);
    check(after_undo != nullptr && after_undo->startTime == 1.500, "undo restores the original onset");
    check(after_undo != nullptr && std::abs(after_undo->amplitude - 120.0 / 127.0) < 1e-9,
          "undo keeps the accepted estimated velocity");

    audio.deleteFile();
}

// ---------------------------------------------------------------------------------------------
// Phase 6 production adapter: the queue's real seam to load, conditioning, run, export and state.

BatchJob::Configuration makeBatchConfiguration(const juce::File& inDestination, const std::string& inBaseName)
{
    BatchJob::Configuration configuration;
    configuration.workflow = BatchJob::Workflow::Mixed;
    configuration.automatic = true;
    configuration.exportSettings.destinationDirectory = inDestination.getFullPathName().toStdString();
    configuration.exportSettings.baseName = inBaseName;
    configuration.exportSettings.useSourceTempo = true;
    return configuration;
}

juce::File batchOutDir()
{
    const juce::File dir = juce::File::getSpecialLocation(juce::File::tempDirectory).getChildFile("nn_batch_out");
    dir.createDirectory();
    return dir;
}

void testBatchAdapterInjectedRunExportsArrangement()
{
    NeuralNoteAudioProcessor processor;
    const juce::File audio = writeMonoWav("nn_batch_adapter.wav", makeStepAudio(TRUE_ONSET_SECONDS));
    check(audio != juce::File {}, "the batch adapter audio is written");

    BatchTranscriptionAdapter adapter(processor);
    adapter.setInferenceFunction(
        [](const BatchJob::Configuration&, const juce::File&, const BatchTranscriptionAdapter::CancelQuery&,
           std::vector<NoteEvent>& outNotes, std::string&) {
            outNotes = baselineNotes();
            return true;
        });

    const juce::File out_dir = batchOutDir();

    std::string error;
    check(adapter.loadSource(audio, &error), "the batch adapter loads the source: " + error);

    const BatchJob::Configuration configuration = makeBatchConfiguration(out_dir, "batch-mix");
    adapter.applyConfiguration(configuration);

    check(adapter.startTranscription(configuration, nullptr, &error), "the injected run starts: " + error);
    check(adapter.isFinished(), "the injected run finishes synchronously");
    check(!adapter.isTranscribing(), "a finished injected run is not transcribing");
    check(adapter.notes().size() == 4, "the injected arrangement has all four notes");
    check(!adapter.hasZeroNotes(), "an arrangement with notes is not empty");

    const juce::File midi = out_dir.getChildFile("batch-mix-out.mid");
    check(adapter.exportMidi(midi, &error), "the arrangement exports to MIDI: " + error);

    const auto summary = BatchOutputs::validateMidiFile(midi);
    check(summary.valid, "the exported arrangement is a valid MIDI file: " + summary.error);
    check(summary.noteCount == 4, "the exported arrangement carries every note");

    const juce::File state = out_dir.getChildFile("batch-mix-out.state.xml");
    check(adapter.writeStateFile(state, &error), "the arrangement state is written: " + error);
    check(state.existsAsFile() && state.getSize() > 0, "the state file is non-empty");

    // Save/reopen: the written state restores into a fresh processor over the same source.
    NeuralNoteAudioProcessor reopened;
    reopened.prepareToPlay(48000.0, 512);
    check(reopened.getSourceAudioManager()->onFileDrop(audio), "the reopened processor loads the same source");

    const auto xml = juce::XmlDocument::parse(state);
    check(xml != nullptr, "the state file parses as XML");

    if (xml != nullptr) {
        const juce::ValueTree root = juce::ValueTree::fromXml(*xml);
        reopened.getTranscriptionManager()->restoreFromStateTree(root);
        check(reopened.getState() == PopulatedAudioAndMidiRegions, "the saved arrangement repopulates a fresh processor");
        check(reopened.getTranscriptionManager()->getNoteEventVector().size() == 4,
              "the reopened arrangement keeps its notes");
    }

    audio.deleteFile();
    out_dir.deleteRecursively();
}

void testBatchAdapterInjectedCancellation()
{
    NeuralNoteAudioProcessor processor;
    const juce::File audio = writeMonoWav("nn_batch_cancel.wav", makeStepAudio(TRUE_ONSET_SECONDS));

    bool observed_cancel = false;
    BatchTranscriptionAdapter adapter(processor);
    adapter.setInferenceFunction(
        [&observed_cancel](const BatchJob::Configuration&, const juce::File&,
                           const BatchTranscriptionAdapter::CancelQuery& inCancelled, std::vector<NoteEvent>& outNotes,
                           std::string&) {
            observed_cancel = inCancelled != nullptr && inCancelled();
            outNotes = baselineNotes();
            return false; // an empty reason is a cancellation, not a failure
        });

    const juce::File out_dir = batchOutDir();

    std::string error;
    check(adapter.loadSource(audio, &error), "the cancelling adapter loads the source: " + error);
    adapter.applyConfiguration(makeBatchConfiguration(out_dir, "batch-cancel"));

    check(!adapter.startTranscription(makeBatchConfiguration(out_dir, "batch-cancel"), [] { return true; }, &error),
          "a cancelled injected run reports failure");
    check(error.empty(), "a cancellation is not reported as an error");
    check(observed_cancel, "the injected run sees the cancellation request");
    check(!adapter.isFinished(), "a cancelled run leaves the processor unpopulated");
    check(adapter.notes().empty(), "a cancelled run produces no notes");

    audio.deleteFile();
    out_dir.deleteRecursively();
}

void testBatchAdapterAppliesConditioningAndRange()
{
    NeuralNoteAudioProcessor processor;
    const juce::File audio = writeMonoWav("nn_batch_condition.wav", makeStepAudio(TRUE_ONSET_SECONDS));

    BatchTranscriptionAdapter adapter(processor);
    adapter.setInferenceFunction(
        [](const BatchJob::Configuration& inConfiguration, const juce::File&,
           const BatchTranscriptionAdapter::CancelQuery&, std::vector<NoteEvent>& outNotes, std::string&) {
            // Stands in for the model's conditioning: emit only the requested instruments.
            const bool piano = std::find(inConfiguration.groups.begin(), inConfiguration.groups.end(), PIANO)
                               != inConfiguration.groups.end();

            if (piano) {
                outNotes.push_back(makeNote(0.200, 0.500, 60, PIANO));
            }

            outNotes.push_back(makeNote(0.900, 1.300, 30, PIANO));
            outNotes.push_back(makeNote(1.500, 1.900, 72, GUITAR));
            return true;
        });

    const juce::File out_dir = batchOutDir();

    std::string error;
    check(adapter.loadSource(audio, &error), "the conditioning adapter loads the source: " + error);

    BatchJob::Configuration configuration = makeBatchConfiguration(out_dir, "batch-condition");
    configuration.automatic = false;
    configuration.groups = {PIANO};
    configuration.range.enabled = true;
    configuration.range.minPitch = 60;
    configuration.range.maxPitch = 64;
    adapter.applyConfiguration(configuration);

    const auto groups = InstrumentSelection::get(processor.getValueTree());
    check(groups.size() == 1 && static_cast<int>(groups.front()) == PIANO,
          "the frozen conditioning is written to the live state");
    const auto range = InstrumentPresetState::getRangeSettings(processor.getValueTree());
    check(range.enabled && range.minimum == 60 && range.maximum == 64,
          "the frozen melodic range is written to the live state");

    check(adapter.startTranscription(configuration, nullptr, &error), "the conditioned run starts: " + error);
    check(adapter.isFinished(), "the conditioned run finishes");

    // The range filter runs in post-processing, exactly as the Export button sees it: 60 survives
    // inside 60..64, 30 is below the range and 72 is above it.
    check(adapter.notes().size() == 1, "the melodic range crops the exported arrangement");
    check(!adapter.notes().empty() && adapter.notes().front().pitch == 60, "the surviving note is in range");
    const auto stateFile = out_dir.getChildFile("conditioned.state.xml");
    check(adapter.writeStateFile(stateFile, &error), "conditioned snapshot writes");
    const auto xml = juce::XmlDocument::parse(stateFile);
    check(xml != nullptr, "conditioned snapshot is XML");
    if (xml) {
        juce::MemoryBlock binary;
        juce::AudioProcessor::copyXmlToBinary(*xml, binary);
        NeuralNoteAudioProcessor reopened;
        reopened.setStateInformation(binary.getData(), static_cast<int>(binary.getSize()));
        const auto& reopenedNotes = reopened.getTranscriptionManager()->getNoteEventVector();
        check(reopenedNotes.size() == 1 && reopenedNotes[0].pitch == 60,
              "full processor restore retains source, frozen conditioning and range-filtered arrangement");
        check(InstrumentSelection::get(reopened.getValueTree()) == groups, "conditioning survives state-file restore");
    }

    audio.deleteFile();
    out_dir.deleteRecursively();
}

// ---------------------------------------------------------------------------------------------
// Phase 6 sequential scheduler: ordering, one-at-a-time ownership, pause/stop/cancel/retry and the
// durable queue. Every run goes through the production adapter with injected inference.

juce::File batchQueueDir(const juce::String& inName)
{
    const juce::File dir = batchOutDir().getChildFile(inName);
    dir.deleteRecursively();
    dir.createDirectory();
    return dir;
}

void pump(BatchQueueController& inController, int inTicks)
{
    for (int i = 0; i < inTicks; ++i) {
        inController.timerCallback();
    }
}

BatchJob::Job makeBatchQueueJob(const juce::File& inSource, const juce::File& inDestination, const std::string& inBaseName)
{
    BatchJob::Job job;
    job.source.path = inSource.getFullPathName().toStdString();
    job.configuration = makeBatchConfiguration(inDestination, inBaseName);
    return job;
}

void testBatchControllerSequentialRunAndManifest()
{
    NeuralNoteAudioProcessor processor;
    const juce::File dir = batchQueueDir("controller_seq");
    const juce::File queue_file = dir.getChildFile("queue.json");

    const juce::File audio_a = writeMonoWav("nn_batch_seq_a.wav", makeStepAudio(TRUE_ONSET_SECONDS));
    const juce::File audio_b = writeMonoWav("nn_batch_seq_b.wav", makeStepAudio(TRUE_ONSET_SECONDS));

    BatchQueueController controller(processor, queue_file);

    std::vector<std::string> run_order;
    bool overlap = false;

    controller.setInferenceFunction(
        [&controller, &run_order, &overlap](const BatchJob::Configuration& inConfiguration, const juce::File& inSource,
                                           const BatchTranscriptionAdapter::CancelQuery&, std::vector<NoteEvent>& outNotes,
                                           std::string&) {
            run_order.push_back(inSource.getFileName().toStdString());

            // No other job may be mid-flight while this one runs (matched by base name, since a
            // temp path can resolve differently to the fingerprint's canonical form). A job merely
            // sitting in Queued is not in flight.
            for (const BatchJob::Job& job: controller.document().jobs) {
                const bool in_flight = job.state == BatchJob::State::Loading || job.state == BatchJob::State::Transcribing
                                       || job.state == BatchJob::State::Proposing
                                       || job.state == BatchJob::State::Exporting;

                if (in_flight && job.configuration.exportSettings.baseName != inConfiguration.exportSettings.baseName) {
                    overlap = true;
                }
            }

            outNotes = baselineNotes();
            return true;
        });

    std::string error;
    check(controller.addJob(makeBatchQueueJob(audio_a, dir, "seq-one"), &error),
          "the first job is enqueued: " + error);
    check(controller.addJob(makeBatchQueueJob(audio_b, dir, "seq-two"), &error),
          "the second job is enqueued: " + error);
    check(controller.document().jobs.size() == 2, "the queue holds both jobs");

    const std::string first_id = controller.document().jobs[0].id;

    controller.startDispatch();
    pump(controller, 200);

    check(!overlap, "only one job owns the engine at a time");
    check(run_order.size() == 2, "every job ran exactly once");
    check(run_order.size() == 2 && run_order[0] == "nn_batch_seq_a.wav" && run_order[1] == "nn_batch_seq_b.wav",
          "jobs ran in queue order");
    check(controller.dispatch() == BatchQueueStore::Dispatch::Idle, "dispatch stops when the queue runs dry");
    check(!controller.ownsEngine(), "no job owns the engine once the queue drained");

    for (const BatchJob::Job& job: controller.document().jobs) {
        check(job.state == BatchJob::State::Completed, "the job completed");
        check(job.artifacts.completed, "a completed job has a completed artifact set");

        const juce::File midi = dir.getChildFile(juce::String(job.artifacts.baseMidiName));
        const auto summary = BatchOutputs::validateMidiFile(midi);
        check(summary.valid, "the queued MIDI is a valid complete arrangement: " + summary.error);
        check(summary.noteCount == 4, "the queued MIDI carries every note");

        const juce::File manifest_file = dir.getChildFile(BatchOutputs::manifestNameFor(job.artifacts.baseMidiName));
        std::string manifest_error;
        const auto manifest = BatchOutputs::readManifest(manifest_file, &manifest_error);
        check(manifest.has_value(), "the completion manifest is readable: " + manifest_error);
        if (manifest.has_value()) {
            check(manifest->jobId == job.id, "the manifest names its job");
            check(manifest->attemptId == job.attemptId, "the manifest names its attempt");
            check(manifest->baseMidiDigest == job.artifacts.baseMidiDigest, "the manifest digest matches the artifact");
            const auto settings = juce::JSON::parse(juce::String(manifest->configurationJson));
            check(settings.isObject() && settings["fingerprint"].toString().toStdString() == job.configuration.fingerprint(),
                  "completion manifest retains frozen per-file settings independently of queue checkpoint");
        }
    }

    // The durable queue round-trips, and restoring never auto-dispatches.
    BatchQueueController reopened(processor, queue_file);
    check(reopened.document().jobs.size() == 2, "the queue persisted both jobs");
    check(reopened.dispatch() == BatchQueueStore::Dispatch::Idle, "a restored queue is idle");
    check(reopened.findJob(first_id) != nullptr && reopened.findJob(first_id)->state == BatchJob::State::Completed,
          "a completed job survives restore as completed");

    pump(reopened, 5);
    check(!reopened.ownsEngine(), "restoring the queue dispatches nothing on its own");

    audio_a.deleteFile();
    audio_b.deleteFile();
    dir.deleteRecursively();
}

void testBatchControllerPauseThenResume()
{
    NeuralNoteAudioProcessor processor;
    const juce::File dir = batchQueueDir("controller_pause");
    const juce::File queue_file = dir.getChildFile("queue.json");

    const juce::File audio_a = writeMonoWav("nn_batch_pause_a.wav", makeStepAudio(TRUE_ONSET_SECONDS));
    const juce::File audio_b = writeMonoWav("nn_batch_pause_b.wav", makeStepAudio(TRUE_ONSET_SECONDS));

    BatchQueueController controller(processor, queue_file);
    controller.setInferenceFunction(
        [](const BatchJob::Configuration&, const juce::File&, const BatchTranscriptionAdapter::CancelQuery&,
           std::vector<NoteEvent>& outNotes, std::string&) {
            outNotes = baselineNotes();
            return true;
        });

    std::string error;
    check(controller.addJob(makeBatchQueueJob(audio_a, dir, "pause-one"), &error), "the first job is enqueued: " + error);
    check(controller.addJob(makeBatchQueueJob(audio_b, dir, "pause-two"), &error), "the second job is enqueued: " + error);

    controller.startDispatch();
    pump(controller, 1); // the first job starts and begins transcribing
    controller.pauseDispatch();

    check(controller.document().jobs[0].state != BatchJob::State::Queued, "pausing does not strand the active job");
    check(controller.document().jobs[1].state == BatchJob::State::Queued, "a paused queue starts no next job");

    pump(controller, 50);
    check(controller.document().jobs[0].state == BatchJob::State::Completed, "the active job settles normally after a pause");
    check(controller.document().jobs[1].state == BatchJob::State::Queued, "the second job stays queued while paused");
    check(controller.dispatch() == BatchQueueStore::Dispatch::Paused, "the queue reports itself paused");

    controller.startDispatch();
    pump(controller, 200);
    check(controller.document().jobs[1].state == BatchJob::State::Completed, "resuming runs the remaining job");

    audio_a.deleteFile();
    audio_b.deleteFile();
    dir.deleteRecursively();
}

void testBatchControllerCancelAtBoundaryAndRetryKeepsOutput()
{
    NeuralNoteAudioProcessor processor;
    const juce::File dir = batchQueueDir("controller_cancel");
    const juce::File queue_file = dir.getChildFile("queue.json");

    const juce::File audio = writeMonoWav("nn_batch_cancel_job.wav", makeStepAudio(TRUE_ONSET_SECONDS));

    BatchQueueController controller(processor, queue_file);
    controller.setInferenceFunction(
        [](const BatchJob::Configuration&, const juce::File&, const BatchTranscriptionAdapter::CancelQuery&,
           std::vector<NoteEvent>& outNotes, std::string&) {
            outNotes = baselineNotes();
            return true;
        });

    std::string error;
    check(controller.addJob(makeBatchQueueJob(audio, dir, "cancel-job"), &error), "the job is enqueued: " + error);
    const std::string job_id = controller.document().jobs[0].id;

    // Cancellation before the manifest commits aborts the attempt and writes nothing.
    controller.startDispatch();
    pump(controller, 1); // starts and finishes inference; export has not run
    controller.cancelCurrent();
    pump(controller, 5);

    const BatchJob::Job* cancelled = controller.findJob(job_id);
    check(cancelled != nullptr && cancelled->state == BatchJob::State::Cancelled, "a cancelled attempt is cancelled");
    check(cancelled != nullptr && !cancelled->artifacts.completed, "a cancelled attempt commits no artifact");
    check(cancelled != nullptr && BatchOutputs::stagedArtifacts(dir, juce::String(cancelled->attemptId)).empty(),
          "a cancelled attempt leaves no staging file");

    // Retry runs a new attempt whose output name differs, so the earlier result is never overwritten.
    check(controller.retry(job_id, &error), "the cancelled job retries: " + error);
    const BatchJob::Job* retried = controller.findJob(job_id);
    check(retried != nullptr && retried->attemptCount == 2, "a retry is a new attempt");
    const std::string second_attempt = retried != nullptr ? retried->attemptId : std::string();

    controller.startDispatch();
    pump(controller, 200);

    check(controller.findJob(job_id)->state == BatchJob::State::Completed, "the retry completes");

    const std::string first_attempt_name = BatchJob::makeAttemptId(job_id, 1);
    check(second_attempt != first_attempt_name, "the retry has a distinct attempt identity");

    // Run once more from a clean, completed state: a further retry must add a new file, not replace.
    const std::string midi_before = controller.findJob(job_id)->artifacts.baseMidiName;
    check(controller.retry(job_id, &error), "a completed job can be re-run as a new attempt: " + error);
    controller.startDispatch();
    pump(controller, 200);

    const std::string midi_after = controller.findJob(job_id)->artifacts.baseMidiName;
    check(midi_after != midi_before, "a fresh attempt writes a different file name");
    check(dir.getChildFile(juce::String(midi_before)).existsAsFile(), "the earlier successful output is preserved");

    const int manifests = dir.findChildFiles(juce::File::findFiles, false, "*.manifest.json").size();

    check(manifests == 2, "each published attempt has its own manifest");

    audio.deleteFile();
    dir.deleteRecursively();
}

void testBatchControllerStopQueueLeavesQueuedJobs()
{
    NeuralNoteAudioProcessor processor;
    const juce::File dir = batchQueueDir("controller_stop");
    const juce::File queue_file = dir.getChildFile("queue.json");

    const juce::File audio_a = writeMonoWav("nn_batch_stop_a.wav", makeStepAudio(TRUE_ONSET_SECONDS));
    const juce::File audio_b = writeMonoWav("nn_batch_stop_b.wav", makeStepAudio(TRUE_ONSET_SECONDS));
    const juce::File audio_c = writeMonoWav("nn_batch_stop_c.wav", makeStepAudio(TRUE_ONSET_SECONDS));

    BatchQueueController controller(processor, queue_file);
    controller.setInferenceFunction(
        [](const BatchJob::Configuration&, const juce::File&, const BatchTranscriptionAdapter::CancelQuery&,
           std::vector<NoteEvent>& outNotes, std::string&) {
            outNotes = baselineNotes();
            return true;
        });

    std::string error;
    check(controller.addJob(makeBatchQueueJob(audio_a, dir, "stop-one"), &error), "the first job is enqueued: " + error);
    check(controller.addJob(makeBatchQueueJob(audio_b, dir, "stop-two"), &error), "the second job is enqueued: " + error);
    check(controller.addJob(makeBatchQueueJob(audio_c, dir, "stop-three"), &error), "the third job is enqueued: " + error);

    controller.startDispatch();
    pump(controller, 1); // the first job is active
    controller.stopQueue();
    pump(controller, 20);

    check(controller.dispatch() == BatchQueueStore::Dispatch::Idle, "stopping the queue stops dispatch");
    check(controller.document().jobs[0].state == BatchJob::State::Cancelled, "stopping the queue cancels the active job");
    check(controller.document().jobs[1].state == BatchJob::State::Queued, "the second job is left untouched");
    check(controller.document().jobs[2].state == BatchJob::State::Queued, "the third job is left untouched");
    check(!controller.ownsEngine(), "stopping the queue releases the engine");

    // Remove a queued job while stopped; it disappears from the durable document.
    const std::string second_id = controller.document().jobs[1].id;
    check(controller.removeJob(second_id, &error), "a queued job can be removed: " + error);
    check(controller.findJob(second_id) == nullptr, "the removed job is gone");

    audio_a.deleteFile();
    audio_b.deleteFile();
    audio_c.deleteFile();
    dir.deleteRecursively();
}


// Phase 6 recovery, failure isolation and optional proposals, using the real processor.
void installBatchFixture(BatchQueueController& queue, bool empty = false)
{
    queue.setInferenceFunction([empty](const BatchJob::Configuration&, const juce::File&,
        const BatchTranscriptionAdapter::CancelQuery&, std::vector<NoteEvent>& notes, std::string&) {
        if (!empty) notes = baselineNotes();
        return true;
    });
}

void testBatchRecoveryReconcilesManifestAndCorruption()
{
    NeuralNoteAudioProcessor processor;
    const auto dir = batchQueueDir("recovery");
    const auto file = dir.getChildFile("queue.json");
    const auto audio = writeMonoWav("nn_batch_recovery.wav", makeStepAudio(TRUE_ONSET_SECONDS));
    std::string id, error;
    BatchQueueStore::Document completed;
    {
        BatchQueueController c(processor, file); installBatchFixture(c);
        check(c.addJob(makeBatchQueueJob(audio, dir, "recover"), &error), "recovery job added");
        c.startDispatch(); pump(c, 20); completed = c.document();
        check(completed.jobs[0].state == BatchJob::State::Completed, "recovery fixture completed");
        id = completed.jobs[0].id;
    }
    auto stale = completed;
    stale.jobs[0].state = BatchJob::State::Exporting; stale.jobs[0].artifacts = {};
    check(BatchQueueStore::save(file, stale).ok, "stale queue checkpoint seeded");
    {
        BatchQueueController c(processor, file); installBatchFixture(c);
        check(c.findJob(id)->state == BatchJob::State::Completed, "valid manifest repairs stale checkpoint");
        int runs = 0;
        c.setInferenceFunction([&runs](const BatchJob::Configuration&, const juce::File&,
            const BatchTranscriptionAdapter::CancelQuery&, std::vector<NoteEvent>&, std::string&) { ++runs; return true; });
        c.startDispatch(); pump(c, 10);
        check(runs == 0, "verified completed job is skipped");
    }
    const auto midi = dir.getChildFile(juce::String(completed.jobs[0].artifacts.baseMidiName));
    midi.replaceWithText("truncated");
    {
        BatchQueueController c(processor, file);
        check(c.findJob(id)->state == BatchJob::State::NeedsAttention, "corrupt completed MIDI requires attention");
        check(!c.isDispatching(), "corrupt output never auto-dispatches");
    }
    auto interrupted = completed;
    interrupted.jobs[0].state = BatchJob::State::Transcribing;
    interrupted.jobs[0].attemptCount += 1;
    interrupted.jobs[0].attemptId = BatchJob::makeAttemptId(id, interrupted.jobs[0].attemptCount);
    interrupted.jobs[0].artifacts = {};
    const auto orphan = dir.getChildFile(juce::String(interrupted.jobs[0].attemptId) + ".mid.part");
    orphan.replaceWithText("incomplete");
    check(BatchQueueStore::save(file, interrupted).ok, "interrupted checkpoint seeded");
    {
        BatchQueueController c(processor, file);
        check(c.findJob(id)->state == BatchJob::State::NeedsAttention, "interrupted attempt is retryable, not complete");
        check(!c.findJob(id)->warnings.empty(), "interrupted staging reported");
        check(orphan.existsAsFile(), "orphan preserved without deleting unrelated content");
    }
    audio.deleteFile(); dir.deleteRecursively();
}

void testBatchInteractiveOwnershipAndQueueLock()
{
    NeuralNoteAudioProcessor processor;
    const auto dir = batchQueueDir("ownership");
    const auto audio = writeMonoWav("nn_batch_ownership.wav", makeStepAudio(TRUE_ONSET_SECONDS));
    const auto file = dir.getChildFile("queue.json");
    BatchQueueController first(processor, file); installBatchFixture(first);
    std::string error;
    check(first.addJob(makeBatchQueueJob(audio, dir, "owner"), &error), "ownership job queued");
    check(processor.getSourceAudioManager()->onFileDrop(audio), "interactive audio loaded");
    const auto generation = processor.getSourceAudioManager()->getSourceGeneration();
    first.startDispatch(); pump(first, 2);
    check(!first.isDispatching(), "batch refuses populated interactive source");
    check(processor.getSourceAudioManager()->getSourceGeneration() == generation, "refusal preserves interactive source");
    processor.clear(); first.startDispatch(); pump(first, 1);
    NeuralNoteAudioProcessor other;
    BatchQueueController second(other, file); installBatchFixture(second);
    second.startDispatch(); pump(second, 1);
    check(!second.isDispatching() && !second.lastError().empty(), "second owner cannot dispatch same queue");
    first.stopAfterCurrent(); pump(first, 10);
    check(!first.ownsEngine() && first.dispatch() == BatchQueueStore::Dispatch::Idle, "stop-after settles and releases ownership");
    check(processor.getState() == EmptyAudioAndMidiRegions, "batch releases source buffers when done");
    audio.deleteFile(); dir.deleteRecursively();
}

void testBatchFailuresEmptyAndFrozenSettings()
{
    NeuralNoteAudioProcessor processor;
    const auto dir = batchQueueDir("failures");
    const auto audio = writeMonoWav("nn_batch_failures.wav", makeStepAudio(TRUE_ONSET_SECONDS));
    const auto changed = writeMonoWav("nn_batch_changed.wav", makeStepAudio(TRUE_ONSET_SECONDS));
    const auto invalid = dir.getChildFile("invalid.wav"); invalid.replaceWithText("not a wav");
    const auto blocker = dir.getChildFile("not-directory"); blocker.replaceWithText("file");
    BatchQueueController c(processor, dir.getChildFile("queue.json")); installBatchFixture(c, true);
    std::string error;
    auto first = makeBatchQueueJob(audio, blocker.getChildFile("output"), "failed-output");
    check(c.addJob(first, &error), "unwritable destination job queued for explicit execution failure");
    auto second = makeBatchQueueJob(audio, dir, "empty"); second.configuration.exportSettings.exportTempo = 87.0;
    second.configuration.exportSettings.useSourceTempo = false;
    check(c.addJob(second, &error), "empty result job queued");
    second.configuration.exportSettings.exportTempo = 200.0;
    check(c.document().jobs[1].configuration.exportSettings.exportTempo < 88.0, "job settings captured by value");
    check(c.addJob(makeBatchQueueJob(changed, dir, "changed"), &error), "source mutation job queued");
    check(c.addJob(makeBatchQueueJob(invalid, dir, "invalid"), &error), "invalid WAV job queued");
    changed.appendText("changed after enqueue");
    c.startDispatch(); pump(c, 100);
    check(c.document().jobs[0].state == BatchJob::State::Failed, "output filesystem failure isolated");
    check(c.document().jobs[1].state == BatchJob::State::Completed && c.document().jobs[1].zeroNotes,
          "zero-note result completes honestly after earlier failure");
    check(c.document().jobs[2].state == BatchJob::State::NeedsAttention, "changed source not silently transcribed");
    check(c.document().jobs[3].state == BatchJob::State::Failed, "bad audio fails without dialog");
    const auto& result = c.document().jobs[1];
    check(BatchOutputs::validateMidiFile(dir.getChildFile(juce::String(result.artifacts.baseMidiName))).valid,
          "empty MIDI is structurally valid");
    audio.deleteFile(); changed.deleteFile(); dir.deleteRecursively();
}

void testBatchOptionalProposalsPreserveBase()
{
    for (const auto mode : {BatchJob::ProcessingMode::OnsetTiming, BatchJob::ProcessingMode::Dynamics}) {
        NeuralNoteAudioProcessor processor;
        const auto dir = batchQueueDir(mode == BatchJob::ProcessingMode::Dynamics ? "proposal_dynamics" : "proposal_timing");
        const auto audio = writeMonoWav(mode == BatchJob::ProcessingMode::Dynamics ? "nn_batch_dyn.wav" : "nn_batch_timing.wav",
            mode == BatchJob::ProcessingMode::Dynamics ? makeDynamicsAudio() : makeStepAudio(TRUE_ONSET_SECONDS));
        BatchQueueController c(processor, dir.getChildFile("queue.json"));
        c.setInferenceFunction([](const BatchJob::Configuration&, const juce::File&,
            const BatchTranscriptionAdapter::CancelQuery&, std::vector<NoteEvent>& notes, std::string&) {
            notes = {makeNote(1.50, 1.8, 60), makeNote(2.0, 2.3, 64), makeNote(3.0, 3.3, 67)};
            return true;
        });
        auto job = makeBatchQueueJob(audio, dir, "proposal");
        job.configuration.processing.mode = mode;
        std::string error;
        check(c.addJob(job, &error), "proposal job queued: " + error);
        c.startDispatch();
        for (int i = 0; i < 1500 && (c.isDispatching() || c.ownsEngine()); ++i) {
            c.timerCallback(); juce::Thread::sleep(2);
        }
        const auto& result = c.document().jobs[0];
        check(result.state == BatchJob::State::Completed, "optional proposal job completes");
        check(result.artifacts.hasBase() && result.artifacts.hasProposal() && result.artifacts.proposalUnaccepted,
              "base and unaccepted proposal distinguished");
        const auto base = BatchOutputs::validateMidiFile(dir.getChildFile(juce::String(result.artifacts.baseMidiName)));
        const auto proposed = BatchOutputs::validateMidiFile(dir.getChildFile(juce::String(result.artifacts.proposalMidiName)));
        check(base.valid && proposed.valid && base.noteCount == 3 && base.noteCount == proposed.noteCount,
              "proposal preserves full arrangement note count");
        const auto xml = juce::XmlDocument::parse(dir.getChildFile(juce::String(result.artifacts.stateName)));
        check(xml != nullptr, "base recovery state readable");
        if (xml) {
            NeuralNoteAudioProcessor restored;
            check(restored.getSourceAudioManager()->onFileDrop(audio), "recovery source loaded");
            const auto saved = juce::ValueTree::fromXml(*xml);
            const auto retry = saved.getChildWithName(NnId::TranscriptionId).getChildWithName(NnId::RegionRetryStateId);
            const bool pendingNotice = static_cast<bool>(retry.getProperty(NnId::RegionRetryPendingTrialId, false));
            check(!pendingNotice, "batch base snapshot contains no interactive pending-trial notice");
            if (!pendingNotice) restored.getTranscriptionManager()->restoreFromStateTree(saved);
            const auto& notes = restored.getTranscriptionManager()->getNoteEventVector();
            check(notes.size() == 3 && std::abs(notes[0].startTime - 1.5) < 1.0e-6,
                  "saved base state never accepts optional onset proposal");
            check(notes.size() == 3 && std::abs(notes[0].amplitude - FIXED_NOTE_AMPLITUDE) < 1.0e-6,
                  "saved base state never accepts dynamics proposal");
        }
        audio.deleteFile(); dir.deleteRecursively();
    }
}

void testBatchCorruptStoreAndWriteFailureAreVisible()
{
    NeuralNoteAudioProcessor processor;
    const auto dir = batchQueueDir("corrupt-store");
    const auto file = dir.getChildFile("queue.json"); file.replaceWithText("{corrupt");
    const auto audio = writeMonoWav("nn_batch_badstore.wav", makeStepAudio(TRUE_ONSET_SECONDS));
    {
        BatchQueueController c(processor, file); installBatchFixture(c);
        std::string error;
        check(!c.addJob(makeBatchQueueJob(audio, dir, "refused"), &error), "corrupt queue blocks mutation");
        c.startDispatch(); check(!c.isDispatching(), "corrupt queue refuses dispatch");
        check(file.loadFileAsString() == "{corrupt", "corrupt document is preserved");
    }
    const auto parent = dir.getChildFile("file-parent"); parent.replaceWithText("not a directory");
    {
        BatchQueueController c(processor, parent.getChildFile("queue.json")); installBatchFixture(c);
        std::string error;
        check(!c.addJob(makeBatchQueueJob(audio, dir, "refused"), &error), "queue write failure reported at enqueue");
        check(!c.lastError().empty(), "queue filesystem failure visible");
    }
    audio.deleteFile(); dir.deleteRecursively();
}


void testBatchProposalFailureKeepsBaseAndCancelSettlesWorker()
{
    NeuralNoteAudioProcessor processor;
    const auto dir = batchQueueDir("proposal-failure");
    const auto audio = writeMonoWav("nn_batch_proposal_failure.wav", makeStepAudio(TRUE_ONSET_SECONDS));
    BatchQueueController c(processor, dir.getChildFile("queue.json")); installBatchFixture(c);
    auto job = makeBatchQueueJob(audio, dir, "failure");
    job.configuration.processing = BatchJob::Processing::onsetTiming();
    std::string error;
    check(c.addJob(job, &error), "proposal failure fixture queued");
    c.startDispatch(); pump(c, 2);
    check(c.document().jobs[0].state == BatchJob::State::Proposing, "proposal is a separate stage");
    processor.getTranscriptionManager()->cancelRegionRetry();
    for (int i = 0; i < 1000 && (c.isDispatching() || c.ownsEngine()); ++i) {
        c.timerCallback(); juce::Thread::sleep(2);
    }
    const auto& result = c.document().jobs[0];
    check(result.state == BatchJob::State::NeedsAttention && result.artifacts.hasBase(),
          "failed requested proposal keeps validated base and needs attention");
    check(!result.artifacts.hasProposal(), "failed proposal is never promoted or labelled successful");
    check(BatchOutputs::validateMidiFile(dir.getChildFile(juce::String(result.artifacts.baseMidiName))).valid,
          "base MIDI remains readable after proposal cancellation");
    audio.deleteFile(); dir.deleteRecursively();
}

int main(int, char**)
{
    const juce::ScopedJuceInitialiser_GUI juce_init;

    testTimingRefinementRejectsInvalidRequests();
    testTimingRefinementTransaction();
    testTimingRefinementCancelAndReject();
    testTimingRefinementCrossesCropStart();
    testTimingRefinementNoteEndsExactlyAtCropStart();
    testScopedRegionRetryTransaction();
    testDynamicsRejectsInvalidRequests();
    testDynamicsTransaction();
    testDynamicsCancelAndReject();
    testDynamicsFullMixTransaction();
    testTimingThenDynamicsComposition();
    testDynamicsThenTimingComposition();

    testBatchAdapterInjectedRunExportsArrangement();
    testBatchAdapterInjectedCancellation();
    testBatchAdapterAppliesConditioningAndRange();

    testBatchControllerSequentialRunAndManifest();
    testBatchControllerPauseThenResume();
    testBatchControllerCancelAtBoundaryAndRetryKeepsOutput();
    testBatchControllerStopQueueLeavesQueuedJobs();
    testBatchRecoveryReconcilesManifestAndCorruption();
    testBatchInteractiveOwnershipAndQueueLock();
    testBatchFailuresEmptyAndFrozenSettings();
    testBatchOptionalProposalsPreserveBase();
    testBatchCorruptStoreAndWriteFailureAreVisible();
    testBatchProposalFailureKeepsBaseAndCancelSettlesWorker();

    if (gFailures > 0) {
        std::cout << gFailures << " check(s) failed" << std::endl;
        return 1;
    }

    std::cout << "All integration checks passed" << std::endl;
    return 0;
}
