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
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <sys/types.h>
#include <unistd.h>
#include <vector>

#include "PluginProcessor.h"
#include "NnId.h"
#include "NnGlobalSettings.h"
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
#include "StemWorkflowController.h"

// Test-only access: installs a worker gate and observes the resource the active operation owns.
// The gate is a synchronization barrier, never a sleep, and production never sets it.
struct StemWorkflowTestAccess
{
    static void setWorkerGate(StemWorkflowController& inController, std::function<void(const char*)> inGate)
    {
        inController.mWorkerGate = std::move(inGate);
    }

    static bool holdsStorageLock(const StemWorkflowController& inController)
    {
        return inController.mStorageLock != nullptr;
    }

    static std::uint64_t operationId(const StemWorkflowController& inController)
    {
        return inController.mOperation != nullptr ? inController.mOperation->id : 0;
    }
};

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

juce::File writeMonoWav(const juce::String& inName, const std::vector<float>& inSamples, int inChannels = 1)
{
    const juce::File file =
        juce::File::getSpecialLocation(juce::File::tempDirectory).getChildFile(inName);
    file.deleteFile();

    juce::WavAudioFormat format;
    std::unique_ptr<juce::OutputStream> stream = std::make_unique<juce::FileOutputStream>(file);
    auto writer = format.createWriterFor(stream,
                                         juce::AudioFormatWriterOptions()
                                             .withSampleRate(SAMPLE_RATE)
                                             .withNumChannels(inChannels)
                                             .withBitsPerSample(16));

    if (writer == nullptr) {
        return {};
    }

    juce::AudioBuffer<float> buffer(inChannels, static_cast<int>(inSamples.size()));
    for (int channel = 0; channel < inChannels; ++channel)
        std::copy(inSamples.begin(), inSamples.end(), buffer.getWritePointer(channel));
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


namespace
{
/** A message-thread timer that proves the loop is still running while a child is alive. */
class CountingTimer final : public juce::Timer
{
public:
    void timerCallback() override { ++mTicks; }

    std::atomic<int> mTicks {0};
};

template <typename Predicate>
bool pumpUntil(Predicate inPredicate, int inTimeoutMs)
{
    const double deadline = juce::Time::getMillisecondCounterHiRes() + inTimeoutMs;

    for (;;) {
        if (inPredicate()) {
            return true;
        }

        if (juce::Time::getMillisecondCounterHiRes() >= deadline) {
            return inPredicate();
        }

        juce::MessageManager::getInstance()->runDispatchLoopUntil(10);
    }
}

void pumpFor(int inMilliseconds)
{
    const double deadline = juce::Time::getMillisecondCounterHiRes() + inMilliseconds;

    while (juce::Time::getMillisecondCounterHiRes() < deadline) {
        juce::MessageManager::getInstance()->runDispatchLoopUntil(10);
    }
}

juce::File uniqueTestDirectory(const juce::String& inTag)
{
    const juce::File directory = juce::File::getSpecialLocation(juce::File::tempDirectory)
                                     .getChildFile("nn-" + inTag + "-" + juce::Uuid().toString());
    directory.createDirectory();
    return directory;
}

/** The fake adapter is run by /bin/sh, so these tests need neither Python nor a model. */
juce::File writeFakeAdapterScript(const juce::File& inDirectory, const juce::String& inName,
                                  const juce::String& inBody)
{
    static const char* prelude = R"SH(
input=""
staging=""
status=""
model=""
revision=""
device=""
shifts="1"
overlap="0.25"
segment="0.0"
int24=false
while [ "$#" -gt 0 ]; do
    case "$1" in
        --input) input="$2"; shift 2 ;;
        --staging) staging="$2"; shift 2 ;;
        --status-file) status="$2"; shift 2 ;;
        --hf-home) shift 2 ;;
        --model) model="$2"; shift 2 ;;
        --revision) revision="$2"; shift 2 ;;
        --device) device="$2"; shift 2 ;;
        --shifts) shifts="$2"; shift 2 ;;
        --overlap) overlap="$2"; shift 2 ;;
        --segment) segment="$2"; shift 2 ;;
        --int24) int24=true; shift ;;
        *) shift ;;
    esac
done
status_write() {
    printf '{"phase":"%s","fraction":%s,"message":"%s"}\n' "$1" "$2" "$3" > "${status}.part"
    mv "${status}.part" "$status"
}
marker_dir=${staging%/*}
printf '%s\n' "$staging" > "$marker_dir/child-staging.txt"
printf '%s\n' "$$" > "$marker_dir/child.pid"
)SH";

    const juce::File file = inDirectory.getChildFile(inName);
    file.deleteFile();
    file.replaceWithText(juce::String("#!/bin/sh\nset -eu\n") + prelude + inBody, false, false, "\n");
    return file;
}

NnGlobalSettings::DemucsSettings fakeDemucsSettings(const juce::File& inScript,
                                                    const juce::File& inStorage,
                                                    const juce::File& inCache)
{
    NnGlobalSettings::DemucsSettings settings;
    settings.pythonExecutable = "/bin/sh";
    settings.adapterScript = inScript.getFullPathName().toStdString();
    settings.huggingFaceCache = inCache.getFullPathName().toStdString();
    settings.storageDirectory = inStorage.getFullPathName().toStdString();
    settings.model = "htdemucs_6s";
    settings.device = "cpu";
    settings.modelRevision = "3c5ee475be622df764938de97e4281a7b07ffa58";
    settings.shifts = 1;
    settings.overlap = 0.25;
    settings.segmentSeconds = 0.0;
    settings.int24 = true;
    return settings;
}

std::int64_t readChildPid(const juce::File& inFile)
{
    if (!inFile.existsAsFile()) {
        return 0;
    }

    return static_cast<std::int64_t>(inFile.loadFileAsString().trim().getLargeIntValue());
}

bool childIsAlive(std::int64_t inPid)
{
    if (inPid <= 0) {
        return false;
    }

    errno = 0;
    return ::kill(static_cast<pid_t>(inPid), 0) == 0 || errno == EPERM;
}

bool waitForChildToDisappear(std::int64_t inPid, int inTimeoutMs)
{
    const double deadline = juce::Time::getMillisecondCounterHiRes() + inTimeoutMs;

    while (juce::Time::getMillisecondCounterHiRes() < deadline) {
        if (!childIsAlive(inPid)) {
            return true;
        }

        juce::Thread::sleep(5);
    }

    return !childIsAlive(inPid);
}

void writeFakeStatus(const juce::File& inStaging, const juce::String& inPhase, double inFraction,
                     const juce::String& inMessage)
{
    const juce::File status = inStaging.getChildFile("status.json");
    const juce::File part = inStaging.getChildFile("status.test-part");
    part.deleteFile();
    part.replaceWithText("{\"phase\":\"" + inPhase + "\",\"fraction\":" + juce::String(inFraction, 4)
                         + ",\"message\":\"" + inMessage + "\"}");
    status.deleteFile();
    part.moveFileTo(status);
}

/** Starts a fake separation and waits until the controller has launched the child. */
bool startFakeSeparation(StemWorkflowController& inController, const juce::File& inSource,
                         const juce::File& inStorage, const NnGlobalSettings::DemucsSettings& inSettings,
                         juce::File& outStaging, std::int64_t& outPid)
{
    std::string error;
    const bool started = inController.startSeparation(inSource, inSettings, &error);
    check(started, "fake separation starts: " + error);

    if (!started) {
        return false;
    }

    const bool running = pumpUntil([&inController] {
        return inController.state() == StemWorkflowController::State::Running;
    }, 5000);
    check(running, "the fake child reaches Running without inference");

    if (!running) {
        return false;
    }

    const bool staged = pumpUntil([&inStorage, &outStaging, &outPid] {
        const juce::File staging_file = inStorage.getChildFile("child-staging.txt");
        const juce::File pid_file = inStorage.getChildFile("child.pid");

        if (!staging_file.existsAsFile() || !pid_file.existsAsFile()) {
            return false;
        }

        outStaging = juce::File(staging_file.loadFileAsString().trim());
        outPid = readChildPid(pid_file);
        return outStaging.isDirectory() && outPid > 0;
    }, 5000);
    check(staged, "the fake child announces its staging directory and pid");

    return staged;
}

/** A deterministic barrier installed in a worker before it posts a named completion callback. */
class ControlledWorkerGate
{
public:
    explicit ControlledWorkerGate(std::initializer_list<const char*> inBlockedStages)
    {
        for (const char* stage: inBlockedStages) {
            mBlocked.insert(stage);
        }
    }

    void operator()(const char* inStage)
    {
        const std::string stage(inStage);
        std::unique_lock<std::mutex> lock(mMutex);

        if (mBlocked.erase(stage) == 0) {
            return;
        }

        mReached.insert(stage);
        mCondition.notify_all();
        mCondition.wait(lock, [this, &stage] { return mReleased.count(stage) > 0; });
    }

    bool waitUntilReached(const char* inStage, int inTimeoutMs)
    {
        const std::string stage(inStage);
        std::unique_lock<std::mutex> lock(mMutex);
        return mCondition.wait_for(lock, std::chrono::milliseconds(inTimeoutMs),
                                   [this, &stage] { return mReached.count(stage) > 0; });
    }

    bool isReached(const char* inStage)
    {
        const std::lock_guard<std::mutex> lock(mMutex);
        return mReached.count(inStage) > 0;
    }

    void release(const char* inStage)
    {
        {
            const std::lock_guard<std::mutex> lock(mMutex);
            mReleased.insert(inStage);
        }

        mCondition.notify_all();
    }

private:
    std::mutex mMutex;
    std::condition_variable mCondition;
    std::set<std::string> mBlocked;
    std::set<std::string> mReached;
    std::set<std::string> mReleased;
};

bool pumpUntilGateReached(ControlledWorkerGate& inGate, const char* inStage, int inTimeoutMs)
{
    return pumpUntil([&inGate, inStage] { return inGate.isReached(inStage); }, inTimeoutMs);
}

/** Writes one intact saved set whose identity exactly matches inSource and inSettings. */
juce::File writeSavedSetFixture(const juce::File& inStorage, const juce::File& inSource,
                                const NnGlobalSettings::DemucsSettings& inSettings)
{
    const juce::File set_directory = inStorage.getChildFile("fixture-set-" + juce::Uuid().toString());
    set_directory.createDirectory();
    const juce::File stem_file = set_directory.getChildFile("drums.wav");
    inSource.copyFileTo(stem_file);

    std::string error;
    BatchJob::SourceFingerprint fingerprint;
    check(BatchJob::fingerprintFile(inSource, fingerprint, &error),
          "saved-set fixture fingerprints its source: " + error);

    StemSet::Manifest manifest;
    manifest.setId = "set-" + juce::Uuid().toString().toStdString();
    manifest.createdAtUnixMs = BatchJob::currentUnixMs();
    manifest.source.path = inSource.getFullPathName().toStdString();
    manifest.source.contentHash = fingerprint.contentHash;
    manifest.source.sizeBytes = fingerprint.sizeBytes;
    manifest.source.sampleRate = 16000.0;
    manifest.source.channels = 1;
    manifest.source.frames = 64000;
    manifest.source.durationSeconds = 4.0;
    manifest.settings.model = inSettings.model;
    manifest.settings.device = inSettings.device;
    manifest.settings.shifts = inSettings.shifts;
    manifest.settings.overlap = inSettings.overlap;
    manifest.settings.segmentSeconds = inSettings.segmentSeconds;
    manifest.settings.int24 = inSettings.int24;
    manifest.settings.clipMode = "rescale";
    manifest.model.name = inSettings.model;
    manifest.model.repo = "adefossez/HTDemucs-6s";
    manifest.model.revision = inSettings.modelRevision;
    manifest.model.checkpoints.push_back({"fixture.ckpt", std::string(64, 'c'), 1});
    manifest.runtime.pythonVersion = "fixture";
    manifest.runtime.demucsVersion = "fixture";
    manifest.runtime.torchVersion = "fixture";
    manifest.stems.push_back({"drums", "Drums", "drums.wav", StemSet::digestFile(stem_file, &error),
                              stem_file.getSize(), 16000.0, 1, 64000});
    check(manifest.valid(&error), "saved-set fixture manifest is valid: " + error);
    check(StemSet::writeManifest(StemSet::manifestFileFor(set_directory), manifest, &error),
          "saved-set fixture manifest writes: " + error);
    return set_directory;
}

juce::File writeStemWav(const juce::File& inDirectory, const juce::String& inName, double inSampleRate,
                        int inChannels, int inFrames)
{
    const juce::File file = inDirectory.getChildFile(inName);
    file.deleteFile();

    juce::WavAudioFormat format;
    std::unique_ptr<juce::OutputStream> stream = std::make_unique<juce::FileOutputStream>(file);
    auto writer = format.createWriterFor(stream,
                                         juce::AudioFormatWriterOptions()
                                             .withSampleRate(inSampleRate)
                                             .withNumChannels(inChannels)
                                             .withBitsPerSample(16));

    if (writer == nullptr) {
        return {};
    }

    juce::AudioBuffer<float> buffer(inChannels, inFrames);
    buffer.clear();
    writer->writeFromAudioSampleBuffer(buffer, 0, inFrames);
    writer.reset();
    return file;
}

StemSet::Manifest makeManifestForStemFiles(
    const std::vector<std::pair<std::string, juce::File>>& inStems, double inSourceDurationSeconds)
{
    StemSet::Manifest manifest;
    std::string error;
    manifest.setId = "set-" + juce::Uuid().toString().toStdString();
    manifest.createdAtUnixMs = BatchJob::currentUnixMs();
    manifest.source.path = "/tmp/nn-stem-alignment-source.wav";
    manifest.source.contentHash = std::string(64, 'a');
    manifest.source.sizeBytes = 1;
    manifest.source.sampleRate = 16000.0;
    manifest.source.channels = 1;
    manifest.source.frames = 64000;
    manifest.source.durationSeconds = inSourceDurationSeconds;
    manifest.settings.model = "htdemucs";
    manifest.settings.device = "cpu";
    manifest.settings.shifts = 1;
    manifest.settings.overlap = 0.25;
    manifest.settings.segmentSeconds = 0.0;
    manifest.settings.int24 = true;
    manifest.settings.clipMode = "rescale";
    manifest.model.name = "htdemucs";
    manifest.model.repo = "adefossez/HTDemucs";
    manifest.model.revision = "fixture";
    manifest.model.checkpoints.push_back({"fixture.ckpt", std::string(64, 'c'), 1});
    manifest.runtime.pythonVersion = "fixture";
    manifest.runtime.demucsVersion = "fixture";
    manifest.runtime.torchVersion = "fixture";

    for (const auto& [id, file]: inStems) {
        double sample_rate = 0.0;
        int channels = 0;
        std::int64_t frames = 0;

        if (!StemSet::probeWav(file, sample_rate, channels, frames, &error)) {
            check(false, "alignment fixture stem probes: " + error);
            continue;
        }

        const std::string hash = StemSet::digestFile(file, &error);
        check(hash.size() == 64, "alignment fixture stem hashes: " + error);
        manifest.stems.push_back(
            {id, id, file.getFileName().toStdString(), hash, file.getSize(), sample_rate, channels, frames});
    }

    check(manifest.valid(&error), "alignment fixture manifest is valid: " + error);
    return manifest;
}

bool allStatusesValid(const std::vector<StemSet::StemStatus>& inStatuses)
{
    return !inStatuses.empty() && std::all_of(inStatuses.begin(), inStatuses.end(),
                                              [](const StemSet::StemStatus& inStatus) {
                                                  return inStatus.valid;
                                              });
}

void testStemSetValidationAcceptsAlignedStems()
{
    const juce::File directory = uniqueTestDirectory("stem-alignment-valid");
    const std::vector<std::pair<std::string, juce::File>> stems = {
        {"drums", writeStemWav(directory, "drums.wav", 16000.0, 1, 64000)},
        {"bass", writeStemWav(directory, "bass.wav", 16000.0, 1, 64000)},
    };
    const StemSet::Manifest manifest = makeManifestForStemFiles(stems, 4.0);

    check(allStatusesValid(StemSet::validateStemFiles(directory, manifest, true)),
          "aligned saved stems pass validation");

    directory.deleteRecursively();
}

void testStemSetValidationRejectsMismatchedStemHeaders()
{
    const juce::File directory = uniqueTestDirectory("stem-alignment-mismatch");
    const std::vector<std::pair<std::string, juce::File>> stems = {
        {"drums", writeStemWav(directory, "drums.wav", 16000.0, 1, 64000)},
        {"bass", writeStemWav(directory, "bass.wav", 16000.0, 1, 63000)},
        {"other", writeStemWav(directory, "other.wav", 32000.0, 1, 128000)},
        {"vocals", writeStemWav(directory, "vocals.wav", 16000.0, 2, 64000)},
    };
    const StemSet::Manifest manifest = makeManifestForStemFiles(stems, 4.0);
    const auto statuses = StemSet::validateStemFiles(directory, manifest, true);

    check(statuses.size() == stems.size() && statuses.front().valid,
          "the common-header reference stem remains valid");
    check(statuses.size() == stems.size() && !statuses[1].valid
              && statuses[1].error.find("common sample rate, channel count and frame count") != std::string::npos,
          "a different frame count is rejected");
    check(statuses.size() == stems.size() && !statuses[2].valid
              && statuses[2].error.find("common sample rate, channel count and frame count") != std::string::npos,
          "a different sample rate is rejected");
    check(statuses.size() == stems.size() && !statuses[3].valid
              && statuses[3].error.find("common sample rate, channel count and frame count") != std::string::npos,
          "a different channel count is rejected");

    directory.deleteRecursively();
}

void testStemSetValidationRejectsSourceDurationMismatch()
{
    const juce::File directory = uniqueTestDirectory("stem-alignment-duration");
    const std::vector<std::pair<std::string, juce::File>> stems = {
        {"drums", writeStemWav(directory, "drums.wav", 16000.0, 1, 64002)},
        {"bass", writeStemWav(directory, "bass.wav", 16000.0, 1, 64002)},
    };
    const StemSet::Manifest manifest = makeManifestForStemFiles(stems, 4.0);
    const auto statuses = StemSet::validateStemFiles(directory, manifest, true);

    check(statuses.size() == stems.size()
              && std::all_of(statuses.begin(), statuses.end(), [](const StemSet::StemStatus& inStatus) {
                     return !inStatus.valid
                            && inStatus.error.find("duration does not match the source duration") != std::string::npos;
                 }),
          "a source-duration mismatch beyond one stem frame is rejected");

    directory.deleteRecursively();
}

void testStemSetValidationAllowsResampledAlignedStems()
{
    const juce::File directory = uniqueTestDirectory("stem-alignment-resampled");
    const std::vector<std::pair<std::string, juce::File>> stems = {
        {"drums", writeStemWav(directory, "drums.wav", 48000.0, 2, 192000)},
        {"bass", writeStemWav(directory, "bass.wav", 48000.0, 2, 192000)},
    };
    const StemSet::Manifest manifest = makeManifestForStemFiles(stems, 4.0);

    check(allStatusesValid(StemSet::validateStemFiles(directory, manifest, true)),
          "resampled stems aligned to the source duration pass validation");

    directory.deleteRecursively();
}

void testStemControllerRejectsAdapterMetadataMismatchBeforePublication()
{
    const juce::File source = writeMonoWav("nn-stem-metadata-mismatch-" + juce::Uuid().toString() + ".wav",
                                           makeStepAudio(0.2));
    const juce::File storage = uniqueTestDirectory("stem-metadata-mismatch");
    const juce::File cache = uniqueTestDirectory("stem-metadata-mismatch-cache");
    const juce::File script = writeFakeAdapterScript(
        storage, "metadata-mismatch.sh",
        "status_write \"separating\" 0 \"fake metadata mismatch adapter\"\n"
        "cp \"$input\" \"$staging/drums.wav\"\n"
        "cat > \"$staging/run-info.json\" <<EOF\n"
        "{\n"
        "  \"model\": {\"name\": \"$model\", \"repo\": \"adefossez/HTDemucs\", \"revision\": \"$revision\",\n"
        "             \"checkpoints\": [{\"filename\": \"fake.ckpt\", "
        "\"sha256\": \"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc\", "
        "\"sizeBytes\": 1}]},\n"
        "  \"runtime\": {\"pythonVersion\": \"fake\", \"demucsVersion\": \"fake\", "
        "\"torchVersion\": \"fake\"},\n"
        "  \"settings\": {\"model\": \"$model\", \"device\": \"$device\", \"shifts\": $shifts, "
        "\"overlap\": $overlap, \"segmentSeconds\": $segment, \"int24\": $int24, "
        "\"clipMode\": \"rescale\"},\n"
        "  \"source\": {\"sampleRate\": 16000, \"channels\": 1, \"frames\": 64000},\n"
        "  \"stems\": [{\"id\": \"drums\", \"filename\": \"drums.wav\", \"sampleRate\": 16000, "
        "\"channels\": 1, \"frames\": 63000}]\n"
        "}\n"
        "EOF\n"
        "status_write \"done\" 1 \"fake separation complete\"\n");
    auto settings = fakeDemucsSettings(script, storage, cache);
    settings.model = "htdemucs";

    NeuralNoteAudioProcessor processor;
    auto& controller = processor.getStemWorkflowController();

    juce::File staging;
    std::int64_t pid = 0;
    check(startFakeSeparation(controller, source, storage, settings, staging, pid),
          "metadata-mismatch fake child launched");
    check(pumpUntil([&controller] {
              return controller.state() == StemWorkflowController::State::Failed;
          }, 15000), "metadata mismatch fails before publication");
    check(waitForChildToDisappear(pid, 3000), "metadata-mismatch child has exited");
    check(controller.message().contains("failed validation"),
          "metadata mismatch is rejected by saved-set validation");
    check(StemSet::findSetDirectories(storage).empty(),
          "metadata mismatch publishes no saved set");
    check(!controller.manifest().has_value() && controller.setDirectory() == juce::File(),
          "metadata mismatch exposes no results");

    source.deleteFile();
    storage.deleteRecursively();
    cache.deleteRecursively();
}

struct FakeActiveStemOperation
{
    bool isBusy() const { return true; }
};

void testTranscriptionStartGuardRefusesActiveStemOperation()
{
    const FakeActiveStemOperation fake_active_operation;

    check(!TranscriptionStartGuard::canStart(true, false, false, false, fake_active_operation.isBusy()),
          "a fake active stem operation blocks a transcription start");
    check(TranscriptionStartGuard::canStart(true, false, false, false, false),
          "the same start is eligible while the stem operation is idle");
}

void testStemControllerPollsWhileSilentChildRunsAndCancelsQuickly()
{
    const juce::File source = writeMonoWav("nn-stem-silent-source-" + juce::Uuid().toString() + ".wav",
                                           makeStepAudio(0.2));
    const juce::File storage = uniqueTestDirectory("stem-silent");
    const juce::File cache = uniqueTestDirectory("stem-silent-cache");
    const juce::File script = writeFakeAdapterScript(
        storage, "silent.sh",
        "status_write \"separating\" 0 \"fake silent adapter\"\n"
                "exec sleep 8\n");
    const auto settings = fakeDemucsSettings(script, storage, cache);

    NeuralNoteAudioProcessor processor;
    auto& controller = processor.getStemWorkflowController();
    CountingTimer timer;
    timer.startTimer(5);

    juce::File staging;
    std::int64_t pid = 0;
    check(startFakeSeparation(controller, source, storage, settings, staging, pid),
          "silent fake child launched");

    const int ticks_before = timer.mTicks.load();
    const bool loop_ran = pumpUntil([&timer, ticks_before] {
        return timer.mTicks.load() >= ticks_before + 10;
    }, 1000);
    check(loop_ran, "message-thread callbacks run while a silent child is alive");
    check(controller.state() == StemWorkflowController::State::Running,
          "the silent child is still running while the message thread works");
    check(childIsAlive(pid), "the silent child remains alive");

    writeFakeStatus(staging, "separating", 0.5, "status updated while the child is alive");
    const bool status_seen = pumpUntil([&controller] {
        return controller.message().contains("status updated while the child is alive");
    }, 2000);
    check(status_seen, "status-file updates are processed while the child is alive");
    check(controller.state() == StemWorkflowController::State::Running,
          "a status update does not end the running separation");

    const double cancel_started = juce::Time::getMillisecondCounterHiRes();
    controller.cancel();
    const bool cancelled = pumpUntil([&controller] {
        return controller.state() == StemWorkflowController::State::Cancelled;
    }, 3000);
    const double cancel_elapsed = juce::Time::getMillisecondCounterHiRes() - cancel_started;
    check(cancelled, "cancelling a silent child reaches Cancelled");
    check(cancel_elapsed < 3000.0, "cancelling does not wait for normal child completion");
    check(waitForChildToDisappear(pid, 3000), "the cancelled child process is gone");

    timer.stopTimer();
    source.deleteFile();
    storage.deleteRecursively();
    cache.deleteRecursively();
}

void testStemControllerDrainsLargeOutputWhileChildIsAlive()
{
    const juce::File source = writeMonoWav("nn-stem-output-source-" + juce::Uuid().toString() + ".wav",
                                           makeStepAudio(0.2));
    const juce::File storage = uniqueTestDirectory("stem-output");
    const juce::File cache = uniqueTestDirectory("stem-output-cache");
    const juce::File script = writeFakeAdapterScript(
        storage, "output.sh",
        "status_write \"separating\" 0 \"fake output adapter\"\n"
        "dd if=/dev/zero bs=1024 count=2048 2>/dev/null | tr '\\000' 'x'\n"
        "printf '\nfake stderr tail\n' >&2\n"
        "exec sleep 8\n");
    const auto settings = fakeDemucsSettings(script, storage, cache);

    NeuralNoteAudioProcessor processor;
    auto& controller = processor.getStemWorkflowController();

    juce::File staging;
    std::int64_t pid = 0;
    check(startFakeSeparation(controller, source, storage, settings, staging, pid),
          "large-output fake child launched");

    CountingTimer timer;
    timer.startTimer(5);
    constexpr int payload_bytes = 2 * 1024 * 1024;
    const juce::File log = staging.getChildFile("separation.log");
    // The complete payload fills read blocks. The short stderr tail need not be returned by
    // fread until EOF, so test it only after cancellation has closed the pipe.
    const bool drained = pumpUntil([&log, &controller, &timer] {
        return log.existsAsFile() && log.getSize() >= payload_bytes
               && controller.state() == StemWorkflowController::State::Running
               && timer.mTicks.load() >= 5;
    }, 5000);
    check(drained, "output larger than the pipe buffer is drained while the child is alive");

    if (!drained) {
        std::cout << "DEBUG large-output size=" << (log.existsAsFile() ? log.getSize() : -1)
                  << " state=" << static_cast<int>(controller.state()) << " pid=" << pid
                  << " alive=" << childIsAlive(pid) << std::endl;
    }
    check(controller.state() == StemWorkflowController::State::Running,
          "draining output does not block the message thread or finish the child");
    check(childIsAlive(pid), "the output-writing child remains alive after its output is drained");

    controller.cancel();
    check(pumpUntil([&controller] {
              return controller.state() == StemWorkflowController::State::Cancelled;
          }, 3000), "large-output child cancels");
    check(waitForChildToDisappear(pid, 3000), "large-output child is gone after cancel");
    timer.stopTimer();

    const juce::String captured = log.loadFileAsString();
    const juce::String tail("\nfake stderr tail\n");
    check(captured.length() == payload_bytes + tail.length()
              && captured.substring(0, payload_bytes).containsOnly("x") && captured.endsWith(tail),
          "cancellation settles the drain and preserves the complete stdout payload and short stderr tail");

    source.deleteFile();
    storage.deleteRecursively();
    cache.deleteRecursively();
}

void testStemControllerSuccessfulFakeSeparationPublishesSixStems(bool inTwoGuitars = false, bool inStereo = false)
{
    const juce::File source = writeMonoWav("nn-stem-success-source-" + juce::Uuid().toString() + ".wav",
                                           makeStepAudio(0.2), inTwoGuitars || inStereo ? 2 : 1);
    const juce::File storage = uniqueTestDirectory("stem-success");
    const juce::File cache = uniqueTestDirectory("stem-success-cache");
    const juce::File script = writeFakeAdapterScript(
        storage, "success.sh",
        juce::String("channels=") + (inTwoGuitars || inStereo ? "2\n" : "1\n") +
        "status_write \"separating\" 0 \"fake success adapter\"\n"
        "for stem in drums bass other vocals guitar piano; do cp \"$input\" \"$staging/$stem.wav\"; done\n"
        "printf 'fake stdout line\\n'\n"
        "printf 'fake stderr line\\n' >&2\n"
        "stems=\"\"\n"
        "sep=\"\"\n"
        "for stem in drums bass other vocals guitar piano; do\n"
        "  stems=\"$stems$sep{\\\"id\\\":\\\"$stem\\\",\\\"filename\\\":\\\"$stem.wav\\\","
        "\\\"sampleRate\\\":16000,\\\"channels\\\":$channels,\\\"frames\\\":64000}\"\n"
        "  sep=\",\"\n"
        "done\n"
        "cat > \"$staging/run-info.json\" <<EOF\n"
        "{\n"
        "  \"model\": {\"name\": \"$model\", \"repo\": \"adefossez/HTDemucs-6s\", \"revision\": \"$revision\",\n"
        "             \"checkpoints\": [{\"filename\": \"fake.ckpt\", "
        "\"sha256\": \"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc\", "
        "\"sizeBytes\": 1}]},\n"
        "  \"runtime\": {\"pythonVersion\": \"fake\", \"demucsVersion\": \"fake\", "
        "\"torchVersion\": \"fake\"},\n"
        "  \"settings\": {\"model\": \"$model\", \"device\": \"$device\", \"shifts\": $shifts, "
        "\"overlap\": $overlap, \"segmentSeconds\": $segment, \"int24\": $int24, "
        "\"clipMode\": \"rescale\"},\n"
        "  \"source\": {\"sampleRate\": 16000, \"channels\": $channels, \"frames\": 64000},\n"
        "  \"stems\": [$stems]\n"
        "}\n"
        "EOF\n"
        "status_write \"done\" 1 \"fake separation complete\"\n");
    auto settings = fakeDemucsSettings(script, storage, cache);
    settings.twoGuitars = inTwoGuitars;

    NeuralNoteAudioProcessor processor;
    auto& controller = processor.getStemWorkflowController();

    juce::File staging;
    std::int64_t pid = 0;
    check(startFakeSeparation(controller, source, storage, settings, staging, pid),
          "successful fake child launched");

    const bool ready = pumpUntil([&controller] {
        return controller.state() == StemWorkflowController::State::Ready
               || controller.state() == StemWorkflowController::State::Failed;
    }, 15000);
    check(ready, "successful fake separation settles");
    check(controller.state() == StemWorkflowController::State::Ready,
          "successful fake separation publishes a saved set");
    check(waitForChildToDisappear(pid, 3000), "successful fake child has exited");

    const std::vector<juce::File> sets = StemSet::findSetDirectories(storage);
    check(sets.size() == 1, "successful fake separation publishes exactly one set");

    if (sets.size() == 1) {
        std::string error;
        const auto manifest = StemSet::readManifest(StemSet::manifestFileFor(sets.front()), &error);
        check(manifest.has_value(), "published set manifest is readable: " + error);
        check(manifest.has_value() && manifest->stems.size() == (inTwoGuitars ? 8 : 6),
              "published set contains native stems and the requested guitar estimates");

        if (manifest.has_value()) {
            const auto statuses = StemSet::validateStemFiles(sets.front(), *manifest, true);
            bool all_valid = statuses.size() == (inTwoGuitars ? 8 : 6);

            for (const auto& status: statuses) {
                all_valid = all_valid && status.valid;
            }

            check(all_valid, "all six published stems are valid");
        }

        const juce::String log_text = sets.front().getChildFile("separation.log").loadFileAsString();
        check(log_text.contains("fake stdout line"), "stdout is captured in the separation log");
        check(log_text.contains("fake stderr line"), "stderr is captured in the separation log");

        if (!inTwoGuitars && !inStereo) {
            // The legacy mono set must not be advertised as two independent stereo sources.
            check(!controller.splitSavedGuitars(storage, &error), "mono native sets cannot be spatially split");
        } else if (inTwoGuitars) {
            const auto originalDirectory = controller.setDirectory();
            const auto originalIdentity = controller.manifest()->setId;
            // Reuse does not need the configured runtime, input file or model cache.
            source.deleteFile();
            script.deleteFile();
            cache.deleteRecursively();
            check(controller.openSet(originalDirectory, &error), "derived saved set reopens without a runtime or original mix");
            check(pumpUntil([&] { return !controller.isBusy(); }, 5000), "derived saved-set validation settles");
            check(controller.state() == StemWorkflowController::State::Ready
                  && controller.manifest()->setId == originalIdentity, "reopening preserves the two-guitar source identity");
            check(controller.manifest()->findStem("guitar_1") && controller.manifest()->findStem("guitar_2"),
                  "both guitar sources survive saved-set reopening");
        } else {
            const auto oldDirectory = controller.setDirectory();
            const auto oldId = controller.manifest()->setId;
            source.deleteFile(); script.deleteFile(); cache.deleteRecursively();
            check(controller.splitSavedGuitars(storage, &error), "saved stereo stems split without a runtime: " + error);
            check(pumpUntil([&] { return !controller.isBusy(); }, 15000), "native-only guitar derivation settles");
            check(controller.state() == StemWorkflowController::State::Ready
                  && controller.manifest()->stems.size() == 8 && controller.manifest()->setId != oldId,
                  "saved guitar derivation publishes a distinct eight-source set");
            const auto oldManifest = StemSet::readManifest(StemSet::manifestFileFor(oldDirectory), &error);
            check(oldManifest && oldManifest->stems.size() == 6 && oldManifest->setId == oldId,
                  "the original native saved set remains unchanged");
            if (controller.manifest() && controller.manifest()->stems.size() == 8) {
                BatchQueueController batch(processor, storage.getChildFile("guitar-queue.json"));
                batch.setInferenceFunction([](const BatchJob::Configuration&, const juce::File&,
                                               const BatchTranscriptionAdapter::CancelQuery&,
                                               std::vector<NoteEvent>& out, std::string&) {
                    out = {makeNote(1.0, 1.5, 60)}; // Identical simultaneous note in both source parts.
                    return true;
                });
                for (const auto* id : {"guitar_1", "guitar_2"}) {
                    const auto* stem = controller.manifest()->findStem(id);
                    auto job = makeBatchQueueJob(controller.setDirectory().getChildFile(juce::String(stem->relativePath)), storage, id);
                    job.stemProvenance = BatchJob::StemProvenance {
                        .setId = controller.manifest()->setId, .stemId = id,
                        .originalSourceHash = controller.manifest()->source.contentHash,
                        .stemContentHash = stem->contentHash, .sourceOffsetSeconds = 0.0,
                    };
                    check(batch.addJob(job, &error), "a derived guitar source queues independently: " + error);
                }
                batch.startDispatch(); pump(batch, 200);
                std::set<std::string> outputNames, sourceIds;
                for (const auto& job : batch.document().jobs) {
                    check(job.state == BatchJob::State::Completed, "each guitar completes independently with injected notes");
                    const auto midi = storage.getChildFile(juce::String(job.artifacts.baseMidiName));
                    check(BatchOutputs::validateMidiFile(midi).noteCount == 1,
                          "the identical note is retained in each guitar MIDI, not deduplicated across sources");
                    juce::MidiFile mf;
                    auto input = midi.createInputStream();
                    check(input && mf.readFrom(*input), "derived guitar MIDI parses");
                    mf.convertTimestampTicksToSeconds();
                    for (int track = 0; track < mf.getNumTracks(); ++track)
                        for (int i = 0; i < mf.getTrack(track)->getNumEvents(); ++i) {
                            const auto& message = mf.getTrack(track)->getEventPointer(i)->message;
                            if (message.isNoteOn()) check(std::abs(message.getTimeStamp() - 1.0) < .001,
                                                         "both guitar results keep their shared elapsed origin");
                        }
                    const auto saved = BatchOutputs::readManifest(storage.getChildFile(BatchOutputs::manifestNameFor(job.artifacts.baseMidiName)), &error);
                    check(saved && saved->stemProvenance && saved->stemProvenance->stemId == job.stemProvenance->stemId,
                          "export retains the guitar source provenance");
                    outputNames.insert(job.artifacts.baseMidiName); sourceIds.insert(job.stemProvenance->stemId);
                }
                check(outputNames.size() == 2 && sourceIds.size() == 2, "both guitar performances retain distinct output and source identities");
            }
        }
    }

    source.deleteFile();
    storage.deleteRecursively();
    cache.deleteRecursively();
}

void testStemControllerFailedFakeSeparationKeepsDiagnostics()
{
    const juce::File source = writeMonoWav("nn-stem-failure-source-" + juce::Uuid().toString() + ".wav",
                                           makeStepAudio(0.2));
    const juce::File storage = uniqueTestDirectory("stem-failure");
    const juce::File cache = uniqueTestDirectory("stem-failure-cache");
    const juce::File script = writeFakeAdapterScript(
        storage, "failure.sh",
        "status_write \"separating\" 0 \"fake failure detail\"\n"
        "printf 'fake failure stdout\\n'\n"
        "printf 'fake failure stderr\\n' >&2\n"
        "status_write \"failed\" 0 \"fake failure detail\"\n"
        "exit 7\n");
    const auto settings = fakeDemucsSettings(script, storage, cache);

    NeuralNoteAudioProcessor processor;
    auto& controller = processor.getStemWorkflowController();

    juce::File staging;
    std::int64_t pid = 0;
    check(startFakeSeparation(controller, source, storage, settings, staging, pid),
          "failing fake child launched");

    const bool failed = pumpUntil([&controller] {
        return controller.state() == StemWorkflowController::State::Failed;
    }, 5000);
    check(failed, "a non-zero fake child exit settles as Failed");
    check(controller.message().contains("fake failure detail"), "failure keeps the adapter's detail");
    check(waitForChildToDisappear(pid, 3000), "failed fake child has exited");
    check(StemSet::findSetDirectories(storage).empty(), "a failed separation publishes no set");

    if (staging != juce::File()) {
        const juce::String log_text = staging.getChildFile("separation.log").loadFileAsString();
        check(log_text.contains("fake failure stdout"), "failed child stdout is retained");
        check(log_text.contains("fake failure stderr"), "failed child stderr is retained");
    }

    source.deleteFile();
    storage.deleteRecursively();
    cache.deleteRecursively();
}

void testStemControllerDestructionStopsRunningFakeChild()
{
    const juce::File source = writeMonoWav("nn-stem-destroy-source-" + juce::Uuid().toString() + ".wav",
                                           makeStepAudio(0.2));
    const juce::File storage = uniqueTestDirectory("stem-destroy");
    const juce::File cache = uniqueTestDirectory("stem-destroy-cache");
    const juce::File script = writeFakeAdapterScript(
        storage, "destroy.sh",
        "status_write \"separating\" 0 \"fake destroy adapter\"\n"
                "exec sleep 8\n");
    const auto settings = fakeDemucsSettings(script, storage, cache);
    const auto callbacks = std::make_shared<std::atomic<int>>(0);
    juce::File staging;
    std::int64_t pid = 0;

    {
        NeuralNoteAudioProcessor processor;
        auto& controller = processor.getStemWorkflowController();
        controller.setOnChanged([callbacks] { ++*callbacks; });
        check(startFakeSeparation(controller, source, storage, settings, staging, pid),
              "child for destruction test launched");
    }

    check(waitForChildToDisappear(pid, 3000), "controller destruction kills the running child");
    const int callbacks_at_destruction = callbacks->load();
    pumpFor(200);
    check(callbacks->load() == callbacks_at_destruction,
          "no controller callback runs after destruction");

    source.deleteFile();
    storage.deleteRecursively();
    cache.deleteRecursively();
}
void testStemControllerCancelledPreparationCallbackNeverLaunches()
{
    const juce::File source_a = writeMonoWav("nn-stem-stale-prepare-a-" + juce::Uuid().toString() + ".wav",
                                             makeStepAudio(0.2));
    const juce::File source_b = writeMonoWav("nn-stem-stale-prepare-b-" + juce::Uuid().toString() + ".wav",
                                             makeStepAudio(0.3));
    const juce::File storage_a = uniqueTestDirectory("stem-stale-prepare-a");
    const juce::File storage_b = uniqueTestDirectory("stem-stale-prepare-b");
    const juce::File cache_a = uniqueTestDirectory("stem-stale-prepare-cache-a");
    const juce::File cache_b = uniqueTestDirectory("stem-stale-prepare-cache-b");
    const juce::File script_a = writeFakeAdapterScript(
        storage_a, "stale-prepare.sh",
        "status_write \"separating\" 0 \"stale preparation adapter\"\n"
        "exec sleep 8\n");
    const juce::File script_b = writeFakeAdapterScript(
        storage_b, "next-operation.sh",
        "status_write \"separating\" 0 \"next operation adapter\"\n"
        "exec sleep 8\n");
    const auto settings_a = fakeDemucsSettings(script_a, storage_a, cache_a);
    const auto settings_b = fakeDemucsSettings(script_b, storage_b, cache_b);
    ControlledWorkerGate gate({"prepare-complete"});
    std::string error;

    {
        NeuralNoteAudioProcessor processor;
        auto& controller = processor.getStemWorkflowController();
        StemWorkflowTestAccess::setWorkerGate(controller, [&gate](const char* inStage) { gate(inStage); });

        check(controller.startSeparation(source_a, settings_a, &error),
              "cancelled preparation fixture starts: " + error);
        check(gate.waitUntilReached("prepare-complete", 5000),
              "the first preparation is paused before its completion callback");

        controller.cancel();
        check(controller.state() == StemWorkflowController::State::Cancelled,
              "cancelling preparation settles before the old callback is released");

        check(controller.startSeparation(source_b, settings_b, &error),
              "a new preparation starts after cancelling the first: " + error);
        const std::uint64_t next_id = StemWorkflowTestAccess::operationId(controller);

        gate.release("prepare-complete");

        check(pumpUntil([&controller] {
                  return controller.state() == StemWorkflowController::State::Running;
              }, 5000), "the next operation reaches Running");
        check(pumpUntil([&storage_b] {
                  return readChildPid(storage_b.getChildFile("child.pid")) > 0;
              }, 5000), "the next operation launches its own child");
        pumpFor(100);

        check(StemWorkflowTestAccess::operationId(controller) == next_id,
              "the next operation still owns the controller");
        check(controller.state() == StemWorkflowController::State::Running,
              "the stale preparation callback cannot change the next operation's state");
        check(!storage_a.getChildFile("child.pid").existsAsFile()
                  && !storage_a.getChildFile("child-staging.txt").existsAsFile(),
              "the cancelled preparation never launches its child");
        check(StemSet::findSetDirectories(storage_a).empty(),
              "the cancelled preparation publishes no saved set");

        controller.cancel();
        check(pumpUntil([&controller] {
                  return controller.state() == StemWorkflowController::State::Cancelled;
              }, 3000), "the next operation cancels for cleanup");
        check(waitForChildToDisappear(readChildPid(storage_b.getChildFile("child.pid")), 3000),
              "the next operation's child exits during cleanup");
    }

    source_a.deleteFile();
    source_b.deleteFile();
    storage_a.deleteRecursively();
    storage_b.deleteRecursively();
    cache_a.deleteRecursively();
    cache_b.deleteRecursively();
}

void testStemControllerStaleMatchCallbacksDoNotChangeNextOperation()
{
    const juce::File source_a = writeMonoWav("nn-stem-stale-match-a-" + juce::Uuid().toString() + ".wav",
                                             makeStepAudio(0.2));
    const juce::File source_b = writeMonoWav("nn-stem-stale-match-b-" + juce::Uuid().toString() + ".wav",
                                             makeStepAudio(0.4));
    const juce::File storage = uniqueTestDirectory("stem-stale-match");
    const juce::File cache = uniqueTestDirectory("stem-stale-match-cache");
    const juce::File next_script = writeFakeAdapterScript(
        storage, "next-under-stale-match.sh",
        "status_write \"separating\" 0 \"next operation adapter\"\n"
        "exec sleep 8\n");
    const auto match_settings = fakeDemucsSettings(next_script, storage, cache);
    const auto next_settings = fakeDemucsSettings(next_script, storage, cache);

    const auto assert_next_operation_survives = [&](StemWorkflowController& inController,
                                                    const juce::File& inStorage,
                                                    const char* inWhat) {
        check(pumpUntil([&inController] {
                  return inController.state() == StemWorkflowController::State::Running;
              }, 5000), std::string(inWhat) + ": the next operation reaches Running");
        check(pumpUntil([&inStorage] {
                  return readChildPid(inStorage.getChildFile("child.pid")) > 0;
              }, 5000), std::string(inWhat) + ": the next operation launches its child");
        pumpFor(100);
        check(inController.state() == StemWorkflowController::State::Running,
              std::string(inWhat) + ": the stale match callback cannot change the next state");
        check(!inController.manifest().has_value() && inController.setDirectory() == juce::File(),
              std::string(inWhat) + ": the stale match callback cannot publish results");
        check(childIsAlive(readChildPid(inStorage.getChildFile("child.pid"))),
              std::string(inWhat) + ": the stale match callback cannot stop the next child");
        check(StemWorkflowTestAccess::holdsStorageLock(inController),
              std::string(inWhat) + ": the stale match callback cannot release the next lock");
        inController.cancel();
        check(pumpUntil([&inController] {
                  return inController.state() == StemWorkflowController::State::Cancelled;
              }, 3000), std::string(inWhat) + ": the next operation cancels for cleanup");
        check(waitForChildToDisappear(readChildPid(inStorage.getChildFile("child.pid")), 3000),
              std::string(inWhat) + ": the next child exits during cleanup");
    };

    // A found match queued before cancellation.
    {
        writeSavedSetFixture(storage, source_a, match_settings);
        ControlledWorkerGate gate({"match-found"});
        std::string error;
        NeuralNoteAudioProcessor processor;
        auto& controller = processor.getStemWorkflowController();
        StemWorkflowTestAccess::setWorkerGate(controller, [&gate](const char* inStage) { gate(inStage); });

        check(controller.findMatchingSet(source_a, match_settings, &error),
              "matching fixture starts: " + error);
        check(gate.waitUntilReached("match-found", 5000),
              "a found match is paused before its completion callback");
        controller.cancel();
        check(controller.state() == StemWorkflowController::State::Cancelled,
              "cancelling a found match settles immediately");
        check(controller.startSeparation(source_b, next_settings, &error),
              "the next operation starts after a cancelled found match: " + error);
        gate.release("match-found");
        assert_next_operation_survives(controller, storage, "stale match-found");
    }

    // A no-match result queued before cancellation.
    {
        const juce::File empty_storage = uniqueTestDirectory("stem-stale-no-match");
        const juce::File empty_cache = uniqueTestDirectory("stem-stale-no-match-cache");
        const juce::File script = writeFakeAdapterScript(
            empty_storage, "next-under-stale-no-match.sh",
            "status_write \"separating\" 0 \"next operation adapter\"\n"
            "exec sleep 8\n");
        const auto settings = fakeDemucsSettings(script, empty_storage, empty_cache);
        ControlledWorkerGate gate({"match-none"});
        std::string error;
        NeuralNoteAudioProcessor processor;
        auto& controller = processor.getStemWorkflowController();
        StemWorkflowTestAccess::setWorkerGate(controller, [&gate](const char* inStage) { gate(inStage); });

        check(controller.findMatchingSet(source_a, settings, &error),
              "no-match fixture starts: " + error);
        check(gate.waitUntilReached("match-none", 5000),
              "a no-match result is paused before its completion callback");
        controller.cancel();
        check(controller.state() == StemWorkflowController::State::Cancelled,
              "cancelling a no-match settles immediately");
        check(controller.startSeparation(source_b, settings, &error),
              "the next operation starts after a cancelled no-match: " + error);
        gate.release("match-none");
        assert_next_operation_survives(controller, empty_storage, "stale match-none");

        empty_storage.deleteRecursively();
        empty_cache.deleteRecursively();
    }

    // A matching error queued before cancellation.
    {
        const juce::File error_storage = uniqueTestDirectory("stem-stale-match-error");
        const juce::File error_cache = uniqueTestDirectory("stem-stale-match-error-cache");
        const juce::File error_source =
            writeMonoWav("nn-stem-stale-match-error-" + juce::Uuid().toString() + ".wav", makeStepAudio(0.2));
        const juce::File script = writeFakeAdapterScript(
            error_storage, "next-under-stale-match-error.sh",
            "status_write \"separating\" 0 \"next operation adapter\"\n"
            "exec sleep 8\n");
        const auto settings = fakeDemucsSettings(script, error_storage, error_cache);
        ControlledWorkerGate gate({"match-begin", "match-error"});
        std::string error;
        NeuralNoteAudioProcessor processor;
        auto& controller = processor.getStemWorkflowController();
        StemWorkflowTestAccess::setWorkerGate(controller, [&gate](const char* inStage) { gate(inStage); });

        check(controller.findMatchingSet(error_source, settings, &error),
              "matching error fixture starts: " + error);
        check(gate.waitUntilReached("match-begin", 5000),
              "the matching worker is paused before its input is removed");
        error_source.deleteFile();
        gate.release("match-begin");
        check(gate.waitUntilReached("match-error", 5000),
              "a matching error is paused before its completion callback");
        controller.cancel();
        check(controller.state() == StemWorkflowController::State::Cancelled,
              "cancelling a matching error settles immediately");
        const juce::File next_source =
            writeMonoWav("nn-stem-stale-match-error-next-" + juce::Uuid().toString() + ".wav", makeStepAudio(0.3));
        check(controller.startSeparation(next_source, settings, &error),
              "the next operation starts after a cancelled matching error: " + error);
        gate.release("match-error");
        assert_next_operation_survives(controller, error_storage, "stale match-error");

        next_source.deleteFile();
        error_storage.deleteRecursively();
        error_cache.deleteRecursively();
    }

    source_a.deleteFile();
    source_b.deleteFile();
    storage.deleteRecursively();
    cache.deleteRecursively();
}

void testStemControllerStaleValidationFailureCannotReleaseNextResources()
{
    const juce::File source_a = writeMonoWav("nn-stem-stale-validation-a-" + juce::Uuid().toString() + ".wav",
                                             makeStepAudio(0.2));
    const juce::File source_b = writeMonoWav("nn-stem-stale-validation-b-" + juce::Uuid().toString() + ".wav",
                                             makeStepAudio(0.35));
    const juce::File storage = uniqueTestDirectory("stem-stale-validation");
    const juce::File cache = uniqueTestDirectory("stem-stale-validation-cache");
    const juce::File failing_script = writeFakeAdapterScript(
        storage, "validation-failure.sh",
        "status_write \"separating\" 0 \"fake validation failure\"\n"
        "exit 0\n");
    const juce::File next_script = writeFakeAdapterScript(
        storage, "next-after-validation-failure.sh",
        "status_write \"separating\" 0 \"next operation adapter\"\n"
        "exec sleep 8\n");
    const auto failing_settings = fakeDemucsSettings(failing_script, storage, cache);
    const auto next_settings = fakeDemucsSettings(next_script, storage, cache);
    ControlledWorkerGate gate({"validate-error"});
    std::string error;

    {
        NeuralNoteAudioProcessor processor;
        auto& controller = processor.getStemWorkflowController();
        StemWorkflowTestAccess::setWorkerGate(controller, [&gate](const char* inStage) { gate(inStage); });

        check(controller.startSeparation(source_a, failing_settings, &error),
              "validation-failure fixture starts: " + error);
        check(pumpUntilGateReached(gate, "validate-error", 10000),
              "a validation failure is paused before its completion callback");
        check(controller.state() == StemWorkflowController::State::Validating,
              "the failing separation is validating when its callback is paused");

        controller.cancel();
        check(controller.state() == StemWorkflowController::State::Cancelled,
              "cancelling validation settles before the stale failure is released");

        check(controller.startSeparation(source_b, next_settings, &error),
              "the next operation starts after cancelled validation: " + error);
        gate.release("validate-error");

        check(pumpUntil([&controller] {
                  return controller.state() == StemWorkflowController::State::Running;
              }, 5000), "the next operation survives a stale validation failure");
        check(pumpUntil([&storage] {
                  return readChildPid(storage.getChildFile("child.pid")) > 0;
              }, 5000), "the next operation's child starts");
        pumpFor(100);

        check(controller.state() == StemWorkflowController::State::Running,
              "the stale validation failure cannot change the next state");
        check(!controller.manifest().has_value() && controller.setDirectory() == juce::File(),
              "the stale validation failure cannot publish results");
        check(childIsAlive(readChildPid(storage.getChildFile("child.pid"))),
              "the stale validation failure cannot stop the next child");
        check(StemWorkflowTestAccess::holdsStorageLock(controller),
              "the stale validation failure cannot release the next lock");

        controller.cancel();
        check(pumpUntil([&controller] {
                  return controller.state() == StemWorkflowController::State::Cancelled;
              }, 3000), "the next operation cancels for cleanup");
        check(waitForChildToDisappear(readChildPid(storage.getChildFile("child.pid")), 3000),
              "the next child exits during cleanup");
    }

    source_a.deleteFile();
    source_b.deleteFile();
    storage.deleteRecursively();
    cache.deleteRecursively();
}

void testStemControllerStaleOpenSetCallbackCannotTouchNextOperation()
{
    const juce::File source = writeMonoWav("nn-stem-stale-open-" + juce::Uuid().toString() + ".wav",
                                           makeStepAudio(0.2));
    const juce::File next_source = writeMonoWav("nn-stem-stale-open-next-" + juce::Uuid().toString() + ".wav",
                                                makeStepAudio(0.35));
    const juce::File storage = uniqueTestDirectory("stem-stale-open");
    const juce::File cache = uniqueTestDirectory("stem-stale-open-cache");
    const juce::File next_script = writeFakeAdapterScript(
        storage, "next-after-open.sh",
        "status_write \"separating\" 0 \"next operation adapter\"\n"
        "exec sleep 8\n");
    const auto settings = fakeDemucsSettings(next_script, storage, cache);
    const juce::File set_directory = writeSavedSetFixture(storage, source, settings);
    ControlledWorkerGate gate({"open-complete"});
    std::string error;

    {
        NeuralNoteAudioProcessor processor;
        auto& controller = processor.getStemWorkflowController();
        StemWorkflowTestAccess::setWorkerGate(controller, [&gate](const char* inStage) { gate(inStage); });

        check(controller.openSet(set_directory, &error), "saved-set opening fixture starts: " + error);
        check(gate.waitUntilReached("open-complete", 5000),
              "saved-set validation is paused before its completion callback");

        controller.cancel();
        check(controller.state() == StemWorkflowController::State::Cancelled,
              "cancelling saved-set validation settles before the callback is released");

        check(controller.startSeparation(next_source, settings, &error),
              "the next operation starts after cancelled saved-set validation: " + error);
        gate.release("open-complete");

        check(pumpUntil([&controller] {
                  return controller.state() == StemWorkflowController::State::Running;
              }, 5000), "the next operation survives a stale saved-set callback");
        check(pumpUntil([&storage] {
                  return readChildPid(storage.getChildFile("child.pid")) > 0;
              }, 5000), "the next operation's child starts");
        pumpFor(100);

        check(controller.state() == StemWorkflowController::State::Running
                  && !controller.manifest().has_value() && controller.setDirectory() == juce::File(),
              "the stale saved-set callback cannot publish results");
        check(childIsAlive(readChildPid(storage.getChildFile("child.pid"))),
              "the stale saved-set callback cannot stop the next child");
        check(StemWorkflowTestAccess::holdsStorageLock(controller),
              "the stale saved-set callback cannot release the next lock");

        controller.cancel();
        check(pumpUntil([&controller] {
                  return controller.state() == StemWorkflowController::State::Cancelled;
              }, 3000), "the next operation cancels for cleanup");
        check(waitForChildToDisappear(readChildPid(storage.getChildFile("child.pid")), 3000),
              "the next child exits during cleanup");
    }

    source.deleteFile();
    next_source.deleteFile();
    storage.deleteRecursively();
    cache.deleteRecursively();
}

void testStemControllerCancelDuringValidationPreventsPublication()
{
    const juce::File source = writeMonoWav("nn-stem-cancel-validation-" + juce::Uuid().toString() + ".wav",
                                           makeStepAudio(0.2));
    const juce::File storage = uniqueTestDirectory("stem-cancel-validation");
    const juce::File cache = uniqueTestDirectory("stem-cancel-validation-cache");
    const juce::File script = writeFakeAdapterScript(
        storage, "single-stem.sh",
        "status_write \"separating\" 0 \"fake single-stem adapter\"\n"
        "cp \"$input\" \"$staging/drums.wav\"\n"
        "cat > \"$staging/run-info.json\" <<EOF\n"
        "{\n"
        "  \"model\": {\"name\": \"$model\", \"repo\": \"adefossez/HTDemucs\", \"revision\": \"$revision\",\n"
        "             \"checkpoints\": [{\"filename\": \"fake.ckpt\", "
        "\"sha256\": \"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc\", "
        "\"sizeBytes\": 1}]},\n"
        "  \"runtime\": {\"pythonVersion\": \"fake\", \"demucsVersion\": \"fake\", "
        "\"torchVersion\": \"fake\"},\n"
        "  \"settings\": {\"model\": \"$model\", \"device\": \"$device\", \"shifts\": $shifts, "
        "\"overlap\": $overlap, \"segmentSeconds\": $segment, \"int24\": $int24, "
        "\"clipMode\": \"rescale\"},\n"
        "  \"source\": {\"sampleRate\": 16000, \"channels\": 1, \"frames\": 64000},\n"
        "  \"stems\": [{\"id\": \"drums\", \"filename\": \"drums.wav\", \"sampleRate\": 16000, "
        "\"channels\": 1, \"frames\": 64000}]\n"
        "}\n"
        "EOF\n"
        "status_write \"done\" 1 \"fake separation complete\"\n");
    auto settings = fakeDemucsSettings(script, storage, cache);
    settings.model = "htdemucs";
    ControlledWorkerGate gate({"validate-before-publish"});
    std::string error;

    {
        NeuralNoteAudioProcessor processor;
        auto& controller = processor.getStemWorkflowController();
        StemWorkflowTestAccess::setWorkerGate(controller, [&gate](const char* inStage) { gate(inStage); });

        check(controller.startSeparation(source, settings, &error),
              "publication fixture starts: " + error);
        check(pumpUntilGateReached(gate, "validate-before-publish", 15000),
              "validation reaches the publication commit point with a barrier");
        check(controller.state() == StemWorkflowController::State::Validating,
              "the separation is validating before the publication commit point");
        check(StemSet::findSetDirectories(storage).empty(),
              "nothing is published before the commit point");

        controller.cancel();
        check(controller.state() == StemWorkflowController::State::Cancelled,
              "cancellation before the commit point settles immediately");

        gate.release("validate-before-publish");
        pumpFor(200);

        check(controller.state() == StemWorkflowController::State::Cancelled,
              "the cancelled validation cannot publish after cancellation");
        check(StemSet::findSetDirectories(storage).empty(),
              "cancellation before the commit point leaves no published set");
        check(!controller.manifest().has_value() && controller.setDirectory() == juce::File(),
              "the cancelled validation exposes no results");
    }

    source.deleteFile();
    storage.deleteRecursively();
    cache.deleteRecursively();
}

void testStemControllerDestructionWithPendingPreparationDoesNotLaunch()
{
    const juce::File source = writeMonoWav("nn-stem-destroy-pending-" + juce::Uuid().toString() + ".wav",
                                           makeStepAudio(0.2));
    const juce::File storage = uniqueTestDirectory("stem-destroy-pending");
    const juce::File cache = uniqueTestDirectory("stem-destroy-pending-cache");
    const juce::File script = writeFakeAdapterScript(
        storage, "destroy-pending.sh",
        "status_write \"separating\" 0 \"fake destroy adapter\"\n"
        "exec sleep 8\n");
    const auto settings = fakeDemucsSettings(script, storage, cache);
    const auto callbacks = std::make_shared<std::atomic<int>>(0);
    ControlledWorkerGate gate({"prepare-complete"});
    std::string error;

    {
        NeuralNoteAudioProcessor processor;
        auto& controller = processor.getStemWorkflowController();
        controller.setOnChanged([callbacks] { ++*callbacks; });
        StemWorkflowTestAccess::setWorkerGate(controller, [&gate](const char* inStage) { gate(inStage); });

        check(controller.startSeparation(source, settings, &error),
              "destruction fixture starts: " + error);
        check(gate.waitUntilReached("prepare-complete", 5000),
              "preparation is pending before the controller is destroyed");
        gate.release("prepare-complete");
    }

    const int callbacks_after_destruction = callbacks->load();
    pumpFor(200);
    check(callbacks->load() == callbacks_after_destruction,
          "no pending preparation callback runs after destruction");
    check(!storage.getChildFile("child.pid").existsAsFile()
              && !storage.getChildFile("child-staging.txt").existsAsFile(),
          "a pending preparation callback cannot launch a child after destruction");
    check(StemSet::findSetDirectories(storage).empty(),
          "a pending preparation callback cannot publish after destruction");

    source.deleteFile();
    storage.deleteRecursively();
    cache.deleteRecursively();
}

} // namespace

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

    testStemSetValidationAcceptsAlignedStems();
    testStemSetValidationRejectsMismatchedStemHeaders();
    testStemSetValidationRejectsSourceDurationMismatch();
    testStemSetValidationAllowsResampledAlignedStems();
    testStemControllerRejectsAdapterMetadataMismatchBeforePublication();
    testTranscriptionStartGuardRefusesActiveStemOperation();

    testStemControllerPollsWhileSilentChildRunsAndCancelsQuickly();
    testStemControllerDrainsLargeOutputWhileChildIsAlive();
    testStemControllerSuccessfulFakeSeparationPublishesSixStems();
    testStemControllerSuccessfulFakeSeparationPublishesSixStems(true);
    testStemControllerSuccessfulFakeSeparationPublishesSixStems(false, true);
    testStemControllerFailedFakeSeparationKeepsDiagnostics();
    testStemControllerDestructionStopsRunningFakeChild();
    testStemControllerCancelledPreparationCallbackNeverLaunches();
    testStemControllerStaleMatchCallbacksDoNotChangeNextOperation();
    testStemControllerStaleValidationFailureCannotReleaseNextResources();
    testStemControllerStaleOpenSetCallbackCannotTouchNextOperation();
    testStemControllerCancelDuringValidationPreventsPublication();
    testStemControllerDestructionWithPendingPreparationDoesNotLaunch();

    if (gFailures > 0) {
        std::cout << gFailures << " check(s) failed" << std::endl;
        return 1;
    }

    std::cout << "All integration checks passed" << std::endl;
    return 0;
}
