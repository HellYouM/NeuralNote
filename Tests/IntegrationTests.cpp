//
// Created by Damien Ronssin on 18.10.26.
//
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
#include <string>
#include <vector>

#include "PluginProcessor.h"
#include "NnId.h"
#include "SourceAudioManager.h"
#include "TranscriptionManager.h"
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

int main(int, char**)
{
    const juce::ScopedJuceInitialiser_GUI juce_init;

    testTimingRefinementRejectsInvalidRequests();
    testTimingRefinementTransaction();
    testTimingRefinementCancelAndReject();
    testDynamicsRejectsInvalidRequests();
    testDynamicsTransaction();
    testDynamicsCancelAndReject();
    testDynamicsFullMixTransaction();
    testTimingThenDynamicsComposition();
    testDynamicsThenTimingComposition();

    if (gFailures > 0) {
        std::cout << gFailures << " check(s) failed" << std::endl;
        return 1;
    }

    std::cout << "All integration checks passed" << std::endl;
    return 0;
}
