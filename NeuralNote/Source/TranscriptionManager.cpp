// Modified by HellYouM for the NeuralNote fork.

//
// Created by Damien Ronssin on 02.06.2024.
//

#include "TranscriptionManager.h"
#include "PluginProcessor.h"
#include "NeuralNoteMainView.h"
#include "InstrumentInfo.h"
#include "InstrumentPresetState.h"
#include "InstrumentSelection.h"
#include "NNFileUtils.h"
#include "NnGlobalSettings.h"
#include "NnLogger.h"
#include "StemWorkflowController.h"
#include "TranscriptionConstants.h"

#include <algorithm>

namespace
{
// The layout of the saved TRANSCRIPTION tree and its notes.
constexpr int TRANSCRIPTION_FORMAT_VERSION = 1;

// The layout of the saved PARTIAL_TRANSCRIPTION tree.
constexpr int PARTIAL_TRANSCRIPTION_FORMAT_VERSION = 1;

// The optional REGION_RETRY child of TRANSCRIPTION. Working notes stay in the legacy NOTES field.
constexpr int REGION_RETRY_FORMAT_VERSION = 1;

std::string deviceLabel(const ComputeDeviceChoice& inDevice)
{
    if (inDevice.isAuto()) {
        return "auto";
    }

    return inDevice.name + " #" + std::to_string(inDevice.ordinal);
}

// Note times are saved to the microsecond. JUCE trims the trailing zeros, so a time on the model's
// 10 ms grid is written as e.g. "0.33".
constexpr int SAVED_TIME_DECIMAL_PLACES = 6;

/**
 * Reads the notes notesToJson wrote. Any malformed entry rejects the whole list; a note starting
 * outside [0, inDuration] is dropped. The end is not bounded: a note left open at the end of the
 * audio ends 10 ms after its onset, which can be past the last sample.
 */
std::optional<std::vector<NoteEvent>> parseNotes(const String& inJson, double inDuration)
{
    const var parsed = JSON::parse(inJson);
    const Array<var>* entries = parsed.getArray();

    if (entries == nullptr) {
        return std::nullopt;
    }

    std::vector<NoteEvent> notes;
    notes.reserve(static_cast<std::size_t>(entries->size()));

    for (const var& entry: *entries) {
        const Array<var>* fields = entry.getArray();

        if (fields == nullptr || fields->size() != 4) {
            return std::nullopt;
        }

        NoteEvent note;
        note.startTime = fields->getReference(0);
        note.endTime = fields->getReference(1);
        note.pitch = fields->getReference(2);
        note.program = fields->getReference(3);
        note.amplitude = FIXED_NOTE_AMPLITUDE;

        const bool valid_times =
            std::isfinite(note.startTime) && std::isfinite(note.endTime) && note.endTime >= note.startTime;
        const bool valid_pitch = note.pitch >= MIN_MIDI_NOTE && note.pitch <= MAX_MIDI_NOTE;
        const bool valid_program = note.program >= 0 && note.program < NUM_INSTRUMENT_IDS;

        if (!valid_times || !valid_pitch || !valid_program) {
            return std::nullopt;
        }

        if (note.startTime >= 0.0 && note.startTime <= inDuration) {
            notes.push_back(note);
        }
    }

    return notes;
}

/**
 * Whether two reads of the same notes agree on everything but amplitude. The amplitude-bearing
 * extension is trusted only when it still describes the legacy notes, so a stale or unrelated blob
 * cannot silently replace a valid transcription with a different velocity result.
 */
bool sameNoteIdentity(const std::vector<NoteEvent>& inA, const std::vector<NoteEvent>& inB)
{
    if (inA.size() != inB.size()) {
        return false;
    }

    for (std::size_t i = 0; i < inA.size(); ++i) {
        if (inA[i].pitch != inB[i].pitch || inA[i].program != inB[i].program
            || !juce::exactlyEqual(inA[i].startTime, inB[i].startTime)
            || !juce::exactlyEqual(inA[i].endTime, inB[i].endTime)) {
            return false;
        }
    }

    return true;
}

String notesToJson(const std::vector<NoteEvent>& inNotes)
{
    Array<var> entries;
    entries.ensureStorageAllocated(static_cast<int>(inNotes.size()));

    for (const NoteEvent& note: inNotes) {
        entries.add(Array<var> {note.startTime, note.endTime, note.pitch, note.program});
    }

    const auto format =
        JSON::FormatOptions {}.withSpacing(JSON::Spacing::none).withMaxDecimalPlaces(SAVED_TIME_DECIMAL_PLACES);

    return JSON::toString(entries, format);
}

const char* outcomeToString(MuscriptorEngine::Outcome inOutcome)
{
    switch (inOutcome) {
        case MuscriptorEngine::Outcome::Success:
            return "success";
        case MuscriptorEngine::Outcome::Cancelled:
            return "cancelled";
        case MuscriptorEngine::Outcome::Failed:
            return "failed";
        case MuscriptorEngine::Outcome::CannotResume:
            return "cannot resume";
    }

    return "unknown";
}
} // namespace

TranscriptionManager::TranscriptionManager(NeuralNoteAudioProcessor* inProcessor)
    : mProcessor(inProcessor)
    , mThreadPool(1)
{
    mJobLambda = [this] { _runModel(); };

    startTimerHz(30);
}

TranscriptionManager::~TranscriptionManager()
{
    stopTimer();

    // The retry controller owns the engine while its worker runs, and is declared after it, so it
    // is destroyed before the engine. Ask it to stop here; its destructor reaps the worker.
    mRetryController.cancel();

    // ~ThreadPool waits 5 s and then kills the thread by force. Cancel and wait here instead, long
    // enough for GPU backend initialisation, which cannot be interrupted and took about 20 s on
    // the first run after a new build.
    mMuscriptorEngine.cancel();

    const bool jobs_finished = mThreadPool.removeAllJobs(true, 30000);
    jassertquiet(jobs_finished);
}

void TranscriptionManager::timerCallback()
{
    _catchUpSynthInstrumentsOnceFontReady();

    // The retry worker publishes only through the controller, and validation of what it produced
    // belongs here: it reads the accepted notes, the state tree and the audio duration.
    mRetryController.poll();

    if (mRetryController.isReviewing()) {
        if (!mRetryCompositionReady) {
            _validateReviewedRetryCandidate();
        }
    } else if (mRetryCompositionReady) {
        // The candidate was rejected, cancelled or failed after review started.
        mRetryCompositionReady = false;
        mRetryComposition = {};
        _stopRetryPreview(true);
    }

    mRetryPending.store(mRetryController.isRunning() || mRetryController.isReviewing()
                        || mRetryController.isWorkerActive());

    if (mResetEngineAfterRetry && !mRetryController.isWorkerActive()) {
        // clear() cancelled a retry but could not reset the engine while its worker could still be
        // inside transcribeToMIDI. The worker has now been reaped by poll().
        mMuscriptorEngine.reset();
        mResetEngineAfterRetry = false;
    }

    if (mJobFinished.exchange(false)) {
        _handleFinishedJob();
        return;
    }

    if (mJobActive) {
        _drainEngine();
    }
}

void TranscriptionManager::_drainEngine()
{
    // Gated on the drain having something, so this runs at the model's pace -- once per 5 s of
    // audio -- rather than at the timer's.
    if (mMuscriptorEngine.drainNewNotes(mRawNotes, mFinalizedThrough, mResumePoint, mResumeProgress)) {
        _updateSavedTranscription();
        _updatePostProcessing();
        _repaintPianoRoll();
    }
}

void TranscriptionManager::_runModel()
{
    mJobOutcome = mMuscriptorEngine.transcribeToMIDI(
        mJobModelSize,
        mJobDevice,
        mProcessor->getSourceAudioManager()->getDownsampledSourceAudioForTranscription().getWritePointer(0),
        mProcessor->getSourceAudioManager()->getNumSamplesDownAcquired(),
        mJobInstruments,
        mJobResumeFrom,
        mJobStartProgress);

    // Post-processing and the synth handoff belong to the message thread, which has been doing
    // both per chunk while this ran. All that is left here is to say so.
    //
    // Published last: the message thread treats this as the signal that the job is done with
    // everything it owns, and clearing while a job is in flight would race with it.
    mJobFinished = true;
}

void TranscriptionManager::_handleFinishedJob()
{
    using Outcome = MuscriptorEngine::Outcome;

    jassert(MessageManager::getInstance()->isThisTheMessageThread());

    // The job published its outcome as its last act, so nothing on the pool thread can touch the
    // state this manager owns from here on. Dropped before clear() runs below, which asserts it.
    mJobActive = false;

    if (mJobOutcome == Outcome::Success) {
        // Replaces what this job streamed rather than extending it: transcribe()'s own result is
        // authoritative, and the streamed one is missing any note the model never closed.
        auto final_notes = mMuscriptorEngine.takeFinalNotes();
        mRawNotes.resize(mNotesBeforeJob);
        mRawNotes.insert(mRawNotes.end(), final_notes.begin(), final_notes.end());
        mFinalizedThrough = mProcessor->getSourceAudioManager()->getAudioSampleDuration();
        mResumePoint.clear();
        mResumeProgress = 0.0f;

        // A full run replaces the notes the retry history described; its undo level would restore
        // notes from a transcription that no longer exists.
        mRetryHistory.reset(mRawNotes);
        mLastRetryProvenance.reset();
        mRetryPending.store(false);

        _updateSavedTranscription();
        _updatePostProcessing();
        mProcessor->setStateToPopulatedAudioAndMidiRegions();
        _repaintPianoRoll();
        NnLogger::write(NnLogger::Level::Info, "TranscriptionManager: job finished: success");
        return;
    }

    // Read before clearTranscription(), which resets the engine and with it the message.
    const String reason = mMuscriptorEngine.getLastErrorMessage();
    if (mBatchMode) mBatchError = reason.isEmpty() ? "Inference failed or was cancelled" : reason.toStdString();
    bool keep = !mDiscardOnStop && mJobOutcome != Outcome::CannotResume;

    if (keep) {
        // Whatever landed between the last timer tick and the stop belongs to the paused transcription.
        _drainEngine();
        keep = !mResumePoint.empty();
    }

    NnLogger::write(NnLogger::Level::Info,
                    String("TranscriptionManager: job finished: ") + outcomeToString(mJobOutcome)
                        + (keep ? ", can be resumed" : ", cleared"));

    if (keep) {
        mProcessor->setStateToPaused();
        _repaintPianoRoll();
    } else {
        // Back to where the transcribe button was, with the audio still loaded: stopping a run
        // the user misconfigured should not cost them the file as well.
        mProcessor->clearTranscription();
    }

    if (mJobOutcome == Outcome::Failed && !mBatchMode) {
        String message = reason.isEmpty() ? String("The transcription model could not be loaded or run.")
                                          : "The transcription model could not be loaded or run: " + reason + ".";

        if (keep) {
            message += " What was transcribed so far is kept, and can be resumed.";
        }

        NativeMessageBox::showMessageBoxAsync(MessageBoxIconType::NoIcon, "Transcription failed.", message);
    }

    if (mJobOutcome == Outcome::CannotResume && !mBatchMode) {
        NativeMessageBox::showMessageBoxAsync(MessageBoxIconType::NoIcon,
                                              "Transcription could not be resumed.",
                                              "The paused transcription does not match the loaded audio. "
                                              "Transcribe again to start over.");
    }
}

void TranscriptionManager::_updatePostProcessing()
{
    jassert(mProcessor->hasTranscription());

    if (mProcessor->hasTranscription()) {
        // Always re-derived from the raw model notes by TranscriptionResult, which also notifies
        // its listeners: that is how the preset panel's exclusion count follows a streaming
        // transcription, whose chunks change no value-tree property.
        const InstrumentPresetSettings::NoteRangeSettings range =
            InstrumentPresetState::getRangeSettings(mProcessor->getValueTree());
        mTranscriptionResult.updateFromRawNotes(mRawNotes, range);

        // Before the notes reach the scheduler, so no note can arrive at the synth for an
        // instrument that has no player yet. Creating one allocates and touches the list the audio
        // thread walks, so it happens here on the message thread rather than on demand.
        _ensureSynthInstruments();

        // After the synth has players for them, so the faders it pushes land somewhere.
        mProcessor->getInstrumentMixer()->rebuildFromNotes(mTranscriptionResult.getNotes());

        // For the synth. A copy, because the result's notes are what the piano roll draws and the
        // scheduler takes ownership of what it is given. Removing a note here is how a range edit
        // releases a note that is sounding.
        auto notes_to_play = mTranscriptionResult.getNotes();
        mProcessor->getPlayer()->getSynthController()->setNotes(notes_to_play);
    }
}

TranscriptionResult& TranscriptionManager::getTranscriptionResult()
{
    return mTranscriptionResult;
}

void TranscriptionManager::refreshPostProcessing()
{
    jassert(MessageManager::getInstance()->isThisTheMessageThread());

    // Only a finished transcription can have its range edited in this phase: while one is running
    // or paused the selection is fixed, and reprocessing would publish a result the engine is still
    // adding to.
    if (mProcessor->getState() != PopulatedAudioAndMidiRegions) {
        return;
    }

    // A reviewed candidate was composed with the range and instrument selection of its run. Changing
    // either would make what is on screen no longer what accepting would commit, so drop it now
    // rather than at the accept-time guard.
    if (mRetryController.isReviewing()) {
        std::string stale_error;

        if (!_retryRequestStillCurrent(stale_error)) {
            mRetryController.fail(stale_error);
            mRetryComposition = {};
            mRetryCompositionReady = false;
            _stopRetryPreview(true);
            mRetryPending.store(false);
        }
    }

    _updatePostProcessing();
    _repaintPianoRoll();
}

bool TranscriptionManager::isRegionRetryActive() const
{
    return mRetryController.isRunning() || mRetryController.isReviewing() || mRetryController.isWorkerActive();
}

bool TranscriptionManager::canUndoRegionRetry() const
{
    return mProcessor->getState() == PopulatedAudioAndMidiRegions && mRetryHistory.canUndo()
           && !isRegionRetryActive();
}

bool TranscriptionManager::isRegionRetryPreviewCandidate() const
{
    return mRegionRetryPreviewCandidate;
}

RegionRetryController& TranscriptionManager::getRegionRetryController()
{
    return mRetryController;
}

const RegionRetryController& TranscriptionManager::getRegionRetryController() const
{
    return mRetryController;
}

const RegionRetry::Composition& TranscriptionManager::getRegionRetryComposition() const
{
    return mRetryComposition;
}

bool TranscriptionManager::startRegionRetry(const RegionRetry::SourceInterval& inSelection,
                                            double inContextSeconds,
                                            std::string* outError)
{
    return startRegionRetry(inSelection,
                            inContextSeconds,
                            InstrumentSelection::get(mProcessor->getValueTree()),
                            outError);
}

bool TranscriptionManager::startRegionRetry(const RegionRetry::SourceInterval& inSelection,
                                            double inContextSeconds,
                                            const std::vector<msl::InstrumentGroup>& inGroups,
                                            std::string* outError)
{
    return startRegionRetry(inSelection,
                            inContextSeconds,
                            inGroups,
                            RegionRetry::ReplacementScope {},
                            outError);
}

bool TranscriptionManager::startRegionRetry(const RegionRetry::SourceInterval& inSelection,
                                            double inContextSeconds,
                                            const std::vector<msl::InstrumentGroup>& inGroups,
                                            const RegionRetry::ReplacementScope& inScope,
                                            std::string* outError)
{
    jassert(MessageManager::getInstance()->isThisTheMessageThread());

    if (outError) {
        outError->clear();
    }

    const auto fail = [outError](const std::string& inMessage) {
        if (outError) {
            *outError = inMessage;
        }
        return false;
    };

    if (mProcessor->getState() != PopulatedAudioAndMidiRegions) {
        return fail("A finished transcription is required before retrying a passage.");
    }
    if (mProcessor->getStemWorkflowController().isBusy())
        return fail("Wait for the stem operation to finish before retrying a passage.");

    if (mJobActive.load()) {
        return fail("Wait for the current transcription to stop before retrying a passage.");
    }

    if (mResetEngineAfterRetry) {
        return fail("The previous retry is still stopping.");
    }

    if (!mTranscriptionModelSize.has_value()) {
        return fail("This transcription has no model recorded.");
    }

    if (mRetryController.isRunning() || mRetryController.isReviewing()) {
        return fail("A retry is already in progress.");
    }

    if (mRetryController.isWorkerActive()) {
        return fail("The previous retry is still stopping.");
    }

    if (!NNFileUtils::isModelInstalled(*mTranscriptionModelSize)) {
        return fail("The model that produced this transcription is no longer installed.");
    }

    auto* source = mProcessor->getSourceAudioManager();
    const double duration = source->getAudioSampleDuration();
    const RegionRetry::CropPlan crop =
        RegionRetry::planCrop(inSelection, inContextSeconds, TRANSCRIPTION_SAMPLE_RATE, source->getNumSamplesDownAcquired());

    if (!crop.valid) {
        return fail(crop.error);
    }

    if (crop.effectiveContext.end > duration + 1e-9) {
        return fail("The retry range extends past the end of the audio.");
    }

    auto crop_audio =
        std::make_shared<AudioBuffer<float>>(source->createDownsampledCrop(crop.firstSample, crop.numSamples));

    if (crop_audio->getNumSamples() != crop.numSamples) {
        return fail("The selected audio could not be copied for the retry.");
    }

    const InstrumentPresetSettings::Settings settings =
        InstrumentPresetState::getSettings(mProcessor->getValueTree());
    std::vector<msl::InstrumentGroup> groups = inGroups;
    std::sort(groups.begin(), groups.end());
    groups.erase(std::unique(groups.begin(), groups.end()), groups.end());

    // The replacement scope is normalized here once: out-of-scope notes stay protected, so an
    // unknown group would otherwise silently replace nothing.
    RegionRetry::ReplacementScope scope = inScope;

    if (scope.mode == RegionRetry::ReplacementScope::Mode::SelectedInstruments) {
        std::string scope_error;
        std::optional<RegionRetry::ReplacementScope> normalized =
            RegionRetry::ReplacementScope::selected(scope.groups, &scope_error);

        if (!normalized.has_value()) {
            return fail(scope_error);
        }

        scope = *normalized;

        // Without an explicit conditioning list the user conditioned on nothing less than all
        // instruments by using the retry at all, so a selected subset is fine.
        if (!groups.empty()) {
            for (const msl::InstrumentGroup replacement: scope.groups) {
                if (std::find(groups.begin(), groups.end(), replacement) == groups.end()) {
                    return fail("The replacement scope must be part of the conditioning groups.");
                }
            }
        }
    }

    const std::string profile_label =
        settings.profileLabel.empty() ? settings.presetId : settings.profileLabel;
    const ModelSize model_size = *mTranscriptionModelSize;
    const ComputeDeviceChoice device = NnGlobalSettings::getComputeDevice();

    mRetryModelSize = model_size;
    mRetryDeviceLabel = deviceLabel(device);
    mRetryOperation = RetryOperation::ModelRetry;
    mTimingProposal = {};
    mPendingTimingProposal.reset();
    mDynamicsResult = {};
    mPendingDynamicsResult.reset();
    mRetryComposition = {};
    mRetryCompositionReady = false;

    // The engine is idle: startTranscription and _launchJob both refuse while a retry is active.
    mMuscriptorEngine.reset();

    mRetryController.setRunner(
        [this, crop_audio, model_size, device](const RegionRetry::CropPlan&,
                                               const InstrumentPresetSettings::Settings&,
                                               const std::vector<msl::InstrumentGroup>& inJobGroups,
                                               const std::atomic<bool>& inCancel,
                                               std::vector<NoteEvent>& outNotes,
                                               std::string& outRunError) {
            using RunStatus = RegionRetryController::RunStatus;

            if (inCancel.load()) {
                return RunStatus::Cancelled;
            }

            const auto outcome = mMuscriptorEngine.transcribeToMIDI(model_size,
                                                                    device,
                                                                    crop_audio->getReadPointer(0),
                                                                    crop_audio->getNumSamples(),
                                                                    inJobGroups,
                                                                    "",
                                                                    0.0f);

            if (inCancel.load() || outcome == MuscriptorEngine::Outcome::Cancelled) {
                return RunStatus::Cancelled;
            }

            if (outcome != MuscriptorEngine::Outcome::Success) {
                outRunError = mMuscriptorEngine.getLastErrorMessage();

                if (outRunError.empty()) {
                    outRunError = "The model could not run on the selected passage.";
                }

                return RunStatus::Failed;
            }

            outNotes = mMuscriptorEngine.takeFinalNotes();
            return RunStatus::Succeeded;
        });

    mRetryController.setCanceller([this] { mMuscriptorEngine.cancel(); });
    mRetryController.setProgressProvider(
        [this] { return static_cast<double>(mMuscriptorEngine.getProgress().fraction); });

    std::string start_error;

    if (!mRetryController.start(crop,
                                settings,
                                groups,
                                scope,
                                profile_label,
                                mRetryHistory.getRevision(),
                                source->getSourceGeneration(),
                                &start_error)) {
        return fail(start_error);
    }

    mRetryPending.store(true);

    // Refresh the saved snapshot with the pending flag, so a host save during the run records that
    // the candidate was transient even when no retry had been accepted before.
    _updateSavedTranscription();

    NnLogger::write(NnLogger::Level::Info,
                    "TranscriptionManager: retry started: [" + String(crop.selection.start, 3) + ", "
                        + String(crop.selection.end, 3) + "] s, context " + String(crop.effectiveContext.start, 3)
                        + ".." + String(crop.effectiveContext.end, 3) + " s, " + String(crop.numSamples)
                        + " samples, " + (groups.empty() ? String("all") : String(groups.size()))
                        + " instruments");

    return true;
}

bool TranscriptionManager::startTimingRefinement(const RegionRetry::SourceInterval& inSelection,
                                                 double inContextSeconds,
                                                 const TimingRefinement::Parameters& inParameters,
                                                 std::string* outError)
{
    jassert(MessageManager::getInstance()->isThisTheMessageThread());

    if (outError) {
        outError->clear();
    }

    const auto fail = [outError](const std::string& inMessage) {
        if (outError) {
            *outError = inMessage;
        }
        return false;
    };

    std::string parameter_error;

    if (!TimingRefinement::areValidParameters(inParameters, &parameter_error)) {
        return fail(parameter_error);
    }

    // Off by default and only ever reached with an explicit, enabled request: a recalled profile
    // must never switch timing correction on by itself.
    if (!inParameters.enabled) {
        return fail("Timing refinement is disabled.");
    }

    if (mProcessor->getState() != PopulatedAudioAndMidiRegions) {
        return fail("A finished transcription is required before refining timing.");
    }

    if (mJobActive.load()) {
        return fail("Wait for the current transcription to stop before refining timing.");
    }

    if (mResetEngineAfterRetry) {
        return fail("The previous retry is still stopping.");
    }

    if (mRetryController.isRunning() || mRetryController.isReviewing()) {
        return fail("A retry is already in progress.");
    }

    if (mRetryController.isWorkerActive()) {
        return fail("The previous retry is still stopping.");
    }

    auto* source = mProcessor->getSourceAudioManager();
    const double duration = source->getAudioSampleDuration();
    const RegionRetry::CropPlan crop =
        RegionRetry::planCrop(inSelection, inContextSeconds, TRANSCRIPTION_SAMPLE_RATE, source->getNumSamplesDownAcquired());

    if (!crop.valid) {
        return fail(crop.error);
    }

    if (crop.effectiveContext.end > duration + 1e-9) {
        return fail("The retry range extends past the end of the audio.");
    }

    auto crop_audio =
        std::make_shared<AudioBuffer<float>>(source->createDownsampledCrop(crop.firstSample, crop.numSamples));

    if (crop_audio->getNumSamples() != crop.numSamples) {
        return fail("The selected audio could not be copied for the refinement.");
    }

    // The baseline in crop-local time, limited to what the analysis buffer actually covers. A note
    // outside the context can be neither eligible nor a same-pitch neighbour of an eligible one, so
    // dropping it changes nothing and bounds the neighbour scan. A note crossing the crop origin
    // keeps its negative local start; areValidCropLocalNoteEvents accepts it as context, and the
    // composition later restores the accepted note from the unshifted source-time baseline.
    auto baseline_local = std::make_shared<std::vector<NoteEvent>>();
    const std::vector<NoteEvent>& working = mRetryHistory.getWorking();
    baseline_local->reserve(working.size());

    for (const NoteEvent& note: working) {
        if (note.endTime <= crop.effectiveContext.start || note.startTime > crop.effectiveContext.end) {
            continue;
        }

        NoteEvent local = note;
        local.startTime = note.startTime - crop.originSeconds;
        local.endTime = note.endTime - crop.originSeconds;
        baseline_local->push_back(local);
    }

    const InstrumentPresetSettings::Settings settings =
        InstrumentPresetState::getSettings(mProcessor->getValueTree());
    // Conditioning does not shape a timing correction, but the operation is recorded with the
    // instruments the arrangement had, so the accepted result still names them.
    std::vector<msl::InstrumentGroup> groups = InstrumentSelection::get(mProcessor->getValueTree());
    std::sort(groups.begin(), groups.end());
    groups.erase(std::unique(groups.begin(), groups.end()), groups.end());
    const std::string profile_label =
        settings.profileLabel.empty() ? settings.presetId : settings.profileLabel;
    const ComputeDeviceChoice device = NnGlobalSettings::getComputeDevice();

    mRetryModelSize = mTranscriptionModelSize.value_or(DEFAULT_MODEL_SIZE);
    mRetryDeviceLabel = deviceLabel(device);
    mRetryOperation = RetryOperation::TimingRefinement;
    mTimingProposal = {};
    mPendingTimingProposal.reset();
    auto pending_proposal = std::make_shared<TimingRefinement::Proposal>();
    mPendingTimingProposal = pending_proposal;
    mDynamicsResult = {};
    mPendingDynamicsResult.reset();
    mRetryComposition = {};
    mRetryCompositionReady = false;

    mRetryController.setRunner(
        [this, crop_audio, baseline_local, pending_proposal, inParameters](const RegionRetry::CropPlan& inCrop,
                                                                          const InstrumentPresetSettings::Settings&,
                                                                          const std::vector<msl::InstrumentGroup>&,
                                                                          const std::atomic<bool>& inCancel,
                                                                          std::vector<NoteEvent>& outNotes,
                                                                          std::string& outRunError) {
            using RunStatus = RegionRetryController::RunStatus;

            if (inCancel.load()) {
                return RunStatus::Cancelled;
            }

            const RegionRetry::SourceInterval local_selection {inCrop.selection.start - inCrop.originSeconds,
                                                               inCrop.selection.end - inCrop.originSeconds};

            TimingRefinement::Proposal proposal = TimingRefinement::refine(crop_audio->getReadPointer(0),
                                                                           crop_audio->getNumSamples(),
                                                                           TRANSCRIPTION_SAMPLE_RATE,
                                                                           local_selection,
                                                                           *baseline_local,
                                                                           inParameters,
                                                                           inCrop.originSeconds);

            if (inCancel.load()) {
                return RunStatus::Cancelled;
            }

            if (!proposal.valid) {
                outRunError = proposal.error.empty()
                    ? "The timing refinement could not run on the selected passage."
                    : proposal.error;
                return RunStatus::Failed;
            }

            // Publish the notes the controller validates, and the richer proposal the message
            // thread reads back for the review counts and provenance. Both are written before the
            // runner returns, i.e. before the controller makes the candidate visible.
            outNotes = proposal.notes;
            {
                const std::lock_guard<std::mutex> lock(mTimingProposalMutex);
                *pending_proposal = proposal;
            }

            return RunStatus::Succeeded;
        });

    // No inference to interrupt; the runner checks the cancel flag itself. Progress is instantaneous.
    mRetryController.setCanceller([] {});
    mRetryController.setProgressProvider([] { return 1.0; });

    std::string start_error;

    if (!mRetryController.start(crop,
                                settings,
                                groups,
                                RegionRetry::ReplacementScope {},
                                profile_label,
                                mRetryHistory.getRevision(),
                                source->getSourceGeneration(),
                                &start_error)) {
        mRetryOperation = RetryOperation::ModelRetry;
        return fail(start_error);
    }

    mRetryPending.store(true);

    _updateSavedTranscription();

    NnLogger::write(NnLogger::Level::Info,
                    "TranscriptionManager: timing refinement started: [" + String(crop.selection.start, 3) + ", "
                        + String(crop.selection.end, 3) + "] s, displacement capped at "
                        + String(inParameters.maxDisplacementSeconds, 3) + " s");

    return true;
}

bool TranscriptionManager::startDynamics(const RegionRetry::SourceInterval& inSelection,
                                         const DynamicsEstimator::Settings& inSettings,
                                         std::string* outError)
{
    jassert(MessageManager::getInstance()->isThisTheMessageThread());

    if (outError) {
        outError->clear();
    }

    const auto fail = [outError](const std::string& inMessage) {
        if (outError) {
            *outError = inMessage;
        }
        return false;
    };

    std::string settings_error;

    if (!DynamicsEstimator::areValidSettings(inSettings, &settings_error)) {
        return fail(settings_error);
    }

    if (mProcessor->getState() != PopulatedAudioAndMidiRegions) {
        return fail("A finished transcription is required before estimating dynamics.");
    }

    if (mJobActive.load()) {
        return fail("Wait for the current transcription to stop before estimating dynamics.");
    }

    if (mResetEngineAfterRetry) {
        return fail("The previous retry is still stopping.");
    }

    if (mRetryController.isRunning() || mRetryController.isReviewing()) {
        return fail("A retry is already in progress.");
    }

    if (mRetryController.isWorkerActive()) {
        return fail("The previous retry is still stopping.");
    }

    auto* source = mProcessor->getSourceAudioManager();
    const double duration = source->getAudioSampleDuration();
    const RegionRetry::CropPlan crop = RegionRetry::planCrop(
        inSelection, RegionRetry::DEFAULT_CONTEXT_SECONDS, TRANSCRIPTION_SAMPLE_RATE, source->getNumSamplesDownAcquired());

    if (!crop.valid) {
        return fail(crop.error);
    }

    if (crop.effectiveContext.end > duration + 1e-9) {
        return fail("The retry range extends past the end of the audio.");
    }

    // The estimate normalizes every instrument against the whole accepted arrangement, so it reads
    // the whole downsampled audio, not the passage crop. Only the selection's velocities change: the
    // candidate is composed against the passage crop, so every note outside it is protected.
    auto whole_audio = std::make_shared<AudioBuffer<float>>(
        source->createDownsampledCrop(0, source->getNumSamplesDownAcquired()));

    if (whole_audio->getNumSamples() != source->getNumSamplesDownAcquired()) {
        return fail("The audio could not be copied for the dynamics estimate.");
    }

    // The estimator works in source time from an origin-zero view; the controller composes against
    // the passage crop, whose origin is where planCrop placed it. The runner converts the proposal
    // back to crop-local time, so the controller offsets it back exactly once, as for a model retry.
    auto baseline_source = std::make_shared<std::vector<NoteEvent>>(mRetryHistory.getWorking());
    auto pending_result = std::make_shared<DynamicsEstimator::Result>();

    const InstrumentPresetSettings::Settings settings =
        InstrumentPresetState::getSettings(mProcessor->getValueTree());
    // Conditioning does not shape a velocity estimate, but the operation is recorded with the
    // instruments the arrangement had, so the accepted result still names them.
    std::vector<msl::InstrumentGroup> groups = InstrumentSelection::get(mProcessor->getValueTree());
    std::sort(groups.begin(), groups.end());
    groups.erase(std::unique(groups.begin(), groups.end()), groups.end());
    const std::string profile_label =
        settings.profileLabel.empty() ? settings.presetId : settings.profileLabel;
    const ComputeDeviceChoice device = NnGlobalSettings::getComputeDevice();

    mRetryModelSize = mTranscriptionModelSize.value_or(DEFAULT_MODEL_SIZE);
    mRetryDeviceLabel = deviceLabel(device);
    mRetryOperation = RetryOperation::Dynamics;
    mTimingProposal = {};
    mPendingTimingProposal.reset();
    mDynamicsResult = {};
    mDynamicsSettings = inSettings;
    mPendingDynamicsResult = pending_result;
    mRetryComposition = {};
    mRetryCompositionReady = false;

    mRetryController.setRunner(
        [this, whole_audio, baseline_source, inSettings, pending_result](
            const RegionRetry::CropPlan& inCrop,
            const InstrumentPresetSettings::Settings&,
            const std::vector<msl::InstrumentGroup>&,
            const std::atomic<bool>& inCancel,
            std::vector<NoteEvent>& outNotes,
            std::string& outRunError) {
            using RunStatus = RegionRetryController::RunStatus;

            if (inCancel.load()) {
                return RunStatus::Cancelled;
            }

            const std::span<const float> samples(whole_audio->getReadPointer(0),
                                                 static_cast<std::size_t>(whole_audio->getNumSamples()));

            const DynamicsEstimator::Result result =
                DynamicsEstimator::estimate(inSettings,
                                            {samples, TRANSCRIPTION_SAMPLE_RATE, 0.0},
                                            *baseline_source,
                                            inCrop.selection);

            if (inCancel.load()) {
                return RunStatus::Cancelled;
            }

            if (!result.valid) {
                outRunError = result.error.empty()
                    ? "The dynamics estimate could not run on the selected passage."
                    : result.error;
                return RunStatus::Failed;
            }

            // Every eligible baseline note must have a candidate, or composition would drop it. The
            // eligibility test mirrors RegionRetry::isEligibleForReplacement: a boundary-crossing note
            // is not eligible, stays protected, and is left out here.
            outNotes.clear();
            outNotes.reserve(result.notes.size());

            for (const NoteEvent& note: result.notes) {
                if (note.startTime < inCrop.selection.start || note.startTime >= inCrop.selection.end
                    || note.endTime > inCrop.selection.end) {
                    continue;
                }

                NoteEvent local = note;
                local.startTime = note.startTime - inCrop.originSeconds;
                local.endTime = note.endTime - inCrop.originSeconds;
                outNotes.push_back(local);
            }

            if (inCancel.load()) {
                return RunStatus::Cancelled;
            }

            {
                const std::lock_guard<std::mutex> lock(mDynamicsResultMutex);
                *pending_result = result;
            }

            return RunStatus::Succeeded;
        });

    // No inference to interrupt; the runner checks the cancel flag itself. Progress is instantaneous.
    mRetryController.setCanceller([] {});
    mRetryController.setProgressProvider([] { return 1.0; });

    std::string start_error;

    if (!mRetryController.start(crop,
                                settings,
                                groups,
                                RegionRetry::ReplacementScope {},
                                profile_label,
                                mRetryHistory.getRevision(),
                                source->getSourceGeneration(),
                                &start_error)) {
        mRetryOperation = RetryOperation::ModelRetry;
        mPendingDynamicsResult.reset();
        return fail(start_error);
    }

    mRetryPending.store(true);

    _updateSavedTranscription();

    NnLogger::write(NnLogger::Level::Info,
                    "TranscriptionManager: dynamics estimate started: [" + String(crop.selection.start, 3) + ", "
                        + String(crop.selection.end, 3) + "] s, strength " + String(inSettings.strength, 2)
                        + ", velocities " + String(inSettings.minVelocity) + ".." + String(inSettings.maxVelocity));

    return true;
}

void TranscriptionManager::cancelRegionRetry()
{
    jassert(MessageManager::getInstance()->isThisTheMessageThread());

    if (!isRegionRetryActive()) {
        return;
    }

    mRetryController.cancel();
    mRetryComposition = {};
    mRetryCompositionReady = false;
    mTimingProposal = {};
    mPendingTimingProposal.reset();
    mDynamicsResult = {};
    mPendingDynamicsResult.reset();
    _stopRetryPreview(true);
    mRetryPending.store(mRetryController.isWorkerActive());
}

void TranscriptionManager::rejectRegionRetry()
{
    jassert(MessageManager::getInstance()->isThisTheMessageThread());

    if (!mRetryController.isReviewing()) {
        return;
    }

    mRetryController.reject();
    mRetryComposition = {};
    mRetryCompositionReady = false;
    mTimingProposal = {};
    mPendingTimingProposal.reset();
    mDynamicsResult = {};
    mPendingDynamicsResult.reset();
    _stopRetryPreview(true);
    mRetryPending.store(false);
}

bool TranscriptionManager::acceptRegionRetry(bool inConfirmEmptyRemoval, std::string* outError)
{
    jassert(MessageManager::getInstance()->isThisTheMessageThread());

    if (outError) {
        outError->clear();
    }

    const auto fail = [outError](const std::string& inMessage) {
        if (outError) {
            *outError = inMessage;
        }
        return false;
    };

    if (!mRetryController.isReviewing()) {
        return fail("There is no retry candidate to accept.");
    }

    if (!mRetryCompositionReady) {
        _validateReviewedRetryCandidate();
    }

    if (!mRetryController.isReviewing() || !mRetryCompositionReady) {
        const std::string reason = mRetryController.getError();
        return fail(reason.empty() ? "The retry candidate is no longer applicable." : reason);
    }

    std::string stale_error;

    if (!_retryRequestStillCurrent(stale_error)) {
        mRetryController.fail(stale_error);
        mRetryComposition = {};
        mRetryCompositionReady = false;
        _stopRetryPreview(true);
        mRetryPending.store(false);
        return fail(stale_error);
    }

    if (mRetryComposition.requiresEmptyRemovalConfirmation && !inConfirmEmptyRemoval) {
        return fail(regionRetryEmptyRemovalMessage(mRetryComposition).toStdString());
    }

    _stopRetryPreview(false);

    mRetryHistory.commitAccepted(mRetryComposition.proposedRawNotes);
    mRawNotes = mRetryHistory.getWorking();
    mFinalizedThrough = mProcessor->getSourceAudioManager()->getAudioSampleDuration();

    RegionRetryState::Provenance provenance;
    provenance.selectionStart = mRetryComposition.selection.start;
    provenance.selectionEnd = mRetryComposition.selection.end;
    provenance.requestedContextStart = mRetryController.getCrop().requestedContext.start;
    provenance.requestedContextEnd = mRetryController.getCrop().requestedContext.end;
    provenance.effectiveContextStart = mRetryController.getCrop().effectiveContext.start;
    provenance.effectiveContextEnd = mRetryController.getCrop().effectiveContext.end;
    provenance.originSeconds = mRetryController.getCrop().originSeconds;

    for (const msl::InstrumentGroup group: mRetryController.getGroups()) {
        provenance.groups.push_back(static_cast<int>(group));
    }

    if (mRetryController.getReplacementScope().mode
        == RegionRetry::ReplacementScope::Mode::SelectedInstruments) {
        provenance.replacementMode = "selected";

        for (const msl::InstrumentGroup group: mRetryController.getReplacementScope().groups) {
            provenance.replacementGroups.push_back(static_cast<int>(group));
        }
    }

    provenance.modelSize = modelSizeToString(mRetryModelSize);
    provenance.device = mRetryDeviceLabel;
    provenance.profileLabel = mRetryController.getProfileLabel();
    provenance.sourceName = mProcessor->getSourceAudioManager()->getDroppedFilename().toStdString();
    provenance.codeVersion = ProjectInfo::versionString;

    if (mRetryOperation == RetryOperation::TimingRefinement) {
        provenance.operation = "timing-onset";
        provenance.modelSize.clear();
        provenance.device = "timing";
        provenance.algorithmVersion = mTimingProposal.algorithmVersion;
        provenance.maxDisplacementSeconds = mTimingProposal.parameters.maxDisplacementSeconds;
        provenance.minConfidence = mTimingProposal.parameters.minConfidence;
        provenance.timingChangedCount = mTimingProposal.changedCount;
    } else if (mRetryOperation == RetryOperation::Dynamics) {
        provenance.operation = "dynamics";
        provenance.modelSize.clear();
        provenance.device = "dynamics";
        provenance.estimatorVersion = DynamicsEstimator::ESTIMATOR_VERSION;
        provenance.strength = mDynamicsSettings.strength;
        provenance.minVelocity = mDynamicsSettings.minVelocity;
        provenance.maxVelocity = mDynamicsSettings.maxVelocity;
        provenance.estimatedCount = mDynamicsResult.estimatedCount;
        provenance.unchangedCount = mDynamicsResult.unchangedCount;
        provenance.unsupportedCount = mDynamicsResult.unsupportedCount;
    }

    provenance.protectedCount = mRetryComposition.protectedNotes.size();
    provenance.removedCount = mRetryComposition.removedNotes.size();
    provenance.insertedCount = mRetryComposition.insertedNotes.size();
    provenance.contextOnlyCount = mRetryComposition.contextOnlyNotes.size();
    provenance.conflictCount = mRetryComposition.boundaryConflicts.size();
    provenance.derivedCount = mRetryComposition.derivedNotes.size();
    provenance.derivedExcludedCount = mRetryComposition.derivedExcludedCount;
    provenance.ignoredByScopeCount = mRetryComposition.ignoredByScopeNotes.size();
    provenance.acceptedRevision = mRetryHistory.getRevision();
    provenance.acceptedAtUnixMs = static_cast<double>(Time::getCurrentTime().toMilliseconds());

    const std::size_t inserted_count = mRetryComposition.insertedNotes.size();
    mLastRetryProvenance = std::move(provenance);
    mRetryComposition = {};
    mRetryCompositionReady = false;
    mTimingProposal = {};
    mPendingTimingProposal.reset();
    mDynamicsResult = {};
    mPendingDynamicsResult.reset();

    _updateSavedTranscription();
    _updatePostProcessing();
    _repaintPianoRoll();

    mRetryController.markAccepted();
    mRetryPending.store(false);

    NnLogger::write(NnLogger::Level::Info,
                    "TranscriptionManager: retry accepted: revision " + String(mRetryHistory.getRevision())
                        + ", " + String(inserted_count) + " notes inserted");

    return true;
}

bool TranscriptionManager::undoRegionRetry(std::string* outError)
{
    jassert(MessageManager::getInstance()->isThisTheMessageThread());

    if (outError) {
        outError->clear();
    }

    const auto fail = [outError](const std::string& inMessage) {
        if (outError) {
            *outError = inMessage;
        }
        return false;
    };

    if (isRegionRetryActive()) {
        return fail("Finish or cancel the active retry before undoing.");
    }

    if (mProcessor->getState() != PopulatedAudioAndMidiRegions) {
        return fail("A finished transcription is required before undoing a retry.");
    }

    if (!mRetryHistory.canUndo()) {
        return fail("There is no retry to undo.");
    }

    _stopRetryPreview(true);

    if (!mRetryHistory.undo()) {
        return fail("There is no retry to undo.");
    }

    mRawNotes = mRetryHistory.getWorking();
    mLastRetryProvenance.reset();
    mRetryComposition = {};
    mRetryCompositionReady = false;
    mRetryPending.store(false);

    _updateSavedTranscription();
    _updatePostProcessing();
    _repaintPianoRoll();

    NnLogger::write(NnLogger::Level::Info,
                    "TranscriptionManager: retry undone: revision " + String(mRetryHistory.getRevision()));
    return true;
}

void TranscriptionManager::setRegionRetryPreview(bool inCandidate)
{
    jassert(MessageManager::getInstance()->isThisTheMessageThread());

    if (!mRetryController.isReviewing() || !mRetryCompositionReady) {
        return;
    }

    auto* synth = mProcessor->getPlayer()->getSynthController();
    synth->stopAllNotes();

    if (inCandidate) {
        _ensureSynthInstruments(mRetryComposition.derivedNotes);
        auto notes_to_play = mRetryComposition.derivedNotes;
        synth->setNotes(notes_to_play);
    } else {
        auto notes_to_play = mTranscriptionResult.getNotes();
        synth->setNotes(notes_to_play);
    }

    mRegionRetryPreviewCandidate = inCandidate;
    _repaintPianoRoll();
}

void TranscriptionManager::_validateReviewedRetryCandidate()
{
    jassert(MessageManager::getInstance()->isThisTheMessageThread());

    if (!mRetryController.isReviewing()) {
        return;
    }

    std::string error;

    if (!_retryRequestStillCurrent(error)) {
        mRetryController.fail(error);
        mRetryComposition = {};
        mRetryCompositionReady = false;
        mRetryPending.store(false);
        return;
    }

    const double duration = mProcessor->getSourceAudioManager()->getAudioSampleDuration();
    mRetryComposition = RegionRetry::compose(mRetryHistory.getWorking(),
                                             mRetryController.getCandidateSourceNotes(),
                                             mRetryController.getCrop().selection,
                                             mRetryController.getSettings().range,
                                             duration,
                                             mRetryController.getReplacementScope());

    if (!mRetryComposition.valid) {
        const std::string reason = mRetryComposition.error;
        mRetryController.fail(reason);
        mRetryComposition = {};
        mRetryCompositionReady = false;
        mRetryPending.store(false);
        return;
    }

    // The refinement's richer proposal (counts, parameters, algorithm version) is copied off the
    // worker's slot only now, on the message thread, and only for a valid candidate.
    if (mRetryOperation == RetryOperation::TimingRefinement && mPendingTimingProposal != nullptr) {
        const std::lock_guard<std::mutex> lock(mTimingProposalMutex);
        mTimingProposal = *mPendingTimingProposal;
    }

    // The estimate's per-note outcomes and counts likewise feed the review and the provenance.
    if (mRetryOperation == RetryOperation::Dynamics && mPendingDynamicsResult != nullptr) {
        const std::lock_guard<std::mutex> lock(mDynamicsResultMutex);
        mDynamicsResult = *mPendingDynamicsResult;
    }

    mRetryCompositionReady = true;
}

bool TranscriptionManager::_retryRequestStillCurrent(std::string& outError) const
{
    if (mProcessor->getState() != PopulatedAudioAndMidiRegions) {
        outError = "A finished transcription is required before accepting a retry.";
        return false;
    }

    if (mJobActive.load()) {
        outError = "A transcription is running.";
        return false;
    }

    if (mRetryHistory.getRevision() != mRetryController.getAcceptedRevision()) {
        outError = "The accepted transcription changed during the retry. Start it again.";
        return false;
    }

    if (mProcessor->getSourceAudioManager()->getSourceGeneration()
        != mRetryController.getSourceGeneration()) {
        outError = "The audio changed during the retry. Start it again.";
        return false;
    }

    const InstrumentPresetSettings::Settings current =
        InstrumentPresetState::getSettings(mProcessor->getValueTree());

    if (!(current.range == mRetryController.getSettings().range)) {
        outError = "The output range changed during the retry. Start it again.";
        return false;
    }

    // The conditioning groups belong to the retry, not to the full-song selection: the controller
    // owns an immutable copy and the panel locks them while a candidate exists. Only the output
    // range, which shapes the reviewed derivation, has to match the state tree.

    const double duration = mProcessor->getSourceAudioManager()->getAudioSampleDuration();
    std::string interval_error;

    if (!RegionRetry::isValidInterval(mRetryController.getCrop().effectiveContext, duration, &interval_error)
        || mRetryController.getCrop().effectiveContext.end > duration + 1e-9) {
        outError = interval_error.empty() ? "The retry context no longer matches the audio." : interval_error;
        return false;
    }

    return true;
}

void TranscriptionManager::_stopRetryPreview(bool inRestoreAccepted)
{
    auto* synth = mProcessor->getPlayer()->getSynthController();
    synth->stopAllNotes();

    if (inRestoreAccepted) {
        auto notes_to_play = mTranscriptionResult.getNotes();
        synth->setNotes(notes_to_play);
    }

    mRegionRetryPreviewCandidate = false;
}

void TranscriptionManager::_clearRetryState()
{
    mRetryController.clear();
    mRetryHistory.clear();
    mRetryComposition = {};
    mRetryCompositionReady = false;
    mRegionRetryPreviewCandidate = false;
    mRetryOperation = RetryOperation::ModelRetry;
    mTimingProposal = {};
    mPendingTimingProposal.reset();
    mDynamicsResult = {};
    mDynamicsSettings = {};
    mPendingDynamicsResult.reset();
    mLastRetryProvenance.reset();
    mRetryPending.store(false);
}

void TranscriptionManager::_ensureSynthInstruments()
{
    _ensureSynthInstruments(mTranscriptionResult.getNotes());
}

void TranscriptionManager::_ensureSynthInstruments(const std::vector<NoteEvent>& inNotes)
{
    jassert(MessageManager::getInstance()->isThisTheMessageThread());

    auto* synth = mProcessor->getPlayer()->getInstrumentSynth();

    // A transcription streams in, so the set of instruments grows as it decodes; this runs once per
    // chunk and adds whatever is new. Scanning the whole note list each time is a pass over
    // something the piano roll redraws entirely anyway, and it keeps the "which instruments exist"
    // question answerable from the notes alone rather than from a second, driftable record.
    std::array<bool, NUM_INSTRUMENT_IDS> seen {};

    for (const NoteEvent& note: inNotes) {
        if (note.program >= 0 && note.program < NUM_INSTRUMENT_IDS) {
            seen[static_cast<std::size_t>(note.program)] = true;
        }
    }

    // Under the callback lock, for the same reason setNotes takes it: this appends to the list the
    // audio thread walks every block.
    const ScopedLock sl(mProcessor->getCallbackLock());

    for (std::size_t program = 0; program < seen.size(); program++) {
        if (seen[program]) {
            synth->ensureInstrument(static_cast<int>(program));
        }
    }
}

void TranscriptionManager::_catchUpSynthInstrumentsOnceFontReady()
{
    if (mDidCatchUpSynthInstruments || !mProcessor->hasTranscription()) {
        return;
    }

    if (mProcessor->getPlayer()->getInstrumentSynth()->isReady()) {
        // Whatever _ensureSynthInstruments has already run so far may have found the synth not
        // ready yet and done nothing; this repeats it exactly once now that it is, for every
        // instrument the current notes name. A no-op for any instrument that already exists.
        _ensureSynthInstruments();
        mDidCatchUpSynthInstruments = true;
    }
}

const std::vector<NoteEvent>& TranscriptionManager::getNoteEventVector() const
{
    return mTranscriptionResult.getNotes();
}

MuscriptorEngine::Progress TranscriptionManager::getTranscriptionProgress() const
{
    if (mProcessor->getState() == Paused) {
        return {MuscriptorEngine::Phase::Transcribing, mResumeProgress};
    }

    return mMuscriptorEngine.getProgress();
}

double TranscriptionManager::getFinalizedThrough() const
{
    return mFinalizedThrough;
}

void TranscriptionManager::pauseTranscription()
{
    NnLogger::write(NnLogger::Level::Info, "TranscriptionManager: pause requested");
    mMuscriptorEngine.cancel();
}

void TranscriptionManager::discardTranscription()
{
    NnLogger::write(NnLogger::Level::Info, "TranscriptionManager: discard requested");
    mDiscardOnStop = true;
    mMuscriptorEngine.cancel();
}

bool TranscriptionManager::isCancelRequested() const
{
    return mMuscriptorEngine.isCancelRequested();
}

void TranscriptionManager::clear()
{
    // Resets state a running job owns, so it must not be called while one is in flight. Every
    // path here either runs before the job is launched or after _handleFinishedJob.
    jassert(!mJobActive.load());

    // A retry worker is not gated by mJobActive: cancel it, and if its worker has not settled yet
    // leave the engine reset to the timer, after poll() has reaped it.
    _clearRetryState();
    if (mRetryController.isWorkerActive()) {
        mResetEngineAfterRetry = true;
    } else {
        mMuscriptorEngine.reset();
        mResetEngineAfterRetry = false;
    }

    mJobFinished = false;
    mRawNotes.clear();
    mRawNotes.shrink_to_fit();
    mNotesBeforeJob = 0;
    mResumePoint.clear();
    mResumeProgress = 0.0f;
    mDiscardOnStop = false;
    mFinalizedThrough = 0.0;
    mTranscriptionResult.clear();
    mTranscriptionModelSize.reset();

    {
        const ScopedLock sl(mSavedTranscriptionLock);
        mSavedTranscription.reset();
        mSavedNotesJson.reset();
        mSavedNotesAmplitudeJson.reset();
    }

    mProcessor->getInstrumentMixer()->clear();

    // Otherwise the synth keeps playing the notes of the transcription that was just thrown away.
    std::vector<NoteEvent> no_notes;
    mProcessor->getPlayer()->getSynthController()->setNotes(no_notes);
    mProcessor->getPlayer()->getSynthController()->stopAllNotes();

    {
        // Drops the instruments and their faders with the transcription that named them. Under the
        // callback lock: it destroys what the audio thread renders from.
        const ScopedLock sl(mProcessor->getCallbackLock());
        mProcessor->getPlayer()->getInstrumentSynth()->reset();
    }
}

void TranscriptionManager::startTranscription()
{
    _startTranscription(std::nullopt, std::nullopt);
}

void TranscriptionManager::startBatchTranscription(ModelSize inModel, const ComputeDeviceChoice& inDevice)
{
    _startTranscription(inModel, inDevice);
}

void TranscriptionManager::_startTranscription(std::optional<ModelSize> inModel,
                                               std::optional<ComputeDeviceChoice> inDevice)
{
    jassert(MessageManager::getInstance()->isThisTheMessageThread());

    // The Transcribe button only hides on the next timer tick, so a second click can arrive while
    // the first job is already running. Everything below writes state that job owns.
    if (!TranscriptionStartGuard::canStart(mProcessor->getState() == AudioLoaded, mJobActive.load(),
                                           isRegionRetryActive(), mResetEngineAfterRetry,
                                           mProcessor->getStemWorkflowController().isBusy())) {
        return;
    }

    // A stale retry history cannot describe the transcription this run is about to replace.
    _clearRetryState();

    // The stored size is a preference: when that checkpoint is missing and another is there, the
    // run uses the one that is there.
    mBatchMode = inModel.has_value();
    mBatchDevice = inDevice;
    mBatchError.clear();
    const std::optional<ModelSize> model_size = inModel.has_value()
        ? (NNFileUtils::isModelInstalled(*inModel) ? inModel : std::nullopt)
        : NNFileUtils::getInstalledModelSize(NnGlobalSettings::getModelSize());

    // The checkpoint went since the button was shown. The model panel's next poll replaces the button.
    if (!model_size.has_value()) {
        return;
    }

    // Have at least one second to transcribe
    if (mProcessor->getSourceAudioManager()->getNumSamplesDownAcquired() < 1 * TRANSCRIPTION_SAMPLE_RATE) {
        mProcessor->clear();
        return;
    }

    // Nothing is transcribed yet, and the piano roll is about to start drawing what arrives.
    mRawNotes.clear();
    mNotesBeforeJob = 0;
    mResumePoint.clear();
    mResumeProgress = 0.0f;
    mFinalizedThrough = 0.0;
    mTranscriptionResult.clear();

    // Every instrument this run finds is a new one, and should start at unity and unmuted rather
    // than inherit a fader from whatever was transcribed before.
    mProcessor->getInstrumentMixer()->resetStoredSettings();

    mJobModelSize = *model_size;
    mTranscriptionModelSize = *model_size;
    mJobResumeFrom.clear();
    mJobStartProgress = 0.0f;

    _launchJob();
}

void TranscriptionManager::resumeTranscription()
{
    mBatchMode = false;
    mBatchDevice.reset();
    jassert(MessageManager::getInstance()->isThisTheMessageThread());

    if (mProcessor->getState() != Paused || mJobActive.load() || mResumePoint.empty()
        || !mTranscriptionModelSize.has_value() || isRegionRetryActive() || mResetEngineAfterRetry
        || mProcessor->getStemWorkflowController().isBusy()) {
        return;
    }

    // Another checkpoint would continue another model's transcription.
    if (!NNFileUtils::isModelInstalled(*mTranscriptionModelSize)) {
        const String message = "This transcription was started with the "
                               + String(modelSizeToDisplayName(*mTranscriptionModelSize))
                               + " model. Download it from the model menu to resume.";
        NnLogger::write(NnLogger::Level::Warning, "TranscriptionManager: Model not installed. " + message);
        NativeMessageBox::showMessageBoxAsync(MessageBoxIconType::NoIcon, "Model not installed.", message);
        return;
    }

    // The engine's final notes replace everything this job streams, and nothing before.
    mNotesBeforeJob = mRawNotes.size();

    mJobModelSize = *mTranscriptionModelSize;
    mJobResumeFrom = mResumePoint;
    mJobStartProgress = mResumeProgress;

    _launchJob();
}

void TranscriptionManager::_launchJob()
{
    // One engine, one run: a retry always finishes or is cancelled and reaped first.
    jassert(!isRegionRetryActive() && !mResetEngineAfterRetry);

    // Armed before the Processing state is published, not after: that state is what makes the
    // pause button live, and reset() is what clears a pending cancellation request. Doing it in
    // this order means no click can be discarded, without having to argue about which thread
    // observes what.
    mMuscriptorEngine.reset();
    mDiscardOnStop = false;

    // Read here, not in the job: the selection lives on the state tree, which belongs to this
    // thread. The job only ever sees the copy. It cannot change while a transcription exists, so a
    // resumed run gets the selection its resume point was made with.
    mJobInstruments = InstrumentSelection::get(mProcessor->getValueTree());
    mJobDevice = mBatchDevice.value_or(NnGlobalSettings::getComputeDevice());

    NnLogger::write(
        NnLogger::Level::Info,
        String("TranscriptionManager: ") + (mJobResumeFrom.empty() ? "starting" : "resuming") + ": model "
            + modelSizeToString(mJobModelSize) + ", device "
            + (mJobDevice.isAuto() ? String("auto") : String(mJobDevice.name) + " #" + String(mJobDevice.ordinal))
            + ", " + (mJobInstruments.empty() ? String("all") : String(mJobInstruments.size())) + " instruments, "
            + String(mProcessor->getSourceAudioManager()->getAudioSampleDuration(), 1) + " s of audio");

    mProcessor->setStateToProcessing();

    mJobActive = true;
    mThreadPool.addJob(mJobLambda);
}

std::optional<ModelSize> TranscriptionManager::getTranscriptionModelSize() const
{
    return mTranscriptionModelSize;
}

ValueTree TranscriptionManager::createStateTree() const
{
    const ScopedLock sl(mSavedTranscriptionLock);

    if (!mSavedTranscription.has_value()) {
        return {};
    }

    const SavedTranscription& saved = *mSavedTranscription;

    if (!mSavedNotesJson.has_value()) {
        mSavedNotesJson = notesToJson(saved.notes);
    }

    if (!mSavedNotesAmplitudeJson.has_value()) {
        mSavedNotesAmplitudeJson = String(RegionRetryState::notesToJson(saved.notes));
    }

    const bool finished = saved.resumePoint.empty();

    // A separate node for a partial one, so an older version that knows only TRANSCRIPTION skips it
    // rather than showing it as finished.
    ValueTree tree(finished ? NnId::TranscriptionId : NnId::PartialTranscriptionId);
    tree.setProperty(NnId::TranscriptionFormatVersionId,
                     finished ? TRANSCRIPTION_FORMAT_VERSION : PARTIAL_TRANSCRIPTION_FORMAT_VERSION,
                     nullptr);
    tree.setProperty(NnId::TranscriptionModelSizeId, modelSizeToString(saved.modelSize), nullptr);
    tree.setProperty(NnId::TranscriptionNotesId, *mSavedNotesJson, nullptr);
    // Additive: the exact amplitudes, beside the legacy four-field notes. See NnId.
    tree.setProperty(NnId::TranscriptionNotesAmplitudeId, *mSavedNotesAmplitudeJson, nullptr);

    if (!finished) {
        tree.setProperty(NnId::FinalizedThroughId, saved.finalizedThrough, nullptr);
        tree.setProperty(NnId::ResumePointId, String(saved.resumePoint), nullptr);
        tree.setProperty(NnId::ResumeProgressId, saved.resumeProgress, nullptr);
        return tree;
    }

    if (saved.retry.has_value()) {
        const SavedRetryState& retry = *saved.retry;
        ValueTree retry_tree(NnId::RegionRetryStateId);
        retry_tree.setProperty(NnId::RegionRetryFormatVersionId, REGION_RETRY_FORMAT_VERSION, nullptr);
        retry_tree.setProperty(NnId::RegionRetryRevisionId, static_cast<int64>(retry.revision), nullptr);
        retry_tree.setProperty(NnId::RegionRetryOriginalNotesId, String(retry.originalNotesJson), nullptr);

        if (retry.hasUndo) {
            retry_tree.setProperty(NnId::RegionRetryUndoNotesId, String(retry.undoNotesJson), nullptr);
            retry_tree.setProperty(NnId::RegionRetryUndoRevisionId, static_cast<int64>(retry.undoRevision), nullptr);
        }

        if (!retry.provenanceJson.empty()) {
            retry_tree.setProperty(NnId::RegionRetryProvenanceId, String(retry.provenanceJson), nullptr);
        }

        // The candidate is transient and never saved. This tells a restored session that what it
        // sees is the last accepted result, not the trial the user was listening to when saving.
        retry_tree.setProperty(NnId::RegionRetryPendingTrialId, mRetryPending.load(), nullptr);
        tree.addChild(retry_tree, -1, nullptr);
    }

    return tree;
}

void TranscriptionManager::restoreFromStateTree(const ValueTree& inFullState)
{
    if (mJobActive.load()) {
        return;
    }

    // Replaced even when the restored state has no transcription: the audio path may not have
    // changed, in which case nothing else would drop the notes on screen.
    if (mProcessor->getState() == PopulatedAudioAndMidiRegions || mProcessor->getState() == Paused) {
        mProcessor->clearTranscription();
    }

    if (mProcessor->getState() != AudioLoaded) {
        return;
    }

    ValueTree tree = inFullState.getChildWithName(NnId::TranscriptionId);
    int format_version = TRANSCRIPTION_FORMAT_VERSION;

    if (!tree.isValid()) {
        tree = inFullState.getChildWithName(NnId::PartialTranscriptionId);
        format_version = PARTIAL_TRANSCRIPTION_FORMAT_VERSION;
    }

    const bool finished = tree.hasType(NnId::TranscriptionId);
    const std::string resume_point = tree.getProperty(NnId::ResumePointId).toString().toStdString();

    if (!tree.isValid() || static_cast<int>(tree.getProperty(NnId::TranscriptionFormatVersionId)) != format_version
        || (!finished && resume_point.empty())) {
        return;
    }

    const double duration = mProcessor->getSourceAudioManager()->getAudioSampleDuration();

    // Prefer the amplitude-bearing notes when present. A session saved since Phase 5 always has
    // them; an older one has only the four-field notes, whose amplitude is the fixed default. An
    // unreadable extension never replaces readable notes with a different velocity result: fall
    // back to the legacy notes and surface it below.
    auto legacy_notes = parseNotes(tree.getProperty(NnId::TranscriptionNotesId).toString(), duration);

    const String amplitude_json = tree.getProperty(NnId::TranscriptionNotesAmplitudeId).toString();
    bool unreadable_amplitudes = false;
    std::optional<std::vector<NoteEvent>> notes;

    if (amplitude_json.isNotEmpty()) {
        auto amplitude_notes = RegionRetryState::parseNotes(amplitude_json.toStdString(), duration);

        if (amplitude_notes.has_value() && legacy_notes.has_value()
            && sameNoteIdentity(*amplitude_notes, *legacy_notes)) {
            notes = std::move(amplitude_notes);
        } else {
            unreadable_amplitudes = true;
            NnLogger::write(NnLogger::Level::Warning,
                            "TranscriptionManager: unreadable or inconsistent amplitude notes ignored, "
                            "using fixed velocities");
        }
    }

    if (!notes.has_value()) {
        notes = std::move(legacy_notes);
    }

    const std::optional<ModelSize> model_size =
        modelSizeFromString(tree.getProperty(NnId::TranscriptionModelSizeId).toString().toStdString());

    // Resuming with another checkpoint would mix two models' notes. A finished one only shows the name.
    if (!notes.has_value() || (!finished && !model_size.has_value())) {
        return;
    }

    mRawNotes = std::move(*notes);
    mTranscriptionModelSize = model_size.value_or(DEFAULT_MODEL_SIZE);

    mRetryController.clear();
    mRetryComposition = {};
    mRetryCompositionReady = false;
    mRegionRetryPreviewCandidate = false;
    mDynamicsResult = {};
    mPendingDynamicsResult.reset();
    mLastRetryProvenance.reset();
    mRetryPending.store(false);

    bool pending_trial = false;
    bool unknown_retry_version = false;

    if (!finished) {
        mRetryHistory.clear();
    } else {
        bool restored_retry = false;
        const ValueTree retry_tree = tree.getChildWithName(NnId::RegionRetryStateId);

        if (retry_tree.isValid()) {
            const int retry_version =
                static_cast<int>(retry_tree.getProperty(NnId::RegionRetryFormatVersionId));

            if (retry_version == REGION_RETRY_FORMAT_VERSION) {
                auto original = RegionRetryState::parseNotes(
                    retry_tree.getProperty(NnId::RegionRetryOriginalNotesId).toString().toStdString(), duration);

                if (original.has_value()) {
                    std::optional<RegionRetry::UndoSnapshot> undo;
                    const String undo_json =
                        retry_tree.getProperty(NnId::RegionRetryUndoNotesId).toString();

                    if (undo_json.isNotEmpty()) {
                        auto undo_notes = RegionRetryState::parseNotes(undo_json.toStdString(), duration);

                        if (undo_notes.has_value()) {
                            const auto raw_revision = static_cast<int64>(
                                retry_tree.getProperty(NnId::RegionRetryUndoRevisionId));
                            undo = RegionRetry::UndoSnapshot {std::move(*undo_notes),
                                                               raw_revision > 0
                                                                   ? static_cast<std::uint64_t>(raw_revision)
                                                                   : 0};
                        } else {
                            // Missing undo history is recoverable: keep the accepted notes and drop
                            // only the level that cannot be read.
                            NnLogger::write(NnLogger::Level::Warning,
                                            "TranscriptionManager: unreadable retry undo notes ignored");
                        }
                    }

                    const auto raw_revision =
                        static_cast<int64>(retry_tree.getProperty(NnId::RegionRetryRevisionId));
                    mRetryHistory.restore(std::move(*original),
                                          mRawNotes,
                                          std::move(undo),
                                          raw_revision > 0 ? static_cast<std::uint64_t>(raw_revision) : 0);

                    const String provenance_json =
                        retry_tree.getProperty(NnId::RegionRetryProvenanceId).toString();

                    if (provenance_json.isNotEmpty()) {
                        mLastRetryProvenance =
                            RegionRetryState::Provenance::parse(provenance_json.toStdString());
                    }

                    pending_trial =
                        static_cast<bool>(retry_tree.getProperty(NnId::RegionRetryPendingTrialId));
                    restored_retry = true;
                } else {
                    NnLogger::write(NnLogger::Level::Warning,
                                    "TranscriptionManager: unreadable retry history ignored");
                }
            } else {
                unknown_retry_version = true;
                NnLogger::write(NnLogger::Level::Warning,
                                "TranscriptionManager: unknown retry history version "
                                    + String(retry_version) + " ignored");
            }
        }

        if (!restored_retry) {
            // Sessions saved before retries, and unreadable extensions, open as one accepted
            // transcription with no undo level.
            mRetryHistory.reset(mRawNotes);
        }
    }

    if (finished) {
        mFinalizedThrough = duration;
    } else {
        mFinalizedThrough = std::clamp(static_cast<double>(tree.getProperty(NnId::FinalizedThroughId)), 0.0, duration);
        mResumePoint = resume_point;
        mResumeProgress = std::clamp(static_cast<float>(tree.getProperty(NnId::ResumeProgressId)), 0.0f, 1.0f);
    }

    _updateSavedTranscription();

    // Before post-processing, which only runs on a transcription the processor says it has.
    if (finished) {
        mProcessor->setStateToPopulatedAudioAndMidiRegions();
    } else {
        mProcessor->setStateToPaused();
    }

    _updatePostProcessing();
    _repaintPianoRoll();

    if (pending_trial) {
        NativeMessageBox::showMessageBoxAsync(
            MessageBoxIconType::NoIcon,
            "Retry not restored.",
            "This session was saved while a retry was running or waiting for review. "
            "The accepted transcription was restored; the unaccepted candidate was not saved.");
    }

    if (unknown_retry_version) {
        NativeMessageBox::showMessageBoxAsync(MessageBoxIconType::NoIcon,
                                              "Retry history not restored.",
                                              "This session's retry history was saved by a newer version. "
                                              "The accepted transcription was restored without its retry undo "
                                              "level.");
    }

    if (unreadable_amplitudes) {
        NativeMessageBox::showMessageBoxAsync(MessageBoxIconType::NoIcon,
                                              "Estimated velocities not restored.",
                                              "This session's estimated velocities could not be read or were "
                                              "saved by a newer version. The notes were restored at the "
                                              "default velocity.");
    }
}

void TranscriptionManager::_updateSavedTranscription()
{
    jassert(MessageManager::getInstance()->isThisTheMessageThread());
    jassert(mTranscriptionModelSize.has_value());

    SavedTranscription saved {mRawNotes,
                              *mTranscriptionModelSize,
                              mFinalizedThrough,
                              mResumePoint,
                              mResumeProgress,
                              std::nullopt};

    if (mResumePoint.empty() && (mRetryHistory.getRevision() > 0 || mRetryPending.load())) {
        SavedRetryState retry;
        retry.originalNotesJson = RegionRetryState::notesToJson(mRetryHistory.getOriginal());
        retry.revision = mRetryHistory.getRevision();

        if (const auto& undo = mRetryHistory.getUndo()) {
            retry.hasUndo = true;
            retry.undoNotesJson = RegionRetryState::notesToJson(undo->notes);
            retry.undoRevision = undo->revision;
        }

        if (mLastRetryProvenance.has_value()) {
            retry.provenanceJson = mLastRetryProvenance->serialize();
        }

        saved.retry = std::move(retry);
    }

    const ScopedLock sl(mSavedTranscriptionLock);
    mSavedTranscription = std::move(saved);
    mSavedNotesJson.reset();
    mSavedNotesAmplitudeJson.reset();
}

void TranscriptionManager::_repaintPianoRoll()
{
    auto* main_view = mProcessor->getNeuralNoteMainView();

    if (main_view) {
        main_view->repaintPianoRoll();
    }
}
