// Modified by HellYouM for the NeuralNote fork.

//
// Created by Damien Ronssin on 02.06.2024.
//

#ifndef TranscriptionManager_h
#define TranscriptionManager_h

#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include <JuceHeader.h>
#include "DynamicsEstimator.h"
#include "MuscriptorEngine.h"
#include "RegionRetry.h"
#include "RegionRetryController.h"
#include "RegionRetryState.h"
#include "TimingRefinement.h"
#include "TranscriptionConstants.h"
#include "TranscriptionResult.h"

class NeuralNoteAudioProcessor;
class NeuralNoteMainView;
class NeuralNoteEditor;

/**
 * Pure start-eligibility guard. The stem workflow contributes only its current isBusy() result,
 * so tests can exercise a fake active operation without entering the transcription engine.
 */
namespace TranscriptionStartGuard
{
inline bool canStart(bool inAudioLoaded, bool inJobActive, bool inRegionRetryActive,
                     bool inResetEngineAfterRetry, bool inStemWorkflowBusy)
{
    return inAudioLoaded && !inJobActive && !inRegionRetryActive && !inResetEngineAfterRetry
           && !inStemWorkflowBusy;
}
} // namespace TranscriptionStartGuard

class TranscriptionManager : public Timer
{
public:
    /**
     * Which selected-passage transaction produced (or is producing) the candidate. The model retry
     * runs inference; the timing refinement moves onsets in the accepted notes without inference;
     * the dynamics estimate rewrites velocities without inference. All share the same controller,
     * review, accept and undo path.
     */
    enum class RetryOperation {
        ModelRetry,
        TimingRefinement,
        Dynamics,
    };

    explicit TranscriptionManager(NeuralNoteAudioProcessor* inProcessor);

    ~TranscriptionManager() override;

    void timerCallback() override;

    /** Transcribes the loaded audio from the start. AudioLoaded only. Message thread. */
    void startTranscription();
    void startBatchTranscription(ModelSize inModel, const ComputeDeviceChoice& inDevice);
    bool isJobActive() const { return mJobActive.load() || mRetryController.isWorkerActive(); }
    const std::string& getBatchError() const { return mBatchError; }

    /**
     * Continues a paused transcription where it stopped. Paused only. Tells the user instead when
     * the model it was started with is no longer installed. Message thread.
     */
    void resumeTranscription();

    /**
     * Stops the running transcription and keeps what it has transcribed, landing in Paused -- or in
     * AudioLoaded if there is nothing to resume from: a fresh run stopped before its first chunk
     * finished.
     */
    void pauseTranscription();

    /** Stops the running transcription and drops what it has transcribed, landing in AudioLoaded. */
    void discardTranscription();

    const std::vector<NoteEvent>& getNoteEventVector() const;

    /**
     * @return Phase and progress of the current/last transcription. While paused, the progress the
     *         run had reached at its resume point. Message thread.
     */
    MuscriptorEngine::Progress getTranscriptionProgress() const;

    /**
     * @return Time in seconds below which the note vector is complete, not merely correct. While a
     *         transcription runs or is paused it is the decode frontier: everything before it can be
     *         played and drawn, and nothing is known after it. Equal to the audio duration once finished.
     */
    double getFinalizedThrough() const;

    /** @return Whether the current transcription has been asked to stop. */
    bool isCancelRequested() const;

    /**
     * The published post-processed result: the notes the UI draws, plays and exports, with the
     * range's exclusion count. Republished per decoded chunk and on restore, completion and
     * finished-result range edits. Listen to it for a status refresh while a transcription
     * streams, which changes the count without writing any setting. Message thread.
     */
    TranscriptionResult& getTranscriptionResult();

    /**
     * Re-derives the played, drawn and exported notes from the raw ones and repaints, without
     * running inference. What a finished-transcription range edit calls. A no-op while a
     * transcription is incomplete, where the range cannot be edited in this phase. Message thread.
     */
    void refreshPostProcessing();

    /**
     * Retry one selected passage without touching the accepted notes until the user accepts.
     * Available on a finished transcription with no full-song or retry job in flight. The audio is
     * copied, inference runs on a separate worker, and the candidate is reviewed with the current
     * conditioning snapshot. Message thread.
     */
    bool startRegionRetry(const RegionRetry::SourceInterval& inSelection,
                          double inContextSeconds,
                          std::string* outError = nullptr);

    /**
     * As above with a retry-local instrument conditioning. Passing an empty list conditions on all
     * instruments. The full-song selection on the state tree is not modified.
     */
    bool startRegionRetry(const RegionRetry::SourceInterval& inSelection,
                          double inContextSeconds,
                          const std::vector<msl::InstrumentGroup>& inGroups,
                          std::string* outError = nullptr);

    /**
     * As the above, with an explicit replacement scope. In SelectedInstruments mode only notes of
     * the scope's named groups are replaced and everything else in the passage stays protected; in
     * AllInstruments mode the candidate replaces the passage as in every earlier phase. A selected
     * scope must be part of the conditioning groups whenever explicit conditioning is given.
     */
    bool startRegionRetry(const RegionRetry::SourceInterval& inSelection,
                          double inContextSeconds,
                          const std::vector<msl::InstrumentGroup>& inGroups,
                          const RegionRetry::ReplacementScope& inScope,
                          std::string* outError = nullptr);

    /**
     * Refine the onset timing of the accepted notes in one selected passage, without inference.
     *
     * Same transaction as a retry: the audio crop is copied, the refinement runs on a worker, the
     * candidate is reviewed, and nothing is committed before an explicit accept. Conditioning
     * groups are not part of this operation; the current instrument groups are preserved because
     * only onsets move. Parameters default to disabled, so this is only ever reachable with an
     * explicit, enabled request. Message thread.
     */
    bool startTimingRefinement(const RegionRetry::SourceInterval& inSelection,
                               double inContextSeconds,
                               const TimingRefinement::Parameters& inParameters,
                               std::string* outError = nullptr);

    /**
     * Estimate the velocities of the accepted notes in one selected passage from the audio, without
     * inference. Same transaction as a retry: the candidate is reviewed and nothing is committed
     * before an explicit accept. Notes are normalized against the whole accepted arrangement, but
     * only the ones fully inside the selection change. Conditioning groups are not part of this
     * operation. The parameters default to a full-strength estimate, so this is only ever reachable
     * with an explicit, enabled request. Message thread.
     */
    bool startDynamics(const RegionRetry::SourceInterval& inSelection,
                       const DynamicsEstimator::Settings& inSettings,
                       std::string* outError = nullptr);

    /** Stops a running retry or drops a candidate waiting for review. Message thread. */
    void cancelRegionRetry();

    /** Drops a reviewed candidate. No accepted note, range count or saved state changes. */
    void rejectRegionRetry();

    /**
     * Commits a reviewed candidate as one transaction. `inConfirmEmptyRemoval` is the second
     * confirmation for a candidate that removes every selected note.
     * @return false with a reason for a stale request, changed settings or a failed composition;
     *         the accepted notes and undo level are untouched.
     */
    bool acceptRegionRetry(bool inConfirmEmptyRemoval, std::string* outError = nullptr);

    /** Restores the one-level undo snapshot. Refused while a retry is active. */
    bool undoRegionRetry(std::string* outError = nullptr);

    /** Auditions the candidate proposal or the accepted result. Mixer and export stay accepted. */
    void setRegionRetryPreview(bool inCandidate);

    bool canUndoRegionRetry() const;
    bool isRegionRetryPreviewCandidate() const;
    bool isRegionRetryActive() const;

    RegionRetryController& getRegionRetryController();
    const RegionRetryController& getRegionRetryController() const;

    /** The composed replacement for the reviewed candidate; empty unless one is being reviewed. */
    const RegionRetry::Composition& getRegionRetryComposition() const;

    /** Which operation the current (or last accepted) selected-passage transaction is. */
    RetryOperation getRegionRetryOperation() const { return mRetryOperation; }

    /**
     * The last timing refinement proposal, kept only while its transaction is live (running,
     * reviewing or just accepted). Empty for a model retry. Its `notes` are crop-local.
     */
    const TimingRefinement::Proposal& getTimingRefinementProposal() const { return mTimingProposal; }

    /**
     * The last dynamics estimate, kept only while its transaction is live (running, reviewing or
     * just accepted). Its `notes` are in source time. Invalid for a model retry or timing
     * refinement.
     */
    const DynamicsEstimator::Result& getDynamicsResult() const { return mDynamicsResult; }

    void clear();

    /** @return The checkpoint the current transcription is from, running or finished. Message thread. */
    std::optional<ModelSize> getTranscriptionModelSize() const;

    /**
     * @return The transcription as an NnId::TranscriptionId tree once finished, as an
     *         NnId::PartialTranscriptionId tree while running or paused with at least one chunk done,
     *         or an invalid tree. Safe from any thread: reads only what was serialised ahead, under a lock.
     */
    ValueTree createStateTree() const;

    /**
     * Restores the transcription a saved full state holds, landing in PopulatedAudioAndMidiRegions
     * or Paused without going through Processing. No transcription, or an unreadable one, leaves
     * AudioLoaded. Expects the audio it was made from to be loaded already, and does nothing while a
     * job is running. Message thread.
     */
    void restoreFromStateTree(const ValueTree& inFullState);

private:
    friend struct McpSettingsTestAccess;
    /** Queues the job with mJob* set. Message thread. */
    void _launchJob();
    void _startTranscription(std::optional<ModelSize> inModel, std::optional<ComputeDeviceChoice> inDevice);
    bool mBatchMode = false;
    std::optional<ComputeDeviceChoice> mBatchDevice;
    std::string mBatchError;

    void _runModel();

    /**
     * Applies mJobOutcome. Message thread only: everything downstream of it (the processor state,
     * the value tree, the UI) belongs to that thread.
     */
    void _handleFinishedJob();

    /** Takes whatever the engine has decoded since the last call, and passes it on. */
    void _drainEngine();

    /**
     * Re-derives the played and drawn notes from the raw ones and fans them out to the synth, the
     * mixer and the piano roll. Runs per decoded chunk, so a partial transcription is playable.
     */
    void _updatePostProcessing();

    /** Gives the synth a player for every instrument in the current notes. Message thread. */
    void _ensureSynthInstruments();

    void _ensureSynthInstruments(const std::vector<NoteEvent>& inNotes);

    /**
     * Composes and validates the reviewed candidate against the accepted working notes. A failure
     * discards the candidate with a boundary explanation rather than showing an inapplicable one.
     */
    void _validateReviewedRetryCandidate();

    /** Revision, source generation, settings and groups still match the job's snapshot. */
    bool _retryRequestStillCurrent(std::string& outError) const;

    void _stopRetryPreview(bool inRestoreAccepted);

    void _clearRetryState();

    /**
     * Catches up once the soundfont finishes loading, in case it was still loading the last time
     * _ensureSynthInstruments ran. It normally is not: a transcription takes minutes and the font
     * loads in about a second. Without this, a transcription that finishes inside that window would
     * leave every instrument silent for good, because nothing else re-scans the note list once the
     * font becomes ready.
     */
    void _catchUpSynthInstrumentsOnceFontReady();

    void _repaintPianoRoll();

    /**
     * Snapshots the transcription for createStateTree: finished, or partial with its resume point.
     * Message thread, once per decoded chunk and once when the run ends.
     */
    void _updateSavedTranscription();

    NeuralNoteAudioProcessor* mProcessor;

    MuscriptorEngine mMuscriptorEngine;

    // Retry state. Declared after the engine so it is destroyed before it: the retry worker can
    // still be inside transcribeToMIDI when the manager is torn down.
    RegionRetryController mRetryController;
    RegionRetry::History mRetryHistory;
    RegionRetry::Composition mRetryComposition;
    bool mRetryCompositionReady = false;
    bool mRegionRetryPreviewCandidate = false;
    RetryOperation mRetryOperation = RetryOperation::ModelRetry;

    // The refinement runs on a worker, so its proposal cannot be written straight into
    // mTimingProposal: the worker fills the shared slot under mTimingProposalMutex, and the message
    // thread copies it into mTimingProposal (message-thread only) once the candidate is reviewed.
    std::mutex mTimingProposalMutex;
    std::shared_ptr<TimingRefinement::Proposal> mPendingTimingProposal;
    TimingRefinement::Proposal mTimingProposal;

    // The dynamics estimate runs on a worker for the same reason; the settings are kept beside the
    // result so the accepted provenance can record what was asked for.
    std::mutex mDynamicsResultMutex;
    std::shared_ptr<DynamicsEstimator::Result> mPendingDynamicsResult;
    DynamicsEstimator::Result mDynamicsResult;
    DynamicsEstimator::Settings mDynamicsSettings;

    std::optional<RegionRetryState::Provenance> mLastRetryProvenance;
    std::atomic<bool> mRetryPending {false};
    bool mResetEngineAfterRetry = false;
    std::string mRetryDeviceLabel;
    ModelSize mRetryModelSize = DEFAULT_MODEL_SIZE;

    // What the running job was launched with. Written by _launchJob and its callers before the job
    // is queued and read only by the job, so they need no synchronisation of their own.
    std::vector<msl::InstrumentGroup> mJobInstruments;
    ModelSize mJobModelSize = DEFAULT_MODEL_SIZE;
    ComputeDeviceChoice mJobDevice;
    std::string mJobResumeFrom;
    float mJobStartProgress = 0.0f;

    // The model's own output, accumulated chunk by chunk as the job decodes it. Message thread
    // only, and owned here rather than by the engine because it has to outlive it: the engine is
    // reset between runs, and this is what post-processing re-derives from and what the plugin
    // state persists.
    std::vector<NoteEvent> mRawNotes;

    // How many of mRawNotes a resumed job started with. Its final notes replace everything after.
    std::size_t mNotesBeforeJob = 0;

    // Where the library can continue from; empty unless the transcription is unfinished and at
    // least one chunk is in. Message thread only.
    std::string mResumePoint;

    // The run's progress at mResumePoint, in [0, 1].
    float mResumeProgress = 0.0f;

    // Set by discardTranscription, so the stopped job lands in AudioLoaded rather than Paused.
    bool mDiscardOnStop = false;

    // Message thread only. Set from the moment a job is launched, so it names a partial transcription too.
    std::optional<ModelSize> mTranscriptionModelSize;

    // What createStateTree writes, copied because hosts can ask for the state from any thread. An
    // empty resume point means a finished transcription.
    struct SavedRetryState {
        std::string originalNotesJson;
        std::string undoNotesJson;
        bool hasUndo = false;
        std::uint64_t undoRevision = 0;
        std::uint64_t revision = 0;
        std::string provenanceJson;
    };

    struct SavedTranscription {
        std::vector<NoteEvent> notes;
        ModelSize modelSize;
        double finalizedThrough;
        std::string resumePoint;
        float resumeProgress;
        std::optional<SavedRetryState> retry;
    };

    std::optional<SavedTranscription> mSavedTranscription;
    // mSavedTranscription's notes as JSON, built on the first createStateTree after they change.
    mutable std::optional<String> mSavedNotesJson;
    // The same notes with the amplitude field, written beside the legacy JSON. Always written, so a
    // reader with dynamics support sees the exact accepted amplitudes.
    mutable std::optional<String> mSavedNotesAmplitudeJson;
    mutable CriticalSection mSavedTranscriptionLock;

    // How far mRawNotes is complete; see getFinalizedThrough.
    double mFinalizedThrough = 0.0;

    // The post-processed result, republished for the UI, the mixer, the synth and the exporter.
    // Publishing also notifies its listeners, which is how the preset panel's exclusion count
    // follows a streaming transcription.
    TranscriptionResult mTranscriptionResult;

    // Written by the job, then published by mJobFinished.
    MuscriptorEngine::Outcome mJobOutcome = MuscriptorEngine::Outcome::Success;
    std::atomic<bool> mJobFinished = false;

    // True from the moment a job is queued until the message thread has applied its outcome. Only
    // there to make clear()'s "no job may be in flight" precondition assertable: it cannot be
    // derived from mThreadPool, which still reports the job as running when the outcome lands.
    std::atomic<bool> mJobActive = false;

    // Set once _catchUpSynthInstrumentsOnceFontReady has done its one catch-up pass, so it does not
    // rescan the note list on every timer tick for the rest of the session.
    bool mDidCatchUpSynthInstruments = false;

    ThreadPool mThreadPool;
    std::function<void()> mJobLambda;
};

#endif //TranscriptionManager_h
