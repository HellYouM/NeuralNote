#ifndef NN_BATCHQUEUECONTROLLER_H
#define NN_BATCHQUEUECONTROLLER_H

#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <JuceHeader.h>

#include "BatchJob.h"
#include "BatchOutputs.h"
#include "BatchQueueStore.h"
#include "BatchTranscriptionAdapter.h"

class NeuralNoteAudioProcessor;

/**
 * The sequential batch scheduler: exactly one job owns the engine at a time, jobs run in queue
 * order, and every transition is persisted to the queue store so a crash cannot lose a settled job
 * or silently re-run a completed one.
 *
 * The controller owns no engine and no exporter of its own; it drives a BatchTranscriptionAdapter
 * and a BatchQueueStore and nothing else. Inference can be injected into the adapter, so the whole
 * scheduler -- ordering, tokens, cancellation, stop and retry -- is exercised deterministically in
 * tests through the production code paths.
 *
 * Message thread only. Advance it by pumping timerCallback(): in the app a timer does that, in a
 * test the test does.
 */
class BatchQueueController : private juce::Timer
{
public:
    using JobSettledCallback = std::function<void(const BatchJob::Job&)>;
    using ChangedCallback = std::function<void()>;

    /** An empty inQueueFile uses the default location in the NeuralNote directory. */
    explicit BatchQueueController(NeuralNoteAudioProcessor& inProcessor, juce::File inQueueFile = {});
    ~BatchQueueController() override;

    void timerCallback() override;

    /** Installs the injected inference the adapter uses, or clears it with an empty function. */
    void setInferenceFunction(BatchTranscriptionAdapter::InferenceFn inInference);

    // ---- Document -----------------------------------------------------------------------

    const BatchQueueStore::Document& document() const { return mDocument; }
    BatchQueueStore::Dispatch dispatch() const { return mDocument.dispatch; }
    bool isDispatching() const { return mDocument.dispatch == BatchQueueStore::Dispatch::Running; }

    /** @return The job with inJobId, or nullptr. */
    const BatchJob::Job* findJob(const std::string& inJobId) const;

    /** @return Whether the adapter currently owns the engine (a job is active). */
    bool ownsEngine() const { return mActive.has_value(); }

    /** @return The id of the active job, or empty. */
    const std::string& currentJobId() const;

    // ---- Editing ------------------------------------------------------------------------

    /**
     * Validates and enqueues a job. The caller supplies the source and configuration; the id,
     * attempt identity and source fingerprint are filled in here. @return false with a reason.
     */
    bool addJob(BatchJob::Job inJob, std::string* outError);

    /**
     * Enqueues with an already-computed source fingerprint, so a caller that hashed the source off
     * the message thread does not hash it again. The path, size and hash are checked; the file must
     * still exist at the recorded size.
     */
    bool addJobWithFingerprint(BatchJob::Job inJob, BatchJob::SourceFingerprint inFingerprint,
                               std::string* outError);

    /** Removes a job that is not active. @return false with a reason. */
    bool removeJob(const std::string& inJobId, std::string* outError);

    /**
     * Starts a new attempt of inJobId's frozen configuration, preserving prior errors and output
     * identities. @return false with a reason (unknown id, or the job is active).
     */
    bool retry(const std::string& inJobId, std::string* outError);

    // ---- Dispatch control ---------------------------------------------------------------

    /** Enables dispatch. The next pumped tick picks up the first queued job. */
    void startDispatch();
    const std::string& lastError() const { return mStorageError; }
    bool updateConfiguration(const std::string& inJobId, BatchJob::Configuration inConfig, std::string* outError);

    /** Lets the active job settle normally and starts no next job. */
    void pauseDispatch();

    /** Finishes the active job, then stops dispatch. */
    void stopAfterCurrent();

    /** Stops dispatch and cancels the active job, leaving queued jobs untouched. */
    void stopQueue();

    /**
     * Requests cancellation of the active job. Resources settle, late results are suppressed, the
     * attempt is marked cancelled, and remaining jobs continue only if dispatch is still running.
     */
    void cancelCurrent();

    void setOnJobSettled(JobSettledCallback inCallback);
    void setOnChanged(ChangedCallback inCallback);

    /**
     * Reconciles a just-loaded queue with what is actually on disk, conservatively and without
     * executing anything:
     *  - an active attempt that already has a valid, intact committed output becomes Completed
     *    (a crash between publishing the manifest and saving the queue); one without becomes
     *    NeedsAttention (interrupted, never completed);
     *  - a Completed job whose output is missing or changed becomes NeedsAttention;
     *  - staging leftovers from an interrupted attempt are recorded as a warning, never deleted.
     * Never dispatches. Called automatically once on construction.
     */
    void reconcile();

private:
    friend struct McpSettingsTestAccess;
    enum class Stage { Loading, Transcribing, Proposing, Exporting };

    struct ActiveAttempt
    {
        std::size_t jobIndex = 0;
        std::string jobId;
        std::string attemptId;
        std::uint64_t configurationRevision = 0;
        std::uint64_t sourceGeneration = 0;
        Stage stage = Stage::Loading;
        bool cancelled = false;
    };

    bool _addJob(BatchJob::Job inJob, BatchJob::SourceFingerprint inFingerprint, std::string* outError);
    void _startNextJob();
    void _advanceActive();
    void _exportActive();
    void _settleActive(BatchJob::State inState, const std::string& inError);
    bool _persist();
    void _releaseOwnership();
    void _notifyChanged();
    BatchJob::Job* _mutableJob(const std::string& inJobId);

    bool _findManifestForJob(const BatchJob::Job& inJob,
                             BatchOutputs::Manifest& outManifest,
                             juce::File& outFile) const;
    bool _manifestArtifactsIntact(const BatchJob::Job& inJob, const BatchOutputs::Manifest& inManifest) const;
    void _adoptManifest(BatchJob::Job& inOutJob, const BatchOutputs::Manifest& inManifest, const juce::File& inFile);
    void _addWarning(BatchJob::Job& inOutJob, const std::string& inWarning);
    void _addError(BatchJob::Job& inOutJob, const std::string& inError);

    NeuralNoteAudioProcessor& mProcessor;
    BatchTranscriptionAdapter mAdapter;
    BatchQueueStore::Document mDocument;
    const juce::File mQueueFile;
    juce::File mLoadedQueueFile;
    bool mRecoveredFromBackup = false;
    bool mStoreReadable = true;
    std::string mStorageError;
    BatchQueueStore::QueueLock mOwnershipLock;
    bool mOwnsProcessor = false;
    bool mProposalFailed = false;

    std::optional<ActiveAttempt> mActive;
    bool mStopAfterCurrent = false;


    JobSettledCallback mOnJobSettled;
    ChangedCallback mOnChanged;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(BatchQueueController)
};

#endif // NN_BATCHQUEUECONTROLLER_H
