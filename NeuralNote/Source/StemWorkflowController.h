#ifndef NN_STEMWORKFLOWCONTROLLER_H
#define NN_STEMWORKFLOWCONTROLLER_H

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <JuceHeader.h>

#include "NnGlobalSettings.h"
#include "StemSet.h"

class NeuralNoteAudioProcessor;

/**
 * Owns one Demucs separation at a time and the saved-set validation that follows it.
 *
 * The controller never runs inference itself and never downloads anything: it launches the
 * explicitly configured adapter as a child process, polls its bounded status file, validates the
 * produced WAVs and publishes a completed set by renaming a staging directory into place. Opening
 * a saved set only reads and validates files, so it works without Python, Demucs or the original
 * recording.
 *
 * Message-thread only. Hashing, WAV validation and manifest writing run on a worker pool; results
 * return through the message queue. A child process is killed on cancel and on shutdown.
 */
class StemWorkflowController : private juce::Timer
{
public:
    enum class State { Idle, Matching, Preparing, Running, Validating, Ready, Failed, Cancelled };

    using Callback = std::function<void()>;

    explicit StemWorkflowController(NeuralNoteAudioProcessor& inProcessor);
    ~StemWorkflowController() override;

    void timerCallback() override;

    bool isBusy() const;
    State state() const { return mState; }
    const juce::String& message() const { return mMessage; }
    double fraction() const { return mFraction; }
    const std::optional<StemSet::Manifest>& manifest() const { return mManifest; }
    const std::vector<StemSet::StemStatus>& stemStatuses() const { return mStemStatuses; }
    const juce::File& setDirectory() const { return mSetDirectory; }

    void setOnChanged(Callback inCallback) { mOnChanged = std::move(inCallback); }

    /**
     * Starts a separation of the original stereo recording. Refused while a batch job owns the
     * engine or the processor is recording/processing, so the two workflows never contend.
     */
    bool startSeparation(const juce::File& inInput, const NnGlobalSettings::DemucsSettings& inSettings,
                         std::string* outError);

    /**
     * Reopens and validates an existing set. No inference is ever started, even if a stem is
     * missing or damaged; the per-stem statuses are reported instead.
     */
    bool openSet(const juce::File& inSetDirectory, std::string* outError);

    /**
     * Hashes the recording and looks for an intact saved set with the same source content, model
     * revision and separation settings. Loading the result never touches the original recording.
     */
    bool findMatchingSet(const juce::File& inInput, const NnGlobalSettings::DemucsSettings& inSettings,
                         std::string* outError);
    /** Derive two guitar WAVs from the open native set into a new set, without Python or Demucs. */
    bool splitSavedGuitars(const juce::File& inStorageRoot, std::string* outError);

    /** Kills a running child, leaves its hidden staging directory for diagnosis, and releases locks. */
    void cancel();

private:
    struct Request
    {
        juce::File input;
        juce::File staging;
        juce::File finalDirectory;
        NnGlobalSettings::DemucsSettings settings;
        BatchJob::SourceFingerprint fingerprint;
        StemSet::Source source;
        std::string setId;
        double createdAtUnixMs = 0.0;
        std::string requestIdentity;
    };

    /**
     * One asynchronous operation. Cancellation and the publication claim live in the operation,
     * not in the controller, so a worker or queued callback from an older operation can only ever
     * observe its own state. Message-thread callbacks must match the id before mutating the
     * controller or touching its process, lock or results.
     */
    struct Operation
    {
        enum class Phase { Active, Cancelling, Committed };

        std::uint64_t id = 0;
        std::atomic<Phase> phase {Phase::Active};
    };

    using WorkerGate = std::function<void(const char*)>;

    std::shared_ptr<Operation> _beginOperation();
    void _endOperation(const std::shared_ptr<Operation>& inOperation);
    bool _isCurrent(const std::shared_ptr<Operation>& inOperation) const;

    void _setState(State inState, const juce::String& inMessage);
    void _changed();
    void _teardownProcess();
    void _startOutputDrain();
    bool _stopOutputDrain();
    void _launch(const std::shared_ptr<Operation>& inOperation, const Request& inRequest);
    void _pollStatusFile();
    void _startValidation(const std::shared_ptr<Operation>& inOperation, const Request& inRequest, int inExitCode);
    void _publishPreparedSet(const std::shared_ptr<Operation>& inOperation, const Request& inRequest,
                              const StemSet::Manifest& inManifest);
    void _finishWithNoMatch(const std::shared_ptr<Operation>& inOperation);
    void _finishWithFailure(const std::shared_ptr<Operation>& inOperation, const juce::String& inMessage,
                            bool inCancelled);
    void _finishWithSet(const std::shared_ptr<Operation>& inOperation, const juce::File& inDirectory,
                        const StemSet::Manifest& inManifest, std::vector<StemSet::StemStatus> inStatuses);
    bool _acquireStorageLock(const juce::File& inStorageRoot, std::string* outError);
    void _releaseStorageLock();

    NeuralNoteAudioProcessor& mProcessor;
    juce::ThreadPool mPool {1};
    std::shared_ptr<std::atomic<bool>> mAlive;
    Callback mOnChanged;

    State mState = State::Idle;
    juce::String mMessage;
    double mFraction = -1.0;
    std::optional<StemSet::Manifest> mManifest;
    std::vector<StemSet::StemStatus> mStemStatuses;
    juce::File mSetDirectory;

    /**
     * The process and log are shared with the output-drain thread. Teardown may detach that thread
     * after a bounded wait; the shared objects keep it safe even after this controller is gone.
     */
    std::shared_ptr<juce::ChildProcess> mProcess;
    std::shared_ptr<juce::FileOutputStream> mLog;
    std::shared_ptr<std::atomic<bool>> mOutputDrained;
    std::thread mOutputThread;
    double mProcessExitSeenAtMs = 0.0;
    juce::File mStatusFile;
    juce::String mLastStatusPhase;
    Request mRequest;
    std::unique_ptr<juce::InterProcessLock> mStorageLock;
    /** The only operation whose callbacks may mutate this controller. Message thread only. */
    std::shared_ptr<Operation> mOperation;
    std::uint64_t mNextOperationId = 1;
    /** Test-only seam: blocks a worker before it posts a named completion. Never set in production. */
    WorkerGate mWorkerGate;

    friend struct StemWorkflowTestAccess;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(StemWorkflowController)
};

#endif // NN_STEMWORKFLOWCONTROLLER_H
