#ifndef NN_REGIONRETRYCONTROLLER_H
#define NN_REGIONRETRYCONTROLLER_H

#include <atomic>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <vector>

#include <JuceHeader.h>

#include "InstrumentPresetSettings.h"
#include "RegionRetry.h"

/**
 * Job lifecycle for one selected-passage retry.
 *
 * The controller never touches accepted notes, the model or the audio buffers itself: it takes a
 * validated CropPlan and a Runner supplied by the manager, runs the Runner once on a single worker
 * thread, and only publishes a candidate after the worker has finished. Candidate notes are
 * validated and offset from crop-local time to source time exactly once, here, so the manager and
 * the UI cannot each apply a different origin.
 *
 * `poll()` is the only state-advancing call and must run on the message thread. A cancel request
 * never destroys a candidate that the message thread is already reviewing; it either stops a
 * running job or discards a reviewed candidate.
 */
class RegionRetryController
{
public:
    enum class State {
        Idle,
        Running,
        Reviewing,
    };

    enum class Outcome {
        None,
        Accepted,
        Rejected,
        Cancelled,
        Failed,
    };

    enum class RunStatus {
        Succeeded,
        Cancelled,
        Failed,
    };

    /**
     * Runs inference on the crop. `inCropNotes` are crop-local (0 = first sample of the crop) and
     * are offset by the controller. The runner must check `inCancel` cooperatively and must not
     * touch the controller, the manager's accepted notes or any UI.
     */
    using Runner = std::function<RunStatus(const RegionRetry::CropPlan&,
                                           const InstrumentPresetSettings::Settings&,
                                           const std::vector<msl::InstrumentGroup>&,
                                           const std::atomic<bool>&,
                                           std::vector<NoteEvent>&,
                                           std::string&)>;

    /** Stops the underlying inference as soon as possible (called on the message thread). */
    using Canceller = std::function<void()>;

    /** 0..1 while a job runs. Read from any thread; must be cheap and lock-free. */
    using ProgressProvider = std::function<double()>;

    RegionRetryController();
    ~RegionRetryController();

    RegionRetryController(const RegionRetryController&) = delete;
    RegionRetryController& operator=(const RegionRetryController&) = delete;

    void setRunner(Runner inRunner);
    void setCanceller(Canceller inCanceller);
    void setProgressProvider(ProgressProvider inProvider);

    /**
     * Queues the job. Fails when a worker is still active (including a cancelled one that has not
     * settled yet), when a candidate is waiting for review, or when the crop is invalid. The
     * replacement scope is snapshotted with the groups: the reviewed composition applies it.
     */
    bool start(const RegionRetry::CropPlan& inCrop,
               InstrumentPresetSettings::Settings inSettings,
               std::vector<msl::InstrumentGroup> inGroups,
               RegionRetry::ReplacementScope inScope,
               std::string inProfileLabel,
               std::uint64_t inAcceptedRevision,
               std::uint64_t inSourceGeneration,
               std::string* outError = nullptr);

    /** Message thread. Reaps a finished worker; publishes, cancels or fails the candidate. */
    void poll();

    /** Stops a running job, or discards a candidate waiting for review. */
    void cancel();

    /** Discards a reviewed candidate without changing accepted notes. */
    void reject();

    /** Called by the manager after the reviewed candidate has been committed. */
    void markAccepted();

    /** Called by the manager when commit-time validation fails. */
    void fail(std::string inError);

    /** Drops the reviewed state and any queued job. A worker may still be settling. */
    void clear();

    State getState() const { return mState; }
    Outcome getOutcome() const { return mOutcome; }
    bool isRunning() const { return mState == State::Running; }
    bool isReviewing() const { return mState == State::Reviewing; }
    bool isCancelling() const { return mCancelling; }

    /** True until the worker future has been reaped by poll(), even after clear(). */
    bool isWorkerActive() const { return mWorkerActive; }

    const std::vector<NoteEvent>& getCandidateSourceNotes() const { return mCandidateNotes; }
    const RegionRetry::CropPlan& getCrop() const { return mCrop; }
    const InstrumentPresetSettings::Settings& getSettings() const { return mSettings; }
    const std::vector<msl::InstrumentGroup>& getGroups() const { return mGroups; }
    const RegionRetry::ReplacementScope& getReplacementScope() const { return mReplacementScope; }
    const std::string& getProfileLabel() const { return mProfileLabel; }
    std::uint64_t getAcceptedRevision() const { return mAcceptedRevision; }
    std::uint64_t getSourceGeneration() const { return mSourceGeneration; }
    const std::string& getError() const { return mError; }
    double getProgress() const;

private:
    struct RunResult {
        RunStatus status = RunStatus::Failed;
        std::string error;
        std::vector<NoteEvent> cropNotes;
    };

    void _reapWorker();
    void _resetReview();

    juce::ThreadPool mPool {1};
    Runner mRunner;
    Canceller mCanceller;
    ProgressProvider mProgressProvider;

    State mState = State::Idle;
    Outcome mOutcome = Outcome::None;
    bool mCancelling = false;
    bool mWorkerActive = false;
    std::shared_ptr<std::atomic<bool>> mCancelFlag;
    std::future<RunResult> mFuture;

    RegionRetry::CropPlan mCrop;
    InstrumentPresetSettings::Settings mSettings;
    std::vector<msl::InstrumentGroup> mGroups;
    RegionRetry::ReplacementScope mReplacementScope;
    std::string mProfileLabel;
    std::uint64_t mAcceptedRevision = 0;
    std::uint64_t mSourceGeneration = 0;

    std::vector<NoteEvent> mCandidateNotes;
    std::string mError;
};

#endif // NN_REGIONRETRYCONTROLLER_H
