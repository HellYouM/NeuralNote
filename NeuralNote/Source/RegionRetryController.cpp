#include "RegionRetryController.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>

namespace
{
constexpr double CROP_BOUNDARY_TOLERANCE_SECONDS = 1.0e-6;

double clampProgress(double inProgress)
{
    if (!std::isfinite(inProgress)) {
        return 0.0;
    }
    return std::clamp(inProgress, 0.0, 1.0);
}
} // namespace

RegionRetryController::RegionRetryController() = default;

RegionRetryController::~RegionRetryController()
{
    if (mWorkerActive || mState == State::Running) {
        cancel();
    }

    // Same reason as TranscriptionManager: a first GPU backend initialisation cannot be interrupted
    // and takes longer than the 5 s juce::ThreadPool waits before killing its thread.
    const bool jobs_finished = mPool.removeAllJobs(true, 30000);
    jassertquiet(jobs_finished);
}

void RegionRetryController::setRunner(Runner inRunner)
{
    mRunner = std::move(inRunner);
}

void RegionRetryController::setCanceller(Canceller inCanceller)
{
    mCanceller = std::move(inCanceller);
}

void RegionRetryController::setProgressProvider(ProgressProvider inProvider)
{
    mProgressProvider = std::move(inProvider);
}

bool RegionRetryController::start(const RegionRetry::CropPlan& inCrop,
                                  InstrumentPresetSettings::Settings inSettings,
                                  std::vector<msl::InstrumentGroup> inGroups,
                                  RegionRetry::ReplacementScope inScope,
                                  std::string inProfileLabel,
                                  std::uint64_t inAcceptedRevision,
                                  std::uint64_t inSourceGeneration,
                                  std::string* outError)
{
    const auto fail = [outError](const char* inMessage) {
        if (outError != nullptr) {
            *outError = inMessage;
        }
        return false;
    };

    if (!mRunner) {
        return fail("The retry engine is not available.");
    }

    if (mWorkerActive) {
        return fail("The previous retry is still finishing. Wait for it to stop.");
    }

    if (mState == State::Reviewing) {
        return fail("Accept or reject the current candidate before starting another retry.");
    }

    if (!inCrop.valid || inCrop.numSamples <= 0 || inCrop.sampleRate <= 0.0) {
        return fail("The selection could not be cropped for a retry.");
    }

    mCrop = inCrop;
    mSettings = std::move(inSettings);
    mGroups = std::move(inGroups);
    mReplacementScope = std::move(inScope);
    mProfileLabel = std::move(inProfileLabel);
    mAcceptedRevision = inAcceptedRevision;
    mSourceGeneration = inSourceGeneration;
    mCandidateNotes.clear();
    mError.clear();
    mOutcome = Outcome::None;
    mCancelling = false;

    mCancelFlag = std::make_shared<std::atomic<bool>>(false);

    const Runner runner = mRunner;
    const RegionRetry::CropPlan crop = mCrop;
    const InstrumentPresetSettings::Settings settings = mSettings;
    const std::vector<msl::InstrumentGroup> groups = mGroups;
    const auto cancel_flag = mCancelFlag;

    auto task = std::make_shared<std::packaged_task<RunResult()>>([runner, crop, settings, groups, cancel_flag]() {
        RunResult result;

        try {
            result.status = runner(crop, settings, groups, *cancel_flag, result.cropNotes, result.error);
        } catch (const std::exception& exception) {
            result.status = RunStatus::Failed;
            result.error = exception.what();
        } catch (...) {
            result.status = RunStatus::Failed;
            result.error = "The retry failed with an unknown error.";
        }

        return result;
    });

    mFuture = task->get_future();
    mWorkerActive = true;
    mState = State::Running;

    mPool.addJob([task] { (*task)(); });
    return true;
}

void RegionRetryController::poll()
{
    _reapWorker();
}

void RegionRetryController::_reapWorker()
{
    if (!mWorkerActive || !mFuture.valid()) {
        return;
    }

    if (mFuture.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        return;
    }

    RunResult result;

    try {
        result = mFuture.get();
    } catch (const std::exception& exception) {
        result.status = RunStatus::Failed;
        result.error = exception.what();
    } catch (...) {
        result.status = RunStatus::Failed;
        result.error = "The retry failed with an unknown error.";
    }

    mFuture = {};
    mWorkerActive = false;

    // clear() drops the review state while a cancelled worker is still settling. Its result must
    // never appear afterwards as a candidate.
    if (mState != State::Running) {
        return;
    }

    const bool cancel_requested = mCancelFlag != nullptr && mCancelFlag->load();

    mCancelling = false;

    if (cancel_requested || result.status == RunStatus::Cancelled) {
        mState = State::Idle;
        mOutcome = Outcome::Cancelled;
        mCandidateNotes.clear();
        return;
    }

    if (result.status != RunStatus::Succeeded) {
        mState = State::Idle;
        mOutcome = Outcome::Failed;
        mError = result.error.empty() ? "The retry failed." : result.error;
        mCandidateNotes.clear();
        return;
    }

    std::string error;

    if (!RegionRetry::areValidCropLocalNoteEvents(result.cropNotes, mCrop.originSeconds, &error)) {
        mState = State::Idle;
        mOutcome = Outcome::Failed;
        mError = error;
        mCandidateNotes.clear();
        return;
    }

    const double crop_duration =
        mCrop.sampleRate > 0.0 ? mCrop.numSamples / mCrop.sampleRate : 0.0;

    for (NoteEvent& note: result.cropNotes) {
        if (note.startTime > crop_duration + CROP_BOUNDARY_TOLERANCE_SECONDS) {
            mState = State::Idle;
            mOutcome = Outcome::Failed;
            mError = "The candidate contains a note outside the retried passage.";
            mCandidateNotes.clear();
            return;
        }

        note.startTime += mCrop.originSeconds;
        note.endTime += mCrop.originSeconds;
    }

    NoteEvent::sortEvents(result.cropNotes);

    mCandidateNotes = std::move(result.cropNotes);
    mState = State::Reviewing;
    mOutcome = Outcome::None;
}

void RegionRetryController::cancel()
{
    if (mState == State::Reviewing) {
        _resetReview();
        mState = State::Idle;
        mOutcome = Outcome::Cancelled;
        return;
    }

    if (mState == State::Running || mWorkerActive) {
        mCancelling = true;

        if (mCancelFlag != nullptr) {
            mCancelFlag->store(true);
        }

        if (mCanceller) {
            mCanceller();
        }
    }
}

void RegionRetryController::reject()
{
    if (mState != State::Reviewing) {
        return;
    }

    _resetReview();
    mState = State::Idle;
    mOutcome = Outcome::Rejected;
}

void RegionRetryController::markAccepted()
{
    if (mState != State::Reviewing) {
        return;
    }

    _resetReview();
    mState = State::Idle;
    mOutcome = Outcome::Accepted;
}

void RegionRetryController::fail(std::string inError)
{
    if (mState != State::Reviewing) {
        return;
    }

    _resetReview();
    mState = State::Idle;
    mOutcome = Outcome::Failed;
    mError = std::move(inError);
}

void RegionRetryController::clear()
{
    if (mState == State::Running || mWorkerActive) {
        if (mCancelFlag != nullptr) {
            mCancelFlag->store(true);
        }

        if (mCanceller) {
            mCanceller();
        }
    }

    mState = State::Idle;
    mOutcome = Outcome::None;
    mCancelling = false;
    mCandidateNotes.clear();
    mError.clear();
    mAcceptedRevision = 0;
    mSourceGeneration = 0;
    mSettings = {};
    mGroups.clear();
    mProfileLabel.clear();
    mCrop = {};

    _reapWorker();
}

void RegionRetryController::_resetReview()
{
    mCandidateNotes.clear();
    mError.clear();
    mCancelling = false;
}

double RegionRetryController::getProgress() const
{
    if (mState == State::Reviewing) {
        return 1.0;
    }

    if (mState != State::Running || !mProgressProvider) {
        return 0.0;
    }

    return clampProgress(mProgressProvider());
}
