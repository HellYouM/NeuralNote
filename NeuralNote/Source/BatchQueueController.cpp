#include "BatchQueueController.h"

#include "BatchOutputs.h"
#include "NnLogger.h"
#include "PluginProcessor.h"
#include "StemWorkflowController.h"
#include <set>

namespace { std::set<juce::String> ownedBatchQueues; }

BatchQueueController::BatchQueueController(NeuralNoteAudioProcessor& inProcessor, juce::File inQueueFile)
    : mProcessor(inProcessor)
    , mAdapter(inProcessor)
    , mQueueFile(inQueueFile != juce::File {} ? inQueueFile : BatchQueueStore::defaultQueueFile())
    , mLoadedQueueFile(mQueueFile)
{
    const BatchQueueStore::LoadResult result = BatchQueueStore::load(mQueueFile);
    mRecoveredFromBackup = result.recoveredFromBackup;
    mStoreReadable = result.readable;
    if (result.error.isNotEmpty()) mStorageError = result.error.toStdString();

    if (result.readable) {
        mDocument = result.document;
    }

    // Restoring never dispatches: the queue comes back Idle and waits for an explicit start.
    mDocument.dispatch = BatchQueueStore::Dispatch::Idle;
    reconcile();
    startTimerHz(30);
}

BatchQueueController::~BatchQueueController()
{
    stopTimer();
    if (mActive) {
        mAdapter.cancelTranscription();
        mAdapter.discardProposal();
        auto* manager = mProcessor.getTranscriptionManager();
        // Never release the processor to a next owner while its worker still touches it.
        while (mAdapter.isBusy()) { juce::Thread::sleep(5); manager->timerCallback(); }
        _settleActive(BatchJob::State::NeedsAttention, "Interrupted by queue shutdown; retry explicitly.");
    }
    _releaseOwnership();
}

void BatchQueueController::setInferenceFunction(BatchTranscriptionAdapter::InferenceFn inInference)
{
    mAdapter.setInferenceFunction(std::move(inInference));
}

void BatchQueueController::setOnJobSettled(JobSettledCallback inCallback)
{
    mOnJobSettled = std::move(inCallback);
}

void BatchQueueController::setOnChanged(ChangedCallback inCallback)
{
    mOnChanged = std::move(inCallback);
}

const BatchJob::Job* BatchQueueController::findJob(const std::string& inJobId) const
{
    for (const BatchJob::Job& job: mDocument.jobs) {
        if (job.id == inJobId) {
            return &job;
        }
    }

    return nullptr;
}

BatchJob::Job* BatchQueueController::_mutableJob(const std::string& inJobId)
{
    for (BatchJob::Job& job: mDocument.jobs) {
        if (job.id == inJobId) {
            return &job;
        }
    }

    return nullptr;
}

const std::string& BatchQueueController::currentJobId() const
{
    static const std::string empty;
    return mActive.has_value() ? mActive->jobId : empty;
}

bool BatchQueueController::addJob(BatchJob::Job inJob, std::string* outError)
{
    const auto fail = [outError](const std::string& inReason) {
        if (outError != nullptr) {
            *outError = inReason;
        }

        return false;
    };

    if (!mStoreReadable) return fail("Queue storage is unreadable; preserve it and choose a valid queue file.");
    if (inJob.source.path.empty()) {
        return fail("the job has no source path");
    }

    std::string error;
    BatchJob::SourceFingerprint fingerprint;

    if (!BatchJob::fingerprintFile(juce::File(juce::String(inJob.source.path)), fingerprint, &error)) {
        return fail("the source could not be fingerprinted: " + error);
    }

    return _addJob(std::move(inJob), std::move(fingerprint), outError);
}

bool BatchQueueController::addJobWithFingerprint(BatchJob::Job inJob,
                                                 BatchJob::SourceFingerprint inFingerprint,
                                                 std::string* outError)
{
    const auto fail = [outError](const std::string& inReason) {
        if (outError != nullptr) {
            *outError = inReason;
        }

        return false;
    };

    if (!mStoreReadable) return fail("Queue storage is unreadable; preserve it and choose a valid queue file.");
    if (inJob.source.path.empty() || inFingerprint.path != inJob.source.path) {
        return fail("the prepared source fingerprint does not match the job");
    }

    const juce::File source(juce::String(inJob.source.path));

    if (!source.existsAsFile() || source.getSize() != inFingerprint.sizeBytes
        || inFingerprint.contentHash.size() != 64) {
        return fail("the prepared source changed before it could be queued");
    }

    return _addJob(std::move(inJob), std::move(inFingerprint), outError);
}

bool BatchQueueController::_addJob(BatchJob::Job inJob, BatchJob::SourceFingerprint inFingerprint,
                                   std::string* outError)
{
    const auto fail = [outError](const std::string& inReason) {
        if (outError != nullptr) {
            *outError = inReason;
        }

        return false;
    };

    std::string error;
    inJob.source = std::move(inFingerprint);

    if (!mAdapter.freezeInference(inJob.configuration, &error)) return fail(error);
    if (!inJob.configuration.valid(&error)) {
        return fail("the configuration is invalid: " + error);
    }

    if (mDocument.jobs.size() >= BatchJob::MAX_JOBS) {
        return fail("the queue is full");
    }

    inJob.codeFingerprint = std::string("NeuralNote ") + JucePlugin_VersionString + " build " + __DATE__ + " " + __TIME__;
    inJob.schemaVersion = BatchJob::CURRENT_SCHEMA_VERSION;
    inJob.id = "job-" + juce::Uuid().toString().toStdString();
    inJob.attemptCount = 1;
    inJob.attemptId = BatchJob::makeAttemptId(inJob.id, 1);
    inJob.configurationRevision = 1;
    inJob.state = BatchJob::State::Queued;
    inJob.progress = {};
    inJob.progress.phase = "queued";
    inJob.progress.fraction = -1.0;
    inJob.artifacts = {};
    inJob.errors.clear();
    inJob.warnings.clear();
    inJob.musicalReview = "unreviewed";
    inJob.enqueuedAtUnixMs = BatchJob::currentUnixMs();
    inJob.settledAtUnixMs = 0.0;

    mDocument.jobs.push_back(std::move(inJob));
    if (!_persist()) { mDocument.jobs.pop_back(); return fail(mStorageError); }
    _notifyChanged();
    return true;
}

bool BatchQueueController::removeJob(const std::string& inJobId, std::string* outError)
{
    if (mActive.has_value() && mActive->jobId == inJobId) {
        if (outError != nullptr) {
            *outError = "the job is active and cannot be removed";
        }

        return false;
    }

    for (auto it = mDocument.jobs.begin(); it != mDocument.jobs.end(); ++it) {
        if (it->id == inJobId) {
            const auto previous = mDocument.jobs;
            mDocument.jobs.erase(it);
            if (!_persist()) { mDocument.jobs = previous; if (outError) *outError = mStorageError; return false; }
            _notifyChanged();
            return true;
        }
    }

    if (outError != nullptr) {
        *outError = "no job has that id";
    }

    return false;
}

bool BatchQueueController::retry(const std::string& inJobId, std::string* outError)
{
    if (mActive.has_value() && mActive->jobId == inJobId) {
        if (outError != nullptr) {
            *outError = "the job is active and cannot be retried";
        }

        return false;
    }

    BatchJob::Job* job = _mutableJob(inJobId);

    if (job == nullptr) {
        if (outError != nullptr) {
            *outError = "no job has that id";
        }

        return false;
    }

    const auto previous = *job;
    // A new attempt of the frozen configuration. Prior errors and any earlier output identity are
    // kept; the new attempt id makes its output names distinct, so nothing is overwritten.
    job->attemptCount += 1;
    job->attemptId = BatchJob::makeAttemptId(job->id, job->attemptCount);
    job->state = BatchJob::State::Queued;
    job->progress = {};
    job->progress.phase = "queued";
    job->progress.fraction = -1.0;
    job->artifacts = {};
    job->zeroNotes = false;
    job->settledAtUnixMs = 0.0;
    job->musicalReview = "unreviewed";

    if (!_persist()) { *job = previous; if (outError) *outError = mStorageError; return false; }
    _notifyChanged();
    return true;
}

void BatchQueueController::startDispatch()
{
    if (mDocument.dispatch == BatchQueueStore::Dispatch::Running) {
        return;
    }

    if (mProcessor.getStemWorkflowController().isBusy()) {
        mStorageError = "Wait for the running stem separation to finish before starting Batch.";
        _notifyChanged();
        return;
    }

    if (!mStoreReadable) { mStorageError = "Queue storage is unreadable; dispatch refused."; return; }
    if (!mOwnsProcessor) {
        if (mProcessor.getState() != EmptyAudioAndMidiRegions || mAdapter.isBusy()
            || mProcessor.getTranscriptionManager()->isRegionRetryActive()) {
            mStorageError = "Save/export and clear the interactive session before starting Batch.";
            _notifyChanged(); return;
        }
        const auto ownerPath = mQueueFile.getFullPathName();
        juce::String error;
        if (ownedBatchQueues.contains(ownerPath)
            || !mOwnershipLock.tryAcquire(mQueueFile.getSiblingFile(mQueueFile.getFileName() + ".owner"), 0, error)) {
            mStorageError = "Another instance owns this batch queue: " + error.toStdString();
            _notifyChanged(); return;
        }
        ownedBatchQueues.insert(ownerPath);
        mOwnsProcessor = true;
        mStorageError.clear();
        // Re-read after acquiring ownership so a stale second window cannot repeat completed work.
        const auto latest = BatchQueueStore::load(mQueueFile);
        if (!latest.readable) { mStoreReadable = false; _releaseOwnership(); return; }
        mDocument = latest.document;
        reconcile();
    }
    mStopAfterCurrent = false;
    mDocument.dispatch = BatchQueueStore::Dispatch::Running;
    if (!_persist()) _releaseOwnership();
    _notifyChanged();
}

void BatchQueueController::pauseDispatch()
{
    if (mDocument.dispatch == BatchQueueStore::Dispatch::Paused) {
        return;
    }

    mDocument.dispatch = BatchQueueStore::Dispatch::Paused;
    if (!mActive) _releaseOwnership();
    _persist();
    _notifyChanged();
}

void BatchQueueController::stopAfterCurrent()
{
    if (!mActive.has_value()) {
        mDocument.dispatch = BatchQueueStore::Dispatch::Idle;
        _persist();
        _notifyChanged();
        return;
    }

    mStopAfterCurrent = true;
}

void BatchQueueController::stopQueue()
{
    mStopAfterCurrent = false;
    mDocument.dispatch = BatchQueueStore::Dispatch::Idle;

    if (mActive.has_value()) {
        mActive->cancelled = true;
        mAdapter.cancelTranscription();
        mAdapter.discardProposal();
    }

    _persist();
    if (!mActive) _releaseOwnership();
    _notifyChanged();
}

void BatchQueueController::cancelCurrent()
{
    if (!mActive.has_value()) {
        return;
    }

    mActive->cancelled = true;
    mAdapter.cancelTranscription();
    mAdapter.discardProposal();
    _notifyChanged();
}

void BatchQueueController::timerCallback()
{
    if (mActive.has_value()) {
        _advanceActive();
        return;
    }

    if (mDocument.dispatch == BatchQueueStore::Dispatch::Running && !mStopAfterCurrent) {
        _startNextJob();
    }
}

void BatchQueueController::_startNextJob()
{
    for (std::size_t index = 0; index < mDocument.jobs.size(); ++index) {
        if (mDocument.jobs[index].state != BatchJob::State::Queued) {
            continue;
        }

        BatchJob::Job& job = mDocument.jobs[index];
        mActive = ActiveAttempt {};
        mActive->jobIndex = index;
        mActive->jobId = job.id;
        mActive->attemptId = job.attemptId;
        mActive->configurationRevision = job.configurationRevision;
        mActive->sourceGeneration = mProcessor.getSourceAudioManager()->getSourceGeneration();
        mActive->stage = Stage::Loading;

        job.state = BatchJob::State::Loading;
        job.progress.phase = "loading";
        job.progress.fraction = -1.0;
        if (!_persist()) { _settleActive(BatchJob::State::NeedsAttention, mStorageError); return; }
        _notifyChanged();

        std::string error;
        const juce::File source(juce::String(job.source.path));

        // Revalidate the source identity at execution: analysis from one version must never be
        // exported under another version's fingerprint.
        BatchJob::SourceFingerprint current;
        if (!BatchJob::fingerprintFile(source, current, &error) || !job.source.sameContent(current)) {
            _settleActive(BatchJob::State::NeedsAttention,
                          "the source changed or disappeared since it was added");
            return;
        }

        if (!mAdapter.loadSource(source, &error)) {
            _settleActive(BatchJob::State::Failed, error);
            return;
        }

        if (!mAdapter.validateInference(job.configuration, &error)) {
        _settleActive(BatchJob::State::NeedsAttention, error); return;
    }
    mActive->sourceGeneration = mAdapter.sourceGeneration();
    mAdapter.applyConfiguration(job.configuration);

        job.state = BatchJob::State::Transcribing;
        job.progress.phase = "transcribing";
        job.progress.fraction = -1.0;
        mActive->stage = Stage::Transcribing;
        if (!_persist()) { _settleActive(BatchJob::State::NeedsAttention, mStorageError); return; }
        _notifyChanged();

        const BatchTranscriptionAdapter::CancelQuery cancelled = [this] {
            return mActive.has_value() && mActive->cancelled;
        };

        if (!mAdapter.startTranscription(job.configuration, cancelled, &error)) {
            _settleActive(mActive->cancelled ? BatchJob::State::Cancelled : BatchJob::State::Failed, error);
            return;
        }

        // Completion is observed on a later tick, whether the run finished synchronously or is still
        // running: one tick of ownership per phase, never a job handed straight to export.
        return;
    }

    // Nothing queued left: dispatch has run dry.
    if (mDocument.dispatch == BatchQueueStore::Dispatch::Running) {
        mDocument.dispatch = BatchQueueStore::Dispatch::Idle;
        _persist();
        _releaseOwnership();
        _notifyChanged();
    }
}

void BatchQueueController::_advanceActive()
{
    BatchJob::Job* job = _mutableJob(mActive->jobId);

    if (job == nullptr) {
        mActive.reset();
        return;
    }

    mProcessor.getTranscriptionManager()->timerCallback();
    if (mAdapter.sourceGeneration() != mActive->sourceGeneration) {
        mActive->cancelled = true;
        mAdapter.cancelTranscription(); mAdapter.discardProposal();
    }
    if (mActive->cancelled) {
        if (mAdapter.isBusy()) return;
        _settleActive(BatchJob::State::Cancelled, ""); return;
    }
    if (mActive->stage == Stage::Proposing) {
        if (mAdapter.proposalRunning()) return;
        if (!mAdapter.proposalReady()) {
            mProposalFailed = true;
            _addError(*job, mAdapter.proposalError());
        }
        _exportActive(); return;
    }
    if (mActive->stage == Stage::Transcribing) {
        if (mActive->cancelled) {
            // The manifest has not been published, so the attempt is abortable; the finished
            // inference result is dropped rather than exported.
            _settleActive(BatchJob::State::Cancelled, "");
            return;
        }

        if (mAdapter.isFinished()) {
            if (job->configuration.processing.enabled()) {
                std::string error;
                mActive->stage = Stage::Proposing;
                job->state = BatchJob::State::Proposing;
                job->progress.phase = "proposing";
                _persist();
                if (!mAdapter.startProposal(job->configuration.processing, &error)) {
                    mProposalFailed = true; _addError(*job, error); _exportActive();
                }
            } else _exportActive();
            return;
        }

        if (mAdapter.isTranscribing()) {
            const MuscriptorEngine::Progress progress = mAdapter.getProgress();
            job->progress.phase = "transcribing";
            job->progress.fraction = progress.fraction;
            _notifyChanged();
            return;
        }

        _settleActive(BatchJob::State::Failed, mAdapter.lastError().empty()
            ? mProcessor.getTranscriptionManager()->getBatchError() : mAdapter.lastError());
        return;
    }

    // Exporting is synchronous inside _exportActive; nothing is left in that stage once it returns.
    jassert(mActive->stage != Stage::Exporting);
}

void BatchQueueController::_exportActive()
{
    BatchJob::Job* job = _mutableJob(mActive->jobId);

    if (job == nullptr) {
        mActive.reset();
        return;
    }

    BatchJob::SourceFingerprint currentSource;
    std::string identityError;
    if (!BatchJob::fingerprintFile(juce::File(juce::String(job->source.path)), currentSource, &identityError)
        || !job->source.sameContent(currentSource)) {
        _settleActive(BatchJob::State::NeedsAttention, "Source changed during transcription."); return;
    }
    mActive->stage = Stage::Exporting;
    job->state = BatchJob::State::Exporting;
    job->progress.phase = "exporting";
    job->progress.fraction = -1.0;
    if (!_persist()) { _settleActive(BatchJob::State::NeedsAttention, mStorageError); return; }
    _notifyChanged();

    if (mActive->cancelled) { _settleActive(BatchJob::State::Cancelled, ""); return; }
    const BatchJob::Export& export_settings = job->configuration.exportSettings;
    const juce::File directory(juce::String(export_settings.destinationDirectory));

    if (!directory.isDirectory() && !directory.createDirectory().wasOk()) {
        _settleActive(BatchJob::State::Failed, "the destination directory could not be created");
        return;
    }

    InterprocessFileLock::Lock outputLock(directory.getChildFile(".neuralnote-batch-outputs.lock"));
    if (!outputLock.tryAcquire(0)) {
        _settleActive(BatchJob::State::NeedsAttention, "Output directory is owned by another exporting instance."); return;
    }
    const auto reservation =
        BatchOutputs::reserveUniqueName(directory, export_settings.baseName, mActive->attemptId, ".mid");

    if (!reservation.ok) {
        _settleActive(BatchJob::State::Failed, reservation.error);
        return;
    }

    if (BatchOutputs::sameFile(reservation.file, juce::File(juce::String(job->source.path)))) {
        _settleActive(BatchJob::State::Failed, "the output would overwrite the source audio");
        return;
    }

    std::string error;

    // 2. Write the MIDI to a staging file on the destination filesystem.
    const juce::File staged_midi = BatchOutputs::stageFileFor(reservation.file);

    if (!mAdapter.exportMidi(staged_midi, &error)) {
        staged_midi.deleteFile();
        _settleActive(BatchJob::State::Failed, error);
        return;
    }

    // 3. Reopen and validate it before publishing.
    const auto summary = BatchOutputs::validateMidiFile(staged_midi);

    if (!summary.valid) {
        staged_midi.deleteFile();
        _settleActive(BatchJob::State::Failed, "the exported MIDI failed validation: " + summary.error);
        return;
    }

    // 4. Rename the validated artifact to its reserved name.
    if (reservation.file.exists() || !staged_midi.moveFileTo(reservation.file)) {
        staged_midi.deleteFile();
        _settleActive(BatchJob::State::Failed, "the validated MIDI could not be published");
        return;
    }

    const juce::File state_file =
        directory.getChildFile(reservation.file.getFileNameWithoutExtension() + ".state.xml");
    const juce::File staged_state = BatchOutputs::stageFileFor(state_file);

    if (!mAdapter.writeStateFile(staged_state, &error)) {
        staged_state.deleteFile();
        reservation.file.deleteFile();
        _settleActive(BatchJob::State::Failed, error);
        return;
    }

    const auto stateXml = juce::XmlDocument::parse(staged_state);
    if (!stateXml || !juce::ValueTree::fromXml(*stateXml).isValid() || state_file.exists()) {
        _settleActive(BatchJob::State::Failed, "Staged state is invalid or its final path is occupied."); return;
    }
    if (!staged_state.moveFileTo(state_file)) {
        staged_state.deleteFile();
        reservation.file.deleteFile();
        _settleActive(BatchJob::State::Failed, "the transcription state could not be published");
        return;
    }

    bool midi_ok = false;
    bool state_ok = false;
    const std::string midi_digest = BatchOutputs::digestFile(reservation.file, midi_ok);
    const std::string state_digest = BatchOutputs::digestFile(state_file, state_ok);

    if (!midi_ok || !state_ok) {
        _settleActive(BatchJob::State::Failed, "Could not fingerprint output artifacts."); return;
    }

    // 5. Publish the completion manifest last: it is the commit point.
    BatchOutputs::Manifest manifest;
    manifest.jobId = job->id;
    manifest.attemptId = mActive->attemptId;
    manifest.sourcePath = job->source.path;
    manifest.sourceContentHash = job->source.contentHash;
    manifest.configurationFingerprint = job->configuration.fingerprint();
    manifest.configurationJson = juce::JSON::toString(BatchJob::toVar(job->configuration), false, 15).toStdString();
    manifest.stemProvenance = job->stemProvenance;
    manifest.codeFingerprint = job->codeFingerprint;
    manifest.onsetAlgorithmVersion = TimingRefinement::CURRENT_ALGORITHM_VERSION;
    manifest.dynamicsEstimatorVersion = DynamicsEstimator::ESTIMATOR_VERSION;
    manifest.baseMidiName = reservation.file.getFileName().toStdString();
    manifest.baseMidiDigest = midi_digest;
    manifest.baseMidiBytes = reservation.file.getSize();
    manifest.stateName = state_file.getFileName().toStdString();
    manifest.stateDigest = state_digest;
    manifest.processingMode = BatchJob::processingModeToString(job->configuration.processing.mode);
    manifest.zeroNotes = mAdapter.hasZeroNotes();
    manifest.musicalReview = "unreviewed";
    manifest.createdAtUnixMs = BatchJob::currentUnixMs();

    if (job->configuration.processing.enabled() && !mProposalFailed) {
        const auto proposal = directory.getChildFile(reservation.file.getFileNameWithoutExtension() + ".unaccepted.mid");
        const auto staged = BatchOutputs::stageFileFor(proposal);
        if (proposal.exists() || !mAdapter.exportProposal(staged, &error)
            || !BatchOutputs::validateMidiFile(staged).valid || !staged.moveFileTo(proposal)) {
            mProposalFailed = true;
            _addError(*job, "Base saved; optional proposal export failed: " + error);
        } else {
            bool ok = false;
            manifest.proposalMidiName = proposal.getFileName().toStdString();
            manifest.proposalDigest = BatchOutputs::digestFile(proposal, ok);
            manifest.proposalBytes = proposal.getSize();
            if (!ok) mProposalFailed = true;
        }
    }
    const juce::File manifest_file = directory.getChildFile(BatchOutputs::manifestNameFor(manifest.baseMidiName));

    if (manifest_file.exists() || !BatchOutputs::writeManifest(manifest_file, manifest, &error)) {
        reservation.file.deleteFile();
        state_file.deleteFile();
        _settleActive(BatchJob::State::Failed, "the completion manifest could not be published: " + error);
        return;
    }

    job->artifacts.completed = true;
    job->artifacts.baseMidiName = manifest.baseMidiName;
    job->artifacts.baseMidiDigest = midi_digest;
    job->artifacts.baseMidiBytes = manifest.baseMidiBytes;
    job->artifacts.stateName = manifest.stateName;
    job->artifacts.stateDigest = state_digest;
    job->artifacts.manifestName = manifest_file.getFileName().toStdString();
    job->artifacts.proposalMidiName = manifest.proposalMidiName;
    job->artifacts.proposalDigest = manifest.proposalDigest;
    job->artifacts.proposalBytes = manifest.proposalBytes;
    job->zeroNotes = manifest.zeroNotes;
    job->musicalReview = "unreviewed";

    _settleActive(mProposalFailed ? BatchJob::State::NeedsAttention : BatchJob::State::Completed,
                  mProposalFailed ? "Base output preserved; requested proposal is incomplete." : "");
}

void BatchQueueController::_settleActive(BatchJob::State inState, const std::string& inError)
{
    if (!mActive.has_value()) {
        return;
    }

    BatchJob::Job* job = _mutableJob(mActive->jobId);

    if (job != nullptr) {
        job->state = inState;
        job->settledAtUnixMs = BatchJob::currentUnixMs();
        job->progress.phase = BatchJob::stateToString(inState);
        job->progress.fraction = BatchJob::isTerminalState(inState) ? 1.0 : -1.0;

        if (!inError.empty() && job->errors.size() < BatchJob::MAX_ERRORS) {
            job->errors.push_back(inError);
        }

        if (inState == BatchJob::State::Cancelled && !inError.empty() && job->warnings.size() < BatchJob::MAX_WARNINGS) {
            job->warnings.push_back(inError);
        }
    }

    mActive.reset();
    mProposalFailed = false;
    mAdapter.discardProposal();

    const bool was_stop_after = mStopAfterCurrent;

    if (was_stop_after) {
        mStopAfterCurrent = false;
        mDocument.dispatch = BatchQueueStore::Dispatch::Idle;
    }

    _persist();
    if (mDocument.dispatch != BatchQueueStore::Dispatch::Running) _releaseOwnership();
    else if (!mAdapter.isBusy()) mProcessor.clear();
    _notifyChanged();

    if (job != nullptr && mOnJobSettled != nullptr) {
        mOnJobSettled(*job);
    }
}

bool BatchQueueController::_persist()
{
    if (!mStoreReadable) return false;
    BatchQueueStore::QueueLock editLock;
    juce::String lockError;
    if (!mOwnsProcessor && (ownedBatchQueues.contains(mQueueFile.getFullPathName())
        || !editLock.tryAcquire(mQueueFile.getSiblingFile(mQueueFile.getFileName() + ".owner"), 0, lockError))) {
        mStorageError = "Another instance owns the queue; changes were not saved.";
        return false;
    }
    mDocument.queueRevision += 1;
    const BatchQueueStore::SaveResult result = BatchQueueStore::save(mLoadedQueueFile, mDocument);

    if (!result.ok) {
        mStorageError = result.error.toStdString();
        mDocument.dispatch = BatchQueueStore::Dispatch::Idle;
        NnLogger::write(NnLogger::Level::Error, "BatchQueueController: " + result.error);
        return false;
    }
    return true;
}

void BatchQueueController::_notifyChanged()
{
    if (mOnChanged != nullptr) {
        mOnChanged();
    }
}


void BatchQueueController::_releaseOwnership()
{
    if (!mOwnsProcessor) return;
    if (!mAdapter.isBusy()) mProcessor.clear();
    ownedBatchQueues.erase(mQueueFile.getFullPathName());
    mOwnershipLock.release();
    mOwnsProcessor = false;
}

void BatchQueueController::_addWarning(BatchJob::Job& job, const std::string& text)
{
    if (job.warnings.size() < BatchJob::MAX_WARNINGS
        && std::find(job.warnings.begin(), job.warnings.end(), text) == job.warnings.end()) job.warnings.push_back(text);
}
void BatchQueueController::_addError(BatchJob::Job& job, const std::string& text)
{
    if (job.errors.size() < BatchJob::MAX_ERRORS) job.errors.push_back(text);
}

bool BatchQueueController::_manifestArtifactsIntact(const BatchJob::Job& job, const BatchOutputs::Manifest& m) const
{
    if (m.jobId != job.id || m.attemptId != job.attemptId || m.sourcePath != job.source.path
        || m.sourceContentHash != job.source.contentHash
        || m.configurationFingerprint != job.configuration.fingerprint()) return false;
    const juce::File dir(juce::String(job.configuration.exportSettings.destinationDirectory));
    auto intact = [&dir](const std::string& name, const std::string& digest) {
        const auto file = dir.getChildFile(juce::String(name));
        bool ok = false;
        return BatchJob::isSafeRelativeName(name) && BatchOutputs::isInside(dir, file)
            && BatchOutputs::digestFile(file, ok) == digest && ok;
    };
    if (!intact(m.baseMidiName, m.baseMidiDigest) || !intact(m.stateName, m.stateDigest)) return false;
    if (!BatchOutputs::validateMidiFile(dir.getChildFile(juce::String(m.baseMidiName))).valid) return false;
    const auto xml = juce::XmlDocument::parse(dir.getChildFile(juce::String(m.stateName)));
    if (!xml || !juce::ValueTree::fromXml(*xml).isValid()) return false;
    if (!m.proposalMidiName.empty() && (!intact(m.proposalMidiName, m.proposalDigest)
        || !BatchOutputs::validateMidiFile(dir.getChildFile(juce::String(m.proposalMidiName))).valid)) return false;
    BatchJob::SourceFingerprint now;
    std::string error;
    return BatchJob::fingerprintFile(juce::File(juce::String(job.source.path)), now, &error) && job.source.sameContent(now);
}

bool BatchQueueController::_findManifestForJob(const BatchJob::Job& job, BatchOutputs::Manifest& out, juce::File& file) const
{
    const juce::File dir(juce::String(job.configuration.exportSettings.destinationDirectory));
    if (!dir.isDirectory()) return false;
    for (const auto& entry : juce::RangedDirectoryIterator(dir, false, "*.manifest.json", juce::File::findFiles)) {
        std::string error;
        const auto manifest = BatchOutputs::readManifest(entry.getFile(), &error);
        if (manifest && _manifestArtifactsIntact(job, *manifest)) { out = *manifest; file = entry.getFile(); return true; }
    }
    return false;
}

void BatchQueueController::_adoptManifest(BatchJob::Job& job, const BatchOutputs::Manifest& m, const juce::File& file)
{
    job.artifacts.completed = true;
    job.artifacts.baseMidiName = m.baseMidiName; job.artifacts.baseMidiDigest = m.baseMidiDigest;
    job.artifacts.baseMidiBytes = m.baseMidiBytes;
    job.artifacts.stateName = m.stateName; job.artifacts.stateDigest = m.stateDigest;
    job.artifacts.manifestName = file.getFileName().toStdString();
    job.artifacts.proposalMidiName = m.proposalMidiName; job.artifacts.proposalDigest = m.proposalDigest;
    job.artifacts.proposalBytes = m.proposalBytes;
    job.zeroNotes = m.zeroNotes; job.musicalReview = "unreviewed";
    job.settledAtUnixMs = m.createdAtUnixMs;
    job.progress.phase = "recovered"; job.progress.fraction = 1.0;
    job.state = job.configuration.processing.enabled() && m.proposalMidiName.empty()
        ? BatchJob::State::NeedsAttention : BatchJob::State::Completed;
}

void BatchQueueController::reconcile()
{
    if (!mStoreReadable || mActive) return;
    bool changed = false;
    for (auto& job : mDocument.jobs) {
        if (job.state == BatchJob::State::Queued || job.state == BatchJob::State::Cancelled) continue;
        BatchOutputs::Manifest m; juce::File file;
        if (_findManifestForJob(job, m, file)) {
            const auto oldState = job.state;
            _adoptManifest(job, m, file);
            changed |= oldState != job.state;
        } else if (BatchJob::isActiveState(job.state) || job.state == BatchJob::State::Completed) {
            job.state = BatchJob::State::NeedsAttention;
            _addWarning(job, "Interrupted attempt, changed source, or missing/corrupt output. Retry explicitly.");
            changed = true;
        }
        const juce::File dir(juce::String(job.configuration.exportSettings.destinationDirectory));
        for (const auto& entry : BatchOutputs::stagedArtifacts(dir, ""))
            if (entry.getFileName().contains(juce::String(job.attemptId))) {
                _addWarning(job, "Uncommitted staging artifact retained: " + entry.getFileName().toStdString());
                changed = true;
            }
    }
    if (changed) _persist();
}

bool BatchQueueController::updateConfiguration(const std::string& id, BatchJob::Configuration config, std::string* error)
{
    auto* job = _mutableJob(id);
    if (!job || (mActive && mActive->jobId == id)) { if (error) *error = "Job is missing or active."; return false; }
    if (!config.valid(error) || !mAdapter.freezeInference(config, error)) return false;
    BatchJob::SourceFingerprint source;
    if (!BatchJob::fingerprintFile(juce::File(juce::String(job->source.path)), source, error)) return false;
    const auto previous = *job;
    job->source = source;
    job->configuration = std::move(config); ++job->configurationRevision;
    if (!retry(id, error)) { *job = previous; return false; }
    return true;
}
