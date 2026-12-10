#include "StemWorkflowController.h"

#include <algorithm>
#include <cmath>
#include <set>

#include "BatchJob.h"
#include "BatchQueueController.h"
#include "GuitarSplit.h"
#include "NnLogger.h"
#include "PluginProcessor.h"
#include "TranscriptionManager.h"

namespace
{
bool isSafeToken(const std::string& inText, std::size_t inMaxLength)
{
    if (inText.empty() || inText.size() > inMaxLength) {
        return false;
    }

    for (const char character: inText) {
        const bool safe = (character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z')
                          || (character >= '0' && character <= '9') || character == '.' || character == '-'
                          || character == '_';

        if (!safe) {
            return false;
        }
    }

    return true;
}

bool readString(const juce::var& inObject, const juce::Identifier& inKey, std::string& outValue)
{
    if (!inObject.hasProperty(inKey) || !inObject[inKey].isString()) {
        return false;
    }

    outValue = inObject[inKey].toString().toStdString();
    return outValue.size() <= StemSet::MAX_TEXT_LENGTH;
}

bool readInt(const juce::var& inObject, const juce::Identifier& inKey, int& outValue)
{
    if (!inObject.hasProperty(inKey) || !(inObject[inKey].isInt() || inObject[inKey].isInt64()
                                          || inObject[inKey].isDouble())) {
        return false;
    }

    outValue = static_cast<int>(inObject[inKey]);
    return true;
}

bool readInt64(const juce::var& inObject, const juce::Identifier& inKey, std::int64_t& outValue)
{
    if (!inObject.hasProperty(inKey) || !(inObject[inKey].isInt() || inObject[inKey].isInt64()
                                          || inObject[inKey].isDouble())) {
        return false;
    }

    outValue = static_cast<std::int64_t>(inObject[inKey]);
    return true;
}

bool readDouble(const juce::var& inObject, const juce::Identifier& inKey, double& outValue)
{
    if (!inObject.hasProperty(inKey) || !(inObject[inKey].isInt() || inObject[inKey].isInt64()
                                          || inObject[inKey].isDouble())) {
        return false;
    }

    outValue = static_cast<double>(inObject[inKey]);
    return std::isfinite(outValue);
}

bool readBool(const juce::var& inObject, const juce::Identifier& inKey, bool& outValue)
{
    if (!inObject.hasProperty(inKey) || !inObject[inKey].isBool()) {
        return false;
    }

    outValue = static_cast<bool>(inObject[inKey]);
    return true;
}

std::string failMessage(std::string* outError, const char* inMessage)
{
    if (outError != nullptr) {
        *outError = inMessage;
    }

    return {};
}
} // namespace

StemWorkflowController::StemWorkflowController(NeuralNoteAudioProcessor& inProcessor)
    : mProcessor(inProcessor)
    , mAlive(std::make_shared<std::atomic<bool>>(true))
{
}

StemWorkflowController::~StemWorkflowController()
{
    mAlive->store(false);

    if (mOperation != nullptr) {
        // Stop any publication that has not claimed the commit point, then invalidate callbacks.
        Operation::Phase expected = Operation::Phase::Active;
        mOperation->phase.compare_exchange_strong(expected, Operation::Phase::Cancelling);
        mOperation.reset();
    }

    stopTimer();
    mPool.removeAllJobs(true, 10000);
    _teardownProcess();
    _releaseStorageLock();
}

std::shared_ptr<StemWorkflowController::Operation> StemWorkflowController::_beginOperation()
{
    auto operation = std::make_shared<Operation>();
    operation->id = mNextOperationId++;
    mOperation = operation;
    return operation;
}

void StemWorkflowController::_endOperation(const std::shared_ptr<Operation>& inOperation)
{
    if (_isCurrent(inOperation)) {
        mOperation.reset();
    }
}

bool StemWorkflowController::_isCurrent(const std::shared_ptr<Operation>& inOperation) const
{
    return inOperation != nullptr && mOperation != nullptr && mOperation->id == inOperation->id;
}

bool StemWorkflowController::isBusy() const
{
    return mState == State::Matching || mState == State::Preparing || mState == State::Running
           || mState == State::Validating;
}

void StemWorkflowController::timerCallback()
{
    const auto operation = mOperation;

    if (mState != State::Running || operation == nullptr || operation->phase.load() != Operation::Phase::Active
        || mProcess == nullptr) {
        return;
    }

    _pollStatusFile();

    // Output is drained by mOutputThread; this thread must only ever poll non-blocking state.
    if (mProcess->isRunning()) {
        mProcessExitSeenAtMs = 0.0;
        return;
    }

    if (mOutputDrained == nullptr || !mOutputDrained->load()) {
        const double now = juce::Time::getMillisecondCounterHiRes();

        if (mProcessExitSeenAtMs == 0.0) {
            mProcessExitSeenAtMs = now;
            return;
        }

        // A descendant that inherited the pipe can keep it open after the adapter exits. Do not
        // hang forever; the detached drain thread keeps the shared process/log objects alive.
        if (now - mProcessExitSeenAtMs < 5000.0) {
            return;
        }

        _pollStatusFile();
        _teardownProcess();
        _finishWithFailure(operation, "The adapter output did not close after it exited.", false);
        return;
    }

    const int exit_code = static_cast<int>(mProcess->getExitCode());
    _pollStatusFile();
    _teardownProcess();

    if (exit_code != 0) {
        const juce::String detail =
            mMessage.isNotEmpty() ? mMessage : juce::String("exit code ") + juce::String(exit_code);
        _finishWithFailure(operation, "Separation failed: " + detail + " (see separation.log)", false);
        return;
    }

    _startValidation(operation, mRequest, exit_code);
}

void StemWorkflowController::_setState(State inState, const juce::String& inMessage)
{
    mState = inState;
    mMessage = inMessage;
    _changed();
}

void StemWorkflowController::_changed()
{
    if (mOnChanged != nullptr) {
        mOnChanged();
    }
}

void StemWorkflowController::_pollStatusFile()
{
    if (!mStatusFile.existsAsFile() || mStatusFile.getSize() > 64 * 1024) {
        return;
    }

    juce::var value;
    const juce::Result parsed = juce::JSON::parse(mStatusFile.loadFileAsString(), value);

    if (parsed.failed() || !value.isObject()) {
        return;
    }

    std::string phase;
    std::string message;
    double fraction = mFraction;

    if (readString(value, "phase", phase) && readDouble(value, "fraction", fraction)) {
        mFraction = juce::jlimit(-1.0, 1.0, fraction);
        mLastStatusPhase = phase;
    }

    if (readString(value, "message", message) && !message.empty()) {
        mMessage = juce::String(message);
    }

    _changed();
}

bool StemWorkflowController::_acquireStorageLock(const juce::File& inStorageRoot, std::string* outError)
{
    _releaseStorageLock();
    const juce::String name = "NeuralNoteStemSet-" + juce::String(inStorageRoot.getFullPathName().hashCode64());
    mStorageLock = std::make_unique<juce::InterProcessLock>(name);

    if (!mStorageLock->enter(0)) {
        mStorageLock.reset();
        failMessage(outError, "another NeuralNote instance is already writing saved stems in this folder");
        return false;
    }

    return true;
}

void StemWorkflowController::_releaseStorageLock()
{
    if (mStorageLock != nullptr) {
        mStorageLock->exit();
        mStorageLock.reset();
    }
}

bool StemWorkflowController::startSeparation(const juce::File& inInput,
                                             const NnGlobalSettings::DemucsSettings& inSettings,
                                             std::string* outError)
{
    if (isBusy()) {
        failMessage(outError, "a stem operation is already running");
        return false;
    }

    if (mProcessor.getBatchQueueController().ownsEngine() || mProcessor.getBatchQueueController().isDispatching()
        || mProcessor.getState() == Recording || mProcessor.getState() == Processing
        || mProcessor.getTranscriptionManager()->isJobActive()
        || mProcessor.getTranscriptionManager()->isRegionRetryActive()) {
        failMessage(outError, "finish or pause transcription before separating stems");
        return false;
    }

    if (!inInput.existsAsFile()) {
        failMessage(outError, "choose an existing stereo recording");
        return false;
    }

    if (inSettings.pythonExecutable.empty() || inSettings.adapterScript.empty() || inSettings.huggingFaceCache.empty()
        || inSettings.storageDirectory.empty() || inSettings.model.empty() || inSettings.modelRevision.empty()) {
        failMessage(outError, "the Demucs runtime, model revision and storage folder must all be configured");
        return false;
    }

    const juce::File python(juce::String(inSettings.pythonExecutable));

    if (juce::File::isAbsolutePath(juce::String(inSettings.pythonExecutable)) && !python.existsAsFile()) {
        failMessage(outError, "the configured Python executable does not exist");
        return false;
    }

    if (!juce::File(juce::String(inSettings.adapterScript)).existsAsFile()) {
        failMessage(outError, "the Demucs adapter script does not exist");
        return false;
    }

    if (!juce::File(juce::String(inSettings.huggingFaceCache)).isDirectory()) {
        failMessage(outError, "the configured Hugging Face cache does not exist");
        return false;
    }

    const juce::File storage(juce::String(inSettings.storageDirectory));

    if (storage.createDirectory().failed()) {
        failMessage(outError, "the saved-stem folder could not be created");
        return false;
    }

    if (!_acquireStorageLock(storage, outError)) {
        return false;
    }

    const double created = BatchJob::currentUnixMs();
    const juce::String set_id = StemSet::newSetId(created);
    const juce::String directory_name =
        StemSet::makeSetDirectoryName(inInput.getFileNameWithoutExtension(), set_id);

    mRequest = {};
    mRequest.input = inInput;
    mRequest.staging = storage.getChildFile("." + directory_name + ".staging");
    mRequest.finalDirectory = storage.getChildFile(directory_name);
    mRequest.settings = inSettings;
    mRequest.setId = set_id.toStdString();
    mRequest.createdAtUnixMs = created;
    mRequest.requestIdentity = inSettings.model + "|" + inSettings.modelRevision + "|"
                               + std::to_string(inSettings.shifts) + "|"
                               + juce::String(inSettings.overlap, 8).toStdString()
                               + "|" + juce::String(inSettings.segmentSeconds, 8).toStdString() + "|"
                               + (inSettings.int24 ? "24" : "16");
    mManifest.reset();
    mStemStatuses.clear();
    mSetDirectory = juce::File();
    mFraction = 0.0;
    const auto operation = _beginOperation();
    _setState(State::Preparing, "Preparing the source and the saved-stem folder");

    const auto alive = mAlive;
    const auto hook = mWorkerGate;
    Request request = mRequest;
    mPool.addJob(
        [this, alive, operation, hook, request]() mutable {
            if (!alive->load() || operation->phase.load() != Operation::Phase::Active) {
                return;
            }

            if (hook != nullptr) {
                hook("prepare-begin");
            }

            const auto post_failure = [this, alive, operation, hook](const juce::String& inMessage) {
                if (hook != nullptr) {
                    hook("prepare-error");
                }

                juce::MessageManager::callAsync([this, alive, operation, inMessage] {
                    if (alive->load()) {
                        _finishWithFailure(operation, inMessage, false);
                    }
                });
            };

            std::string error;
            BatchJob::SourceFingerprint fingerprint;

            if (!BatchJob::fingerprintFile(request.input, fingerprint, &error)) {
                post_failure("Could not read the recording: " + juce::String(error));
                return;
            }

            double sample_rate = 0.0;
            int channels = 0;
            std::int64_t frames = 0;

            if (!StemSet::probeWav(request.input, sample_rate, channels, frames, &error)) {
                post_failure("The recording is not a readable WAV: " + juce::String(error));
                return;
            }
            if (request.settings.twoGuitars && (channels != 2 || request.settings.model != "htdemucs_6s")) {
                post_failure("Two-guitar separation requires an original stereo WAV and htdemucs_6s.");
                return;
            }

            if (operation->phase.load() != Operation::Phase::Active) {
                return;
            }

            if (request.staging.createDirectory().failed()) {
                post_failure("The hidden staging folder could not be created.");
                return;
            }

            request.fingerprint = fingerprint;
            request.source.path = request.input.getFullPathName().toStdString();
            request.source.contentHash = fingerprint.contentHash;
            request.source.sizeBytes = fingerprint.sizeBytes;
            request.source.sampleRate = sample_rate;
            request.source.channels = channels;
            request.source.frames = frames;
            request.source.durationSeconds = static_cast<double>(frames) / sample_rate;

            if (hook != nullptr) {
                hook("prepare-complete");
            }

            juce::MessageManager::callAsync([this, alive, operation, request] {
                if (alive->load()) {
                    _launch(operation, request);
                }
            });
        });

    return true;
}

void StemWorkflowController::_launch(const std::shared_ptr<Operation>& inOperation, const Request& inRequest)
{
    if (!_isCurrent(inOperation)) {
        return;
    }

    if (inOperation->phase.load() != Operation::Phase::Active) {
        _finishWithFailure(inOperation, "Separation cancelled before it started.", true);
        return;
    }

    if (inRequest.finalDirectory.exists()) {
        _finishWithFailure(inOperation, "A saved set with this identity already exists.", false);
        return;
    }

    mRequest = inRequest;
    mStatusFile = inRequest.staging.getChildFile("status.json");
    const juce::File log_file = inRequest.staging.getChildFile("separation.log");
    log_file.deleteFile();
    mLog = std::make_shared<juce::FileOutputStream>(log_file);

    if (!mLog->openedOk()) {
        mLog.reset();
        _finishWithFailure(inOperation, "The separation log could not be created.", false);
        return;
    }

    juce::StringArray command;
    command.add(inRequest.settings.pythonExecutable);
    command.add(inRequest.settings.adapterScript);
    command.add("--input");
    command.add(inRequest.input.getFullPathName());
    command.add("--staging");
    command.add(inRequest.staging.getFullPathName());
    command.add("--status-file");
    command.add(mStatusFile.getFullPathName());
    command.add("--hf-home");
    command.add(inRequest.settings.huggingFaceCache);
    command.add("--model");
    command.add(inRequest.settings.model);
    command.add("--revision");
    command.add(inRequest.settings.modelRevision);
    command.add("--device");
    command.add(inRequest.settings.device);
    command.add("--shifts");
    command.add(juce::String(inRequest.settings.shifts));
    command.add("--overlap");
    command.add(juce::String(inRequest.settings.overlap, 6));
    command.add("--segment");
    command.add(juce::String(inRequest.settings.segmentSeconds, 6));

    if (inRequest.settings.int24) {
        command.add("--int24");
    }

    mProcess = std::make_shared<juce::ChildProcess>();

    if (!mProcess->start(command, juce::ChildProcess::wantStdOut | juce::ChildProcess::wantStdErr)) {
        _teardownProcess();
        _finishWithFailure(inOperation,
                           "The Demucs adapter could not be started. Check the Python path and permissions.", false);
        return;
    }

    mOutputDrained = std::make_shared<std::atomic<bool>>(false);
    mProcessExitSeenAtMs = 0.0;
    _startOutputDrain();
    mFraction = 0.0;
    _setState(State::Running, "Separating six stems");
    startTimerHz(10);
}

void StemWorkflowController::_startOutputDrain()
{
    auto process = mProcess;
    auto log = mLog;
    auto drained = mOutputDrained;

    mOutputThread = std::thread([process, log, drained] {
        char buffer[8192];

        for (;;) {
            const int read = process->readProcessOutput(buffer, static_cast<int>(sizeof(buffer)));

            if (read <= 0) {
                break;
            }

            if (log != nullptr) {
                log->write(buffer, read);
                // Publish complete read blocks while the child is still alive. A short final
                // block may remain in fread until EOF; never wait for it on the message thread.
                log->flush();
            }
        }

        if (log != nullptr) {
            log->flush();
        }

        drained->store(true);
    });
}

bool StemWorkflowController::_stopOutputDrain()
{
    if (!mOutputThread.joinable()) {
        return true;
    }

    const double deadline = juce::Time::getMillisecondCounterHiRes() + 2000.0;

    while (mOutputDrained != nullptr && !mOutputDrained->load()
           && juce::Time::getMillisecondCounterHiRes() < deadline) {
        juce::Thread::sleep(2);
    }

    if (mOutputDrained != nullptr && mOutputDrained->load()) {
        mOutputThread.join();
        return true;
    }

    // The process was killed but a descendant still holds the pipe. The drain thread only owns
    // shared process/log state, so detaching cannot touch this controller.
    mOutputThread.detach();
    return false;
}

void StemWorkflowController::_teardownProcess()
{
    stopTimer();

    if (mProcess != nullptr && mProcess->isRunning()) {
        mProcess->kill();
        mProcess->waitForProcessToFinish(2000);
    }

    const bool drained = _stopOutputDrain();

    if (mLog != nullptr) {
        if (drained) {
            mLog->flush();
        }

        mLog.reset();
    }

    mProcess.reset();
    mOutputDrained.reset();
    mProcessExitSeenAtMs = 0.0;
}

void StemWorkflowController::_startValidation(const std::shared_ptr<Operation>& inOperation,
                                              const Request& inRequest, int inExitCode)
{
    if (!_isCurrent(inOperation)) {
        return;
    }

    mFraction = inRequest.settings.twoGuitars ? -1.0 : 1.0;
    _setState(State::Validating, inRequest.settings.twoGuitars
                                  ? "Validating native stems and preparing two guitar estimates"
                                  : "Validating the six WAV stems");

    const auto alive = mAlive;
    const auto hook = mWorkerGate;
    mPool.addJob(
        [this, alive, hook, inOperation, inRequest, inExitCode] {
            if (!alive->load()) {
                return;
            }

            const auto post_failure = [this, alive, hook, inOperation](const juce::String& inMessage,
                                                                       bool inCancelled) {
                if (hook != nullptr) {
                    hook("validate-error");
                }

                juce::MessageManager::callAsync([this, alive, inOperation, inMessage, inCancelled] {
                    if (alive->load()) {
                        _finishWithFailure(inOperation, inMessage, inCancelled);
                    }
                });
            };

            if (inExitCode != 0) {
                post_failure("The separation did not complete.", false);
                return;
            }

            if (inOperation->phase.load() != Operation::Phase::Active) {
                return;
            }

            const juce::File run_info_file = inRequest.staging.getChildFile("run-info.json");

            if (!run_info_file.existsAsFile() || run_info_file.getSize() > 1024 * 1024) {
                post_failure("The adapter did not write run-info.json.", false);
                return;
            }

            juce::var value;
            const juce::Result parsed = juce::JSON::parse(run_info_file.loadFileAsString(), value);

            if (parsed.failed() || !value.isObject()) {
                post_failure("The adapter's run-info.json is malformed.", false);
                return;
            }

            StemSet::Manifest manifest;
            manifest.setId = inRequest.setId;
            manifest.createdAtUnixMs = inRequest.createdAtUnixMs;
            manifest.source = inRequest.source;
            manifest.settings.model = inRequest.settings.model;
            manifest.settings.device = inRequest.settings.device;
            manifest.settings.shifts = inRequest.settings.shifts;
            manifest.settings.overlap = inRequest.settings.overlap;
            manifest.settings.segmentSeconds = inRequest.settings.segmentSeconds;
            manifest.settings.int24 = inRequest.settings.int24;
            manifest.settings.clipMode = "rescale";

            const juce::var model = value["model"];
            const juce::var runtime = value["runtime"];
            const juce::var reported_settings = value["settings"];
            std::string reported_model;
            std::string reported_revision;
            std::string reported_device;
            std::string reported_clip_mode;
            int reported_shifts = 0;
            double reported_overlap = 0.0;
            double reported_segment = 0.0;
            bool reported_int24 = false;

            if (!model.isObject() || !runtime.isObject() || !reported_settings.isObject()
                || !readString(model, "name", reported_model) || !readString(model, "repo", manifest.model.repo)
                || !readString(model, "revision", reported_revision)
                || !readString(reported_settings, "model", manifest.settings.model)
                || !readString(reported_settings, "device", reported_device)
                || !readInt(reported_settings, "shifts", reported_shifts)
                || !readDouble(reported_settings, "overlap", reported_overlap)
                || !readDouble(reported_settings, "segmentSeconds", reported_segment)
                || !readBool(reported_settings, "int24", reported_int24)
                || !readString(reported_settings, "clipMode", reported_clip_mode) || reported_clip_mode != "rescale"
                || reported_model != inRequest.settings.model || reported_revision != inRequest.settings.modelRevision
                || reported_device != inRequest.settings.device
                || reported_shifts != inRequest.settings.shifts
                || std::abs(reported_overlap - inRequest.settings.overlap) > 1.0e-6
                || std::abs(reported_segment - inRequest.settings.segmentSeconds) > 1.0e-6
                || reported_int24 != inRequest.settings.int24) {
                post_failure("The adapter ran a different model or revision than requested.", false);
                return;
            }

            const juce::var reported_source = value["source"];
            double reported_source_rate = 0.0;
            int reported_source_channels = 0;
            std::int64_t reported_source_frames = 0;

            if (!reported_source.isObject()
                || !readDouble(reported_source, "sampleRate", reported_source_rate)
                || !readInt(reported_source, "channels", reported_source_channels)
                || !readInt64(reported_source, "frames", reported_source_frames)
                || !juce::exactlyEqual(reported_source_rate, inRequest.source.sampleRate)
                || reported_source_channels != inRequest.source.channels
                || reported_source_frames != inRequest.source.frames) {
                post_failure("The adapter separated a different recording than requested.", false);
                return;
            }

            manifest.model.name = reported_model;
            manifest.model.revision = reported_revision;
            const juce::var checkpoints = model["checkpoints"];

            if (!checkpoints.isArray() || checkpoints.getArray()->isEmpty()
                || checkpoints.getArray()->size() > static_cast<int>(StemSet::MAX_CHECKPOINTS)) {
                post_failure("The adapter reported no model checkpoints.", false);
                return;
            }

            for (const juce::var& item: *checkpoints.getArray()) {
                StemSet::Checkpoint checkpoint;

                if (!item.isObject() || !readString(item, "filename", checkpoint.filename)
                    || !readString(item, "sha256", checkpoint.sha256)
                    || !readInt64(item, "sizeBytes", checkpoint.sizeBytes)) {
                    post_failure("The adapter's checkpoint record is malformed.", false);
                    return;
                }

                manifest.model.checkpoints.push_back(checkpoint);
            }

            if (!readString(runtime, "pythonVersion", manifest.runtime.pythonVersion)
                || !readString(runtime, "demucsVersion", manifest.runtime.demucsVersion)
                || !readString(runtime, "torchVersion", manifest.runtime.torchVersion)) {
                post_failure("The adapter's runtime record is malformed.", false);
                return;
            }

            const juce::var stems = value["stems"];

            if (!stems.isArray() || stems.getArray()->isEmpty()
                || stems.getArray()->size() > static_cast<int>(StemSet::MAX_STEMS)) {
                post_failure("The adapter reported no usable stems.", false);
                return;
            }

            std::set<std::string> ids;
            std::string error;

            for (const juce::var& item: *stems.getArray()) {
                StemSet::Stem stem;

                if (!item.isObject() || !readString(item, "id", stem.id)
                    || !readString(item, "filename", stem.relativePath)
                    || !readDouble(item, "sampleRate", stem.sampleRate) || !readInt(item, "channels", stem.channels)
                    || !readInt64(item, "frames", stem.frames) || !isSafeToken(stem.id, 64)
                    || !isSafeToken(stem.relativePath, 255) || !ids.insert(stem.id).second) {
                    post_failure("The adapter's stem record is malformed.", false);
                    return;
                }

                if (inOperation->phase.load() != Operation::Phase::Active) {
                    return;
                }

                stem.displayName = StemSet::defaultDisplayName(stem.id).toStdString();
                const juce::File file = inRequest.staging.getChildFile(juce::String(stem.relativePath));
                double actual_sample_rate = 0.0;
                int actual_channels = 0;
                std::int64_t actual_frames = 0;

                if (!file.existsAsFile()
                    || !StemSet::probeWav(file, actual_sample_rate, actual_channels, actual_frames, &error)) {
                    post_failure("A produced stem is missing or unreadable: " + juce::String(error), false);
                    return;
                }

                // Keep the adapter's reported metadata here. The shared saved-set validation below
                // probes the actual WAV and rejects any disagreement before publication.
                juce::ignoreUnused(actual_sample_rate, actual_channels, actual_frames);
                stem.sizeBytes = file.getSize();
                stem.contentHash = StemSet::digestFile(file, &error);

                if (stem.contentHash.empty()) {
                    post_failure("A produced stem could not be hashed.", false);
                    return;
                }

                manifest.stems.push_back(stem);
            }

            if (manifest.settings.model == "htdemucs_6s") {
                const std::set<std::string> expected = {"drums", "bass", "other", "vocals", "guitar", "piano"};

                if (ids != expected) {
                    post_failure("The six-source model did not return the six expected stems.", false);
                    return;
                }
            }

            if (inOperation->phase.load() != Operation::Phase::Active) {
                return;
            }

            if (inRequest.settings.twoGuitars
                && !StemSet::addGuitarEstimates(inRequest.staging, manifest,
                    [inOperation] { return inOperation->phase.load() != Operation::Phase::Active; }, &error)) {
                post_failure("Two-guitar separation failed: " + juce::String(error),
                             inOperation->phase.load() != Operation::Phase::Active);
                return;
            }

            _publishPreparedSet(inOperation, inRequest, manifest);
        });
}

void StemWorkflowController::_publishPreparedSet(const std::shared_ptr<Operation>& inOperation,
                                                 const Request& inRequest,
                                                 const StemSet::Manifest& manifest)
{
    if (!mAlive->load() || inOperation->phase.load() != Operation::Phase::Active) return;
    const auto alive = mAlive;
    const auto hook = mWorkerGate;
    const auto post_failure = [this, alive, inOperation](const juce::String& message, bool cancelled) {
        juce::MessageManager::callAsync([this, alive, inOperation, message, cancelled] {
            if (alive->load()) _finishWithFailure(inOperation, message, cancelled);
        });
    };
    std::string error;
    if (!manifest.valid(&error)
        || !StemSet::writeManifest(StemSet::manifestFileFor(inRequest.staging), manifest, &error)) {
        post_failure("The saved-set manifest is invalid: " + juce::String(error), false);
        return;
    }

    const std::vector<StemSet::StemStatus> statuses =
        StemSet::validateStemFiles(inRequest.staging, manifest, false);
    const auto invalid = std::find_if(statuses.begin(), statuses.end(),
                                      [](const StemSet::StemStatus& inStatus) {
                                          return !inStatus.valid;
                                      });

    if (invalid != statuses.end()) {
        post_failure("The produced stems failed validation: " + juce::String(invalid->error), false);
        return;
    }

    if (hook != nullptr) {
        hook("validate-before-publish");
    }

    // Publication commit point. Cancellation uses the same atomic phase, so whichever
    // operation wins the exchange decides whether the staging folder may be renamed.
    Operation::Phase expected = Operation::Phase::Active;

    if (!inOperation->phase.compare_exchange_strong(expected, Operation::Phase::Committed)) {
        if (expected == Operation::Phase::Cancelling) {
            juce::MessageManager::callAsync([this, alive, inOperation] {
                if (alive->load()) {
                    _finishWithFailure(inOperation, "Separation cancelled.", true);
                }
            });
        }

        return;
    }

    if (inRequest.finalDirectory.exists() || !inRequest.staging.moveFileTo(inRequest.finalDirectory)) {
        post_failure("The completed set could not be published without overwriting.", false);
        return;
    }

    if (hook != nullptr) {
        hook("validate-complete");
    }

    juce::MessageManager::callAsync([this, alive, inOperation, inRequest, manifest, statuses] {
        if (alive->load()) {
            _finishWithSet(inOperation, inRequest.finalDirectory, manifest, statuses);
        }
    });
}

void StemWorkflowController::_finishWithSet(const std::shared_ptr<Operation>& inOperation,
                                            const juce::File& inDirectory,
                                            const StemSet::Manifest& inManifest,
                                            std::vector<StemSet::StemStatus> inStatuses)
{
    if (!_isCurrent(inOperation)) {
        return;
    }

    if (inOperation->phase.load() == Operation::Phase::Cancelling) {
        _finishWithFailure(inOperation, "Stem operation cancelled.", true);
        return;
    }

    _teardownProcess();
    _releaseStorageLock();
    mManifest = inManifest;
    mStemStatuses = std::move(inStatuses);
    mSetDirectory = inDirectory;
    mFraction = 1.0;
    const int available = static_cast<int>(
        std::count_if(mStemStatuses.begin(), mStemStatuses.end(), [](const StemSet::StemStatus& inStatus) {
            return inStatus.valid;
        }));
    _setState(State::Ready, "Saved set ready: " + juce::String(available) + " of "
                                + juce::String(static_cast<int>(mStemStatuses.size())) + " stems available.");
    _endOperation(inOperation);
}

void StemWorkflowController::_finishWithNoMatch(const std::shared_ptr<Operation>& inOperation)
{
    if (!_isCurrent(inOperation)) {
        return;
    }

    if (inOperation->phase.load() != Operation::Phase::Active) {
        _finishWithFailure(inOperation, "Stem operation cancelled.", true);
        return;
    }

    mFraction = -1.0;
    _setState(State::Idle, "No intact saved set matches this recording and these settings.");
    _endOperation(inOperation);
}

void StemWorkflowController::_finishWithFailure(const std::shared_ptr<Operation>& inOperation,
                                                const juce::String& inMessage, bool inCancelled)
{
    if (!_isCurrent(inOperation)) {
        return;
    }

    _teardownProcess();
    _releaseStorageLock();
    mFraction = -1.0;
    _setState(inCancelled ? State::Cancelled : State::Failed, inMessage);
    _endOperation(inOperation);
}

void StemWorkflowController::cancel()
{
    const auto operation = mOperation;

    if (operation == nullptr) {
        return;
    }

    Operation::Phase expected = Operation::Phase::Active;

    if (!operation->phase.compare_exchange_strong(expected, Operation::Phase::Cancelling)) {
        if (expected == Operation::Phase::Committed) {
            _setState(State::Validating, "Finishing publication of the completed set");
        }

        return;
    }

    // The operation can no longer commit a publication, so it is safe to settle immediately and
    // invalidate every callback it has queued.
    _finishWithFailure(operation, "Stem operation cancelled.", true);
}

bool StemWorkflowController::splitSavedGuitars(const juce::File& inStorageRoot, std::string* outError)
{
    if (isBusy() || mProcessor.getBatchQueueController().ownsEngine()
        || mProcessor.getBatchQueueController().isDispatching() || mProcessor.getState() == Recording
        || mProcessor.getState() == Processing || mProcessor.getTranscriptionManager()->isJobActive()
        || mProcessor.getTranscriptionManager()->isRegionRetryActive()) {
        failMessage(outError, "finish the current audio operation before splitting saved guitars");
        return false;
    }
    if (!mManifest || mManifest->settings.guitarSplitMode != "none"
        || mManifest->model.name != "htdemucs_6s" || mManifest->source.channels != 2
        || mManifest->stems.size() != 6) {
        failMessage(outError, "open a native stereo six-source set before splitting its guitars");
        return false;
    }
    if (inStorageRoot.createDirectory().failed() || !_acquireStorageLock(inStorageRoot, outError)) return false;
    Request request;
    request.createdAtUnixMs = BatchJob::currentUnixMs();
    request.setId = StemSet::newSetId(request.createdAtUnixMs).toStdString();
    const auto name = StemSet::makeSetDirectoryName(juce::File(juce::String(mManifest->source.path)).getFileNameWithoutExtension(), juce::String(request.setId));
    request.staging = inStorageRoot.getChildFile("." + name + ".staging");
    request.finalDirectory = inStorageRoot.getChildFile(name);
    auto manifest = *mManifest;
    const auto sourceDirectory = mSetDirectory;
    manifest.setId = request.setId;
    manifest.createdAtUnixMs = request.createdAtUnixMs;
    const auto operation = _beginOperation();
    const auto alive = mAlive;
    mFraction = -1.0;
    _setState(State::Preparing, "Preparing two guitar estimates from saved audio; Demucs will not run");
    mPool.addJob([this, alive, operation, request, manifest, sourceDirectory]() mutable {
        const auto cancelled = [alive, operation] { return !alive->load() || operation->phase.load() != Operation::Phase::Active; };
        const auto failure = [this, alive, operation](const juce::String& message) {
            juce::MessageManager::callAsync([this, alive, operation, message] {
                if (alive->load()) _finishWithFailure(operation, message, false);
            });
        };
        if (cancelled()) return;
        const auto statuses = StemSet::validateStemFiles(sourceDirectory, manifest, true);
        if (std::any_of(statuses.begin(), statuses.end(), [](const auto& status) { return !status.valid; })) {
            failure("A saved native stem is missing or changed; the original set was left untouched."); return;
        }
        if (request.staging.createDirectory().failed()) { failure("The guitar staging folder could not be created."); return; }
        for (const auto& stem : manifest.stems) {
            if (cancelled()) return;
            const auto destination = request.staging.getChildFile(juce::String(stem.relativePath));
            if (destination.getParentDirectory().createDirectory().failed()
                || !sourceDirectory.getChildFile(juce::String(stem.relativePath)).copyFileTo(destination)) {
                failure("A native stem could not be copied into the new set."); return;
            }
        }
        std::string error;
        if (!StemSet::addGuitarEstimates(request.staging, manifest, cancelled, &error)) {
            if (!cancelled()) failure("Guitar separation failed: " + juce::String(error));
            return;
        }
        _publishPreparedSet(operation, request, manifest);
    });
    return true;
}

bool StemWorkflowController::openSet(const juce::File& inSetDirectory, std::string* outError)
{
    if (isBusy()) {
        failMessage(outError, "a stem operation is already running");
        return false;
    }

    if (!StemSet::manifestFileFor(inSetDirectory).existsAsFile()) {
        failMessage(outError, "choose a saved-stem folder that contains separation.json");
        return false;
    }

    mManifest.reset();
    mStemStatuses.clear();
    mSetDirectory = juce::File();
    mFraction = 0.0;
    const auto operation = _beginOperation();
    _setState(State::Validating, "Opening and validating the saved set");

    const auto alive = mAlive;
    const auto hook = mWorkerGate;
    mPool.addJob(
        [this, alive, hook, operation, inSetDirectory] {
            if (!alive->load() || operation->phase.load() != Operation::Phase::Active) {
                return;
            }

            if (hook != nullptr) {
                hook("open-begin");
            }

            const auto post_failure = [this, alive, hook, operation](const juce::String& inMessage) {
                if (hook != nullptr) {
                    hook("open-error");
                }

                juce::MessageManager::callAsync([this, alive, operation, inMessage] {
                    if (alive->load()) {
                        _finishWithFailure(operation, inMessage, false);
                    }
                });
            };

            std::string error;
            const auto manifest = StemSet::readManifest(StemSet::manifestFileFor(inSetDirectory), &error);

            if (!manifest.has_value()) {
                post_failure("The saved set is unreadable: " + juce::String(error));
                return;
            }

            if (operation->phase.load() != Operation::Phase::Active) {
                return;
            }

            auto statuses = StemSet::validateStemFiles(inSetDirectory, *manifest, true);

            if (hook != nullptr) {
                hook("open-complete");
            }

            juce::MessageManager::callAsync([this, alive, operation, inSetDirectory, manifest, statuses] {
                if (alive->load()) {
                    _finishWithSet(operation, inSetDirectory, *manifest, statuses);
                }
            });
        });

    return true;
}

bool StemWorkflowController::findMatchingSet(const juce::File& inInput,
                                             const NnGlobalSettings::DemucsSettings& inSettings,
                                             std::string* outError)
{
    if (isBusy()) {
        failMessage(outError, "a stem operation is already running");
        return false;
    }

    if (!inInput.existsAsFile()) {
        failMessage(outError, "choose an existing recording");
        return false;
    }

    const juce::File storage(juce::String(inSettings.storageDirectory));

    if (!storage.isDirectory()) {
        failMessage(outError, "no saved-stem folder exists yet");
        return false;
    }

    mManifest.reset();
    mStemStatuses.clear();
    mSetDirectory = juce::File();
    mFraction = 0.0;
    const auto operation = _beginOperation();
    _setState(State::Matching, "Looking for an intact saved set that matches this recording");

    const auto alive = mAlive;
    const auto hook = mWorkerGate;
    mPool.addJob(
        [this, alive, hook, operation, inInput, inSettings, storage] {
            if (!alive->load() || operation->phase.load() != Operation::Phase::Active) {
                return;
            }

            if (hook != nullptr) {
                hook("match-begin");
            }

            const auto post_failure = [this, alive, hook, operation](const juce::String& inMessage) {
                if (hook != nullptr) {
                    hook("match-error");
                }

                juce::MessageManager::callAsync([this, alive, operation, inMessage] {
                    if (alive->load()) {
                        _finishWithFailure(operation, inMessage, false);
                    }
                });
            };

            std::string error;
            BatchJob::SourceFingerprint fingerprint;

            if (!BatchJob::fingerprintFile(inInput, fingerprint, &error)) {
                post_failure("The recording could not be read: " + juce::String(error));
                return;
            }

            for (const juce::File& directory: StemSet::findSetDirectories(storage)) {
                if (operation->phase.load() != Operation::Phase::Active) {
                    return;
                }

                const auto manifest = StemSet::readManifest(StemSet::manifestFileFor(directory), &error);

                if (!manifest.has_value() || manifest->source.contentHash != fingerprint.contentHash
                    || manifest->settings.model != inSettings.model
                    || manifest->model.revision != inSettings.modelRevision
                    || manifest->settings.device != inSettings.device
                    || manifest->settings.shifts != inSettings.shifts
                    || !juce::exactlyEqual(manifest->settings.overlap, inSettings.overlap)
                    || !juce::exactlyEqual(manifest->settings.segmentSeconds, inSettings.segmentSeconds)
                    || manifest->settings.int24 != inSettings.int24 || manifest->settings.clipMode != "rescale") {
                    continue;
                }
                if (manifest->settings.guitarSplitMode != (inSettings.twoGuitars ? GuitarSplit::ALGORITHM : "none"))
                    continue;

                auto statuses = StemSet::validateStemFiles(directory, *manifest, true);
                const bool complete = std::all_of(statuses.begin(), statuses.end(),
                                                  [](const StemSet::StemStatus& inStatus) {
                                                      return inStatus.valid;
                                                  });

                if (!complete) {
                    continue;
                }

                if (hook != nullptr) {
                    hook("match-found");
                }

                juce::MessageManager::callAsync([this, alive, operation, directory, manifest, statuses] {
                    if (alive->load()) {
                        _finishWithSet(operation, directory, *manifest, statuses);
                    }
                });
                return;
            }

            if (hook != nullptr) {
                hook("match-none");
            }

            juce::MessageManager::callAsync([this, alive, operation] {
                if (alive->load()) {
                    _finishWithNoMatch(operation);
                }
            });
        });

    return true;
}
