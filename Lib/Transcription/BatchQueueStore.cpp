#include "BatchQueueStore.h"

#include "NNFileUtils.h"
#include <cmath>

namespace BatchQueueStore
{
namespace
{
using juce::Identifier;
using juce::var;

std::optional<Document> parseDocument(const juce::String& inText, std::string* outError)
{
    juce::var value;
    const juce::Result result = juce::JSON::parse(inText, value);

    if (result.failed()) {
        if (outError != nullptr) {
            *outError = result.getErrorMessage().toStdString();
        }

        return std::nullopt;
    }

    if (!value.isObject()) {
        if (outError != nullptr) {
            *outError = "the queue document is not a JSON object";
        }

        return std::nullopt;
    }

    return fromVar(value, outError);
}

std::optional<Document> readDocument(const juce::File& inFile, std::string* outError)
{
    if (!inFile.existsAsFile()) {
        return std::nullopt;
    }

    if (inFile.getSize() > 32 * 1024 * 1024) {
        if (outError) *outError = "Queue file exceeds the 32 MiB limit";
        return std::nullopt;
    }
    const juce::String text = inFile.loadFileAsString();

    if (text.isEmpty()) {
        if (outError != nullptr) {
            *outError = "the queue file is empty";
        }

        return std::nullopt;
    }

    return parseDocument(text, outError);
}
} // namespace

const char* dispatchToString(Dispatch inDispatch)
{
    switch (inDispatch) {
        case Dispatch::Idle:
            return "idle";
        case Dispatch::Running:
            return "running";
        case Dispatch::Paused:
            return "paused";
    }

    return "idle";
}

std::optional<Dispatch> dispatchFromString(std::string_view inText)
{
    if (inText == "idle") {
        return Dispatch::Idle;
    }

    if (inText == "running") {
        return Dispatch::Running;
    }

    if (inText == "paused") {
        return Dispatch::Paused;
    }

    return std::nullopt;
}

bool Document::valid(std::string* outError) const
{
    if (!BatchJob::isSupportedSchemaVersion(schemaVersion)) {
        if (outError != nullptr) {
            *outError = "unsupported queue schema version";
        }

        return false;
    }

    if (jobs.size() > BatchJob::MAX_JOBS) {
        if (outError != nullptr) {
            *outError = "the queue has too many jobs";
        }

        return false;
    }

    std::vector<std::string> seen;

    for (const BatchJob::Job& job: jobs) {
        std::string error;

        if (!job.valid(&error)) {
            if (outError != nullptr) {
                *outError = "a job record is invalid: " + error;
            }

            return false;
        }

        for (const std::string& existing: seen) {
            if (existing == job.id) {
                if (outError != nullptr) {
                    *outError = "two jobs share the id " + job.id;
                }

                return false;
            }
        }

        seen.push_back(job.id);
    }

    return true;
}

juce::var toVar(const Document& inDocument)
{
    auto* object = new juce::DynamicObject();
    object->setProperty("schemaVersion", inDocument.schemaVersion);
    object->setProperty("queueRevision", static_cast<juce::int64>(inDocument.queueRevision));
    object->setProperty("dispatch", juce::String(dispatchToString(inDocument.dispatch)));

    juce::Array<var> jobs;

    for (const BatchJob::Job& job: inDocument.jobs) {
        jobs.add(BatchJob::toVar(job));
    }

    object->setProperty("jobs", jobs);
    return var(object);
}

std::optional<Document> fromVar(const juce::var& inValue, std::string* outError)
{
    const auto fail = [outError](const char* inReason) -> std::optional<Document> {
        if (outError != nullptr) {
            *outError = inReason;
        }

        return std::nullopt;
    };

    if (!inValue.isObject()) {
        return fail("the queue document is not a JSON object");
    }

    if (!inValue.hasProperty("schemaVersion") || !inValue.hasProperty("jobs")
        || !inValue.hasProperty("queueRevision")) return fail("Missing queue header or job list");
    Document document;

    if (inValue.hasProperty("schemaVersion")) {
        const var& version = inValue["schemaVersion"];

        if (!(version.isInt() || version.isInt64() || version.isDouble())) {
            return fail("the queue schema version is not an integer");
        }

        const double numeric = static_cast<double>(version);
        if (!std::isfinite(numeric) || numeric != std::floor(numeric) || numeric != CURRENT_DOCUMENT_VERSION)
            return fail("Unsupported or fractional queue version");
        document.schemaVersion = static_cast<int>(version);
    }

    if (inValue.hasProperty("queueRevision")) {
        const var& revision = inValue["queueRevision"];

        if (!(revision.isInt() || revision.isInt64() || revision.isDouble())
            || static_cast<juce::int64>(revision) < 0) {
            return fail("the queue revision is malformed");
        }

        const double numeric = static_cast<double>(revision);
        if (!std::isfinite(numeric) || numeric != std::floor(numeric) || numeric < 0 || numeric >= 9223372036854775808.0)
            return fail("Invalid queue revision");
        document.queueRevision = static_cast<std::uint64_t>(static_cast<juce::int64>(revision));
    }

    if (inValue.hasProperty("dispatch")) {
        const var& dispatch = inValue["dispatch"];

        if (!dispatch.isString()) {
            return fail("the dispatch state is not a string");
        }

        const auto parsed = dispatchFromString(dispatch.toString().toStdString());

        if (!parsed.has_value()) {
            return fail("unknown dispatch state");
        }

        document.dispatch = *parsed;
    }

    if (inValue.hasProperty("jobs")) {
        const var& jobs = inValue["jobs"];

        if (!jobs.isArray()) {
            return fail("the jobs list is not an array");
        }

        if (jobs.getArray()->size() > static_cast<int>(BatchJob::MAX_JOBS)) {
            return fail("the queue has too many jobs");
        }

        for (const var& job_var: *jobs.getArray()) {
            std::string error;
            auto job = BatchJob::jobFromVar(job_var, &error);

            if (!job.has_value()) {
                return fail(("a job record is invalid: " + error).c_str());
            }

            document.jobs.push_back(std::move(*job));
        }
    }

    std::string error;

    if (!document.valid(&error)) {
        return fail(error.c_str());
    }

    return document;
}

juce::File defaultQueueFile()
{
    return NNFileUtils::getNeuralNoteDirectory().getChildFile("batch_queue.json");
}

juce::File backupFileFor(const juce::File& inQueueFile)
{
    return inQueueFile.getSiblingFile(inQueueFile.getFileName() + ".bak");
}

juce::File lockFileFor(const juce::File& inQueueFile)
{
    return inQueueFile.getSiblingFile(inQueueFile.getFileName() + ".lock");
}

LoadResult load(const juce::File& inQueueFile)
{
    LoadResult result;
    result.existed = inQueueFile.existsAsFile();

    InterprocessFileLock::Lock lock(lockFileFor(inQueueFile));

    if (!lock.tryAcquire(2000)) {
        result.lockAcquired = false;
        result.readable = false;
        result.error = "the queue is locked by another NeuralNote instance";
        return result;
    }

    std::string error;
    auto document = readDocument(inQueueFile, &error);

    if (document.has_value()) {
        result.document = std::move(*document);
        result.readable = true;
        return result;
    }

    if (!result.existed) {
        // No file yet is a valid empty queue, not an error.
        result.readable = true;
        return result;
    }

    // The main file is present but unusable. Try the last-good backup before giving up; never delete
    // the corrupt file, so it can be inspected.
    std::string backup_error;
    auto backup = readDocument(backupFileFor(inQueueFile), &backup_error);

    if (backup.has_value()) {
        result.document = std::move(*backup);
        result.readable = true;
        result.recoveredFromBackup = true;
        result.error = "the queue file could not be parsed; recovered the last-good backup";
        return result;
    }

    result.readable = false;
    result.error = ("the queue file could not be parsed: " + error).c_str();
    return result;
}

LoadResult load()
{
    return load(defaultQueueFile());
}

SaveResult save(const juce::File& inQueueFile, const Document& inDocument)
{
    SaveResult result;

    std::string error;

    if (!inDocument.valid(&error)) {
        result.error = error.c_str();
        return result;
    }

    const juce::Result directory_ok = inQueueFile.getParentDirectory().createDirectory();

    if (directory_ok.failed()) {
        result.error = ("could not create the queue directory: " + directory_ok.getErrorMessage());
        return result;
    }

    InterprocessFileLock::Lock lock(lockFileFor(inQueueFile));

    if (!lock.tryAcquire(2000)) {
        result.error = "the queue is locked by another NeuralNote instance";
        return result;
    }

    // Keep the previous readable queue as the backup, so a crash between the replace and a later load
    // still has a coherent document.
    if (inQueueFile.existsAsFile()) {
        std::string ignored;
        const auto existing = readDocument(inQueueFile, &ignored);

        if (existing.has_value()) {
            if (!inQueueFile.copyFileTo(backupFileFor(inQueueFile))) {
                result.error = "Could not retain the last-good queue backup"; return result;
            }
        } else {
            const auto preserved = inQueueFile.getSiblingFile(inQueueFile.getFileName() + ".corrupt-" + juce::Uuid().toString());
            if (!inQueueFile.copyFileTo(preserved)) { result.error = "Could not preserve the corrupt queue"; return result; }
        }
    }

    const juce::String text = juce::JSON::toString(toVar(inDocument), false, 15);

    // replaceWithText writes a sibling and renames it into place, which is the durability primitive
    // this store relies on: a partially written file never becomes the queue.
    if (!inQueueFile.replaceWithText(text, false, false, "\n")) {
        result.error = "could not write the queue file";
        return result;
    }

    result.ok = true;
    return result;
}

QueueLock::QueueLock() = default;
QueueLock::~QueueLock() = default;

bool QueueLock::tryAcquire(const juce::File& inQueueFile, int inTimeoutMs, juce::String& outError)
{
    release();

    mLock = std::make_unique<InterprocessFileLock::Lock>(lockFileFor(inQueueFile));

    if (!mLock->tryAcquire(inTimeoutMs)) {
        outError = "the queue is locked by another NeuralNote instance";
        mLock.reset();
        return false;
    }

    return true;
}

void QueueLock::release()
{
    if (mLock != nullptr) {
        mLock->release();
        mLock.reset();
    }
}

bool QueueLock::isHeld() const
{
    return mLock != nullptr && mLock->isHeld();
}
} // namespace BatchQueueStore
