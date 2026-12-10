#ifndef NN_BATCHQUEUESTORE_H
#define NN_BATCHQUEUESTORE_H

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <JuceHeader.h>

#include "BatchJob.h"
#include "InterprocessFileLock.h"

/**
 * The durable, versioned queue document and its atomic store.
 *
 * The document holds the whole queue plus the desired dispatch state. It is a plain data file, not
 * executable instructions: it is parsed and validated, and a document this build cannot interpret is
 * reported rather than silently treated as empty. Writes go through a temporary sibling and an
 * atomic replace, and a retained last-good copy is kept so a crash between a write and its rename
 * cannot lose the previous queue. A bounded inter-process lock stops two app instances dispatching
 * the same queue.
 *
 * The store never reads or writes anything but the files it is pointed at, and it never deletes a
 * file it could not parse -- a corrupt queue is preserved for diagnosis.
 */
namespace BatchQueueStore
{
inline constexpr int CURRENT_DOCUMENT_VERSION = 1;

/** The queue's desired dispatch state. Job cancellation is deliberately separate from this. */
enum class Dispatch { Idle = 0, Running, Paused };

const char* dispatchToString(Dispatch inDispatch);
std::optional<Dispatch> dispatchFromString(std::string_view inText);

struct Document
{
    int schemaVersion = CURRENT_DOCUMENT_VERSION;
    std::uint64_t queueRevision = 0;
    Dispatch dispatch = Dispatch::Idle;
    std::vector<BatchJob::Job> jobs;

    bool valid(std::string* outError) const;
};

juce::var toVar(const Document& inDocument);
std::optional<Document> fromVar(const juce::var& inValue, std::string* outError);

/** The default queue file: <NeuralNote>/batch_queue.json. */
juce::File defaultQueueFile();

/** The retained last-good copy beside a queue file: <name>.bak. */
juce::File backupFileFor(const juce::File& inQueueFile);

/** The inter-process lock file beside a queue file: <name>.lock. */
juce::File lockFileFor(const juce::File& inQueueFile);

struct LoadResult
{
    Document document;
    bool existed = false; // the file was present
    bool readable = true; // the document parsed and validated
    bool lockAcquired = true; // false when the inter-process lock could not be taken
    bool recoveredFromBackup = false; // the main file was unusable; the backup was used
    juce::String error; // empty unless a lock error, or a corrupt-main note
};

/** Reads and parses the default queue file. Use the explicit-path overload in tests. */
LoadResult load();

/** Reads and parses `inQueueFile`, falling back to its backup when the main file is unusable. */
LoadResult load(const juce::File& inQueueFile);

struct SaveResult
{
    bool ok = false;
    juce::String error; // empty when ok
};

/**
 * Atomically writes `inDocument`, keeping the previous readable queue as the backup. The directory
 * is created first. All write/flush/close errors are reported.
 */
SaveResult save(const juce::File& inQueueFile, const Document& inDocument);

/**
 * A held inter-process lock on a queue file. Taken for the duration of the app's ownership of the
 * queue, so a second instance cannot dispatch the same jobs.
 */
class QueueLock
{
public:
    QueueLock();
    ~QueueLock();

    QueueLock(const QueueLock&) = delete;
    QueueLock& operator=(const QueueLock&) = delete;

    /** @return true only when the lock is held on return. A timeout or filesystem error fails. */
    bool tryAcquire(const juce::File& inQueueFile, int inTimeoutMs, juce::String& outError);

    void release();
    bool isHeld() const;

private:
    std::unique_ptr<InterprocessFileLock::Lock> mLock;
};
} // namespace BatchQueueStore

#endif // NN_BATCHQUEUESTORE_H
