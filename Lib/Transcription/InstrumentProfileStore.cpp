//
// Created by Damien Ronssin on 17.10.26.
//

#include "InstrumentProfileStore.h"

#include <optional>
#include <string>
#include <utility>

#include "InterprocessFileLock.h"
#include "NNFileUtils.h"

namespace InstrumentProfileStore
{
namespace
{
// Bounded so a stuck holder or an unusable lock file cannot hang the message thread indefinitely.
// Saves are quick; a second is generous.
constexpr int LOCK_TIMEOUT_MS = 1000;

constexpr const char* LOCK_FAILED_ERROR =
    "Could not lock the instrument profiles file (another instance may be saving it, or the "
    "profiles folder is not writable). Nothing was read or written.";

/** The lock file sits beside the store it protects, so it is ours rather than JUCE's shared cache. */
juce::File lockFileFor(const juce::File& inFile)
{
    return inFile.getSiblingFile(inFile.getFileName() + ".lock");
}

LoadResult loadUnlocked(const juce::File& inFile)
{
    LoadResult result;
    result.existed = inFile.existsAsFile();

    if (!result.existed) {
        return result;
    }

    const juce::String text = inFile.loadFileAsString();

    if (const std::optional<InstrumentProfile::Store> parsed = InstrumentProfile::parseStore(text.toStdString())) {
        result.store = *parsed;
    } else {
        result.readable = false;
    }

    return result;
}

/** A sibling name that is free, so preserving a corrupt file never overwrites an earlier backup. */
juce::File backupFileFor(const juce::File& inFile)
{
    const juce::File target = inFile.getSiblingFile(inFile.getFileName() + ".corrupt");

    return target.getNonexistentSibling(false);
}
} // namespace

LoadResult load(const juce::File& inFile)
{
    InterprocessFileLock::Lock lock(lockFileFor(inFile));

    if (!lock.tryAcquire(LOCK_TIMEOUT_MS)) {
        LoadResult result;
        result.lockAcquired = false;
        result.error = LOCK_FAILED_ERROR;
        return result;
    }

    return loadUnlocked(inFile);
}

MutationResult mutate(const juce::File& inFile, const Mutator& inMutator)
{
    MutationResult result;

    InterprocessFileLock::Lock lock(lockFileFor(inFile));

    if (!lock.tryAcquire(LOCK_TIMEOUT_MS)) {
        // Do not read or modify the store: either another process is mid-write, or the lock file
        // itself is unusable. This build must not guess at the state it would be overwriting.
        result.error = LOCK_FAILED_ERROR;
        return result;
    }

    // Fresh read inside the lock: one instance cannot silently overwrite another's new profile.
    const LoadResult loaded = loadUnlocked(inFile);
    result.store = loaded.store;

    if (!inMutator(result.store)) {
        result.ok = true;
        return result;
    }

    // Replace a file we could not parse only after keeping a copy, so a hand-edit that went wrong is
    // recoverable rather than lost to the first save.
    if (loaded.existed && !loaded.readable) {
        const juce::File backup = backupFileFor(inFile);

        if (!inFile.copyFileTo(backup)) {
            result.error = "Could not back up the unreadable profiles file.";
            return result;
        }
    }

    if (!NNFileUtils::ensureDirectoryExists(inFile.getParentDirectory())) {
        result.error = "Could not create the profiles folder.";
        return result;
    }

    const juce::String json(InstrumentProfile::serializeStore(result.store));

    if (!inFile.replaceWithText(json)) {
        result.error = "Could not write the profiles file.";
        return result;
    }

    result.ok = true;
    return result;
}
} // namespace InstrumentProfileStore
