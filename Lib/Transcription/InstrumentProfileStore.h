//
// Created by Damien Ronssin on 17.10.26.
//

#ifndef NN_INSTRUMENTPROFILESTORE_H
#define NN_INSTRUMENTPROFILESTORE_H

#include <functional>

#include <JuceHeader.h>

#include "InstrumentProfile.h"

/**
 * The on-disk store for user instrument profiles.
 *
 * Why a dedicated JSON file rather than another key in NnGlobalSettings: that store is a
 * juce::PropertiesFile whose named setters each rewrite the whole file and hold their inter-process
 * lock only for the duration of that write, and its header is explicit that it assumes one instance
 * is open at a time. Adding a profile and another instance adding an unrelated setting would then
 * clobber each other. What is wanted here is a serialized read-modify-write, so this reuses the same
 * small, lock-protected pattern but scopes the lock across the whole read-modify-write and replaces
 * the file atomically (juce::File::replaceWithText writes a sibling and renames it into place).
 *
 * Reads never write, so merely opening the editor cannot overwrite a corrupt file. Only a successful
 * explicit save does, and before it replaces a file that could not be parsed, it copies that file
 * aside. Message thread only, but safe across plugin instances and processes via the named lock.
 */
namespace InstrumentProfileStore
{
struct LoadResult {
    InstrumentProfile::Store store;
    bool existed = false; // the file is present
    bool readable = true; // false when it is present but not a store this build can parse
    /** False when the inter-process lock could not be taken; nothing was read. Distinct from a
        missing, empty or corrupt file, which are reported through `existed` and `readable`. */
    bool lockAcquired = true;
    juce::String error; // empty unless the lock could not be acquired

    bool operator==(const LoadResult&) const = default;
};

/** Reads and parses the file. Never writes. */
LoadResult load(const juce::File& inFile);

using Mutator = std::function<bool(InstrumentProfile::Store&)>;

struct MutationResult {
    bool ok = false;
    juce::String error; // empty when ok
    InstrumentProfile::Store store; // the store as it stands after the attempt
};

/**
 * Runs `inMutator` against a freshly loaded store under the inter-process lock, then replaces the
 * file atomically when the mutator reports it changed the store.
 *
 * The read happens inside the lock, so two instances adding a profile in turn both survive: the
 * second sees the first's write and appends to it rather than overwriting it. A mutator returning
 * false skips the write and still reports success. `inMutator` must not throw; store validation is
 * parseStore's job, and this only serializes and writes what it is handed.
 *
 * The lock is an application-owned bounded lock (see InterprocessFileLock) taken with a timeout, so
 * a stuck holder or a filesystem error cannot hang the message thread and cannot be mistaken for a
 * successful acquisition. When it cannot be taken the store is neither read nor written and `ok` is
 * false with an actionable `error`.
 */
MutationResult mutate(const juce::File& inFile, const Mutator& inMutator);
} // namespace InstrumentProfileStore

#endif // NN_INSTRUMENTPROFILESTORE_H
