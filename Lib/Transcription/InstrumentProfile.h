//
// Created by Damien Ronssin on 17.10.26.
//

#ifndef NN_INSTRUMENTPROFILE_H
#define NN_INSTRUMENTPROFILE_H

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "muscriptor/note.hpp"

/**
 * Named, reusable instrument-combination profiles: the user's own multi-instrument selections, saved
 * and recalled across projects.
 *
 * A profile is only a shortcut onto a set of msl instrument groups -- the same canonical selection
 * the manual picker writes to SelectedInstrumentGroupsId. It never carries a range, a model size, a
 * backend, a tempo, a quantization setting or any output processing; the model's conditioning is the
 * whole payload. `automatic` (the empty selection) and every single-instrument preset stay reachable
 * through InstrumentPreset, so a profile is additive to that catalog rather than a replacement.
 *
 * The list the UI offers is the factory definitions below (code, so they survive a lost settings
 * file) followed by the user profiles read from disk. This header is pure: no juce, no I/O, no
 * state. The file it parses and writes lives in InstrumentProfileStore.
 */
namespace InstrumentProfile
{
inline constexpr int CURRENT_SCHEMA_VERSION = 1;

/**
 * Longest a normalized display name may be, in bytes. Bounds both what the UI draws and what is
 * written back, so a pasted paragraph cannot become an id-less blob in the settings file.
 */
inline constexpr std::size_t MAX_NAME_LENGTH = 64;

struct Profile {
    std::string id; // stable, generated once and kept across renames
    std::string name; // normalized, non-empty
    std::vector<msl::InstrumentGroup> groups; // deduplicated, validated, enumerator order
    bool factory = false; // true for the built-in definitions; never rename/delete these

    bool operator==(const Profile&) const = default;
};

/** The user profiles, read from the settings file. Factory definitions are not stored here. */
struct Store {
    int schemaVersion = CURRENT_SCHEMA_VERSION;
    std::vector<Profile> profiles;

    bool operator==(const Store&) const = default;
};

/** @return The factory profiles defined in code, in display order. Always at least the current-song one. */
std::span<const Profile> factoryProfiles();

/** @return Whether `inGroup` is one of the groups the library names, so a profile can condition on it. */
bool isSupportedGroup(msl::InstrumentGroup inGroup);

/**
 * Trims, collapses internal whitespace runs to a single space and bounds the length.
 * @return The normalized name, or nothing when it is empty or whitespace-only.
 */
std::optional<std::string> normalizeName(std::string_view inName);

/** Drops groups the library does not name and duplicates, then sorts into enumerator order. */
std::vector<msl::InstrumentGroup> normalizeGroups(std::span<const msl::InstrumentGroup> inGroups);

/**
 * Parses a profile store. Malformed entries are dropped and the valid ones kept, so a hand-edited or
 * partially corrupted file loses only what it could not describe.
 *
 * @return Nothing when the text is not a JSON object, when its schema version is not an integer in
 *         1..CURRENT_SCHEMA_VERSION (a future version this build cannot interpret), or when
 *         `profiles` is present but not an array. A missing `profiles` reads as an empty store.
 */
std::optional<Store> parseStore(std::string_view inJson);

/** Writes the compact JSON object parseStore() reads back. */
std::string serializeStore(const Store& inStore);

/** @return The profile with `inId`, or nullptr. */
const Profile* find(std::span<const Profile> inProfiles, std::string_view inId);
const Profile* find(const Store& inStore, std::string_view inId);

/**
 * The next free generated id, of the form `user_<n>`.
 *
 * Derived from the ids already present rather than from time or a random source, so a re-run in a
 * test is deterministic; callers generate the id inside their serialized read-modify-write, so the
 * id is unique against the store they are about to append to.
 */
std::string generateId(std::span<const Profile> inExisting);
} // namespace InstrumentProfile

#endif // NN_INSTRUMENTPROFILE_H
