//
// Created by Damien Ronssin on 17.10.26.
//

#include "InstrumentProfile.h"

#include <algorithm>
#include <cstdint>

#include <JuceHeader.h>

namespace InstrumentProfile
{
namespace
{
// The factory profiles, defined in code so a missing or reset settings file cannot lose them. The
// current-song combination is the one Phase 2 compares against Automatic and the earlier Acoustic
// selection. Not constexpr: std::string and std::vector are not literal types.
const Profile FACTORY_PROFILES[] = {
    {"factory_electric_guitars_bass_drums",
     "Two electric guitars, bass and drums",
     {msl::InstrumentGroup::CleanElectricGuitar,
      msl::InstrumentGroup::DistortedElectricGuitar,
      msl::InstrumentGroup::ElectricBass,
      msl::InstrumentGroup::Drums},
     true},
};

constexpr std::string_view GENERATED_ID_PREFIX = "user_";

// The largest sequence number generateId() will ever count from. Far beyond any real store, and
// chosen so that value * 10 + digit cannot overflow a uint64_t while a suffix is being parsed.
constexpr uint64_t MAX_GENERATED_SEQUENCE = 1'000'000'000'000'000'000ull; // 1e18

bool isAsciiDigit(char inCharacter)
{
    return inCharacter >= '0' && inCharacter <= '9';
}

/**
 * Parses an all-digit suffix without throwing or overflowing, saturating at `MAX_GENERATED_SEQUENCE`.
 *
 * A suffix that does not fit is reported as the cap. The caller treats the cap as "too large to
 * count from" and leaves that id untouched: it is an opaque persisted identity, not a number this
 * build is entitled to reinterpret.
 */
uint64_t parseBoundedSuffix(std::string_view inDigits)
{
    uint64_t value = 0;

    for (const char character: inDigits) {
        const uint64_t digit = static_cast<uint64_t>(character - '0');

        if (value > (MAX_GENERATED_SEQUENCE - digit) / 10u) {
            return MAX_GENERATED_SEQUENCE;
        }

        value = value * 10u + digit;
    }

    return value;
}
} // namespace

std::span<const Profile> factoryProfiles()
{
    return FACTORY_PROFILES;
}

bool isSupportedGroup(msl::InstrumentGroup inGroup)
{
    const std::span<const msl::InstrumentGroup> all = msl::allInstrumentGroups();

    return std::find(all.begin(), all.end(), inGroup) != all.end();
}

std::optional<std::string> normalizeName(std::string_view inName)
{
    std::string normalized;
    normalized.reserve(inName.size());

    bool pending_space = false;

    for (const char character: inName) {
        if (character == ' ' || character == '\t' || character == '\r' || character == '\n') {
            // A run of whitespace becomes one space, and only between words: leading and trailing
            // runs leave nothing behind.
            pending_space = !normalized.empty();
            continue;
        }

        if (pending_space) {
            normalized.push_back(' ');
            pending_space = false;
        }

        normalized.push_back(character);
    }

    if (normalized.empty()) {
        return std::nullopt;
    }

    if (normalized.size() > MAX_NAME_LENGTH) {
        normalized.resize(MAX_NAME_LENGTH);

        // The cut may have landed on the single space between words.
        while (!normalized.empty() && normalized.back() == ' ') {
            normalized.pop_back();
        }
    }

    if (normalized.empty()) {
        return std::nullopt;
    }

    return normalized;
}

std::vector<msl::InstrumentGroup> normalizeGroups(std::span<const msl::InstrumentGroup> inGroups)
{
    std::vector<msl::InstrumentGroup> groups;
    groups.reserve(inGroups.size());

    for (const msl::InstrumentGroup group: inGroups) {
        if (isSupportedGroup(group) && std::find(groups.begin(), groups.end(), group) == groups.end()) {
            groups.push_back(group);
        }
    }

    std::sort(groups.begin(), groups.end());

    return groups;
}

std::optional<Store> parseStore(std::string_view inJson)
{
    if (inJson.empty()) {
        return std::nullopt;
    }

    const juce::var root = juce::JSON::parse(juce::String(inJson.data(), inJson.size()));
    const juce::DynamicObject* object = root.getDynamicObject();

    if (object == nullptr) {
        return std::nullopt;
    }

    const juce::var version_value = object->getProperty(juce::Identifier("schemaVersion"));

    // Only an integer version is interpretable. A future one is not an error the caller should rewrite
    // over: returning nothing tells it to leave the file alone.
    if (!version_value.isInt() && !version_value.isInt64()) {
        return std::nullopt;
    }

    const int64_t version = static_cast<int64_t>(version_value);

    if (version < 1 || version > CURRENT_SCHEMA_VERSION) {
        return std::nullopt;
    }

    Store store;
    store.schemaVersion = CURRENT_SCHEMA_VERSION;

    const juce::var profiles_value = object->getProperty(juce::Identifier("profiles"));

    // A file with a valid version but no list is an empty store, not a corrupt one.
    if (profiles_value.isVoid()) {
        return store;
    }

    const juce::Array<juce::var>* array = profiles_value.getArray();

    if (array == nullptr) {
        return std::nullopt;
    }

    for (const juce::var& entry: *array) {
        const juce::DynamicObject* entry_object = entry.getDynamicObject();

        if (entry_object == nullptr) {
            continue;
        }

        const juce::var id_value = entry_object->getProperty(juce::Identifier("id"));

        if (!id_value.isString()) {
            continue;
        }

        const std::string id = id_value.toString().toStdString();

        // Empty ids cannot be recalled; a factory id would shadow the code definition; a repeat would
        // make the id ambiguous. All are dropped, and the rest of the file is still read.
        if (id.empty() || find(factoryProfiles(), id) != nullptr || find(store.profiles, id) != nullptr) {
            continue;
        }

        const juce::var name_value = entry_object->getProperty(juce::Identifier("name"));

        if (!name_value.isString()) {
            continue;
        }

        const std::optional<std::string> name = normalizeName(name_value.toString().toStdString());

        if (!name.has_value()) {
            continue;
        }

        const juce::var groups_value = entry_object->getProperty(juce::Identifier("groups"));
        const juce::Array<juce::var>* groups_array = groups_value.getArray();

        if (groups_array == nullptr) {
            continue;
        }

        std::vector<msl::InstrumentGroup> declared;
        declared.reserve(static_cast<std::size_t>(groups_array->size()));

        bool groups_well_typed = true;

        for (const juce::var& group_value: *groups_array) {
            if (!group_value.isInt()) {
                groups_well_typed = false;
                break;
            }

            declared.push_back(static_cast<msl::InstrumentGroup>(static_cast<int>(group_value)));
        }

        if (!groups_well_typed) {
            continue;
        }

        std::vector<msl::InstrumentGroup> groups = normalizeGroups(declared);

        if (groups.empty()) {
            continue;
        }

        store.profiles.push_back(Profile {id, *name, std::move(groups), false});
    }

    return store;
}

std::string serializeStore(const Store& inStore)
{
    juce::Array<juce::var> profiles;

    for (const Profile& profile: inStore.profiles) {
        juce::DynamicObject::Ptr entry = new juce::DynamicObject();
        entry->setProperty("id", juce::String(profile.id));
        entry->setProperty("name", juce::String(profile.name));

        juce::Array<juce::var> groups;

        for (const msl::InstrumentGroup group: profile.groups) {
            groups.add(static_cast<int>(group));
        }

        entry->setProperty("groups", groups);
        profiles.add(juce::var(entry.get()));
    }

    juce::DynamicObject::Ptr object = new juce::DynamicObject();
    object->setProperty("schemaVersion", inStore.schemaVersion);
    object->setProperty("profiles", profiles);

    const auto format = juce::JSON::FormatOptions {}.withSpacing(juce::JSON::Spacing::none);

    return juce::JSON::toString(juce::var(object.get()), format).toStdString();
}

const Profile* find(std::span<const Profile> inProfiles, std::string_view inId)
{
    const auto it = std::find_if(inProfiles.begin(), inProfiles.end(), [inId](const Profile& inProfile) {
        return inProfile.id == inId;
    });

    return it == inProfiles.end() ? nullptr : &*it;
}

const Profile* find(const Store& inStore, std::string_view inId)
{
    return find(std::span<const Profile>(inStore.profiles), inId);
}

std::string generateId(std::span<const Profile> inExisting)
{
    uint64_t next = 1;

    for (const Profile& profile: inExisting) {
        if (profile.id.rfind(GENERATED_ID_PREFIX, 0) != 0) {
            continue;
        }

        const std::string_view digits(profile.id.data() + GENERATED_ID_PREFIX.size(),
                                      profile.id.size() - GENERATED_ID_PREFIX.size());

        if (digits.empty() || !std::all_of(digits.begin(), digits.end(), isAsciiDigit)) {
            continue;
        }

        const uint64_t value = parseBoundedSuffix(digits);

        // A suffix too large to count from forces no collision and cannot overflow `next`; it is
        // simply skipped. The id keeps its exact stored spelling.
        if (value >= MAX_GENERATED_SEQUENCE) {
            continue;
        }

        if (value >= next) {
            next = value + 1;
        }
    }

    // The store is finite, so among `size + 1` consecutive sequence numbers at least one is free:
    // at most `size` of them can be claimed by a stored `user_<n>` id. Scanning a bounded number of
    // candidates therefore always terminates, and `next` cannot wrap.
    const uint64_t attempts = static_cast<uint64_t>(inExisting.size()) + 1;

    for (uint64_t attempt = 0; attempt < attempts; ++attempt) {
        std::string candidate = std::string(GENERATED_ID_PREFIX) + std::to_string(next);

        if (find(inExisting, candidate) == nullptr) {
            return candidate;
        }

        ++next;
    }

    // Unreachable for any store that fits in memory, but a deterministic, collision-free fallback
    // keeps the function total without an unbounded loop or an integer overflow.
    uint64_t salt = 0;
    std::string fallback;

    do {
        fallback = std::string(GENERATED_ID_PREFIX) + std::to_string(MAX_GENERATED_SEQUENCE) + "_"
                   + std::to_string(salt);
        ++salt;
    } while (find(inExisting, fallback) != nullptr);

    return fallback;
}
} // namespace InstrumentProfile
