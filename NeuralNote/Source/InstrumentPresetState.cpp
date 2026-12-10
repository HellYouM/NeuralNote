#include "InstrumentPresetState.h"

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

#include "InstrumentPreset.h"
#include "InstrumentPresetSettings.h"
#include "InstrumentProfile.h"
#include "InstrumentProfileStore.h"
#include "InstrumentSelection.h"
#include "NnId.h"

using InstrumentPresetSettings::NoteRangeSettings;
using InstrumentPresetSettings::Settings;

void InstrumentPresetState::applyRestoredState(ValueTree& inOutState, const ValueTree& inRestoredState)
{
    // Always written from the restored state, never left at the instance's value: a session without
    // the property restores as Automatic. InstrumentSelection validates, drops unknown ids, sorts
    // and de-duplicates, so this also canonicalizes whatever the session stored.
    const std::vector<msl::InstrumentGroup> groups = InstrumentSelection::get(inRestoredState);
    InstrumentSelection::set(inOutState, groups);

    // The preset settings are derived from the restored groups and published exactly once. The raw
    // saved value is read but never published, so a listener cannot observe a preset that has not
    // yet been reconciled against the groups that were just restored.
    const std::string saved_settings =
        inRestoredState.getProperty(NnId::InstrumentPresetSettingsId, String()).toString().toStdString();
    const InstrumentPresetSettings::Settings settings =
        InstrumentPresetSettings::normalizedForRestore(saved_settings, groups);

    const String serialized(InstrumentPresetSettings::serialize(settings));
    if (inOutState.getProperty(NnId::InstrumentPresetSettingsId) == var(serialized)) {
        // JUCE suppresses notifications for equal values, but a restore must still discard any
        // uncommitted range-field edit. Notify the panel's existing restore-sync path without
        // changing the saved settings or publishing an intermediate value.
        inOutState.sendPropertyChangeMessage(NnId::InstrumentPresetSettingsId);
    } else {
        inOutState.setProperty(NnId::InstrumentPresetSettingsId, serialized, nullptr);
    }
}

InstrumentPresetSettings::NoteRangeSettings InstrumentPresetState::getRangeSettings(const ValueTree& inState)
{
    return getSettings(inState).range;
}

Settings InstrumentPresetState::getSettings(const ValueTree& inState)
{
    const std::vector<msl::InstrumentGroup> groups = InstrumentSelection::get(inState);
    const std::string stored = inState.getProperty(NnId::InstrumentPresetSettingsId, String()).toString().toStdString();

    // The same normalization restore uses: a valid object keeps its range with its id reconciled
    // against the groups, and an absent or malformed one disables the range and derives the id from
    // the groups. Reading through it is what makes a corrupted property safe to display and edit.
    return InstrumentPresetSettings::normalizedForRestore(stored, groups);
}

void InstrumentPresetState::applyPreset(ValueTree& inOutState, std::string_view inPresetId)
{
    const InstrumentPreset::Definition* definition = InstrumentPreset::find(inPresetId);

    if (definition == nullptr) {
        return;
    }

    if (inPresetId == InstrumentPreset::CUSTOM_ID) {
        // Custom is the identity for a manual selection: the groups and the range are already the
        // user's, so only the remembered id changes, and the selector stops naming a built-in.
        Settings custom = getSettings(inOutState);
        custom.presetId = std::string(InstrumentPreset::CUSTOM_ID);
        inOutState.setProperty(NnId::InstrumentPresetSettingsId, String(InstrumentPresetSettings::serialize(custom)), nullptr);
        return;
    }

    // The canonical selection changes first, so the settings land on groups that already agree with
    // them. A built-in names one group; Automatic is the empty selection.
    if (definition->group.has_value()) {
        InstrumentSelection::set(inOutState, {*definition->group});
    } else {
        InstrumentSelection::set(inOutState, {});
    }

    // Selecting a built-in resets its range: the catalog default is off, and carrying a range the
    // user set for a different instrument would silently crop this one.
    Settings settings;
    settings.schemaVersion = InstrumentPresetSettings::CURRENT_SCHEMA_VERSION;
    settings.presetId = std::string(inPresetId);
    settings.range = NoteRangeSettings {};
    inOutState.setProperty(NnId::InstrumentPresetSettingsId, String(InstrumentPresetSettings::serialize(settings)), nullptr);
}

void InstrumentPresetState::applyRange(ValueTree& inOutState, const NoteRangeSettings& inRange)
{
    Settings settings = getSettings(inOutState);
    settings.range = inRange;
    inOutState.setProperty(NnId::InstrumentPresetSettingsId, String(InstrumentPresetSettings::serialize(settings)), nullptr);
}

bool InstrumentPresetState::isDrumsOnly(const ValueTree& inState)
{
    const std::vector<msl::InstrumentGroup> groups = InstrumentSelection::get(inState);

    return !groups.empty()
           && std::all_of(groups.begin(), groups.end(), [](msl::InstrumentGroup inGroup) {
                  return inGroup == msl::InstrumentGroup::Drums;
              });
}

bool InstrumentPresetState::tryApplyPreset(ValueTree& inOutState,
                                           std::string_view inPresetId,
                                           const EditPermissions& inPermissions)
{
    if (!inPermissions.selectionEditable || InstrumentPreset::find(inPresetId) == nullptr) {
        return false;
    }

    applyPreset(inOutState, inPresetId);

    return true;
}

bool InstrumentPresetState::tryApplyRange(ValueTree& inOutState,
                                          const NoteRangeSettings& inRange,
                                          const EditPermissions& inPermissions)
{
    const bool bounds_valid =
        inRange.minimum >= MIN_MIDI_NOTE && inRange.maximum <= MAX_MIDI_NOTE && inRange.minimum <= inRange.maximum;

    if (!inPermissions.rangeEditable || !bounds_valid || isDrumsOnly(inOutState)) {
        return false;
    }

    applyRange(inOutState, inRange);

    return true;
}

InstrumentPresetState::AvailableProfiles InstrumentPresetState::availableProfiles(const juce::File& inStoreFile)
{
    AvailableProfiles available;

    const std::span<const InstrumentProfile::Profile> factory = InstrumentProfile::factoryProfiles();
    available.profiles.assign(factory.begin(), factory.end());

    const InstrumentProfileStore::LoadResult loaded = InstrumentProfileStore::load(inStoreFile);
    available.storeExisted = loaded.existed;

    // A file that is corrupt contributes no user profiles, and one whose lock could not be taken
    // contributes none either. Both are reported as not readable, so a session's remembered
    // identity is left alone rather than mistaken for a deleted profile.
    available.storeReadable = loaded.readable && loaded.lockAcquired;
    if (!available.storeReadable)
        available.storeError = loaded.error.isNotEmpty() ? loaded.error
            : "Instrument profiles file is unreadable or unsupported. Factory profiles remain available; an explicit save backs up corrupt storage before replacing it.";

    if (available.storeReadable) {
        available.profiles.insert(available.profiles.end(), loaded.store.profiles.begin(), loaded.store.profiles.end());
    }

    return available;
}

bool InstrumentPresetState::tryApplyProfile(ValueTree& inOutState,
                                            std::string_view inProfileId,
                                            std::span<const InstrumentProfile::Profile> inAvailable,
                                            const EditPermissions& inPermissions)
{
    if (!inPermissions.selectionEditable) {
        return false;
    }

    const InstrumentProfile::Profile* profile = InstrumentProfile::find(inAvailable, inProfileId);

    if (profile == nullptr || profile->groups.empty()) {
        return false;
    }

    // The canonical selection changes first, then the identity is recorded on top of it. The range is
    // read from the current settings and written back untouched, so recalling a profile never enables,
    // resets or crops the melodic output filter.
    InstrumentSelection::set(inOutState, profile->groups);

    Settings settings = getSettings(inOutState);
    settings.presetId = std::string(InstrumentPreset::CUSTOM_ID);
    settings.profileId = profile->id;
    settings.profileLabel = profile->name;
    inOutState.setProperty(NnId::InstrumentPresetSettingsId, String(InstrumentPresetSettings::serialize(settings)), nullptr);

    return true;
}

bool InstrumentPresetState::reconcileProfileIdentity(ValueTree& inOutState,
                                                     std::span<const InstrumentProfile::Profile> inAvailable,
                                                     bool inStoreReadable)
{
    Settings settings = getSettings(inOutState);

    if (settings.profileId.empty() || !inStoreReadable) {
        return false;
    }

    const std::vector<msl::InstrumentGroup> groups = InstrumentSelection::get(inOutState);
    const InstrumentProfile::Profile* match = InstrumentProfile::find(inAvailable, settings.profileId);

    if (match != nullptr && match->groups == groups) {
        if (match->name == settings.profileLabel) {
            return false;
        }

        // The profile was renamed elsewhere: keep the identity, take the new label.
        settings.profileLabel = match->name;
    } else {
        // Gone, or its groups changed under this session: fall back to Custom while keeping the
        // groups, preset and range exactly as they were saved.
        settings.profileId.clear();
        settings.profileLabel.clear();
    }

    inOutState.setProperty(NnId::InstrumentPresetSettingsId, String(InstrumentPresetSettings::serialize(settings)), nullptr);

    return true;
}

InstrumentPresetState::ProfileMutation
    InstrumentPresetState::saveSelectionAsProfile(ValueTree& inOutState, std::string_view inName, const juce::File& inStoreFile)
{
    ProfileMutation result;

    const std::optional<std::string> name = InstrumentProfile::normalizeName(inName);

    if (!name.has_value()) {
        result.error = "Enter a name for the profile.";
        return result;
    }

    const std::vector<msl::InstrumentGroup> groups = InstrumentSelection::get(inOutState);

    if (groups.empty()) {
        result.error = "Select at least one instrument before saving.";
        return result;
    }

    std::string saved_id;
    std::string saved_name;

    const InstrumentProfileStore::MutationResult mutation = InstrumentProfileStore::mutate(
        inStoreFile, [&groups, &name, &saved_id, &saved_name](InstrumentProfile::Store& ioStore) {
            // Generated against the freshly loaded store so the id is unique under the lock.
            saved_id = InstrumentProfile::generateId(ioStore.profiles);
            saved_name = *name;
            ioStore.profiles.push_back(InstrumentProfile::Profile {saved_id, saved_name, groups, false});
            return true;
        });

    if (!mutation.ok) {
        result.error = mutation.error;
        return result;
    }

    // Only now, with the write confirmed, is the identity recorded: a failed save must not leave the
    // UI claiming a profile that was never stored.
    Settings settings = getSettings(inOutState);
    settings.presetId = std::string(InstrumentPreset::CUSTOM_ID);
    settings.profileId = saved_id;
    settings.profileLabel = saved_name;
    inOutState.setProperty(NnId::InstrumentPresetSettingsId, String(InstrumentPresetSettings::serialize(settings)), nullptr);

    result.ok = true;
    result.profileId = saved_id;
    return result;
}

InstrumentPresetState::ProfileMutation
    InstrumentPresetState::renameProfile(std::string_view inId, std::string_view inNewName, const juce::File& inStoreFile)
{
    ProfileMutation result;

    if (InstrumentProfile::find(InstrumentProfile::factoryProfiles(), inId) != nullptr) {
        result.error = "Built-in profiles cannot be renamed.";
        return result;
    }

    const std::optional<std::string> name = InstrumentProfile::normalizeName(inNewName);

    if (!name.has_value()) {
        result.error = "Enter a name for the profile.";
        return result;
    }

    bool found = false;

    const InstrumentProfileStore::MutationResult mutation = InstrumentProfileStore::mutate(
        inStoreFile, [&inId, &name, &found](InstrumentProfile::Store& ioStore) {
            for (InstrumentProfile::Profile& profile: ioStore.profiles) {
                if (profile.id == inId) {
                    profile.name = *name;
                    found = true;
                    return true;
                }
            }

            return false;
        });

    if (!found) {
        result.error = mutation.ok ? "That profile no longer exists." : mutation.error;
        return result;
    }

    if (!mutation.ok) {
        result.error = mutation.error;
        return result;
    }

    result.ok = true;
    result.profileId = std::string(inId);
    return result;
}

InstrumentPresetState::ProfileMutation InstrumentPresetState::deleteProfile(std::string_view inId, const juce::File& inStoreFile)
{
    ProfileMutation result;

    if (InstrumentProfile::find(InstrumentProfile::factoryProfiles(), inId) != nullptr) {
        result.error = "Built-in profiles cannot be deleted.";
        return result;
    }

    bool found = false;

    const InstrumentProfileStore::MutationResult mutation = InstrumentProfileStore::mutate(
        inStoreFile, [&inId, &found](InstrumentProfile::Store& ioStore) {
            const auto it = std::find_if(ioStore.profiles.begin(), ioStore.profiles.end(), [inId](const InstrumentProfile::Profile& inProfile) {
                return inProfile.id == inId;
            });

            if (it == ioStore.profiles.end()) {
                return false;
            }

            ioStore.profiles.erase(it);
            found = true;
            return true;
        });

    if (!found) {
        result.error = mutation.ok ? "That profile no longer exists." : mutation.error;
        return result;
    }

    if (!mutation.ok) {
        result.error = mutation.error;
        return result;
    }

    result.ok = true;
    result.profileId = std::string(inId);
    return result;
}

void InstrumentPresetState::RangeFieldModel::syncFromCommitted(const NoteRangeSettings& inCommitted)
{
    committed = inCommitted;
    minimum = inCommitted.minimum;
    maximum = inCommitted.maximum;
    dirty = false;
}

void InstrumentPresetState::RangeFieldModel::noteEdit(int inMinimum, int inMaximum)
{
    minimum = inMinimum;
    maximum = inMaximum;
    dirty = true;
}

void InstrumentPresetState::RangeFieldModel::commitSucceeded()
{
    dirty = false;
}

bool InstrumentPresetState::trySetGroups(juce::ValueTree& state, std::span<const msl::InstrumentGroup> groups,
                                         const EditPermissions& permissions)
{
    if (!permissions.selectionEditable
        || !std::all_of(groups.begin(), groups.end(), InstrumentProfile::isSupportedGroup))
        return false;
    const auto normalized = InstrumentProfile::normalizeGroups(groups);
    if (normalized == InstrumentSelection::get(state)) return true;
    auto settings = getSettings(state);
    InstrumentSelection::set(state, normalized);
    settings.presetId = normalized.empty() ? std::string(InstrumentPreset::AUTOMATIC_ID)
                                          : std::string(InstrumentPreset::CUSTOM_ID);
    settings.profileId.clear();
    settings.profileLabel.clear();
    state.setProperty(NnId::InstrumentPresetSettingsId, juce::String(InstrumentPresetSettings::serialize(settings)), nullptr);
    return true;
}
