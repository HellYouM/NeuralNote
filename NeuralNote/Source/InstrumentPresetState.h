#ifndef NN_INSTRUMENTPRESETSTATE_H
#define NN_INSTRUMENTPRESETSTATE_H

#include <span>
#include <string_view>
#include <vector>

#include <JuceHeader.h>

#include "InstrumentPresetSettings.h"
#include "InstrumentProfile.h"

/**
 * Reads and writes the instrument selection and preset settings on the live state.
 *
 * Kept as free functions so the plugin's restore path, its selector and its tests run the same code,
 * rather than a test re-deriving what an edit is supposed to do. SelectedInstrumentGroupsId stays
 * the canonical engine selection: every write here goes through InstrumentSelection, and the preset
 * settings only remember the identity the user chose and the optional range. Message thread only.
 */
namespace InstrumentPresetState
{
/**
 * Copies the canonical groups and the normalized preset settings from `inRestoredState` into
 * `inOutState`.
 *
 * The groups are always taken from the restored state, so a session saved before the group property
 * existed -- or one whose groups were cleared -- restores as an empty/Automatic selection instead of
 * keeping whatever this instance last had. Both values come from a single normalized read and
 * listeners receive exactly one preset-settings notification, even when its value is unchanged,
 * so the panel discards pending edits on every restore without observing an unnormalized value.
 */
void applyRestoredState(juce::ValueTree& inOutState, const juce::ValueTree& inRestoredState);

/**
 * @return The current settings, reconciled against the stored groups: the parsed property when it is
 *         valid, and otherwise an id derived from the groups with the range disabled. A malformed
 *         property therefore reads as a safe setting rather than as an unintended filter.
 */
InstrumentPresetSettings::Settings getSettings(const juce::ValueTree& inState);

/**
 * @return The stored melodic output range, or a disabled default when the property is absent or
 *         unreadable. Message thread only.
 */
InstrumentPresetSettings::NoteRangeSettings getRangeSettings(const juce::ValueTree& inState);

/**
 * Applies a preset chosen in the selector: writes the canonical group it names (or clears them for
 * Automatic) and resets the range to the catalog default. Custom keeps the groups and the range the
 * user already has, changing only the displayed identity. An unknown id is ignored.
 */
void applyPreset(juce::ValueTree& inOutState, std::string_view inPresetId);

/**
 * Writes a new melodic output range, preserving the preset identity and the groups. The caller is
 * responsible for validating the bounds; the settings are always written together with the identity
 * they belong to, so a listener never sees a range without a matching preset.
 */
void applyRange(juce::ValueTree& inOutState, const InstrumentPresetSettings::NoteRangeSettings& inRange);

/**
 * What the processor's current state allows. The UI samples this immediately before a mutation,
 * rather than trusting what was true when a control was clicked or when an async callback was
 * posted, so a menu choice that lands after the state locked refuses to write.
 */
struct EditPermissions
{
    bool selectionEditable = false;
    bool rangeEditable = false;
};

/**
 * @return Whether the selection is non-empty and every selected group is Drums. The range is a
 *         melodic-output filter, so it never applies to a drums-only selection.
 */
bool isDrumsOnly(const juce::ValueTree& inState);

/**
 * Replaces the manual picker selection, retaining the range and clearing a stale profile identity.
 * Empty groups mean Automatic. Refuses unknown groups and locked selections.
 * @return Whether the request was accepted, including an unchanged selection.
 */
bool trySetGroups(juce::ValueTree& inOutState, std::span<const msl::InstrumentGroup> inGroups,
                  const EditPermissions& inPermissions);

/**
 * Applies a preset only when selectionEditable is set and the id is known.
 * @return Whether the request was accepted, including an unchanged value.
 */
bool tryApplyPreset(juce::ValueTree& inOutState, std::string_view inPresetId, const EditPermissions& inPermissions);

/**
 * Applies a range only when `inPermissions.rangeEditable` is set, the bounds are valid (within
 * 0..127 and ordered) and the selection is not drums-only.
 * @return Whether the request was accepted (including an unchanged value); a refused call leaves the state untouched.
 */
bool tryApplyRange(juce::ValueTree& inOutState,
                   const InstrumentPresetSettings::NoteRangeSettings& inRange,
                   const EditPermissions& inPermissions);

/**
 * The profiles offered for recall: the factory definitions first, then the user profiles read from
 * `inStoreFile`.
 *
 * `storeReadable` is false when the file is present but could not be parsed; callers then leave a
 * session's remembered identity alone rather than treating a temporarily unreadable file as the
 * profile having been deleted.
 */
struct AvailableProfiles
{
    std::vector<InstrumentProfile::Profile> profiles;
    bool storeExisted = false;
    bool storeReadable = true;
    juce::String storeError;
};

AvailableProfiles availableProfiles(const juce::File& inStoreFile);

/**
 * Applies a profile chosen in the selector: writes its groups as the canonical selection and records
 * the profile's id and label, when `inPermissions.selectionEditable` is set and the id resolves to a
 * profile with at least one group.
 *
 * The range is deliberately left as it was: a profile carries instruments only, so recalling one
 * never activates, resets or crops the melodic output filter (unlike a legacy single-instrument
 * preset). @return whether the request was accepted; a refused call leaves the state untouched.
 */
bool tryApplyProfile(juce::ValueTree& inOutState,
                     std::string_view inProfileId,
                     std::span<const InstrumentProfile::Profile> inAvailable,
                     const EditPermissions& inPermissions);

/**
 * Clears a remembered profile identity that no longer matches the current groups or the profiles
 * available now, and refreshes the stored label when the profile was renamed. Everything else -- the
 * groups, the preset id and the range -- is preserved. A stale id therefore falls back to Custom
 * rather than replacing the saved groups with the profile's current contents.
 *
 * When `inStoreReadable` is false nothing is cleared: the profile may still exist.
 * @return whether the settings were rewritten.
 */
bool reconcileProfileIdentity(juce::ValueTree& inOutState,
                              std::span<const InstrumentProfile::Profile> inAvailable,
                              bool inStoreReadable);

/** The outcome of saving, renaming or deleting a user profile. */
struct ProfileMutation
{
    bool ok = false;
    std::string profileId; // the affected profile on success
    juce::String error; // empty when ok
};

/**
 * Saves the current canonical selection under `inName` as a new user profile, then records that
 * profile as the active identity on the state.
 *
 * Refuses an empty selection or an empty name. The write is a serialized read-modify-write on
 * `inStoreFile`, so a concurrently saved profile on another instance survives. @return ok with the
 * new profile id, or an error string; the caller surfaces a failure instead of assuming the write
 * landed.
 */
ProfileMutation saveSelectionAsProfile(juce::ValueTree& inOutState,
                                      std::string_view inName,
                                      const juce::File& inStoreFile);

/** Renames a user profile in place, keeping its id and groups. Refuses an empty name or a factory id. */
ProfileMutation renameProfile(std::string_view inId, std::string_view inNewName, const juce::File& inStoreFile);

/** Removes a user profile. Refuses a factory id. A session still naming it reconciles to Custom. */
ProfileMutation deleteProfile(std::string_view inId, const juce::File& inStoreFile);

/**
 * The value behind the editor's two range fields, kept apart from the widgets so the rule that a
 * restore wins over an uncommitted edit is plain data and can be covered without a window.
 *
 * `minimum`/`maximum` are what the fields show, which diverge from `committed` only while the user
 * is typing; a commit writes the shown bounds, and a restore adopts the committed ones and discards
 * the edit, leaving nothing for a later focus loss to commit.
 */
struct RangeFieldModel
{
    InstrumentPresetSettings::NoteRangeSettings committed;
    int minimum = MIN_MIDI_NOTE;
    int maximum = MAX_MIDI_NOTE;
    bool dirty = false;

    /** Takes committed bounds from a fresh read and discards any uncommitted edit. */
    void syncFromCommitted(const InstrumentPresetSettings::NoteRangeSettings& inCommitted);

    /** Records an edit to the shown bounds. */
    void noteEdit(int inMinimum, int inMaximum);

    /** Clears the pending flag after the shown bounds have been written. */
    void commitSucceeded();
};
} // namespace InstrumentPresetState

#endif // NN_INSTRUMENTPRESETSTATE_H
