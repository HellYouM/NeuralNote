//
// Created by Damien Ronssin on 16.10.26.
//

#ifndef NN_INSTRUMENTPRESETSETTINGS_H
#define NN_INSTRUMENTPRESETSETTINGS_H

#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "InstrumentPreset.h"
#include "TranscriptionConstants.h"

/**
 * The saved instrument-preset state: which preset is selected and the optional melodic output range.
 *
 * Stored as one versioned JSON object on the plugin's flat state tree, next to the canonical
 * comma-separated SelectedInstrumentGroupsId. The groups stay the authority for what the engine
 * decodes; this object only remembers the user's preset identity and range preferences so the
 * selector can be rebuilt. Keeping it flat means it rides through the existing save/restore path
 * without a child tree or a preset database.
 *
 * The range is an output filter over derived notes, not a constraint on the model: enabling it
 * never changes conditioning or decoding. Batch B only persists and validates it.
 */
namespace InstrumentPresetSettings
{
inline constexpr int CURRENT_SCHEMA_VERSION = 1;

/** Inclusive MIDI bounds of the optional melodic output range. */
struct NoteRangeSettings {
    bool enabled = false;
    int minimum = MIN_MIDI_NOTE;
    int maximum = MAX_MIDI_NOTE;

    bool operator==(const NoteRangeSettings&) const = default;
};

struct Settings {
    int schemaVersion = CURRENT_SCHEMA_VERSION;
    std::string presetId = std::string(InstrumentPreset::AUTOMATIC_ID);
    NoteRangeSettings range;

    // The remembered user-profile identity, when the selection came from a saved profile rather than
    // a built-in. Kept as metadata so a session reopens with the same label even if the profile file
    // is gone; it never carries groups, so a stale id cannot replace what was saved. Empty for a
    // built-in, Automatic or a manual Custom selection.
    std::string profileId;
    std::string profileLabel;

    bool operator==(const Settings&) const = default;
};

/**
 * The literal registered as the state property's default. Kept in sync with serialize(defaults())
 * by the catalog tests.
 */
inline constexpr const char* DEFAULT_SERIALIZED =
    R"({"schemaVersion":1,"presetId":"automatic","rangeEnabled":false,"minMidi":0,"maxMidi":127,"profileId":"","profileLabel":""})";

/** Automatic preset, range disabled. */
Settings defaults();

/**
 * Reads a settings object. Nothing is returned for malformed JSON, an unsupported schema version,
 * an unknown preset id, non-boolean/wrong-typed fields, non-integer MIDI bounds, bounds outside
 * 0-127, or reversed bounds: a rejection cannot be mistaken for an intentional range. The optional
 * `profileId`/`profileLabel` metadata is read leniently -- absent or wrong-typed simply means no
 * remembered profile, since it never affects conditioning or filtering.
 */
std::optional<Settings> parse(std::string_view inJson);

/** Writes the compact JSON object parse() reads back. */
std::string serialize(const Settings& inSettings);

/**
 * The settings to apply when restoring a session, given its saved settings JSON (which may be
 * missing or malformed) and the canonical groups that were restored.
 *
 * The value is always derived from the state being restored, never from the instance's current
 * settings, so an older session cannot inherit a restrictive preset from the editor it is loaded
 * into. A valid saved object keeps its range (its preset id is reconciled against the groups); an
 * absent or invalid one disables the range and derives the id from the groups.
 */
Settings normalizedForRestore(std::string_view inSavedJson, std::span<const msl::InstrumentGroup> inGroups);
} // namespace InstrumentPresetSettings

#endif // NN_INSTRUMENTPRESETSETTINGS_H
