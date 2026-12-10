//
// Created by Damien Ronssin on 16.10.26.
//

#include "InstrumentPresetSettings.h"

#include <cmath>
#include <limits>

#include <JuceHeader.h>

namespace InstrumentPresetSettings
{
namespace
{
juce::Identifier makeIdentifier(const char* inName)
{
    return juce::Identifier(inName);
}

/** @return The value as an integer, accepting an integral double but not a fractional one. */
std::optional<int> asInteger(const juce::var& inValue)
{
    // The int64 case is checked and bounded before narrowing. A plain 32-bit cast keeps the low
    // bits, so 4294967297 would read as 1 and pass a range check it should fail. The 32-bit and
    // double cases below cannot overflow, but the double is still bounded in case it lands at the
    // very edge of int.
    if (inValue.isInt64()) {
        const int64_t value = static_cast<int64_t>(inValue);

        if (value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max()) {
            return std::nullopt;
        }

        return static_cast<int>(value);
    }

    if (inValue.isInt()) {
        return static_cast<int>(inValue);
    }

    if (inValue.isDouble()) {
        const double value = static_cast<double>(inValue);

        if (std::isfinite(value) && value == std::floor(value)
            && value >= static_cast<double>(std::numeric_limits<int>::min())
            && value <= static_cast<double>(std::numeric_limits<int>::max())) {
            return static_cast<int>(value);
        }
    }

    return std::nullopt;
}
} // namespace

Settings defaults()
{
    return Settings {};
}

std::optional<Settings> parse(std::string_view inJson)
{
    if (inJson.empty()) {
        return std::nullopt;
    }

    const juce::var root = juce::JSON::parse(juce::String(inJson.data(), inJson.size()));
    const juce::DynamicObject* object = root.getDynamicObject();

    if (object == nullptr) {
        return std::nullopt;
    }

    const std::optional<int> schema = asInteger(object->getProperty(makeIdentifier("schemaVersion")));

    if (!schema.has_value() || *schema != CURRENT_SCHEMA_VERSION) {
        return std::nullopt;
    }

    const juce::var preset = object->getProperty(makeIdentifier("presetId"));

    if (!preset.isString()) {
        return std::nullopt;
    }

    const std::string preset_id = preset.toString().toStdString();

    // An unrecognized id is rejected rather than trusted, so a future or corrupted preset cannot
    // slip past the catalog and enable a range the user never chose.
    if (InstrumentPreset::find(preset_id) == nullptr) {
        return std::nullopt;
    }

    const juce::var enabled = object->getProperty(makeIdentifier("rangeEnabled"));

    if (!enabled.isBool()) {
        return std::nullopt;
    }

    const std::optional<int> minimum = asInteger(object->getProperty(makeIdentifier("minMidi")));
    const std::optional<int> maximum = asInteger(object->getProperty(makeIdentifier("maxMidi")));

    if (!minimum.has_value() || !maximum.has_value() || *minimum < MIN_MIDI_NOTE || *maximum > MAX_MIDI_NOTE
        || *minimum > *maximum) {
        return std::nullopt;
    }

    Settings settings;
    settings.schemaVersion = CURRENT_SCHEMA_VERSION;
    settings.presetId = preset_id;
    settings.range.enabled = static_cast<bool>(enabled);
    settings.range.minimum = *minimum;
    settings.range.maximum = *maximum;

    // The profile identity is display metadata that never affects conditioning or filtering, so it is
    // read leniently: a wrong-typed or absent field is simply no identity, and cannot make an
    // otherwise valid range and preset unreadable. Whether the id still resolves is decided later,
    // against the profiles that are actually available.
    const juce::var profile_id = object->getProperty(makeIdentifier("profileId"));
    const juce::var profile_label = object->getProperty(makeIdentifier("profileLabel"));

    if (profile_id.isString()) {
        settings.profileId = profile_id.toString().toStdString();
    }

    if (profile_label.isString()) {
        settings.profileLabel = profile_label.toString().toStdString();
    }

    return settings;
}

std::string serialize(const Settings& inSettings)
{
    juce::DynamicObject::Ptr object = new juce::DynamicObject();
    object->setProperty("schemaVersion", inSettings.schemaVersion);
    object->setProperty("presetId", juce::String(inSettings.presetId));
    object->setProperty("rangeEnabled", inSettings.range.enabled);
    object->setProperty("minMidi", inSettings.range.minimum);
    object->setProperty("maxMidi", inSettings.range.maximum);
    object->setProperty("profileId", juce::String(inSettings.profileId));
    object->setProperty("profileLabel", juce::String(inSettings.profileLabel));

    const auto format = juce::JSON::FormatOptions {}.withSpacing(juce::JSON::Spacing::none);

    return juce::JSON::toString(juce::var(object.get()), format).toStdString();
}

Settings normalizedForRestore(std::string_view inSavedJson, std::span<const msl::InstrumentGroup> inGroups)
{
    if (const std::optional<Settings> parsed = parse(inSavedJson)) {
        Settings settings = *parsed;
        settings.presetId = std::string(InstrumentPreset::reconcileId(settings.presetId, inGroups));

        // A profile identity only ever accompanies a Custom selection with groups. Dropping it here
        // keeps a stale or inconsistent id from labelling an Automatic or built-in state; whether a
        // still-set id resolves is decided later, against the profiles actually available.
        if (settings.presetId != std::string(InstrumentPreset::CUSTOM_ID)) {
            settings.profileId.clear();
            settings.profileLabel.clear();
        }

        return settings;
    }

    Settings settings;
    settings.schemaVersion = CURRENT_SCHEMA_VERSION;
    settings.presetId = std::string(InstrumentPreset::deriveIdFromGroups(inGroups));
    settings.range = NoteRangeSettings {};
    return settings;
}
} // namespace InstrumentPresetSettings
