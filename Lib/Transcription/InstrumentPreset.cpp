//
// Created by Damien Ronssin on 16.10.26.
//

#include "InstrumentPreset.h"

#include <algorithm>
#include <array>

namespace InstrumentPreset
{
namespace
{
// The order the selector lists them in. Only the group-backed entries name a group.
constexpr Definition PRESETS[] = {
    {AUTOMATIC_ID, "Automatic", std::nullopt},
    {"electric_bass", "Electric bass", msl::InstrumentGroup::ElectricBass},
    {"clean_electric_guitar", "Clean electric guitar", msl::InstrumentGroup::CleanElectricGuitar},
    {"distorted_electric_guitar", "Distorted electric guitar", msl::InstrumentGroup::DistortedElectricGuitar},
    {"acoustic_guitar", "Acoustic guitar", msl::InstrumentGroup::AcousticGuitar},
    {"acoustic_piano", "Acoustic piano", msl::InstrumentGroup::AcousticPiano},
    {"drums", "Drums", msl::InstrumentGroup::Drums},
    {CUSTOM_ID, "Custom", std::nullopt},
};
} // namespace

std::span<const Definition> all()
{
    return PRESETS;
}

const Definition* find(std::string_view inId)
{
    const auto it = std::find_if(std::begin(PRESETS), std::end(PRESETS), [inId](const Definition& inDefinition) {
        return inDefinition.id == inId;
    });

    return it == std::end(PRESETS) ? nullptr : it;
}

std::optional<msl::InstrumentGroup> groupForId(std::string_view inId)
{
    const Definition* definition = find(inId);

    if (definition == nullptr) {
        return std::nullopt;
    }

    return definition->group;
}

std::optional<std::string_view> idForGroup(msl::InstrumentGroup inGroup)
{
    const auto it =
        std::find_if(std::begin(PRESETS), std::end(PRESETS), [inGroup](const Definition& inDefinition) {
            return inDefinition.group.has_value() && *inDefinition.group == inGroup;
        });

    if (it == std::end(PRESETS)) {
        return std::nullopt;
    }

    return it->id;
}

bool isBuiltInId(std::string_view inId)
{
    return groupForId(inId).has_value();
}

std::string_view reconcileId(std::string_view inSavedId, std::span<const msl::InstrumentGroup> inGroups)
{
    if (inGroups.empty()) {
        return AUTOMATIC_ID;
    }

    const Definition* definition = find(inSavedId);

    if (definition != nullptr && definition->group.has_value() && inGroups.size() == 1
        && inGroups.front() == *definition->group) {
        return definition->id;
    }

    return CUSTOM_ID;
}

std::string_view deriveIdFromGroups(std::span<const msl::InstrumentGroup> inGroups)
{
    if (inGroups.empty()) {
        return AUTOMATIC_ID;
    }

    if (inGroups.size() == 1) {
        if (const std::optional<std::string_view> id = idForGroup(inGroups.front())) {
            return *id;
        }
    }

    return CUSTOM_ID;
}
} // namespace InstrumentPreset
