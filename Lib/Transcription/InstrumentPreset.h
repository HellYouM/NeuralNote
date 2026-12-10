//
// Created by Damien Ronssin on 16.10.26.
//

#ifndef NN_INSTRUMENTPRESET_H
#define NN_INSTRUMENTPRESET_H

#include <optional>
#include <span>
#include <string_view>

#include "muscriptor/note.hpp"

/**
 * The named instrument presets offered next to the manual instrument picker.
 *
 * A preset is only a shortcut onto an existing msl instrument group: it selects what the model
 * conditions on and restricts decoding to, it is not a post-hoc filter over the notes and it does
 * not change how a given group is transcribed. The pure catalog here resolves stable string ids to
 * those groups so that saved sessions keep working when a label changes.
 *
 * `automatic` and `custom` are UI/settings states rather than engine groups. `automatic` carries no
 * group, which is the historical "let the model choose". `custom` is an arbitrary manual selection
 * that matches no single built-in and has no group of its own.
 *
 * Message thread only, but pure: no state, no juce, no I/O.
 */
namespace InstrumentPreset
{
struct Definition {
    std::string_view id;
    std::string_view label;
    std::optional<msl::InstrumentGroup> group; // empty for automatic and custom
};

/** The id for "let the model choose". Never a group. */
inline constexpr std::string_view AUTOMATIC_ID = "automatic";

/** The id for an arbitrary manual selection. Never a group. */
inline constexpr std::string_view CUSTOM_ID = "custom";

/** @return Every preset, Automatic first and Custom last, in display order. */
std::span<const Definition> all();

/** @return The definition for `inId`, or nullptr if no preset has that id. */
const Definition* find(std::string_view inId);

/** @return The engine group a built-in selects, or nothing for automatic/custom/unknown. */
std::optional<msl::InstrumentGroup> groupForId(std::string_view inId);

/** @return The built-in id whose group is exactly `inGroup`, or nothing. */
std::optional<std::string_view> idForGroup(msl::InstrumentGroup inGroup);

/** @return Whether `inId` names a group-backed preset (not automatic/custom/unknown). */
bool isBuiltInId(std::string_view inId);

/**
 * The preset to show and persist for a saved id and the canonical groups that were restored.
 *
 * The groups always win: a saved id that disagrees with them becomes custom, so restoring a session
 * can never relabel a manual selection or drop a valid group. Empty groups always display as
 * automatic. A matching built-in id keeps its id, whatever its range settings turned out to be.
 */
std::string_view reconcileId(std::string_view inSavedId, std::span<const msl::InstrumentGroup> inGroups);

/**
 * The preset identity implied by the groups alone, for migration from a session that saved no
 * preset settings: a single built-in group keeps its id, anything else is custom, empty is
 * automatic.
 */
std::string_view deriveIdFromGroups(std::span<const msl::InstrumentGroup> inGroups);
} // namespace InstrumentPreset

#endif // NN_INSTRUMENTPRESET_H
