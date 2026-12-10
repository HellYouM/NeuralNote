#ifndef NN_REGIONRETRYSTATE_H
#define NN_REGIONRETRYSTATE_H

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "NoteEvent.h"
#include "RegionRetry.h"

/**
 * Small versioned representation of what a retry added to a session: the immutable original
 * transcription, the one-level undo snapshot and the provenance of the last acceptance.
 *
 * The notes format here carries amplitude explicitly, unlike the older four-field transcription
 * representation, so an undo level is exact even if the model's fixed amplitude ever changes. An
 * unreadable optional history is ignored rather than allowed to invalidate the accepted notes.
 */
namespace RegionRetryState
{
inline constexpr int CURRENT_FORMAT_VERSION = 1;

struct Provenance {
    int formatVersion = CURRENT_FORMAT_VERSION;
    double selectionStart = 0.0;
    double selectionEnd = 0.0;
    double requestedContextStart = 0.0;
    double requestedContextEnd = 0.0;
    double effectiveContextStart = 0.0;
    double effectiveContextEnd = 0.0;
    double originSeconds = 0.0;
    std::vector<int> groups; // msl::InstrumentGroup values
    std::string modelSize;
    std::string device;
    std::string profileLabel;
    std::string sourceName;
    std::string codeVersion;

    // Which of the selected-passage operations produced the accepted result. "model-retry" (the
    // default, and what an old session without this field is), "timing-onset" or "dynamics". Each
    // operation's parameters below are only meaningful for that operation and default to zero.
    std::string operation = "model-retry";
    int algorithmVersion = 0;
    double maxDisplacementSeconds = 0.0;
    double minConfidence = 0.0;
    std::size_t timingChangedCount = 0;

    // What the accepted result was allowed to replace. "all" is what every session before the
    // replacement scope existed did; "selected" names the groups in replacementGroups below.
    std::string replacementMode = "all";
    std::vector<int> replacementGroups; // msl::InstrumentGroup values when replacementMode="selected"
    std::size_t ignoredByScopeCount = 0;

    // How much of the selected velocity estimate was blended in, and the bounds it mapped onto.
    int estimatorVersion = 0;
    double strength = 0.0;
    int minVelocity = 0;
    int maxVelocity = 0;
    std::size_t estimatedCount = 0;
    std::size_t unchangedCount = 0;
    std::size_t unsupportedCount = 0;

    std::size_t protectedCount = 0;
    std::size_t removedCount = 0;
    std::size_t insertedCount = 0;
    std::size_t contextOnlyCount = 0;
    std::size_t conflictCount = 0;
    std::size_t derivedCount = 0;
    std::size_t derivedExcludedCount = 0;
    std::uint64_t acceptedRevision = 0;
    double acceptedAtUnixMs = 0.0;

    std::string serialize() const;
    static std::optional<Provenance> parse(std::string_view inJson);
};

/** Five-field notes JSON: [start, end, pitch, program, amplitude], six decimal places. */
std::string notesToJson(const std::vector<NoteEvent>& inNotes);

/**
 * Reads notesToJson. A note starting outside [0, inDuration] is dropped; the end is not bounded,
 * because an open note at the end of the audio can extend past the last sample. Any malformed
 * entry rejects the whole list.
 */
std::optional<std::vector<NoteEvent>> parseNotes(const std::string& inJson, double inDuration);
} // namespace RegionRetryState

#endif // NN_REGIONRETRYSTATE_H
