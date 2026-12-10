//
// Created by Damien Ronssin on 16.10.26.
//

#include "NoteRangeFilter.h"

NoteRangeFilter::NoteRangeResult NoteRangeFilter::apply(
    const std::vector<NoteEvent>& inNotes, const InstrumentPresetSettings::NoteRangeSettings& inSettings)
{
    NoteRangeResult result;

    // Disabled is the common case and must be an exact pass-through: same events, same order, no
    // exclusions. A copy rather than a move, so the raw list the caller owns stays untouched.
    if (!inSettings.enabled) {
        result.notes = inNotes;
        return result;
    }

    result.notes.reserve(inNotes.size());

    for (const NoteEvent& note: inNotes) {
        // Drums keep their GM percussion numbers, which name a drum rather than a melodic register,
        // so a melodic range never speaks about them. In a mixed selection they pass through like
        // any other note outside the comparison.
        if (note.isDrum() || (note.pitch >= inSettings.minimum && note.pitch <= inSettings.maximum)) {
            result.notes.push_back(note);
        } else {
            result.excludedCount += 1;
        }
    }

    return result;
}
