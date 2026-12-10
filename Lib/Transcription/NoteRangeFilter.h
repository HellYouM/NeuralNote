//
// Created by Damien Ronssin on 16.10.26.
//

#ifndef NN_NOTERANGEFILTER_H
#define NN_NOTERANGEFILTER_H

#include <cstddef>
#include <vector>

#include "InstrumentPresetSettings.h"
#include "NoteEvent.h"

/**
 * The optional melodic output range: a filter over the notes a transcription derived, not over what
 * the model looked for. Enabling it never changes conditioning or decoding, and disabling it
 * restores the excluded notes without re-running inference, because the result is always re-derived
 * from the raw notes.
 *
 * Pure and order-preserving: the input is never modified, endpoints are inclusive, drums are never
 * excluded (their percussion numbers are drum types, not a melodic register), and every retained
 * event keeps its times, amplitude and program.
 */
namespace NoteRangeFilter
{
struct NoteRangeResult {
    std::vector<NoteEvent> notes;
    std::size_t excludedCount = 0;
};

/**
 * @param inNotes The derived notes to filter.
 * @param inSettings The range; when disabled the notes are returned unchanged and nothing is
 *                   excluded.
 */
NoteRangeResult apply(const std::vector<NoteEvent>& inNotes, const InstrumentPresetSettings::NoteRangeSettings& inSettings);
} // namespace NoteRangeFilter

#endif // NN_NOTERANGEFILTER_H
