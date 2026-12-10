//
// Created by Damien Ronssin on 17.10.26.
//

#include "TranscriptionResult.h"

#include "NoteRangeFilter.h"

void TranscriptionResult::updateFromRawNotes(const std::vector<NoteEvent>& inRawNotes,
                                             const InstrumentPresetSettings::NoteRangeSettings& inRange)
{
    // The same order _updatePostProcessing has always used: merge the raw model output, then apply
    // the optional range to the derived notes. Exclusions are counted after the merge, so one
    // exclusion can correspond to several raw tokens that overlapped.
    std::vector<NoteEvent> derived = inRawNotes;
    NoteEvent::mergeOverlappingNotesWithSamePitch(derived);

    NoteRangeFilter::NoteRangeResult filtered = NoteRangeFilter::apply(derived, inRange);

    mNotes = std::move(filtered.notes);
    mExcludedCount = filtered.excludedCount;

    sendChangeMessage();
}

void TranscriptionResult::clear()
{
    mNotes.clear();
    mExcludedCount = 0;

    sendChangeMessage();
}

const std::vector<NoteEvent>& TranscriptionResult::getNotes() const
{
    return mNotes;
}

std::size_t TranscriptionResult::getExcludedCount() const
{
    return mExcludedCount;
}

bool TranscriptionResult::isAllExcluded() const
{
    return mExcludedCount > 0 && mNotes.empty();
}
