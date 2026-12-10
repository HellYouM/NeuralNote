//
// Created by Damien Ronssin on 17.10.26.
//

#ifndef NN_TRANSCRIPTIONRESULT_H
#define NN_TRANSCRIPTIONRESULT_H

#include <cstddef>
#include <vector>

#include <JuceHeader.h>

#include "InstrumentPresetSettings.h"
#include "NoteEvent.h"

/**
 * The post-processed result of the current transcription: the raw model notes merged the way this
 * app has always merged them and passed through the optional melodic output range, plus the count
 * of melodic notes the range excluded. The UI draws it, the mixer tallies it, the synth plays it
 * and the exporter writes it, so a range edit only has to republish one place.
 *
 * Publishing replaces the whole result and notifies change listeners through JUCE's asynchronous
 * change message -- delivered on the message thread, coalesced, and independent of the settings
 * tree. That is what lets a panel refresh its exclusion count while a transcription is still
 * streaming: the count changes per decoded chunk, when no value-tree property does.
 */
class TranscriptionResult : public juce::ChangeBroadcaster
{
public:
    /**
     * Re-derives the published notes from the raw model notes and the range: merge first, then
     * filter, both order-preserving, and always from the raw notes so nothing an earlier range
     * excluded is lost. Notifies listeners.
     */
    void updateFromRawNotes(const std::vector<NoteEvent>& inRawNotes,
                            const InstrumentPresetSettings::NoteRangeSettings& inRange);

    /** Drops the published result and notifies listeners. */
    void clear();

    /** The notes the rest of the app works from. Replaced wholesale on every publication. */
    const std::vector<NoteEvent>& getNotes() const;

    /** How many melodic notes the range excluded from the raw result. Drums are never excluded. */
    std::size_t getExcludedCount() const;

    /** True when the range excluded every melodic note, leaving nothing to show or play. */
    bool isAllExcluded() const;

private:
    std::vector<NoteEvent> mNotes;
    std::size_t mExcludedCount = 0;
};

#endif // NN_TRANSCRIPTIONRESULT_H
