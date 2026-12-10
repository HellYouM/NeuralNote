//
// Created by Damien Ronssin on 18.10.26.
//

#include "RegionRetry.h"

#include <algorithm>
#include <cmath>
#include <map>

#include <JuceHeader.h>

#include "NoteRangeFilter.h"
#include "TranscriptionConstants.h"

namespace
{
void sortNotes(std::vector<NoteEvent>& inOutNotes)
{
    NoteEvent::sortEvents(inOutNotes);
}

bool sameNote(const NoteEvent& inA, const NoteEvent& inB)
{
    return inA.pitch == inB.pitch && inA.program == inB.program
           && juce::exactlyEqual(inA.startTime, inB.startTime) && juce::exactlyEqual(inA.endTime, inB.endTime)
           && juce::exactlyEqual(inA.amplitude, inB.amplitude);
}

bool containsExact(const std::vector<NoteEvent>& inNotes, const NoteEvent& inNote)
{
    return std::any_of(inNotes.begin(), inNotes.end(), [&inNote](const NoteEvent& inOther) {
        return sameNote(inOther, inNote);
    });
}

bool overlapsSameProgramPitch(const NoteEvent& inA, const NoteEvent& inB)
{
    return inA.program == inB.program && inA.pitch == inB.pitch && inA.startTime < inB.endTime
           && inB.startTime < inA.endTime;
}

bool overlapsAny(const NoteEvent& inNote, const std::vector<NoteEvent>& inOthers)
{
    return std::any_of(inOthers.begin(), inOthers.end(), [&inNote](const NoteEvent& inOther) {
        return overlapsSameProgramPitch(inNote, inOther);
    });
}
} // namespace

bool RegionRetry::isValidInterval(const SourceInterval& inInterval, double inDuration, std::string* outError)
{
    const auto fail = [outError](const char* inMessage) {
        if (outError != nullptr) {
            *outError = inMessage;
        }
        return false;
    };

    if (!std::isfinite(inInterval.start) || !std::isfinite(inInterval.end)) {
        return fail("The selection times must be finite.");
    }

    if (!(inInterval.start >= 0.0) || !(inInterval.end > inInterval.start)) {
        return fail("The selection must start at or after zero and have a positive length.");
    }

    if (!std::isfinite(inDuration) || inDuration <= 0.0 || inInterval.end > inDuration) {
        return fail("The selection must end inside the loaded audio.");
    }

    return true;
}

RegionRetry::CropPlan RegionRetry::planCrop(const SourceInterval& inSelection,
                                            double inContextSeconds,
                                            double inSampleRate,
                                            int inTotalSamples)
{
    CropPlan plan;
    plan.selection = inSelection;

    if (!isValidInterval(inSelection, inTotalSamples / inSampleRate, &plan.error)) {
        return plan;
    }

    if (!std::isfinite(inContextSeconds) || inContextSeconds < 0.0) {
        plan.error = "The context length must be finite and non-negative.";
        return plan;
    }

    if (!std::isfinite(inSampleRate) || inSampleRate <= 0.0 || inTotalSamples <= 0) {
        plan.error = "The crop sample rate and sample count must be positive.";
        return plan;
    }

    const double duration = inTotalSamples / inSampleRate;

    plan.requestedContext.start = std::max(0.0, inSelection.start - inContextSeconds);
    plan.requestedContext.end = std::min(duration, inSelection.end + inContextSeconds);

    const int first = static_cast<int>(std::floor(plan.requestedContext.start * inSampleRate));
    const int last_exclusive = static_cast<int>(std::ceil(plan.requestedContext.end * inSampleRate));

    plan.firstSample = std::clamp(first, 0, inTotalSamples);
    plan.lastSampleExclusive = std::clamp(last_exclusive, plan.firstSample, inTotalSamples);
    plan.numSamples = plan.lastSampleExclusive - plan.firstSample;
    plan.sampleRate = inSampleRate;

    if (plan.numSamples <= 0) {
        plan.error = "The selection produced an empty audio crop.";
        return plan;
    }

    plan.originSeconds = plan.firstSample / inSampleRate;
    plan.effectiveContext = {plan.originSeconds, plan.lastSampleExclusive / inSampleRate};
    plan.valid = true;
    return plan;
}

bool RegionRetry::isEligibleForReplacement(const NoteEvent& inNote, const SourceInterval& inSelection)
{
    return inNote.startTime >= inSelection.start && inNote.startTime < inSelection.end
           && inNote.endTime <= inSelection.end;
}

bool RegionRetry::isValidNoteEvent(const NoteEvent& inNote)
{
    return std::isfinite(inNote.startTime) && std::isfinite(inNote.endTime) && std::isfinite(inNote.amplitude)
           && inNote.startTime >= 0.0 && inNote.endTime >= inNote.startTime && inNote.pitch >= MIN_MIDI_NOTE
           && inNote.pitch <= MAX_MIDI_NOTE && inNote.program >= 0 && inNote.program < NUM_INSTRUMENT_IDS
           && inNote.amplitude >= 0.0 && inNote.amplitude <= 1.0;
}

bool RegionRetry::areValidNoteEvents(const std::vector<NoteEvent>& inNotes, std::string* outError)
{
    if (inNotes.size() > MAX_RETRY_NOTES) {
        if (outError != nullptr) {
            *outError = "The candidate has an implausible number of notes.";
        }
        return false;
    }

    for (const NoteEvent& note: inNotes) {
        if (!isValidNoteEvent(note)) {
            if (outError != nullptr) {
                *outError = "The candidate contains a note with invalid times, pitch, program or amplitude.";
            }
            return false;
        }
    }

    return true;
}

std::vector<NoteEvent> RegionRetry::deriveMerged(const std::vector<NoteEvent>& inNotes)
{
    std::vector<NoteEvent> merged = inNotes;
    NoteEvent::mergeOverlappingNotesWithSamePitch(merged);
    return merged;
}

std::vector<RegionRetry::GroupChange> RegionRetry::makeGroupChanges(const std::vector<NoteEvent>& inRemoved,
                                                                    const std::vector<NoteEvent>& inInserted)
{
    std::map<int, GroupChange> changes;

    for (const NoteEvent& note: inRemoved) {
        changes[note.program].program = note.program;
        changes[note.program].removed += 1;
    }

    for (const NoteEvent& note: inInserted) {
        changes[note.program].program = note.program;
        changes[note.program].inserted += 1;
    }

    std::vector<GroupChange> result;
    result.reserve(changes.size());

    for (const auto& [program, change]: changes) {
        juce::ignoreUnused(program);
        result.push_back(change);
    }

    return result;
}

RegionRetry::Composition RegionRetry::compose(const std::vector<NoteEvent>& inBaseline,
                                              const std::vector<NoteEvent>& inCandidateSourceNotes,
                                              const SourceInterval& inSelection,
                                              const InstrumentPresetSettings::NoteRangeSettings& inRange,
                                              double inSourceDuration)
{
    Composition result;
    result.selection = inSelection;

    if (!isValidInterval(inSelection, inSourceDuration, &result.error)) {
        return result;
    }

    if (!areValidNoteEvents(inBaseline, &result.error)) {
        result.error = "The accepted transcription contains an invalid note; the retry was not applied.";
        return result;
    }

    for (const NoteEvent& note: inBaseline) {
        if (isEligibleForReplacement(note, inSelection)) {
            result.removedNotes.push_back(note);
        } else {
            result.protectedNotes.push_back(note);
        }
    }

    sortNotes(result.protectedNotes);
    sortNotes(result.removedNotes);

    if (!areValidNoteEvents(inCandidateSourceNotes, &result.error)) {
        result.groupChanges = makeGroupChanges({}, {});
        return result;
    }

    for (const NoteEvent& note: inCandidateSourceNotes) {
        if (isEligibleForReplacement(note, inSelection)) {
            result.insertedNotes.push_back(note);
        } else {
            result.contextOnlyNotes.push_back(note);
        }
    }

    sortNotes(result.insertedNotes);
    sortNotes(result.contextOnlyNotes);

    for (const NoteEvent& candidate: result.insertedNotes) {
        if (overlapsAny(candidate, result.protectedNotes)) {
            result.boundaryConflicts.push_back(candidate);
        }
    }

    result.proposedRawNotes = result.protectedNotes;
    result.proposedRawNotes.insert(
        result.proposedRawNotes.end(), result.insertedNotes.begin(), result.insertedNotes.end());
    sortNotes(result.proposedRawNotes);

    // The production derivation is merge-then-range. It runs on the derived proposal, not on the
    // raw vectors, because the merge can change what is actually played across the seam.
    const std::vector<NoteEvent> derived_protected = deriveMerged(result.protectedNotes);
    const std::vector<NoteEvent> derived_baseline = deriveMerged(inBaseline);
    const std::vector<NoteEvent> derived_proposal = deriveMerged(result.proposedRawNotes);

    bool seam = false;

    for (const NoteEvent& derived: derived_baseline) {
        if (!containsExact(derived_protected, derived) && overlapsAny(derived, result.protectedNotes)) {
            seam = true;
            break;
        }
    }

    if (!seam) {
        for (const NoteEvent& protected_derived: derived_protected) {
            if (!containsExact(derived_proposal, protected_derived)) {
                seam = true;
                break;
            }
        }
    }

    const NoteRangeFilter::NoteRangeResult filtered = NoteRangeFilter::apply(derived_proposal, inRange);
    result.derivedNotes = filtered.notes;
    result.derivedExcludedCount = filtered.excludedCount;

    result.groupChanges = makeGroupChanges(result.removedNotes, result.insertedNotes);
    result.requiresEmptyRemovalConfirmation = result.insertedNotes.empty() && !result.removedNotes.empty();

    if (!result.boundaryConflicts.empty()) {
        result.error = "The candidate overlaps notes that the selection protects at its boundary.";
        return result;
    }

    if (seam) {
        result.error = "Replacing this passage would merge edge notes and alter protected material. "
                       "Widen the selection to include the whole note.";
        return result;
    }

    result.valid = true;
    return result;
}

void RegionRetry::History::reset(std::vector<NoteEvent> inOriginalNotes)
{
    mOriginal = std::move(inOriginalNotes);
    mWorking = mOriginal;
    mUndo.reset();
    mRevision = 0;
}

void RegionRetry::History::restore(std::vector<NoteEvent> inOriginalNotes,
                                   std::vector<NoteEvent> inWorkingNotes,
                                   std::optional<UndoSnapshot> inUndo,
                                   std::uint64_t inRevision)
{
    mOriginal = std::move(inOriginalNotes);
    mWorking = std::move(inWorkingNotes);
    mUndo = std::move(inUndo);
    mRevision = inRevision;
}

void RegionRetry::History::commitAccepted(std::vector<NoteEvent> inWorkingNotes)
{
    mUndo = UndoSnapshot {mWorking, mRevision};
    mWorking = std::move(inWorkingNotes);
    mRevision += 1;
}

bool RegionRetry::History::undo()
{
    if (!mUndo.has_value()) {
        return false;
    }

    mWorking = mUndo->notes;
    mUndo.reset();
    mRevision += 1;
    return true;
}

void RegionRetry::History::clear()
{
    mOriginal.clear();
    mWorking.clear();
    mUndo.reset();
    mRevision = 0;
}
