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

bool RegionRetry::areValidCropLocalNoteEvents(const std::vector<NoteEvent>& inNotes,
                                              double inOriginSeconds,
                                              std::string* outError)
{
    const double origin = std::isfinite(inOriginSeconds) ? std::max(0.0, inOriginSeconds) : 0.0;

    if (inNotes.size() > MAX_RETRY_NOTES) {
        if (outError != nullptr) {
            *outError = "The candidate has an implausible number of notes.";
        }
        return false;
    }

    for (const NoteEvent& note: inNotes) {
        bool valid = false;

        if (std::isfinite(note.startTime) && std::isfinite(note.endTime) && std::isfinite(note.amplitude)) {
            if (note.startTime >= 0.0) {
                valid = note.endTime >= note.startTime;
                // A sustained note crossing the crop origin starts before the crop's local zero,
                // but it must still sound inside the analysis audio and never before source time
                // zero, so the explicit single offset back to source time stays valid.
            } else if (note.startTime >= -origin) {
                valid = note.endTime > 0.0;
            }
        }

        if (!valid || note.pitch < MIN_MIDI_NOTE || note.pitch > MAX_MIDI_NOTE || note.program < 0
            || note.program >= NUM_INSTRUMENT_IDS || note.amplitude < 0.0 || note.amplitude > 1.0) {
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

std::optional<RegionRetry::ReplacementScope> RegionRetry::ReplacementScope::selected(
    std::vector<msl::InstrumentGroup> inGroups, std::string* outError)
{
    auto fail = [outError](const char* inMessage) {
        if (outError != nullptr) {
            *outError = inMessage;
        }
        return std::optional<ReplacementScope> {};
    };

    if (inGroups.empty()) {
        return fail("The replacement scope needs at least one instrument group.");
    }

    const std::span<const msl::InstrumentGroup> known = msl::allInstrumentGroups();

    for (const msl::InstrumentGroup group: inGroups) {
        const bool is_known = std::find(known.begin(), known.end(), group) != known.end();

        if (!is_known) {
            return fail("The replacement scope contains an unknown instrument group.");
        }
    }

    std::sort(inGroups.begin(), inGroups.end());
    inGroups.erase(std::unique(inGroups.begin(), inGroups.end()), inGroups.end());

    ReplacementScope scope;
    scope.mode = Mode::SelectedInstruments;
    scope.groups = std::move(inGroups);
    return scope;
}

bool RegionRetry::toggleReplacementGroup(std::vector<msl::InstrumentGroup>& ioGroups,
                                         msl::InstrumentGroup inGroup)
{
    const auto where = std::find(ioGroups.begin(), ioGroups.end(), inGroup);

    if (where != ioGroups.end()) {
        if (ioGroups.size() == 1) {
            return false;
        }

        ioGroups.erase(where);
        return true;
    }

    ioGroups.push_back(inGroup);
    std::sort(ioGroups.begin(), ioGroups.end());
    return true;
}

bool RegionRetry::ReplacementScope::containsProgram(int inProgram) const
{
    if (mode == Mode::AllInstruments) {
        return true;
    }

    const std::optional<msl::InstrumentGroup> group = msl::instrumentGroupFor(inProgram);

    if (!group.has_value()) {
        return false;
    }

    return std::find(groups.begin(), groups.end(), *group) != groups.end();
}

namespace
{
/** Named-group reports over the composed transaction; unnamed programs have no entry. */
std::vector<RegionRetry::ScopeGroupReport> makeScopeGroupReports(
    const RegionRetry::ReplacementScope& inScope,
    const std::vector<NoteEvent>& inBaseline,
    const RegionRetry::SourceInterval& inSelection,
    const std::vector<NoteEvent>& inRemoved,
    const std::vector<NoteEvent>& inInserted,
    const std::vector<NoteEvent>& inIgnored)
{
    std::map<msl::InstrumentGroup, RegionRetry::ScopeGroupReport> reports;

    auto reportFor = [&reports](const msl::InstrumentGroup inGroup) -> RegionRetry::ScopeGroupReport& {
        return reports[inGroup];
    };

    for (const NoteEvent& note: inBaseline) {
        if (RegionRetry::isEligibleForReplacement(note, inSelection)) {
            const std::optional<msl::InstrumentGroup> group = msl::instrumentGroupFor(note.program);

            if (group.has_value()) {
                reportFor(*group).replaceableCount += 1;
            }
        }
    }

    for (const NoteEvent& note: inRemoved) {
        if (const std::optional<msl::InstrumentGroup> group = msl::instrumentGroupFor(note.program);
            group.has_value()) {
            reportFor(*group).removedCount += 1;
        }
    }

    for (const NoteEvent& note: inInserted) {
        if (const std::optional<msl::InstrumentGroup> group = msl::instrumentGroupFor(note.program);
            group.has_value()) {
            reportFor(*group).insertedCount += 1;
        }
    }

    for (const NoteEvent& note: inIgnored) {
        if (const std::optional<msl::InstrumentGroup> group = msl::instrumentGroupFor(note.program);
            group.has_value()) {
            reportFor(*group).ignoredCandidateCount += 1;
        }
    }

    if (inScope.mode == RegionRetry::ReplacementScope::Mode::SelectedInstruments) {
        for (const msl::InstrumentGroup group: inScope.groups) {
            reportFor(group);
        }
    }

    std::vector<RegionRetry::ScopeGroupReport> result;
    result.reserve(reports.size());

    for (auto& [group, report]: reports) {
        report.group = group;
        report.wouldEmpty = report.removedCount > 0 && report.insertedCount == 0;
        report.zeroResult = report.removedCount == 0 && report.insertedCount == 0;
        result.push_back(report);
    }

    return result;
}

bool scopedEmptyRemovalRequired(const std::vector<NoteEvent>& inRemoved,
                                const std::vector<NoteEvent>& inInserted,
                                const std::vector<msl::InstrumentGroup>& inGroups)
{
    for (const msl::InstrumentGroup group: inGroups) {
        const auto removed = static_cast<std::size_t>(std::count_if(inRemoved.begin(), inRemoved.end(),
                                                    [group](const NoteEvent& inNote) {
                                                        return msl::instrumentGroupFor(inNote.program)
                                                               == group;
                                                    }));
        const auto inserted = static_cast<std::size_t>(std::count_if(inInserted.begin(), inInserted.end(),
                                                     [group](const NoteEvent& inNote) {
                                                         return msl::instrumentGroupFor(inNote.program)
                                                                == group;
                                                     }));

        if (removed > 0 && inserted == 0) {
            return true;
        }
    }

    return false;
}
} // namespace

RegionRetry::Composition RegionRetry::compose(const std::vector<NoteEvent>& inBaseline,
                                              const std::vector<NoteEvent>& inCandidateSourceNotes,
                                              const SourceInterval& inSelection,
                                              const InstrumentPresetSettings::NoteRangeSettings& inRange,
                                              double inSourceDuration,
                                              const ReplacementScope& inScope)
{
    Composition result;
    result.selection = inSelection;
    result.scope = inScope;

    if (!isValidInterval(inSelection, inSourceDuration, &result.error)) {
        return result;
    }

    if (!areValidNoteEvents(inBaseline, &result.error)) {
        result.error = "The accepted transcription contains an invalid note; the retry was not applied.";
        return result;
    }

    // An eligible baseline note outside the replacement scope is protected whole, exactly like a
    // boundary note, so the seam guards below preserve it byte for byte.
    for (const NoteEvent& note: inBaseline) {
        if (isEligibleForReplacement(note, inSelection) && inScope.containsProgram(note.program)) {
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
        if (!isEligibleForReplacement(note, inSelection)) {
            result.contextOnlyNotes.push_back(note);
        } else if (inScope.containsProgram(note.program)) {
            result.insertedNotes.push_back(note);
        } else {
            result.ignoredByScopeNotes.push_back(note);
        }
    }

    sortNotes(result.insertedNotes);
    sortNotes(result.contextOnlyNotes);
    sortNotes(result.ignoredByScopeNotes);

    result.scopeGroupReports = makeScopeGroupReports(inScope,
                                                     inBaseline,
                                                     inSelection,
                                                     result.removedNotes,
                                                     result.insertedNotes,
                                                     result.ignoredByScopeNotes);

    // Selected mode replaces per group: one selected instrument can be emptied while another keeps
    // its material, and that destructive outcome needs its own confirmation. AllInstruments mode
    // keeps the historic whole-selection rule.
    result.requiresEmptyRemovalConfirmation =
        inScope.mode == ReplacementScope::Mode::SelectedInstruments
            ? scopedEmptyRemovalRequired(result.removedNotes, result.insertedNotes, inScope.groups)
            : result.insertedNotes.empty() && !result.removedNotes.empty();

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
