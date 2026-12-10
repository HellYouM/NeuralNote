#ifndef NN_REGIONRETRY_H
#define NN_REGIONRETRY_H

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "InstrumentPresetSettings.h"
#include "NoteEvent.h"

/**
 * Pure rules for a selected-passage retry: source-time validation, sample-accurate crop mapping
 * and the boundary-owning replacement of the accepted notes by one candidate.
 *
 * Nothing here runs inference, touches the audio buffers or knows about the UI. Everything is a
 * function of its arguments, and every returned vector is deterministically ordered, so the tests
 * can state the composition rule exactly and the manager can run the same code it was tested with.
 *
 * Notes are source-relative throughout. A crop-local note is converted exactly once:
 * sourceTime = cropLocalTime + effectiveOrigin, with the effective sample origin and never the
 * requested context start.
 */
namespace RegionRetry
{
inline constexpr double DEFAULT_CONTEXT_SECONDS = 5.0;
inline constexpr std::size_t MAX_RETRY_NOTES = 2'000'000;

struct SourceInterval {
    double start = 0.0;
    double end = 0.0;

    bool operator==(const SourceInterval&) const = default;
};

/** A half-open source interval with finite bounds and 0 <= start < end <= duration. */
bool isValidInterval(const SourceInterval& inInterval, double inDuration, std::string* outError = nullptr);

/**
 * The sample crop an inference job reads for a selection.
 *
 * `requestedContext` is the selection widened by the requested context and clamped to the audio;
 * `effectiveContext` is the same region after floor/ceil sample rounding and is what the
 * inference actually sees. Candidate note times are offset by `originSeconds`, not by
 * `requestedContext.start`, so rounding cannot drift the result.
 */
struct CropPlan {
    bool valid = false;
    std::string error;

    SourceInterval selection;
    SourceInterval requestedContext;
    SourceInterval effectiveContext;

    int firstSample = 0;
    int lastSampleExclusive = 0;
    int numSamples = 0;
    double sampleRate = 0.0;
    double originSeconds = 0.0;
};

CropPlan planCrop(const SourceInterval& inSelection,
                  double inContextSeconds,
                  double inSampleRate,
                  int inTotalSamples);

/**
 * A candidate note is eligible under the conservative containment rule: it starts at or after the
 * selection start, starts before the selection end, and ends at or before the selection end. Notes
 * that cross either edge stay protected / diagnostic in full.
 */
bool isEligibleForReplacement(const NoteEvent& inNote, const SourceInterval& inSelection);

/** Finite times, ordered duration, valid pitch/program and an amplitude in [0, 1]. */
bool isValidNoteEvent(const NoteEvent& inNote);

/** @return false with a short reason for the first invalid note in a list. */
bool areValidNoteEvents(const std::vector<NoteEvent>& inNotes, std::string* outError = nullptr);

/**
 * The crop-local counterpart for the lists a retry pipeline keeps in crop-local time.
 *
 * A sustained baseline note may cross the crop origin, so its local start is negative while it
 * still sounds inside the analysis audio. Such a note is valid when it stays inside the analysis
 * audio (`start < 0 < end`) and never reaches before source time zero (`start >= -originSeconds`,
 * so the exact single offset back to source time yields a note at or after zero). Everything else
 * matches areValidNoteEvents. An `originSeconds` of 0 makes this the strict source rule.
 */
bool areValidCropLocalNoteEvents(const std::vector<NoteEvent>& inNotes,
                                 double inOriginSeconds,
                                 std::string* outError = nullptr);

/** Sorts and merges same-program, same-pitch overlaps, the production derivation step. */
std::vector<NoteEvent> deriveMerged(const std::vector<NoteEvent>& inNotes);

/**
 * Which notes a retry may replace. AllInstruments keeps the single-shot behavior of every prior
 * phase; SelectedInstruments replaces only notes whose program belongs to one of the given named
 * groups and protects everything else exactly as if it were at the selection boundary.
 *
 * A program that maps to no named group is out of scope in SelectedInstruments mode, and a scope
 * value that is not one of msl::allInstrumentGroups() is rejected by selected().
 */
struct ReplacementScope {
    enum class Mode { AllInstruments, SelectedInstruments };

    Mode mode = Mode::AllInstruments;

    /** Sorted, deduplicated named groups; meaningful only in SelectedInstruments mode. */
    std::vector<msl::InstrumentGroup> groups;

    /** Builds the SelectedInstruments scope, or std::nullopt with a reason when empty or unknown. */
    static std::optional<ReplacementScope> selected(std::vector<msl::InstrumentGroup> inGroups,
                                                    std::string* outError = nullptr);

    bool containsProgram(int inProgram) const;

    bool operator==(const ReplacementScope&) const = default;
};

/**
 * Toggles one conditioning group in a replacement subset, keeping the subset non-empty.
 *
 * Removing the final group is refused: an empty vector is the AllInstruments default, so silently
 * clearing it would broaden a narrow replacement into every note in the passage. The explicit
 * "All notes" choice is the only clearing path.
 *
 * @return true when the selection changed.
 */
bool toggleReplacementGroup(std::vector<msl::InstrumentGroup>& ioGroups, msl::InstrumentGroup inGroup);

struct GroupChange {
    int program = 0;
    std::size_t removed = 0;
    std::size_t inserted = 0;
};

/** Per-group outcome of a scoped composition, keyed by named instrument group. */
struct ScopeGroupReport {
    msl::InstrumentGroup group = {};
    // Baseline notes of this group inside the selection that plain eligibility would replace.
    std::size_t replaceableCount = 0;
    std::size_t removedCount = 0;
    std::size_t insertedCount = 0;
    // Candidate notes of this group that stayed out of the proposal because of the scope.
    std::size_t ignoredCandidateCount = 0;
    // Every replaceable baseline note of the group removed and none inserted for it.
    bool wouldEmpty = false;
    // Nothing was removed or inserted for the group at all.
    bool zeroResult = false;
};

struct Composition {
    bool valid = false;
    bool requiresEmptyRemovalConfirmation = false;
    std::string error;

    SourceInterval selection;
    ReplacementScope scope;

    // Raw baseline split by ownership. Out-of-scope baseline notes are protected in full.
    std::vector<NoteEvent> protectedNotes;
    std::vector<NoteEvent> removedNotes;

    // Raw candidate split by ownership; contextOnlyNotes and ignoredByScopeNotes never enter
    // the proposal. contextOnlyNotes keeps the boundary-diagnostic meaning of every phase;
    // ignoredByScopeNotes collects eligible candidate notes the scope excludes.
    std::vector<NoteEvent> insertedNotes;
    std::vector<NoteEvent> contextOnlyNotes;
    std::vector<NoteEvent> ignoredByScopeNotes;

    // Inserted notes overlapping a protected baseline note of the same program and pitch.
    std::vector<NoteEvent> boundaryConflicts;

    // Protected baseline notes + eligible candidate notes, sorted.
    std::vector<NoteEvent> proposedRawNotes;

    // The production derivation (merge, then range) of proposedRawNotes.
    std::vector<NoteEvent> derivedNotes;
    std::size_t derivedExcludedCount = 0;

    std::vector<GroupChange> groupChanges;

    // Reports cover named groups in the replaceable baseline, removed, inserted or ignored notes,
    // including out-of-scope groups. SelectedInstruments also includes selected groups with no
    // matching notes. Unnamed groups have no entry.
    std::vector<ScopeGroupReport> scopeGroupReports;
};

/**
 * Composes the transaction for one candidate.
 *
 * Protected notes keep their exact values and order; eligible in-scope baseline notes are removed;
 * eligible in-scope candidate notes are inserted; everything is sorted with NoteEvent::sortEvents.
 * A candidate crossing either edge is retained only as a diagnostic (`contextOnlyNotes`), and an
 * eligible candidate outside the replacement scope is likewise diagnostic-only
 * (`ignoredByScopeNotes`). Baseline notes outside the scope are protected exactly like boundary
 * notes and the seam guards apply to them unchanged.
 *
 * In SelectedInstruments mode the empty-removal confirmation is per selected group: the
 * composition requires it when any selected group would be emptied without insertion. In
 * AllInstruments mode the historic whole-selection rule applies. The composition is invalid when a
 * candidate note is malformed, when an inserted note collides with a protected same-program,
 * same-pitch note, or when the production merge would alter protected material across the seam.
 * Even an invalid composition carries the vectors needed to explain why.
 */
Composition compose(const std::vector<NoteEvent>& inBaseline,
                    const std::vector<NoteEvent>& inCandidateSourceNotes,
                    const SourceInterval& inSelection,
                    const InstrumentPresetSettings::NoteRangeSettings& inRange,
                    double inSourceDuration,
                    const ReplacementScope& inScope = {});

/** Per-program removed/inserted counts, ascending by program. */
std::vector<GroupChange> makeGroupChanges(const std::vector<NoteEvent>& inRemoved,
                                          const std::vector<NoteEvent>& inInserted);

/** Bounded snapshot of one accepted-result vector for the undo level. */
struct UndoSnapshot {
    std::vector<NoteEvent> notes;
    std::uint64_t revision = 0;
};

/**
 * Original / working / one-level-undo ownership and revision guards, without any manager or UI
 * dependency. The manager drives this; the tests drive the same object.
 */
class History
{
public:
    /** A fresh full transcription: original and working are the same vector. */
    void reset(std::vector<NoteEvent> inOriginalNotes);

    /**
     * Restores a saved session. An old session without retry metadata has its saved notes as both
     * original and working; a new one can carry a different original and an optional undo level.
     */
    void restore(std::vector<NoteEvent> inOriginalNotes,
                 std::vector<NoteEvent> inWorkingNotes,
                 std::optional<UndoSnapshot> inUndo,
                 std::uint64_t inRevision);

    const std::vector<NoteEvent>& getOriginal() const { return mOriginal; }
    const std::vector<NoteEvent>& getWorking() const { return mWorking; }
    std::uint64_t getRevision() const { return mRevision; }
    bool canUndo() const { return mUndo.has_value(); }
    const std::optional<UndoSnapshot>& getUndo() const { return mUndo; }

    /** Commits an already-validated proposal, replacing the one-level undo snapshot. */
    void commitAccepted(std::vector<NoteEvent> inWorkingNotes);

    /** Restores the undo level and drops it. @return false when there is nothing to undo. */
    bool undo();

    void clear();

private:
    std::vector<NoteEvent> mOriginal;
    std::vector<NoteEvent> mWorking;
    std::optional<UndoSnapshot> mUndo;
    std::uint64_t mRevision = 0;
};
} // namespace RegionRetry

#endif // NN_REGIONRETRY_H
