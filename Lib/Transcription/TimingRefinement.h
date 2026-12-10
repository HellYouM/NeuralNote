#ifndef NN_TIMINGREFINEMENT_H
#define NN_TIMINGREFINEMENT_H

#include <cstddef>
#include <string>
#include <vector>

#include "NoteEvent.h"
#include "RegionRetry.h"

/**
 * Bounded, conservative onset correction for the accepted notes of one selection, from a
 * crop-local analysis buffer.
 *
 * This is the second operation behind the selected-passage transaction, after the model retry: it
 * never runs inference. It reads the same downsampled crop the retry would analyse, looks for
 * where each eligible note's attack actually is, and moves an onset only when the local evidence
 * is clear, bounded and unambiguous. Everything it declines to move is left byte-identical.
 *
 * Rules, all deliberate:
 *   - Off by default. `Parameters::enabled` is false out of the box, so a recalled profile can
 *     never switch it on by itself.
 *   - Onsets only, release fixed. Extending or trimming a release is not implemented: without
 *     real-audio evidence a deterministic rule cannot tell an intended note-off from a decay or a
 *     reverb tail, and guessing there would damage the arrangement. Repeated-attack splitting is
 *     deferred for the same reason.
 *   - The displacement is bounded by `Parameters::maxDisplacementSeconds`, hard-capped here. A
 *     note whose true attack lies outside the search window is left alone rather than moved to the
 *     window edge.
 *   - A moved onset is confined between the previous and next same-program, same-pitch note, so a
 *     correction cannot merge two repeated attacks or otherwise change the note count.
 *   - No evidence, a flat window, a second equally strong attack, or a crossing pressed against a
 *     search-window edge is an explicit abstention: the note is returned unchanged.
 *
 * Pure and deterministic: no JUCE, no threads, no global state. Times are in the same coordinate
 * system as `inBaselineNotes`, and the returned notes are that list with eligible onsets moved.
 */
namespace TimingRefinement
{
inline constexpr int CURRENT_ALGORITHM_VERSION = 1;

inline constexpr double DEFAULT_MAX_DISPLACEMENT_SECONDS = 0.100;
inline constexpr double MIN_MAX_DISPLACEMENT_SECONDS = 0.005;
inline constexpr double MAX_ALLOWED_MAX_DISPLACEMENT_SECONDS = 0.500;

inline constexpr double DEFAULT_MIN_CONFIDENCE = 0.30;
inline constexpr double MIN_ALLOWED_MIN_CONFIDENCE = 0.0;
inline constexpr double MAX_ALLOWED_MIN_CONFIDENCE = 1.0;

struct Parameters {
    bool enabled = false;
    double maxDisplacementSeconds = DEFAULT_MAX_DISPLACEMENT_SECONDS;
    double minConfidence = DEFAULT_MIN_CONFIDENCE;
};

/** Finite fields, displacement inside [MIN, MAX], confidence inside [0, 1]. */
bool areValidParameters(const Parameters& inParameters, std::string* outError = nullptr);

/** One eligible note whose onset moved, in source-local time. */
struct Change {
    double oldOnset = 0.0;
    double newOnset = 0.0;
    int pitch = 0;
    int program = 0;
};

/** Why an eligible note ends up unchanged is aggregated only as `abstainedCount`: the reasons are
    deliberately not carried per note, to keep the proposal and the state it feeds small. */

inline constexpr std::size_t MAX_REPORTED_CHANGES = 100'000;

struct Proposal {
    bool valid = false;
    std::string error;

    // The baseline list with eligible onsets moved; identical to the input when nothing changed.
    std::vector<NoteEvent> notes;

    // Exactly the notes whose onset moved, ascending, in the same order as `notes`.
    std::vector<Change> changes;

    std::size_t eligibleCount = 0;
    std::size_t changedCount = 0;
    std::size_t abstainedCount = 0;

    int algorithmVersion = CURRENT_ALGORITHM_VERSION;
    Parameters parameters;
};

/** True when `inNote` lies at or after the selection start and wholly inside its end. */
bool isEligible(const NoteEvent& inNote, const RegionRetry::SourceInterval& inSelection);

/**
 * Refines the eligible onsets of `inBaselineNotes` against the crop-local analysis buffer.
 *
 * `inSelection` and `inBaselineNotes` are in the same (crop-local) coordinate system as the
 * returned notes; the caller offsets the result to source time exactly once, as it does for a
 * retry. `inSamples` is mono, `inNumSamples` its length and `inSampleRate` the rate it was taken
 * at (the transcription rate). The baseline may contain a sustained note crossing the crop origin;
 * such context notes start before local zero and may reach `inOriginSeconds` back, i.e. to source
 * zero (the default of 0.0 accepts none). Notes crossing the origin are context only: eligibility
 * keeps requiring a start at or after the selection start, so their onsets are never moved. The
 * function is a total function: anything that cannot be decided confidently is returned unchanged
 * and counted as an abstention.
 */
Proposal refine(const float* inSamples,
                int inNumSamples,
                double inSampleRate,
                const RegionRetry::SourceInterval& inSelection,
                const std::vector<NoteEvent>& inBaselineNotes,
                const Parameters& inParameters,
                double inOriginSeconds = 0.0);
} // namespace TimingRefinement

#endif // NN_TIMINGREFINEMENT_H
