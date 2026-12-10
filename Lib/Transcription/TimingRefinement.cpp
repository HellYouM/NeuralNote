#include "TimingRefinement.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace
{
constexpr double ENVELOPE_FRAME_SECONDS = 0.003;
constexpr double RISE_FRACTION = 0.5;
constexpr double MIN_ABSOLUTE_RISE = 0.01;
constexpr double MIN_CORRECTION_SECONDS = 0.005;
constexpr double AMBIGUITY_RATIO = 0.85;
constexpr double MIN_DURATION_SECONDS = 0.001;
constexpr double EPS = 1e-9;

/**
 * Centred moving average of |x| over one short frame, prefix-summed so a crop of a few million
 * samples costs one pass. The window is [i - half, i + half), so for a hard attack the envelope
 * crosses half its height exactly at the attack sample.
 */
std::vector<double> makeEnvelope(const float* inSamples, int inNumSamples, int inFrame)
{
    const int half = inFrame / 2;

    std::vector<double> prefix(static_cast<std::size_t>(inNumSamples) + 1, 0.0);

    for (int i = 0; i < inNumSamples; ++i) {
        prefix[static_cast<std::size_t>(i) + 1] = prefix[static_cast<std::size_t>(i)] + std::abs(static_cast<double>(inSamples[i]));
    }

    std::vector<double> envelope(static_cast<std::size_t>(inNumSamples), 0.0);

    for (int i = 0; i < inNumSamples; ++i) {
        const int lo = std::max(0, i - half);
        const int hi = std::min(inNumSamples, i + half + 1);
        const double sum = prefix[static_cast<std::size_t>(hi)] - prefix[static_cast<std::size_t>(lo)];
        envelope[static_cast<std::size_t>(i)] = sum / static_cast<double>(hi - lo);
    }

    return envelope;
}

/**
 * The lower/upper time a note's onset may move to: the selection edges, the search radius, the
 * note's own release, and the previous/next same-program, same-pitch note. Keeping the moved
 * onset inside that last pair is what stops a correction from merging two repeated attacks.
 */
struct OnsetBounds {
    bool valid = false;
    double lower = 0.0;
    double upper = 0.0; // exclusive
};

OnsetBounds onsetBounds(std::size_t inIndex,
                        const std::vector<NoteEvent>& inNotes,
                        const RegionRetry::SourceInterval& inSelection,
                        double inMaxDisplacement)
{
    const NoteEvent& note = inNotes[inIndex];
    const double start = note.startTime;

    OnsetBounds bounds;
    bounds.lower = std::max(inSelection.start, start - inMaxDisplacement);
    bounds.upper = std::min({inSelection.end, note.endTime - MIN_DURATION_SECONDS, start + inMaxDisplacement});

    for (std::size_t other = 0; other < inNotes.size(); ++other) {
        if (other == inIndex) {
            continue;
        }

        const NoteEvent& neighbour = inNotes[other];

        if (neighbour.pitch != note.pitch || neighbour.program != note.program) {
            continue;
        }

        // A note ending at or before this one's onset bounds the move from below.
        if (neighbour.endTime <= start + EPS) {
            bounds.lower = std::max(bounds.lower, neighbour.endTime);
        }

        // A note starting strict after this one bounds it from above.
        if (neighbour.startTime > start + EPS) {
            bounds.upper = std::min(bounds.upper, neighbour.startTime);
        }
    }

    bounds.lower = std::max(bounds.lower, 0.0);
    bounds.valid = bounds.lower < bounds.upper;
    return bounds;
}
} // namespace

bool TimingRefinement::areValidParameters(const Parameters& inParameters, std::string* outError)
{
    const auto fail = [outError](const char* inMessage) {
        if (outError != nullptr) {
            *outError = inMessage;
        }
        return false;
    };

    if (!std::isfinite(inParameters.maxDisplacementSeconds)) {
        return fail("The maximum displacement is not a number.");
    }

    if (inParameters.maxDisplacementSeconds < MIN_MAX_DISPLACEMENT_SECONDS
        || inParameters.maxDisplacementSeconds > MAX_ALLOWED_MAX_DISPLACEMENT_SECONDS) {
        return fail("The maximum displacement is out of the allowed range.");
    }

    if (!std::isfinite(inParameters.minConfidence)) {
        return fail("The minimum confidence is not a number.");
    }

    if (inParameters.minConfidence < MIN_ALLOWED_MIN_CONFIDENCE
        || inParameters.minConfidence > MAX_ALLOWED_MIN_CONFIDENCE) {
        return fail("The minimum confidence is out of the allowed range.");
    }

    if (outError != nullptr) {
        outError->clear();
    }

    return true;
}

bool TimingRefinement::isEligible(const NoteEvent& inNote, const RegionRetry::SourceInterval& inSelection)
{
    return inNote.startTime >= inSelection.start && inNote.startTime < inSelection.end
        && inNote.endTime <= inSelection.end;
}

TimingRefinement::Proposal TimingRefinement::refine(const float* inSamples,
                                                    int inNumSamples,
                                                    double inSampleRate,
                                                    const RegionRetry::SourceInterval& inSelection,
                                                    const std::vector<NoteEvent>& inBaselineNotes,
                                                    const Parameters& inParameters,
                                                    double inOriginSeconds)
{
    Proposal proposal;
    proposal.parameters = inParameters;

    if (!areValidParameters(inParameters, &proposal.error)) {
        return proposal;
    }

    if (!inParameters.enabled) {
        proposal.error = "Timing refinement is disabled.";
        return proposal;
    }

    if (inSamples == nullptr || inNumSamples <= 0 || !std::isfinite(inSampleRate) || inSampleRate <= 0.0) {
        proposal.error = "There is no analysis audio for the timing refinement.";
        return proposal;
    }

    std::string notes_error;

    if (!RegionRetry::areValidCropLocalNoteEvents(inBaselineNotes, inOriginSeconds, &notes_error)) {
        proposal.error = notes_error.empty() ? "The baseline notes are not valid." : notes_error;
        return proposal;
    }

    const int frame = std::max(1, static_cast<int>(std::lround(ENVELOPE_FRAME_SECONDS * inSampleRate)));
    const int edge = std::max(1, frame / 2);

    const std::vector<double> envelope = makeEnvelope(inSamples, inNumSamples, frame);

    proposal.notes = inBaselineNotes;
    proposal.changes.reserve(inBaselineNotes.size());

    for (std::size_t index = 0; index < inBaselineNotes.size(); ++index) {
        const NoteEvent& note = inBaselineNotes[index];

        if (!isEligible(note, inSelection)) {
            continue;
        }

        ++proposal.eligibleCount;

        const OnsetBounds bounds =
            onsetBounds(index, inBaselineNotes, inSelection, inParameters.maxDisplacementSeconds);

        if (!bounds.valid) {
            ++proposal.abstainedCount;
            continue;
        }

        const int lo = std::max(0, static_cast<int>(std::ceil(bounds.lower * inSampleRate)));
        const int hi = std::min(inNumSamples - 1, static_cast<int>(std::floor(bounds.upper * inSampleRate)));

        if (hi <= lo || hi - lo < 2 * edge) {
            ++proposal.abstainedCount;
            continue;
        }

        double peak = 0.0;
        double base = std::numeric_limits<double>::max();

        for (int i = lo; i <= hi; ++i) {
            const double value = envelope[static_cast<std::size_t>(i)];
            peak = std::max(peak, value);
            base = std::min(base, value);
        }

        if (!(base < peak) || peak - base < MIN_ABSOLUTE_RISE) {
            ++proposal.abstainedCount;
            continue;
        }

        const double confidence = (peak - base) / (peak + base + EPS);

        if (confidence < inParameters.minConfidence) {
            ++proposal.abstainedCount;
            continue;
        }

        const double threshold = base + RISE_FRACTION * (peak - base);

        int first_cross = -1;

        for (int i = lo; i <= hi; ++i) {
            if (envelope[static_cast<std::size_t>(i)] >= threshold) {
                first_cross = i;
                break;
            }
        }

        if (first_cross < 0 || first_cross - lo < edge || hi - first_cross < edge) {
            ++proposal.abstainedCount;
            continue;
        }

        // A second attack of comparable height after the envelope falls back makes the first one
        // ambiguous. A sustained tone stays above the threshold, so it is not mistaken for a repeat.
        bool ambiguous = false;
        bool below = false;

        for (int i = first_cross + 1; i <= hi; ++i) {
            const double value = envelope[static_cast<std::size_t>(i)];

            if (value < threshold) {
                below = true;
                continue;
            }

            if (!below) {
                continue;
            }

            double second_peak = value;

            for (int j = i; j <= hi && envelope[static_cast<std::size_t>(j)] >= threshold; ++j) {
                second_peak = std::max(second_peak, envelope[static_cast<std::size_t>(j)]);
            }

            ambiguous = second_peak >= AMBIGUITY_RATIO * peak;
            break;
        }

        if (ambiguous) {
            ++proposal.abstainedCount;
            continue;
        }

        const double new_onset = static_cast<double>(first_cross) / inSampleRate;

        if (new_onset >= note.endTime - MIN_DURATION_SECONDS || new_onset < 0.0) {
            ++proposal.abstainedCount;
            continue;
        }

        if (std::abs(new_onset - note.startTime) < MIN_CORRECTION_SECONDS) {
            // Already close enough: leaving it exactly unchanged avoids jitter.
            continue;
        }

        Change change;
        change.oldOnset = note.startTime;
        change.newOnset = new_onset;
        change.pitch = note.pitch;
        change.program = note.program;

        proposal.notes[index].startTime = new_onset;
        proposal.changes.push_back(change);
    }

    proposal.changedCount = proposal.changes.size();
    proposal.valid = true;
    return proposal;
}
