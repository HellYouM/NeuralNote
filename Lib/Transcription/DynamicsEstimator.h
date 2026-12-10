//
// Created by Damien Ronssin on 18.10.26.
//

#ifndef NN_DYNAMICSESTIMATOR_H
#define NN_DYNAMICSESTIMATOR_H

#include <cstddef>
#include <span>
#include <string>
#include <vector>

#include "NoteEvent.h"
#include "RegionRetry.h"

/**
 * Optional audio-derived dynamics, as relative evidence and never as recovered performance
 * intensity.
 *
 * Pure and deterministic: everything is a function of the audio view, the accepted notes, the
 * selection and the settings. No inference, no I/O, no hidden state. The manager runs the same code
 * the tests drive.
 *
 * Evidence is the RMS of a fixed attack-and-early-body window of each note, read from a mono view
 * whose sample rate and source origin are declared. Overlapping notes are clustered; a cluster of
 * one melodic instrument shares a single measurement, a cluster spanning more than one instrument
 * is unsupported and abstains. Drums never carry melodic evidence. Each instrument's cluster
 * features are normalized against the whole accepted arrangement's clusters for that instrument, so
 * moving the selection does not redefine the statistics.
 *
 * The output amplitude blends the estimate with the captured pre-operation amplitude:
 * candidate = baseline + strength * (estimate - baseline). Strength zero is an exact identity. The
 * estimate maps a cluster's normalized position onto [minVelocity, maxVelocity], and every
 * estimated sounding note is kept at a velocity of at least 1 so it cannot become a note-off.
 */
namespace DynamicsEstimator
{
inline constexpr int ESTIMATOR_VERSION = 1;

// Provisional until real-audio validation: a short window that sees the attack and early body of a
// note, which is where playing intensity shows up most.
inline constexpr double ANALYSIS_WINDOW_SECONDS = 0.15;
inline constexpr double ATTACK_SKIP_SECONDS = 0.01;

// Below this RMS (about -80 dBFS) a window is treated as silent, not as a quiet note.
inline constexpr double SILENCE_RMS = 1.0e-4;

// A sample at or above this is taken as clipped, which makes the estimate untrustworthy.
inline constexpr double CLIP_SAMPLE = 0.9995;

// A population whose loudest and quietest clusters differ by less than this relative amount carries
// no usable intensity information.
inline constexpr double SPREAD_RELATIVE_EPS = 1.0e-4;

/** Why a note did or did not change. Estimated is the only reason a note is modified. */
enum class Reason {
    None,
    Estimated,
    Disabled,
    OutsideSelection,
    UnsupportedGroup,
    ZeroAmplitude,
    OverlappingInstruments,
    Silent,
    Clipped,
    NonFinite,
    TooShort,
    NoSpread,
};

const char* reasonToString(Reason inReason);

/** Validated before any work: strength in [0, 1] and 1 <= minVelocity <= maxVelocity <= 127. */
struct Settings {
    double strength = 1.0;
    int minVelocity = 20;
    int maxVelocity = 120;
};

/**
 * Whether settings can be estimated with. Exposed so a caller can refuse an invalid request before
 * starting an operation rather than treating a rejected estimate as an identity result.
 */
bool areValidSettings(const Settings& inSettings, std::string* outError = nullptr);

/** A mono, source-time-mapped view. `originSeconds` is the source time of `samples.front()`. */
struct AudioView {
    std::span<const float> samples;
    double sampleRate = 0.0;
    double originSeconds = 0.0;
};

struct NoteOutcome {
    int noteIndex = 0;
    bool changed = false;
    Reason reason = Reason::None;
};

/** Per-instrument normalization population and outcome, for provenance and the UI counts. */
struct GroupStat {
    int program = 0;
    std::size_t clusterCount = 0;
    double minEnergy = 0.0;
    double maxEnergy = 0.0;
    bool supported = false;
    Reason reason = Reason::None;
};

struct Result {
    bool valid = false;
    std::string error;

    // Same size, order times, pitches, programs and amplitudes as the input except where changed.
    std::vector<NoteEvent> notes;
    std::vector<NoteOutcome> outcomes;
    std::vector<GroupStat> groups;

    std::size_t estimatedCount = 0;
    std::size_t unchangedCount = 0;
    std::size_t unsupportedCount = 0;
};

/**
 * Estimates velocities for the notes fully inside `inSelection`.
 *
 * @param inSettings  validated strength and velocity bounds.
 * @param inAudio     mono view with declared sample rate and origin.
 * @param inNotes     the whole accepted arrangement, source-relative; normalization uses every
 *                    instrument's clusters, not only the selected ones.
 * @param inSelection a half-open source interval; notes outside it are returned unchanged.
 * @return a proposal. A failed validation returns valid=false and an empty notes vector; callers
 *         must not treat that as an identity result.
 */
Result estimate(const Settings& inSettings,
                const AudioView& inAudio,
                const std::vector<NoteEvent>& inNotes,
                const RegionRetry::SourceInterval& inSelection);

/** The MIDI velocity `MidiFileWriter` rounds a normalized amplitude to. */
int velocityFromAmplitude(double inAmplitude);
} // namespace DynamicsEstimator

#endif // NN_DYNAMICSESTIMATOR_H
