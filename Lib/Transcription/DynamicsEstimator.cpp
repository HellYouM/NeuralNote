//
// Created by Damien Ronssin on 18.10.26.
//

#include "DynamicsEstimator.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>

namespace
{
using DynamicsEstimator::Reason;

// A window shorter than this cannot give a stable RMS.
constexpr long long MIN_WINDOW_SAMPLES = 16;

bool settingsValid(const DynamicsEstimator::Settings& inSettings, std::string& outError)
{
    if (!std::isfinite(inSettings.strength) || inSettings.strength < 0.0 || inSettings.strength > 1.0) {
        outError = "strength must be a finite number in [0, 1]";
        return false;
    }

    if (inSettings.minVelocity < 1 || inSettings.minVelocity > 127 || inSettings.maxVelocity < 1
        || inSettings.maxVelocity > 127 || inSettings.minVelocity > inSettings.maxVelocity) {
        outError = "velocities must satisfy 1 <= minimum <= maximum <= 127";
        return false;
    }

    return true;
}

bool audioValid(const DynamicsEstimator::AudioView& inAudio, std::string& outError)
{
    if (!std::isfinite(inAudio.sampleRate) || inAudio.sampleRate <= 0.0) {
        outError = "sample rate must be finite and positive";
        return false;
    }

    if (!std::isfinite(inAudio.originSeconds)) {
        outError = "sample origin must be finite";
        return false;
    }

    if (static_cast<long long>(inAudio.samples.size())
        > static_cast<long long>(std::numeric_limits<int>::max())) {
        outError = "audio view is implausibly large";
        return false;
    }

    return true;
}

struct WindowMeasurement {
    bool ok = false;
    Reason reason = Reason::None;
    double energy = 0.0;
};

/**
 * RMS of the attack-and-early-body window of one cluster.
 *
 * The window starts one attack-skip after the cluster's first onset and lasts one analysis window,
 * never past the cluster's last offset. A cluster shorter than the skip is measured whole. Any
 * non-finite sample rejects the window; a clipped sample or a silent RMS makes it unsupported.
 */
WindowMeasurement measureCluster(const DynamicsEstimator::AudioView& inAudio,
                                 double inClusterStart,
                                 double inClusterEnd)
{
    WindowMeasurement result;

    double window_start = inClusterStart + DynamicsEstimator::ATTACK_SKIP_SECONDS;
    double window_end = window_start + DynamicsEstimator::ANALYSIS_WINDOW_SECONDS;

    if (window_end > inClusterEnd) {
        window_end = inClusterEnd;
    }

    if (window_end <= window_start) {
        window_start = inClusterStart;
        window_end = inClusterEnd;
    }

    const long long num_samples = static_cast<long long>(inAudio.samples.size());
    const auto to_index = [&inAudio](double inTime) {
        const double index = (inTime - inAudio.originSeconds) * inAudio.sampleRate;
        return static_cast<long long>(std::llround(index));
    };

    long long first = std::clamp<long long>(to_index(window_start), 0, num_samples);
    long long last = std::clamp<long long>(to_index(window_end), 0, num_samples);

    if (last <= first || last - first < MIN_WINDOW_SAMPLES) {
        result.reason = Reason::TooShort;
        return result;
    }

    double sum = 0.0;
    bool clipped = false;

    for (long long sample = first; sample < last; ++sample) {
        const float value = inAudio.samples[static_cast<std::size_t>(sample)];

        if (!std::isfinite(value)) {
            result.reason = Reason::NonFinite;
            return result;
        }

        if (std::abs(static_cast<double>(value)) >= DynamicsEstimator::CLIP_SAMPLE) {
            clipped = true;
        }

        sum += static_cast<double>(value) * static_cast<double>(value);
    }

    const double rms = std::sqrt(sum / static_cast<double>(last - first));

    if (rms <= DynamicsEstimator::SILENCE_RMS) {
        result.reason = Reason::Silent;
        return result;
    }

    if (clipped) {
        result.reason = Reason::Clipped;
        return result;
    }

    result.ok = true;
    result.energy = rms;
    return result;
}

struct Cluster {
    std::vector<int> indices;
    int program = 0;
    double start = 0.0;
    double end = 0.0;
    WindowMeasurement measurement;
};
} // namespace

const char* DynamicsEstimator::reasonToString(Reason inReason)
{
    switch (inReason) {
        case Reason::None:
            return "none";
        case Reason::Estimated:
            return "estimated";
        case Reason::Disabled:
            return "disabled";
        case Reason::OutsideSelection:
            return "outside the selection";
        case Reason::UnsupportedGroup:
            return "unsupported instrument";
        case Reason::ZeroAmplitude:
            return "existing muted note";
        case Reason::OverlappingInstruments:
            return "overlaps another instrument";
        case Reason::Silent:
            return "no energy in the analysis window";
        case Reason::Clipped:
            return "clipped audio";
        case Reason::NonFinite:
            return "non-finite audio";
        case Reason::TooShort:
            return "note too short to measure";
        case Reason::NoSpread:
            return "no intensity spread to normalize against";
    }

    return "unknown";
}

int DynamicsEstimator::velocityFromAmplitude(double inAmplitude)
{
    const double clamped = std::clamp(inAmplitude, 0.0, 1.0);
    return std::clamp(static_cast<int>(std::lround(clamped * 127.0)), 0, 127);
}

bool DynamicsEstimator::areValidSettings(const Settings& inSettings, std::string* outError)
{
    std::string error;

    if (!settingsValid(inSettings, error)) {
        if (outError != nullptr) {
            *outError = error;
        }

        return false;
    }

    return true;
}

DynamicsEstimator::Result DynamicsEstimator::estimate(const Settings& inSettings,
                                                      const AudioView& inAudio,
                                                      const std::vector<NoteEvent>& inNotes,
                                                      const RegionRetry::SourceInterval& inSelection)
{
    Result result;

    if (!settingsValid(inSettings, result.error) || !audioValid(inAudio, result.error)) {
        return result;
    }

    if (!RegionRetry::areValidNoteEvents(inNotes, &result.error)) {
        return result;
    }

    result.valid = true;
    result.notes = inNotes;
    result.outcomes.resize(inNotes.size());

    for (std::size_t index = 0; index < inNotes.size(); ++index) {
        result.outcomes[index].noteIndex = static_cast<int>(index);
    }

    // Strength zero is an exact identity, whatever the baselines are.
    if (inSettings.strength == 0.0) {
        for (NoteOutcome& outcome: result.outcomes) {
            outcome.reason = Reason::Disabled;
        }
        result.unchangedCount = inNotes.size();
        return result;
    }

    const bool selection_valid = RegionRetry::isValidInterval(inSelection, std::numeric_limits<double>::max());
    const auto inside_selection = [&inSelection, selection_valid](const NoteEvent& inNote) {
        return selection_valid && inNote.startTime >= inSelection.start && inNote.endTime <= inSelection.end;
    };

    // A melodic sounding note can carry evidence; drums and existing muted notes never do.
    const auto participates = [](const NoteEvent& inNote) {
        return !inNote.isDrum() && velocityFromAmplitude(inNote.amplitude) > 0;
    };

    std::vector<int> participants;

    for (std::size_t index = 0; index < inNotes.size(); ++index) {
        if (participates(inNotes[index])) {
            participants.push_back(static_cast<int>(index));
        }
    }

    std::sort(participants.begin(), participants.end(), [&inNotes](int inA, int inB) {
        const NoteEvent& a = inNotes[static_cast<std::size_t>(inA)];
        const NoteEvent& b = inNotes[static_cast<std::size_t>(inB)];

        if (a.startTime < b.startTime) {
            return true;
        }

        if (b.startTime < a.startTime) {
            return false;
        }

        if (a.endTime < b.endTime) {
            return true;
        }

        if (b.endTime < a.endTime) {
            return false;
        }

        if (a.program != b.program) {
            return a.program < b.program;
        }

        return inA < inB;
    });

    // Maximal overlapping clusters, in the whole arrangement, so normalization does not move with
    // the selection.
    std::vector<Cluster> clusters;

    for (const int index: participants) {
        const NoteEvent& note = inNotes[static_cast<std::size_t>(index)];

        if (!clusters.empty() && note.startTime < clusters.back().end) {
            Cluster& cluster = clusters.back();
            cluster.indices.push_back(index);
            cluster.end = std::max(cluster.end, note.endTime);
            continue;
        }

        Cluster cluster;
        cluster.indices = {index};
        cluster.program = note.program;
        cluster.start = note.startTime;
        cluster.end = note.endTime;
        clusters.push_back(std::move(cluster));
    }

    for (Cluster& cluster: clusters) {
        bool same_program = true;

        for (const int index: cluster.indices) {
            if (inNotes[static_cast<std::size_t>(index)].program != cluster.program) {
                same_program = false;
                break;
            }
        }

        if (!same_program) {
            cluster.measurement.reason = Reason::OverlappingInstruments;
            continue;
        }

        cluster.measurement = measureCluster(inAudio, cluster.start, cluster.end);
    }

    // Normalization population: every supported cluster of each instrument, across the whole
    // arrangement.
    struct Population {
        std::size_t clusterCount = 0;
        std::vector<double> energies;
    };

    std::map<int, Population> populations;

    for (const Cluster& cluster: clusters) {
        Population& population = populations[cluster.program];
        population.clusterCount += 1;

        if (cluster.measurement.ok) {
            population.energies.push_back(cluster.measurement.energy);
        }
    }

    std::map<int, GroupStat> stats;

    for (const auto& [program, population]: populations) {
        GroupStat stat;
        stat.program = program;
        stat.clusterCount = population.clusterCount;

        if (!population.energies.empty()) {
            stat.minEnergy = *std::min_element(population.energies.begin(), population.energies.end());
            stat.maxEnergy = *std::max_element(population.energies.begin(), population.energies.end());
        }

        const bool has_spread =
            population.energies.size() >= 2
            && stat.maxEnergy - stat.minEnergy > SPREAD_RELATIVE_EPS * stat.maxEnergy;

        stat.supported = has_spread;
        stat.reason = has_spread ? Reason::None : Reason::NoSpread;
        stats[program] = stat;
    }

    // Per-note outcome, inside the selection only.
    for (const Cluster& cluster: clusters) {
        const GroupStat& stat = stats.at(cluster.program);

        for (const int index: cluster.indices) {
            NoteOutcome& outcome = result.outcomes[static_cast<std::size_t>(index)];

            if (!inside_selection(inNotes[static_cast<std::size_t>(index)])) {
                outcome.reason = Reason::OutsideSelection;
                continue;
            }

            if (!cluster.measurement.ok) {
                outcome.reason = cluster.measurement.reason;
                continue;
            }

            if (!stat.supported) {
                outcome.reason = Reason::NoSpread;
                continue;
            }

            const double fraction =
                stat.maxEnergy > stat.minEnergy
                    ? (cluster.measurement.energy - stat.minEnergy) / (stat.maxEnergy - stat.minEnergy)
                    : 0.0;
            const double velocity = static_cast<double>(inSettings.minVelocity)
                                    + std::clamp(fraction, 0.0, 1.0)
                                          * static_cast<double>(inSettings.maxVelocity - inSettings.minVelocity);
            const int estimated_velocity =
                std::clamp(static_cast<int>(std::lround(velocity)), inSettings.minVelocity, inSettings.maxVelocity);
            const double estimate = std::max(1.0 / 127.0, static_cast<double>(estimated_velocity) / 127.0);

            const double baseline = inNotes[static_cast<std::size_t>(index)].amplitude;
            const double candidate = baseline + inSettings.strength * (estimate - baseline);

            result.notes[static_cast<std::size_t>(index)].amplitude = candidate;
            outcome.changed = true;
            outcome.reason = Reason::Estimated;
        }
    }

    // Drums and existing muted notes are reported but never modified.
    for (std::size_t index = 0; index < inNotes.size(); ++index) {
        NoteOutcome& outcome = result.outcomes[index];

        if (!inside_selection(inNotes[index])) {
            outcome.reason = Reason::OutsideSelection;
            continue;
        }

        if (inNotes[index].isDrum()) {
            outcome.reason = Reason::UnsupportedGroup;
        } else if (velocityFromAmplitude(inNotes[index].amplitude) == 0) {
            outcome.reason = Reason::ZeroAmplitude;
        }
    }

    for (const auto& [program, stat]: stats) {
        result.groups.push_back(stat);
    }

    for (const NoteOutcome& outcome: result.outcomes) {
        if (outcome.changed) {
            result.estimatedCount += 1;
        } else if (outcome.reason == Reason::UnsupportedGroup || outcome.reason == Reason::OverlappingInstruments
                   || outcome.reason == Reason::Silent || outcome.reason == Reason::Clipped
                   || outcome.reason == Reason::NonFinite || outcome.reason == Reason::TooShort
                   || outcome.reason == Reason::NoSpread) {
            result.unsupportedCount += 1;
        } else {
            result.unchangedCount += 1;
        }
    }

    return result;
}
