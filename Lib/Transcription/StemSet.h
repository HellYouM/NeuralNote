#ifndef NN_STEMSET_H
#define NN_STEMSET_H

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <JuceHeader.h>

#include "BatchJob.h"

/**
 * The durable saved-stem set produced by one Demucs separation.
 *
 * A set is a directory containing six WAV stems and `separation.json`. The manifest is written
 * last inside a staging directory, and the staging directory is renamed into place only after
 * every stem has been reopened and validated, so an interrupted separation can never be offered
 * as a complete set. Sets are data: opening one never runs Python, Demucs or a model.
 *
 * This layer is header-only data plus filesystem validation; it does not spawn processes or touch
 * the processor, so it can be round-tripped and tested without inference.
 */
namespace StemSet
{
inline constexpr int CURRENT_SCHEMA_VERSION = 2;
inline constexpr std::size_t MAX_STEMS = 16;
inline constexpr std::size_t MAX_CHECKPOINTS = 8;
inline constexpr std::size_t MAX_TEXT_LENGTH = 512;
inline constexpr std::size_t MAX_PATH_LENGTH = 4096;
inline constexpr std::int64_t MAX_STEM_BYTES = 8LL * 1024 * 1024 * 1024;

/** The fixed provenance recorded for a checkpoint that was actually used. */
struct Checkpoint
{
    std::string filename;
    std::string sha256;
    std::int64_t sizeBytes = -1;

    bool valid(std::string* outError) const;
    bool operator==(const Checkpoint&) const = default;
};

/** The Demucs run settings that define the stem content. Changing one requires a new set. */
struct Settings
{
    std::string model = "htdemucs_6s";
    std::string device = "cpu";
    int shifts = 1;
    double overlap = 0.25;
    double segmentSeconds = 0.0;
    bool int24 = true;
    std::string clipMode = "rescale";
    std::string guitarSplitMode = "none";

    bool valid(std::string* outError) const;
    bool operator==(const Settings&) const = default;
};

/** The resolved model identity, including the exact snapshot revision and checkpoint digests. */
struct Model
{
    std::string name;
    std::string repo;
    std::string revision;
    std::vector<Checkpoint> checkpoints;

    bool valid(std::string* outError) const;
    std::string identity() const;
    bool operator==(const Model&) const = default;
};

struct Runtime
{
    std::string pythonVersion;
    std::string demucsVersion;
    std::string torchVersion;

    bool valid(std::string* outError) const;
};

/** The original recording. Its path is provenance only: a saved set stays usable without it. */
struct Source
{
    std::string path;
    std::string contentHash;
    std::int64_t sizeBytes = -1;
    double sampleRate = 0.0;
    int channels = 0;
    std::int64_t frames = 0;
    double durationSeconds = 0.0;

    bool valid(std::string* outError) const;
    bool operator==(const Source&) const = default;
};

struct Stem
{
    std::string id;
    std::string displayName;
    std::string relativePath;
    std::string contentHash;
    std::int64_t sizeBytes = -1;
    double sampleRate = 0.0;
    int channels = 0;
    std::int64_t frames = 0;

    bool valid(std::string* outError) const;
    bool operator==(const Stem&) const = default;
};

struct Manifest
{
    int schemaVersion = CURRENT_SCHEMA_VERSION;
    std::string setId;
    double createdAtUnixMs = 0.0;
    Source source;
    Settings settings;
    Model model;
    Runtime runtime;
    std::vector<Stem> stems;
    double guitarSplitGain = 1.0;

    bool valid(std::string* outError) const;

    /** @return The fields that must agree before a saved set can be reused for the same run. */
    std::string reuseIdentity() const;

    const Stem* findStem(const std::string& inId) const;
};

struct StemStatus
{
    std::string id;
    bool present = false;
    bool valid = false;
    std::string error;
};

/** Reads a WAV header without decoding audio. @return false with a reason when unreadable. */
bool probeWav(const juce::File& inFile, double& outSampleRate, int& outChannels,
              std::int64_t& outFrames, std::string* outError);

/** Hashes inFile. Empty with outError set when it cannot be read. */
std::string digestFile(const juce::File& inFile, std::string* outError);

juce::var toVar(const Manifest& inManifest);
std::optional<Manifest> manifestFromVar(const juce::var& inValue, std::string* outError);

/** Writes atomically through a sibling `.part`. The caller decides when this is the commit point. */
bool writeManifest(const juce::File& inFile, const Manifest& inManifest, std::string* outError);
std::optional<Manifest> readManifest(const juce::File& inFile, std::string* outError);

/** @return `separation.json` inside a set directory. */
juce::File manifestFileFor(const juce::File& inSetDirectory);

/** @return The immediate child directories that contain a manifest, newest first. */
std::vector<juce::File> findSetDirectories(const juce::File& inStorageRoot);

/**
 * Reopens every stem and checks its file identity, WAV header and (optionally) its digest. The
 * caller runs this off the message thread. A missing or damaged stem is reported per stem and
 * never triggers a new separation. Valid stems must also share a sample rate, channel count and
 * frame count, and their duration must match the source duration within one stem frame.
 */
std::vector<StemStatus> validateStemFiles(const juce::File& inSetDirectory, const Manifest& inManifest,
                                          bool inVerifyHashes);

/** A safe filename component derived from a recording name; never empty. */
juce::String makeSetDirectoryName(const juce::String& inSourceName, const juce::String& inSetId);

/** Stable, filesystem-safe id for a new set. */
juce::String newSetId(double inUnixMs);

/** @return The display name for a known Demucs source; the id itself for future sources. */
juce::String defaultDisplayName(const std::string& inStemId);
/** Avoid queueing the combined guitar and residual stems alongside both derived parts. */
bool selectByDefault(const Manifest& inManifest, const Stem& inStem);
/** Add derived WAVs to an unpublished set on a worker; native stems are left untouched. */
bool addGuitarEstimates(const juce::File& inDirectory, Manifest& inManifest,
                        const std::function<bool()>& inCancelled, std::string* outError);
} // namespace StemSet

#endif // NN_STEMSET_H
