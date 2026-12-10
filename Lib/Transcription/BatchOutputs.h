#ifndef NN_BATCHOUTPUTS_H
#define NN_BATCHOUTPUTS_H

#include <cstdint>
#include <optional>
#include <set>
#include <string>

#include <JuceHeader.h>

#include "BatchJob.h"

/**
 * The complete-arrangement output transaction: reserve a unique, no-overwrite name on the
 * destination filesystem, stage the file there, reopen and validate it, then publish the completion
 * manifest last.
 *
 * A set of MIDI/state/manifest files is not atomic even though one rename is, so the transaction is
 * ordered and the manifest is the commit point: an interrupted run leaves at most a `.part` file
 * that recovery can flag and keep out of the successful results.
 */
namespace BatchOutputs
{
inline constexpr int CURRENT_MANIFEST_VERSION = 1;

/** What a parsed MIDI file actually contains, for validating a staged artifact before publishing. */
struct MidiSummary
{
    bool valid = false;
    std::string error; // empty when valid
    int noteCount = 0;
    std::set<int> channels;
    std::set<int> programs;
    double maxEndSeconds = 0.0;
};

/**
 * Reopens and parses inFile, checking it is a readable MIDI file with no truncated tail. A zero-note
 * file is valid. Routing (channels, programs) and the last note end are reported so the caller can
 * check the arrangement and origin.
 */
MidiSummary validateMidiFile(const juce::File& inFile);

struct NameReservation
{
    bool ok = false;
    juce::File file; // the reserved, currently-nonexistent final path
    std::string error; // empty when ok
};

/**
 * Reserves a unique final path inside inDirectory for inBaseName, with inToken folded into the name
 * so two jobs sharing a base name do not collide. Never returns a path that already exists, so an
 * existing output is never silently overwritten. inExtension includes the dot (e.g. ".mid").
 */
NameReservation reserveUniqueName(const juce::File& inDirectory,
                                 const std::string& inBaseName,
                                 const std::string& inToken,
                                 const juce::String& inExtension);

/** The staged sibling a writer writes to before the validated rename: <name>.part. */
juce::File stageFileFor(const juce::File& inFinalFile);

/** @return Whether inCandidate is inside inDirectory and not the directory itself. */
bool isInside(const juce::File& inDirectory, const juce::File& inCandidate);

/** Resolves symlinks so two names for the same file compare equal. Falls back to the plain path. */
juce::File canonical(const juce::File& inFile);

/** @return Whether the two paths name the same file once symlinks are resolved. */
bool sameFile(const juce::File& inA, const juce::File& inB);

/** @return The SHA-256 of inFile as hex, or empty with ok=false when it cannot be read. */
std::string digestFile(const juce::File& inFile, bool& outOk);

// ---------------------------------------------------------------------------------------------
// Completion manifest.

struct Manifest
{
    int schemaVersion = CURRENT_MANIFEST_VERSION;
    std::string jobId;
    std::string attemptId;
    std::string sourcePath;
    std::string sourceContentHash;
    std::string configurationFingerprint;
    std::string configurationJson; // full immutable per-file settings snapshot
    std::optional<BatchJob::StemProvenance> stemProvenance; // set only for a saved Demucs stem
    std::string codeFingerprint;
    int onsetAlgorithmVersion = 1;
    int dynamicsEstimatorVersion = 1;

    std::string baseMidiName;
    std::string baseMidiDigest;
    std::int64_t baseMidiBytes = 0;
    std::string stateName;
    std::string stateDigest;

    std::string proposalMidiName;
    std::string proposalDigest;
    std::int64_t proposalBytes = 0;
    bool proposalUnaccepted = true;
    std::string processingMode;

    bool zeroNotes = false;
    std::string musicalReview = "unreviewed";
    double createdAtUnixMs = 0.0;

    bool valid(std::string* outError) const;
};

juce::var toVar(const Manifest& inManifest);
std::optional<Manifest> manifestFromVar(const juce::var& inValue, std::string* outError);

/** Writes the manifest atomically (temp sibling + rename). @return false with a reason. */
bool writeManifest(const juce::File& inFile, const Manifest& inManifest, std::string* outError);

/** Reads and validates a manifest. @return nothing with a reason when missing or malformed. */
std::optional<Manifest> readManifest(const juce::File& inFile, std::string* outError);

/**
 * @return The staging files (`.part`) in inDirectory whose name starts with inNamePrefix, so an
 *         interrupted attempt's leftovers can be flagged without touching unrelated files.
 */
std::vector<juce::File> stagedArtifacts(const juce::File& inDirectory, const juce::String& inNamePrefix);

/** @return The default manifest file name for a job's base name: <base>.manifest.json. */
juce::String manifestNameFor(const std::string& inBaseName);
} // namespace BatchOutputs

#endif // NN_BATCHOUTPUTS_H
