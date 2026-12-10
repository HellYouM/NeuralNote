#ifndef NN_BATCHJOB_H
#define NN_BATCHJOB_H

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <JuceHeader.h>

#include "TranscriptionConstants.h"
#include "muscriptor/note.hpp"

/**
 * The pure Phase 6 batch schema: one immutable per-file configuration plus the durable job record
 * the queue store, the scheduler and the manifest writer all agree on.
 *
 * This layer owns no engine, no UI and no file service beyond reading a source's fingerprint, so it
 * can be validated and round-tripped without a processor. Everything here is data: a queue document
 * read from disk is parsed and validated, never executed. The scheduler freezes a Configuration when
 * a job is added; later profile or setting edits cannot reach a frozen job.
 *
 * Full mixed WAVs are the primary workflow; individual-instrument WAVs, chords included, are
 * first-class. Nothing here infers the workflow from a filename -- the caller declares it.
 */
namespace BatchJob
{
inline constexpr int CURRENT_SCHEMA_VERSION = 1;

/** Bounds, so a corrupt or hostile document cannot make the app allocate without limit. */
inline constexpr std::size_t MAX_JOBS = 1024;
inline constexpr std::size_t MAX_PATH_LENGTH = 4096;
inline constexpr std::size_t MAX_WARNINGS = 256;
inline constexpr std::size_t MAX_ERRORS = 256;
inline constexpr std::size_t MAX_GROUPS = 64;
inline constexpr std::size_t MAX_NAME_LENGTH = 255;

/** @return Whether inSchemaVersion is a version this build can interpret. */
bool isSupportedSchemaVersion(int inSchemaVersion);

// ---------------------------------------------------------------------------------------------
// Enumerations (serialized by name, so a reordered enumerator cannot silently change meaning).

enum class Workflow { Mixed = 0, Individual = 1 };

const char* workflowToString(Workflow inWorkflow);
std::optional<Workflow> workflowFromString(std::string_view inText);

/** Per-job lifecycle. Queued..Exporting are active; the rest are terminal.
    Completed carries a separate `zeroNotes` attribute and always keeps musicalReview=unreviewed
    until real user evidence exists. NeedsAttention is a preflight/recovery decision, not a failure. */
enum class State {
    Queued = 0,
    Loading,
    Transcribing,
    Proposing,
    Exporting,
    Completed,
    Failed,
    Cancelled,
    NeedsAttention,
};

const char* stateToString(State inState);
std::optional<State> stateFromString(std::string_view inText);
bool isActiveState(State inState);
bool isTerminalState(State inState);

/** Which optional post-transcription proposal to compute. Off is the frozen default. */
enum class ProcessingMode { Off = 0, OnsetTiming = 1, Dynamics = 2 };

const char* processingModeToString(ProcessingMode inMode);
std::optional<ProcessingMode> processingModeFromString(std::string_view inText);

// ---------------------------------------------------------------------------------------------
// Configuration sub-records.

/** Explicit melodic output range. Disabled by default, and for full mixes it stays disabled. */
struct NoteRangeFilter
{
    bool enabled = false;
    int minPitch = MIN_MIDI_NOTE;
    int maxPitch = MAX_MIDI_NOTE;

    bool valid(std::string* outError) const;
    bool operator==(const NoteRangeFilter&) const = default;
};

/**
 * Frozen optional processing. The mode is Off by default and its parameters are the defaults of
 * Phases 4/5; the queue only computes a proposal, it never silently promotes it to the base output.
 */
struct Processing
{
    ProcessingMode mode = ProcessingMode::Off;

    // Onset timing (Phase 4 defaults).
    double maxDisplacementSeconds = 0.100;
    double minConfidence = 0.30;

    // Dynamics (Phase 5 defaults).
    double strength = 1.0;
    int minVelocity = 20;
    int maxVelocity = 120;

    bool enabled() const { return mode != ProcessingMode::Off; }
    bool valid(std::string* outError) const;
    static Processing onsetTiming();
    static Processing dynamics();

    bool operator==(const Processing&) const = default;
};

/** Destination, naming and writer policy. No overwrite is the only supported collision policy. */
struct Export
{
    std::string destinationDirectory; // absolute
    std::string baseName; // file stem, no extension, no separators
    int overflowMode = 0; // MidiOverflowMode: 0 reuse, 1 drop
    bool useSourceTempo = true; // otherwise exportTempo
    double exportTempo = 120.0;

    bool valid(std::string* outError) const;
    bool operator==(const Export&) const = default;
};

/** Requested/resolved model identity. Availability is re-verified before execution. */
struct Inference
{
    ModelSize modelSize = DEFAULT_MODEL_SIZE;
    std::string requestedDevice; // empty is resolved at enqueue; otherwise an exact device label
    std::string modelDigest; // frozen checkpoint SHA-256; injected test runs may leave empty

    bool valid(std::string* outError) const;
    bool operator==(const Inference&) const = default;
};

/**
 * The complete immutable per-file configuration. Two jobs never share a mutable configuration: a
 * settings edit creates a new revision on the affected jobs instead of rewriting an active attempt.
 */
struct Configuration
{
    int schemaVersion = CURRENT_SCHEMA_VERSION;
    Workflow workflow = Workflow::Mixed;

    // Conditioning snapshot. `automatic` (an empty selection) is explicit, never inferred.
    bool automatic = true;
    std::vector<int> groups; // msl::InstrumentGroup ids, canonical order
    std::string profileId; // provenance only
    std::string profileName; // provenance only

    NoteRangeFilter range;
    Processing processing;
    Export exportSettings;
    Inference inference;

    bool valid(std::string* outError) const;

    /**
     * A stable digest of the fields that change what the model produces or how it is exported.
     * Two configurations with the same fingerprint are interchangeable for skip-on-resume checks.
     */
    std::string fingerprint() const;

    bool operator==(const Configuration&) const = default;
};

// ---------------------------------------------------------------------------------------------
// Source identity.

/**
 * Content identity for a source file. Metadata alone is not sufficient: the fingerprint carries a
 * content hash, so a file edited in place with its size unchanged is still detected as changed.
 */
struct SourceFingerprint
{
    std::string path; // absolute
    std::int64_t sizeBytes = -1;
    std::int64_t modificationMs = 0;
    std::string contentHash; // SHA-256 hex of the file contents
    double durationSeconds = 0.0;
    double sampleRate = 0.0;

    bool valid(std::string* outError) const;

    /** @return Whether the two describe the same file content (path, size and hash agree). */
    bool sameContent(const SourceFingerprint& inOther) const;

    bool operator==(const SourceFingerprint&) const = default;
};

// ---------------------------------------------------------------------------------------------
// Progress and artifacts.

struct Progress
{
    std::string phase; // "queued", "loading", "transcribing", "proposing", "exporting"
    double fraction = -1.0; // < 0 means indeterminate; there is no invented overall percentage
};

/**
 * What an attempt produced. The base MIDI is the required delivery; the proposal is an optional,
 * distinctly named, unaccepted artifact. A proposal is never written to the base name.
 */
struct Artifacts
{
    bool completed = false;
    std::string baseMidiName;
    std::string baseMidiDigest;
    std::int64_t baseMidiBytes = 0;

    std::string proposalMidiName;
    std::string proposalDigest;
    std::int64_t proposalBytes = 0;
    bool proposalUnaccepted = true;

    std::string stateName; // the saved amplitude-bearing state, beside the MIDI
    std::string stateDigest;

    std::string manifestName;

    bool hasProposal() const { return !proposalMidiName.empty(); }
    bool hasBase() const { return !baseMidiName.empty(); }

    bool operator==(const Artifacts&) const = default;
};

// ---------------------------------------------------------------------------------------------
// Saved-stem provenance.

bool isSafeBaseName(std::string_view inName);

/**
 * Optional identity for a source that came from a saved Demucs stem set. It is provenance, not a
 * routing instruction: the run still loads `source.path` as an ordinary WAV. It lets a result be
 * traced back to the exact set, stem and original recording without merging that stem's notes with
 * any other job.
 */
struct StemProvenance
{
    std::string setId;
    std::string stemId;
    std::string originalSourceHash;
    std::string stemContentHash;
    double sourceOffsetSeconds = 0.0;

    bool valid(std::string* outError) const
    {
        if (setId.empty() || setId.size() > 128 || !isSafeBaseName(setId) || stemId.empty()
            || stemId.size() > 128 || !isSafeBaseName(stemId) || originalSourceHash.size() != 64
            || stemContentHash.size() != 64 || !std::isfinite(sourceOffsetSeconds) || sourceOffsetSeconds < 0.0) {
            if (outError != nullptr) {
                *outError = "the saved-stem provenance is malformed";
            }

            return false;
        }

        return true;
    }

    bool operator==(const StemProvenance&) const = default;
};

// ---------------------------------------------------------------------------------------------
// The job record.

struct Job
{
    std::string id;
    int schemaVersion = CURRENT_SCHEMA_VERSION;
    int attemptCount = 0;
    std::string attemptId; // unique per attempt
    std::uint64_t configurationRevision = 0;

    SourceFingerprint source;
    Configuration configuration;

    /** Empty for an ordinary WAV; set when the source is one saved Demucs stem. */
    std::optional<StemProvenance> stemProvenance;

    State state = State::Queued;
    bool zeroNotes = false;
    std::string musicalReview = "unreviewed";

    Progress progress;
    Artifacts artifacts;
    std::vector<std::string> warnings;
    std::vector<std::string> errors;

    std::string codeFingerprint;
    double enqueuedAtUnixMs = 0.0;
    double settledAtUnixMs = 0.0;

    bool valid(std::string* outError) const;
};

// ---------------------------------------------------------------------------------------------
// Validation helpers.

/** @return Whether inName is a plain file stem: no separators, no traversal, bounded length. */
bool isSafeBaseName(std::string_view inName);

/** @return Whether inName is a relative path with no traversal component and no absolute root. */
bool isSafeRelativeName(std::string_view inName);

/** Validates and canonicalizes a filesystem path string. @return false with a reason. */
bool validateAbsolutePath(std::string_view inPath, std::string* outError);

// ---------------------------------------------------------------------------------------------
// Identity generation.

std::string makeJobId(std::uint64_t inSequence, double inUnixMs);
std::string makeAttemptId(const std::string& inJobId, int inAttempt);

double currentUnixMs();

// ---------------------------------------------------------------------------------------------
// Fingerprinting.

/**
 * Reads the file's size, modification time and a SHA-256 of its contents. The hash is streamed, so
 * a large WAV costs bounded memory. @return false with a reason when the file cannot be read.
 */
bool fingerprintFile(const juce::File& inFile, SourceFingerprint& outFingerprint, std::string* outError);

// ---------------------------------------------------------------------------------------------
// JSON.

juce::var toVar(const Job& inJob);
juce::var toVar(const StemProvenance& inProvenance);
juce::var toVar(const Configuration& inConfiguration);
juce::var toVar(const SourceFingerprint& inFingerprint);
juce::var toVar(const Artifacts& inArtifacts);

/** @return The parsed job, or nothing with a reason. Unknown fields are ignored; a bad type fails. */
std::optional<Job> jobFromVar(const juce::var& inValue, std::string* outError);

std::string serialize(const Job& inJob);
std::optional<Job> parse(const std::string& inJson, std::string* outError);
} // namespace BatchJob

#endif // NN_BATCHJOB_H
