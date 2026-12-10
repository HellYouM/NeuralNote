#include "BatchJob.h"

#include <cmath>
#include <cstdio>
#include <ctime>
#include <limits>
#include "InstrumentProfile.h"

namespace BatchJob
{
namespace
{
using juce::Identifier;
using juce::var;

bool isIntegral(const var& inValue)
{
    return inValue.isInt() || inValue.isInt64() || (inValue.isDouble() && std::floor(static_cast<double>(inValue)) == static_cast<double>(inValue));
}

bool readBool(const var& inObject, const Identifier& inKey, bool& outValue)
{
    if (inObject.isVoid() || !inObject.hasProperty(inKey)) {
        return true;
    }

    const var& value = inObject[inKey];

    if (!value.isBool()) {
        return false;
    }

    outValue = static_cast<bool>(value);
    return true;
}

bool readInt(const var& inObject, const Identifier& inKey, int& outValue)
{
    if (inObject.isVoid() || !inObject.hasProperty(inKey)) {
        return true;
    }

    const var& value = inObject[inKey];

    if (!isIntegral(value) || !std::isfinite(static_cast<double>(value))
        || static_cast<double>(value) < std::numeric_limits<int>::min()
        || static_cast<double>(value) > std::numeric_limits<int>::max()) return false;
    outValue = static_cast<int>(value);
    return true;
}

bool readInt64(const var& inObject, const Identifier& inKey, std::int64_t& outValue)
{
    if (inObject.isVoid() || !inObject.hasProperty(inKey)) {
        return true;
    }

    const var& value = inObject[inKey];

    if (!isIntegral(value) || !std::isfinite(static_cast<double>(value))
        || (value.isDouble() && (static_cast<double>(value) < -9223372036854775808.0
            || static_cast<double>(value) >= 9223372036854775808.0))) return false;
    outValue = static_cast<std::int64_t>(value);
    return true;
}

bool readUInt64(const var& inObject, const Identifier& inKey, std::uint64_t& outValue)
{
    std::int64_t value = static_cast<std::int64_t>(outValue);

    if (!readInt64(inObject, inKey, value) || value < 0) {
        return false;
    }

    outValue = static_cast<std::uint64_t>(value);
    return true;
}

bool readDouble(const var& inObject, const Identifier& inKey, double& outValue)
{
    if (inObject.isVoid() || !inObject.hasProperty(inKey)) {
        return true;
    }

    const var& value = inObject[inKey];

    if (!isIntegral(value) && !value.isDouble()) {
        return false;
    }

    const double read = static_cast<double>(value);

    if (!std::isfinite(read)) {
        return false;
    }

    outValue = read;
    return true;
}

bool readString(const var& inObject, const Identifier& inKey, std::string& outValue)
{
    if (inObject.isVoid() || !inObject.hasProperty(inKey)) {
        return true;
    }

    const var& value = inObject[inKey];

    if (!value.isString()) {
        return false;
    }

    outValue = value.toString().toStdString();
    return true;
}

bool readStringList(const var& inObject, const Identifier& inKey, std::vector<std::string>& outValue, std::size_t inLimit)
{
    if (inObject.isVoid() || !inObject.hasProperty(inKey)) {
        return true;
    }

    const var& value = inObject[inKey];

    if (!value.isArray()) {
        return false;
    }

    const juce::Array<var>* array = value.getArray();

    if (array->size() > static_cast<int>(inLimit)) {
        return false;
    }

    outValue.clear();

    for (const var& entry: *array) {
        if (!entry.isString()) {
            return false;
        }

        outValue.push_back(entry.toString().toStdString());
    }

    return true;
}

std::string absolutePath(const juce::File& inFile)
{
    return inFile.getFullPathName().toStdString();
}

std::string configurationDigest(const Configuration& inConfiguration)
{
    // Fields that change what the model emits or how the result is exported. Destination and base
    // name are excluded: two jobs differing only in where they land are otherwise interchangeable.
    juce::String canonical;
    canonical << "v" << inConfiguration.schemaVersion << ";";
    canonical << workflowToString(inConfiguration.workflow) << ";";
    canonical << (inConfiguration.automatic ? "auto" : "manual") << ";";

    for (const int group: inConfiguration.groups) {
        canonical << group << ",";
    }

    canonical << ";";
    canonical << (inConfiguration.range.enabled ? 1 : 0) << "," << inConfiguration.range.minPitch << ","
              << inConfiguration.range.maxPitch << ";";
    canonical << processingModeToString(inConfiguration.processing.mode) << ";";
    canonical << inConfiguration.processing.maxDisplacementSeconds << "," << inConfiguration.processing.minConfidence
              << "," << inConfiguration.processing.strength << "," << inConfiguration.processing.minVelocity << ","
              << inConfiguration.processing.maxVelocity << ";";
    canonical << modelSizeToString(inConfiguration.inference.modelSize) << ";";
    canonical << inConfiguration.inference.requestedDevice << ";" << inConfiguration.inference.modelDigest << ";";

    juce::SHA256 hash(canonical.toRawUTF8(), canonical.getNumBytesAsUTF8());
    return hash.toHexString().toStdString();
}
} // namespace

bool isSupportedSchemaVersion(int inSchemaVersion)
{
    return inSchemaVersion >= 1 && inSchemaVersion <= CURRENT_SCHEMA_VERSION;
}

const char* workflowToString(Workflow inWorkflow)
{
    switch (inWorkflow) {
        case Workflow::Mixed:
            return "mixed";
        case Workflow::Individual:
            return "individual";
    }

    return "mixed";
}

std::optional<Workflow> workflowFromString(std::string_view inText)
{
    if (inText == "mixed") {
        return Workflow::Mixed;
    }

    if (inText == "individual") {
        return Workflow::Individual;
    }

    return std::nullopt;
}

const char* stateToString(State inState)
{
    switch (inState) {
        case State::Queued:
            return "queued";
        case State::Loading:
            return "loading";
        case State::Transcribing:
            return "transcribing";
        case State::Proposing:
            return "proposing";
        case State::Exporting:
            return "exporting";
        case State::Completed:
            return "completed";
        case State::Failed:
            return "failed";
        case State::Cancelled:
            return "cancelled";
        case State::NeedsAttention:
            return "needs-attention";
    }

    return "queued";
}

std::optional<State> stateFromString(std::string_view inText)
{
    static constexpr State all[] = {State::Queued,
                                    State::Loading,
                                    State::Transcribing,
                                    State::Proposing,
                                    State::Exporting,
                                    State::Completed,
                                    State::Failed,
                                    State::Cancelled,
                                    State::NeedsAttention};

    for (const State state: all) {
        if (inText == stateToString(state)) {
            return state;
        }
    }

    return std::nullopt;
}

bool isActiveState(State inState)
{
    return inState == State::Loading || inState == State::Transcribing || inState == State::Proposing
           || inState == State::Exporting;
}

bool isTerminalState(State inState)
{
    return inState == State::Completed || inState == State::Failed || inState == State::Cancelled
           || inState == State::NeedsAttention;
}

const char* processingModeToString(ProcessingMode inMode)
{
    switch (inMode) {
        case ProcessingMode::Off:
            return "off";
        case ProcessingMode::OnsetTiming:
            return "onset-timing";
        case ProcessingMode::Dynamics:
            return "dynamics";
    }

    return "off";
}

std::optional<ProcessingMode> processingModeFromString(std::string_view inText)
{
    if (inText == "off") {
        return ProcessingMode::Off;
    }

    if (inText == "onset-timing") {
        return ProcessingMode::OnsetTiming;
    }

    if (inText == "dynamics") {
        return ProcessingMode::Dynamics;
    }

    return std::nullopt;
}

bool NoteRangeFilter::valid(std::string* outError) const
{
    if (!enabled) {
        return true;
    }

    if (minPitch < MIN_MIDI_NOTE || maxPitch > MAX_MIDI_NOTE || minPitch > maxPitch) {
        if (outError != nullptr) {
            *outError = "the melodic range must satisfy 0 <= min <= max <= 127";
        }

        return false;
    }

    return true;
}

Processing Processing::onsetTiming()
{
    Processing processing;
    processing.mode = ProcessingMode::OnsetTiming;
    return processing;
}

Processing Processing::dynamics()
{
    Processing processing;
    processing.mode = ProcessingMode::Dynamics;
    return processing;
}

bool Processing::valid(std::string* outError) const
{
    const auto fail = [outError](const char* inReason) {
        if (outError != nullptr) {
            *outError = inReason;
        }

        return false;
    };

    if (mode == ProcessingMode::Off) {
        return true;
    }

    if (mode == ProcessingMode::OnsetTiming) {
        if (!std::isfinite(maxDisplacementSeconds) || maxDisplacementSeconds <= 0.0 || maxDisplacementSeconds > 1.0) {
            return fail("the maximum onset displacement must be inside (0, 1] seconds");
        }

        if (!std::isfinite(minConfidence) || minConfidence < 0.0 || minConfidence > 1.0) {
            return fail("the minimum confidence must be inside [0, 1]");
        }

        return true;
    }

    if (mode == ProcessingMode::Dynamics) {
        if (!std::isfinite(strength) || strength < 0.0 || strength > 1.0) {
            return fail("the dynamics strength must be inside [0, 1]");
        }

        if (minVelocity < 1 || maxVelocity > 127 || minVelocity > maxVelocity) {
            return fail("the velocity bounds must satisfy 1 <= min <= max <= 127");
        }

        return true;
    }

    return fail("unknown processing mode");
}

bool Export::valid(std::string* outError) const
{
    if (destinationDirectory.empty()) {
        if (outError != nullptr) {
            *outError = "a destination directory is required";
        }

        return false;
    }

    if (!validateAbsolutePath(destinationDirectory, outError)) {
        return false;
    }

    if (!isSafeBaseName(baseName)) {
        if (outError != nullptr) {
            *outError = "the base name must be a plain file stem with no separators";
        }

        return false;
    }

    if (overflowMode != 0 && overflowMode != 1) {
        if (outError != nullptr) {
            *outError = "the channel overflow mode must be 0 or 1";
        }

        return false;
    }

    if (!useSourceTempo && (!std::isfinite(exportTempo) || exportTempo <= 0.0 || exportTempo > 999.0)) {
        if (outError != nullptr) {
            *outError = "an explicit export tempo must be inside (0, 999] BPM";
        }

        return false;
    }

    return true;
}

bool Inference::valid(std::string* outError) const
{
    if (requestedDevice.size() > MAX_NAME_LENGTH || modelDigest.size() > 128) {
        if (outError != nullptr) {
            *outError = "the requested backend label is too long";
        }

        return false;
    }

    return true;
}

bool Configuration::valid(std::string* outError) const
{
    if (!isSupportedSchemaVersion(schemaVersion)) {
        if (outError != nullptr) {
            *outError = "unsupported configuration schema version";
        }

        return false;
    }

    if ((automatic && !groups.empty()) || (!automatic && groups.empty())) {
        if (outError != nullptr) {
            *outError = "an automatic selection must not carry explicit groups";
        }

        return false;
    }

    if (groups.size() > MAX_GROUPS) {
        if (outError != nullptr) {
            *outError = "too many instrument groups";
        }

        return false;
    }

    for (const int group: groups) {
        if (!InstrumentProfile::isSupportedGroup(static_cast<msl::InstrumentGroup>(group))) {
            if (outError != nullptr) {
                *outError = "an instrument group id is out of range";
            }

            return false;
        }
    }

    if (profileId.size() > MAX_NAME_LENGTH || profileName.size() > MAX_NAME_LENGTH) {
        if (outError != nullptr) {
            *outError = "the profile identity is too long";
        }

        return false;
    }

    return range.valid(outError) && processing.valid(outError) && exportSettings.valid(outError)
           && inference.valid(outError);
}

std::string Configuration::fingerprint() const
{
    return configurationDigest(*this);
}

bool SourceFingerprint::valid(std::string* outError) const
{
    if (path.empty() || path.size() > MAX_PATH_LENGTH) {
        if (outError != nullptr) {
            *outError = "the source path is empty or too long";
        }

        return false;
    }

    if (!juce::File::isAbsolutePath(juce::String(path))) {
        if (outError != nullptr) {
            *outError = "the source path must be absolute";
        }

        return false;
    }

    if (sizeBytes < 0) {
        if (outError != nullptr) {
            *outError = "the source size is unknown";
        }

        return false;
    }

    if (contentHash.size() != 64) {
        if (outError != nullptr) {
            *outError = "the source content hash is missing";
        }

        return false;
    }

    return true;
}

bool SourceFingerprint::sameContent(const SourceFingerprint& inOther) const
{
    return path == inOther.path && sizeBytes == inOther.sizeBytes && contentHash == inOther.contentHash;
}

bool Job::valid(std::string* outError) const
{
    if (!isSupportedSchemaVersion(schemaVersion)) {
        if (outError != nullptr) {
            *outError = "unsupported job schema version";
        }

        return false;
    }

    if (id.empty() || id.size() > MAX_NAME_LENGTH) {
        if (outError != nullptr) {
            *outError = "the job id is empty or too long";
        }

        return false;
    }

    if (attemptCount < 0) {
        if (outError != nullptr) {
            *outError = "the attempt count is negative";
        }

        return false;
    }

    if (warnings.size() > MAX_WARNINGS || errors.size() > MAX_ERRORS) {
        if (outError != nullptr) {
            *outError = "too many recorded warnings or errors";
        }

        return false;
    }

    if (stemProvenance.has_value() && !stemProvenance->valid(outError)) {
        return false;
    }

    return source.valid(outError) && configuration.valid(outError);
}

bool isSafeBaseName(std::string_view inName)
{
    if (inName.empty() || inName.size() > MAX_NAME_LENGTH) {
        return false;
    }

    if (inName == "." || inName == "..") {
        return false;
    }

    for (const char character: inName) {
        const auto unsigned_character = static_cast<unsigned char>(character);

        if (character == '/' || character == '\\' || character == '\0' || unsigned_character < 0x20) {
            return false;
        }
    }

    return true;
}

bool isSafeRelativeName(std::string_view inName)
{
    if (inName.empty() || inName.size() > MAX_PATH_LENGTH) {
        return false;
    }

    if (inName.front() == '/' || inName.front() == '\\') {
        return false;
    }

    if (inName.size() >= 2 && inName[1] == ':') {
        return false; // Windows drive-letter root
    }

    std::size_t segment_start = 0;

    while (segment_start <= inName.size()) {
        const std::size_t slash = inName.find_first_of("/\\", segment_start);
        const std::size_t segment_end = slash == std::string_view::npos ? inName.size() : slash;
        const std::string_view segment = inName.substr(segment_start, segment_end - segment_start);

        if (segment == ".." || segment.empty()) {
            return false;
        }

        if (slash == std::string_view::npos) {
            break;
        }

        segment_start = slash + 1;
    }

    return true;
}

bool validateAbsolutePath(std::string_view inPath, std::string* outError)
{
    if (inPath.empty() || inPath.size() > MAX_PATH_LENGTH) {
        if (outError != nullptr) {
            *outError = "the path is empty or too long";
        }

        return false;
    }

    if (inPath.find('\0') != std::string_view::npos) {
        if (outError != nullptr) {
            *outError = "the path contains a null byte";
        }

        return false;
    }

    if (!juce::File::isAbsolutePath(juce::String(std::string(inPath)))) {
        if (outError != nullptr) {
            *outError = "the path must be absolute";
        }

        return false;
    }

    return true;
}

std::string makeJobId(std::uint64_t inSequence, double inUnixMs)
{
    return "job-" + std::to_string(static_cast<long long>(inSequence)) + "-"
           + std::to_string(static_cast<long long>(std::llround(inUnixMs)));
}

std::string makeAttemptId(const std::string& inJobId, int inAttempt)
{
    return inJobId + "-a" + std::to_string(inAttempt);
}

double currentUnixMs()
{
    return static_cast<double>(juce::Time::currentTimeMillis());
}

bool fingerprintFile(const juce::File& inFile, SourceFingerprint& outFingerprint, std::string* outError)
{
    if (!inFile.existsAsFile()) {
        if (outError != nullptr) {
            *outError = "the file does not exist";
        }

        return false;
    }

    SourceFingerprint fingerprint;
    fingerprint.path = absolutePath(inFile);
    fingerprint.sizeBytes = inFile.getSize();
    fingerprint.modificationMs = inFile.getLastModificationTime().toMilliseconds();

    const juce::SHA256 hash(inFile);
    fingerprint.contentHash = hash.toHexString().toStdString();

    outFingerprint = std::move(fingerprint);
    return true;
}

// ---------------------------------------------------------------------------------------------
// JSON.

var toVar(const NoteRangeFilter& inRange)
{
    auto* object = new juce::DynamicObject();
    object->setProperty("enabled", inRange.enabled);
    object->setProperty("minPitch", inRange.minPitch);
    object->setProperty("maxPitch", inRange.maxPitch);
    return var(object);
}

var toVar(const Processing& inProcessing)
{
    auto* object = new juce::DynamicObject();
    object->setProperty("mode", juce::String(processingModeToString(inProcessing.mode)));
    object->setProperty("maxDisplacementSeconds", inProcessing.maxDisplacementSeconds);
    object->setProperty("minConfidence", inProcessing.minConfidence);
    object->setProperty("strength", inProcessing.strength);
    object->setProperty("minVelocity", inProcessing.minVelocity);
    object->setProperty("maxVelocity", inProcessing.maxVelocity);
    return var(object);
}

var toVar(const Export& inExport)
{
    auto* object = new juce::DynamicObject();
    object->setProperty("destinationDirectory", juce::String(inExport.destinationDirectory));
    object->setProperty("baseName", juce::String(inExport.baseName));
    object->setProperty("overflowMode", inExport.overflowMode);
    object->setProperty("useSourceTempo", inExport.useSourceTempo);
    object->setProperty("exportTempo", inExport.exportTempo);
    return var(object);
}

var toVar(const Inference& inInference)
{
    auto* object = new juce::DynamicObject();
    object->setProperty("modelSize", juce::String(modelSizeToString(inInference.modelSize)));
    object->setProperty("requestedDevice", juce::String(inInference.requestedDevice));
    object->setProperty("modelDigest", juce::String(inInference.modelDigest));
    return var(object);
}

var toVar(const Configuration& inConfiguration)
{
    auto* object = new juce::DynamicObject();
    object->setProperty("schemaVersion", inConfiguration.schemaVersion);
    object->setProperty("workflow", juce::String(workflowToString(inConfiguration.workflow)));
    object->setProperty("automatic", inConfiguration.automatic);

    juce::Array<var> groups;

    for (const int group: inConfiguration.groups) {
        groups.add(var(group));
    }

    object->setProperty("groups", groups);
    object->setProperty("profileId", juce::String(inConfiguration.profileId));
    object->setProperty("profileName", juce::String(inConfiguration.profileName));
    object->setProperty("range", toVar(inConfiguration.range));
    object->setProperty("processing", toVar(inConfiguration.processing));
    object->setProperty("export", toVar(inConfiguration.exportSettings));
    object->setProperty("inference", toVar(inConfiguration.inference));
    object->setProperty("fingerprint", juce::String(inConfiguration.fingerprint()));
    return var(object);
}

var toVar(const SourceFingerprint& inFingerprint)
{
    auto* object = new juce::DynamicObject();
    object->setProperty("path", juce::String(inFingerprint.path));
    object->setProperty("sizeBytes", static_cast<juce::int64>(inFingerprint.sizeBytes));
    object->setProperty("modificationMs", static_cast<juce::int64>(inFingerprint.modificationMs));
    object->setProperty("contentHash", juce::String(inFingerprint.contentHash));
    object->setProperty("durationSeconds", inFingerprint.durationSeconds);
    object->setProperty("sampleRate", inFingerprint.sampleRate);
    return var(object);
}

var toVar(const Artifacts& inArtifacts)
{
    auto* object = new juce::DynamicObject();
    object->setProperty("completed", inArtifacts.completed);
    object->setProperty("baseMidiName", juce::String(inArtifacts.baseMidiName));
    object->setProperty("baseMidiDigest", juce::String(inArtifacts.baseMidiDigest));
    object->setProperty("baseMidiBytes", static_cast<juce::int64>(inArtifacts.baseMidiBytes));
    object->setProperty("proposalMidiName", juce::String(inArtifacts.proposalMidiName));
    object->setProperty("proposalDigest", juce::String(inArtifacts.proposalDigest));
    object->setProperty("proposalBytes", static_cast<juce::int64>(inArtifacts.proposalBytes));
    object->setProperty("proposalUnaccepted", inArtifacts.proposalUnaccepted);
    object->setProperty("stateName", juce::String(inArtifacts.stateName));
    object->setProperty("stateDigest", juce::String(inArtifacts.stateDigest));
    object->setProperty("manifestName", juce::String(inArtifacts.manifestName));
    return var(object);
}

var toVar(const StemProvenance& inProvenance)
{
    auto* object = new juce::DynamicObject();
    object->setProperty("setId", juce::String(inProvenance.setId));
    object->setProperty("stemId", juce::String(inProvenance.stemId));
    object->setProperty("originalSourceHash", juce::String(inProvenance.originalSourceHash));
    object->setProperty("stemContentHash", juce::String(inProvenance.stemContentHash));
    object->setProperty("sourceOffsetSeconds", inProvenance.sourceOffsetSeconds);
    return var(object);
}

var toVar(const Job& inJob)
{
    auto* object = new juce::DynamicObject();
    object->setProperty("id", juce::String(inJob.id));
    object->setProperty("schemaVersion", inJob.schemaVersion);
    object->setProperty("attemptCount", inJob.attemptCount);
    object->setProperty("attemptId", juce::String(inJob.attemptId));
    object->setProperty("configurationRevision", static_cast<juce::int64>(inJob.configurationRevision));
    object->setProperty("state", juce::String(stateToString(inJob.state)));
    object->setProperty("zeroNotes", inJob.zeroNotes);
    object->setProperty("musicalReview", juce::String(inJob.musicalReview));

    auto* progress = new juce::DynamicObject();
    progress->setProperty("phase", juce::String(inJob.progress.phase));
    progress->setProperty("fraction", inJob.progress.fraction);
    object->setProperty("progress", var(progress));

    object->setProperty("source", toVar(inJob.source));
    object->setProperty("configuration", toVar(inJob.configuration));

    if (inJob.stemProvenance.has_value()) {
        object->setProperty("stemProvenance", toVar(*inJob.stemProvenance));
    }

    object->setProperty("artifacts", toVar(inJob.artifacts));

    juce::Array<var> warnings;

    for (const std::string& warning: inJob.warnings) {
        warnings.add(var(juce::String(warning)));
    }

    object->setProperty("warnings", warnings);

    juce::Array<var> errors;

    for (const std::string& error: inJob.errors) {
        errors.add(var(juce::String(error)));
    }

    object->setProperty("errors", errors);
    object->setProperty("codeFingerprint", juce::String(inJob.codeFingerprint));
    object->setProperty("enqueuedAtUnixMs", inJob.enqueuedAtUnixMs);
    object->setProperty("settledAtUnixMs", inJob.settledAtUnixMs);
    return var(object);
}

std::optional<Job> jobFromVar(const var& inValue, std::string* outError)
{
    const auto fail = [outError](const char* inReason) -> std::optional<Job> {
        if (outError != nullptr) {
            *outError = inReason;
        }

        return std::nullopt;
    };

    if (!inValue.isObject()) {
        return fail("a job record must be a JSON object");
    }

    Job job;
    int schema_version = CURRENT_SCHEMA_VERSION;
    std::string state_text = "queued";
    std::string workflow_text = "mixed";
    std::string processing_text = "off";
    std::string model_text = "medium";

    if (!readInt(inValue, "schemaVersion", schema_version) || !readString(inValue, "id", job.id)
        || !readInt(inValue, "attemptCount", job.attemptCount)
        || !readString(inValue, "attemptId", job.attemptId)
        || !readUInt64(inValue, "configurationRevision", job.configurationRevision)
        || !readString(inValue, "state", state_text) || !readBool(inValue, "zeroNotes", job.zeroNotes)
        || !readString(inValue, "musicalReview", job.musicalReview)
        || !readString(inValue, "codeFingerprint", job.codeFingerprint)
        || !readDouble(inValue, "enqueuedAtUnixMs", job.enqueuedAtUnixMs)
        || !readDouble(inValue, "settledAtUnixMs", job.settledAtUnixMs)) {
        return fail("a job field has the wrong type");
    }

    if (!readStringList(inValue, "warnings", job.warnings, MAX_WARNINGS)
        || !readStringList(inValue, "errors", job.errors, MAX_ERRORS)) {
        return fail("a job warning or error list is malformed");
    }

    job.schemaVersion = schema_version;

    const auto state = stateFromString(state_text);

    if (!state.has_value()) {
        return fail("unknown job state");
    }

    job.state = *state;

    {
        const var progress = inValue["progress"];

        if (progress.isObject()) {
            if (!readString(progress, "phase", job.progress.phase)
                || !readDouble(progress, "fraction", job.progress.fraction)) {
                return fail("the progress record is malformed");
            }
        }
    }

    {
        const var fingerprint = inValue["source"];

        if (!fingerprint.isObject()
            || !readString(fingerprint, "path", job.source.path)
            || !readInt64(fingerprint, "sizeBytes", job.source.sizeBytes)
            || !readInt64(fingerprint, "modificationMs", job.source.modificationMs)
            || !readString(fingerprint, "contentHash", job.source.contentHash)
            || !readDouble(fingerprint, "durationSeconds", job.source.durationSeconds)
            || !readDouble(fingerprint, "sampleRate", job.source.sampleRate)) {
            return fail("the source fingerprint is malformed");
        }
    }

    {
        const var configuration = inValue["configuration"];

        if (!configuration.isObject()) {
            return fail("the configuration is missing");
        }

        if (!readInt(configuration, "schemaVersion", job.configuration.schemaVersion)
            || !readString(configuration, "workflow", workflow_text)
            || !readBool(configuration, "automatic", job.configuration.automatic)
            || !readString(configuration, "profileId", job.configuration.profileId)
            || !readString(configuration, "profileName", job.configuration.profileName)) {
            return fail("a configuration field has the wrong type");
        }

        const auto workflow = workflowFromString(workflow_text);

        if (!workflow.has_value()) {
            return fail("unknown workflow");
        }

        job.configuration.workflow = *workflow;

        if (configuration.hasProperty("groups")) {
            const var groups = configuration["groups"];

            if (!groups.isArray() || groups.getArray()->size() > static_cast<int>(MAX_GROUPS)) {
                return fail("the instrument groups are malformed");
            }

            job.configuration.groups.clear();

            for (const var& group: *groups.getArray()) {
                if (!isIntegral(group)) {
                    return fail("an instrument group is not an integer");
                }

                job.configuration.groups.push_back(static_cast<int>(group));
            }
        }

        const var range = configuration["range"];

        if (range.isObject()
            && (!readBool(range, "enabled", job.configuration.range.enabled)
                || !readInt(range, "minPitch", job.configuration.range.minPitch)
                || !readInt(range, "maxPitch", job.configuration.range.maxPitch))) {
            return fail("the range filter is malformed");
        }

        const var processing = configuration["processing"];

        if (processing.isObject()) {
            if (!readString(processing, "mode", processing_text)
                || !readDouble(processing, "maxDisplacementSeconds", job.configuration.processing.maxDisplacementSeconds)
                || !readDouble(processing, "minConfidence", job.configuration.processing.minConfidence)
                || !readDouble(processing, "strength", job.configuration.processing.strength)
                || !readInt(processing, "minVelocity", job.configuration.processing.minVelocity)
                || !readInt(processing, "maxVelocity", job.configuration.processing.maxVelocity)) {
                return fail("the optional processing record is malformed");
            }

            const auto mode = processingModeFromString(processing_text);

            if (!mode.has_value()) {
                return fail("unknown processing mode");
            }

            job.configuration.processing.mode = *mode;
        }

        const var export_settings = configuration["export"];

        if (export_settings.isObject()) {
            if (!readString(export_settings, "destinationDirectory", job.configuration.exportSettings.destinationDirectory)
                || !readString(export_settings, "baseName", job.configuration.exportSettings.baseName)
                || !readInt(export_settings, "overflowMode", job.configuration.exportSettings.overflowMode)
                || !readBool(export_settings, "useSourceTempo", job.configuration.exportSettings.useSourceTempo)
                || !readDouble(export_settings, "exportTempo", job.configuration.exportSettings.exportTempo)) {
                return fail("the export record is malformed");
            }
        }

        const var inference = configuration["inference"];

        if (inference.isObject()) {
            if (!readString(inference, "modelSize", model_text)
                || !readString(inference, "requestedDevice", job.configuration.inference.requestedDevice)
                || !readString(inference, "modelDigest", job.configuration.inference.modelDigest)) {
                return fail("the inference record is malformed");
            }

            const auto parsed_size = [](const std::string& inText) -> std::optional<ModelSize> {
                for (const ModelSize size: ALL_MODEL_SIZES) {
                    if (inText == modelSizeToString(size)) {
                        return size;
                    }
                }

                return std::nullopt;
            }(model_text);

            if (!parsed_size.has_value()) {
                return fail("unknown model size");
            }

            job.configuration.inference.modelSize = *parsed_size;
        }
    }

    if (inValue.hasProperty("stemProvenance")) {
        const var provenance = inValue["stemProvenance"];

        if (!provenance.isObject()) {
            return fail("the saved-stem provenance is malformed");
        }

        StemProvenance parsed;

        if (!readString(provenance, "setId", parsed.setId) || !readString(provenance, "stemId", parsed.stemId)
            || !readString(provenance, "originalSourceHash", parsed.originalSourceHash)
            || !readString(provenance, "stemContentHash", parsed.stemContentHash)
            || !readDouble(provenance, "sourceOffsetSeconds", parsed.sourceOffsetSeconds)) {
            return fail("the saved-stem provenance is malformed");
        }

        job.stemProvenance = parsed;
    }

    {
        const var artifacts = inValue["artifacts"];

        if (artifacts.isObject()) {
            if (!readBool(artifacts, "completed", job.artifacts.completed)
                || !readString(artifacts, "baseMidiName", job.artifacts.baseMidiName)
                || !readString(artifacts, "baseMidiDigest", job.artifacts.baseMidiDigest)
                || !readInt64(artifacts, "baseMidiBytes", job.artifacts.baseMidiBytes)
                || !readString(artifacts, "proposalMidiName", job.artifacts.proposalMidiName)
                || !readString(artifacts, "proposalDigest", job.artifacts.proposalDigest)
                || !readInt64(artifacts, "proposalBytes", job.artifacts.proposalBytes)
                || !readBool(artifacts, "proposalUnaccepted", job.artifacts.proposalUnaccepted)
                || !readString(artifacts, "stateName", job.artifacts.stateName)
                || !readString(artifacts, "stateDigest", job.artifacts.stateDigest)
                || !readString(artifacts, "manifestName", job.artifacts.manifestName)) {
                return fail("the artifacts record is malformed");
            }
        }
    }

    std::string error;

    if (!job.valid(&error)) {
        return fail(error.c_str());
    }

    return job;
}

std::string serialize(const Job& inJob)
{
    return juce::JSON::toString(toVar(inJob), false, 15).toStdString();
}

std::optional<Job> parse(const std::string& inJson, std::string* outError)
{
    juce::var value;
    const juce::Result result = juce::JSON::parse(juce::String(inJson), value);

    if (result.failed()) {
        if (outError != nullptr) {
            *outError = result.getErrorMessage().toStdString();
        }

        return std::nullopt;
    }

    if (value.isVoid()) {
        if (outError != nullptr) {
            *outError = "the job JSON is empty";
        }

        return std::nullopt;
    }

    return jobFromVar(value, outError);
}
} // namespace BatchJob
