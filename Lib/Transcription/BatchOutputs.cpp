#include "BatchOutputs.h"

#include <cmath>
#include <filesystem>

namespace BatchOutputs
{
namespace
{
using juce::Identifier;
using juce::var;

bool readString(const var& inObject, const Identifier& inKey, std::string& outValue)
{
    if (!inObject.hasProperty(inKey)) {
        return true;
    }

    const var& value = inObject[inKey];

    if (!value.isString()) {
        return false;
    }

    outValue = value.toString().toStdString();
    return true;
}

bool readBool(const var& inObject, const Identifier& inKey, bool& outValue)
{
    if (!inObject.hasProperty(inKey)) {
        return true;
    }

    const var& value = inObject[inKey];

    if (!value.isBool()) {
        return false;
    }

    outValue = static_cast<bool>(value);
    return true;
}

bool readDouble(const var& inObject, const Identifier& inKey, double& outValue)
{
    if (!inObject.hasProperty(inKey)) {
        return true;
    }

    const var& value = inObject[inKey];

    if (!(value.isInt() || value.isInt64() || value.isDouble())) {
        return false;
    }

    const double read = static_cast<double>(value);

    if (!std::isfinite(read)) {
        return false;
    }

    outValue = read;
    return true;
}

bool readInt64(const var& inObject, const Identifier& inKey, std::int64_t& outValue)
{
    if (!inObject.hasProperty(inKey)) {
        return true;
    }

    const var& value = inObject[inKey];

    if (!(value.isInt() || value.isInt64() || value.isDouble())) {
        return false;
    }

    outValue = static_cast<std::int64_t>(value);
    return true;
}
} // namespace

MidiSummary validateMidiFile(const juce::File& inFile)
{
    MidiSummary summary;

    if (!inFile.existsAsFile()) {
        summary.error = "the MIDI file does not exist";
        return summary;
    }

    if (inFile.getSize() == 0) {
        summary.error = "the MIDI file is empty";
        return summary;
    }

    juce::MidiFile midi;
    juce::FileInputStream stream(inFile);

    if (!stream.openedOk()) {
        summary.error = "the MIDI file could not be opened";
        return summary;
    }

    if (stream.readIntBigEndian() != 0x4d546864 || stream.readIntBigEndian() != 6) {
        summary.error = "Invalid MIDI header"; return summary;
    }
    stream.readShortBigEndian();
    const auto trackCount = static_cast<unsigned short>(stream.readShortBigEndian());
    stream.readShortBigEndian();
    if (trackCount == 0) { summary.error = "MIDI has no conductor track"; return summary; }
    for (unsigned int i = 0; i < trackCount; ++i) {
        if (stream.getPosition() + 8 > stream.getTotalLength() || stream.readIntBigEndian() != 0x4d54726b) {
            summary.error = "Truncated MIDI track header"; return summary;
        }
        const auto length = static_cast<unsigned int>(stream.readIntBigEndian());
        if (static_cast<juce::int64>(length) > stream.getTotalLength() - stream.getPosition()) {
            summary.error = "Truncated MIDI track"; return summary;
        }
        stream.setPosition(stream.getPosition() + length);
    }
    if (stream.getPosition() != stream.getTotalLength()) { summary.error = "Unexpected trailing MIDI data"; return summary; }
    stream.setPosition(0);
    // Parse events after validating the outer chunk framing.
    if (!midi.readFrom(stream)) {
        summary.error = "the MIDI file could not be parsed (truncated or malformed)";
        return summary;
    }

    midi.convertTimestampTicksToSeconds();
    for (int track_index = 0; track_index < midi.getNumTracks(); ++track_index) {
        const juce::MidiMessageSequence* track = midi.getTrack(track_index);

        if (track == nullptr) {
            continue;
        }

        for (int event_index = 0; event_index < track->getNumEvents(); ++event_index) {
            const juce::MidiMessage& message = track->getEventPointer(event_index)->message;

            if (message.isNoteOn()) {
                ++summary.noteCount;
                summary.channels.insert(message.getChannel());
            }

            if (message.isNoteOff()) {
                summary.maxEndSeconds = std::max(summary.maxEndSeconds, message.getTimeStamp());
            }
        }
    }

    // Program changes carry the instrument routing; collect them per track.
    for (int track_index = 0; track_index < midi.getNumTracks(); ++track_index) {
        const juce::MidiMessageSequence* track = midi.getTrack(track_index);

        if (track == nullptr) {
            continue;
        }

        for (int event_index = 0; event_index < track->getNumEvents(); ++event_index) {
            const juce::MidiMessage& message = track->getEventPointer(event_index)->message;

            if (message.isProgramChange()) {
                summary.programs.insert(message.getProgramChangeNumber());
                summary.channels.insert(message.getChannel());
            }
        }
    }

    summary.valid = true;
    return summary;
}

NameReservation reserveUniqueName(const juce::File& inDirectory,
                                  const std::string& inBaseName,
                                  const std::string& inToken,
                                  const juce::String& inExtension)
{
    NameReservation reservation;

    if (!BatchJob::isSafeBaseName(inBaseName) || !BatchJob::isSafeBaseName(inToken)) {
        reservation.error = "the base name or token is not a safe file name";
        return reservation;
    }

    const std::string stem = inBaseName + "-" + inToken;

    for (int attempt = 0; attempt < 1000; ++attempt) {
        const std::string candidate = attempt == 0 ? stem : stem + "-" + std::to_string(attempt);
        const juce::File file = inDirectory.getChildFile(juce::String(candidate) + inExtension);

        const auto state = file.getSiblingFile(file.getFileNameWithoutExtension() + ".state.xml");
        const auto proposal = file.getSiblingFile(file.getFileNameWithoutExtension() + ".unaccepted.mid");
        const auto manifest = file.getSiblingFile(manifestNameFor(file.getFileName().toStdString()));
        if (!file.exists() && !stageFileFor(file).exists() && !state.exists() && !stageFileFor(state).exists()
            && !proposal.exists() && !stageFileFor(proposal).exists() && !manifest.exists()) {
            reservation.ok = true;
            reservation.file = file;
            return reservation;
        }
    }

    reservation.error = "could not find an unused output name after 1000 attempts";
    return reservation;
}

juce::File stageFileFor(const juce::File& inFinalFile)
{
    return inFinalFile.getSiblingFile(inFinalFile.getFileName() + ".part");
}

bool isInside(const juce::File& inDirectory, const juce::File& inCandidate)
{
    const auto directory = canonical(inDirectory);
    const auto candidate = canonical(inCandidate);
    return candidate.isAChildOf(directory) && candidate != directory;
}

juce::File canonical(const juce::File& inFile)
{
    std::error_code error;
    const auto path = std::filesystem::weakly_canonical(std::filesystem::path(inFile.getFullPathName().toStdString()), error);
    return error ? inFile : juce::File(juce::String(path.string()));
}

bool sameFile(const juce::File& inA, const juce::File& inB)
{
    if (canonical(inA).getFullPathName().equalsIgnoreCase(canonical(inB).getFullPathName())) {
        return true;
    }

    const juce::File& linked_a = inA.getLinkedTarget();
    const juce::File& linked_b = inB.getLinkedTarget();

    return linked_a != juce::File {} && linked_b != juce::File {} && linked_a == linked_b;
}

std::string digestFile(const juce::File& inFile, bool& outOk)
{
    if (!inFile.existsAsFile()) {
        outOk = false;
        return {};
    }

    juce::FileInputStream stream(inFile);
    if (!stream.openedOk()) { outOk = false; return {}; }
    const juce::SHA256 hash(stream);
    outOk = stream.getStatus().wasOk();
    return hash.toHexString().toStdString();
}

bool Manifest::valid(std::string* outError) const
{
    if (schemaVersion < 1 || schemaVersion > CURRENT_MANIFEST_VERSION) {
        if (outError != nullptr) {
            *outError = "unsupported manifest schema version";
        }

        return false;
    }

    if (jobId.empty() || attemptId.empty()) {
        if (outError != nullptr) {
            *outError = "the manifest is missing its job or attempt identity";
        }

        return false;
    }

    if (baseMidiName.empty() || !BatchJob::isSafeBaseName(baseMidiName)
        || !BatchJob::isSafeBaseName(stateName) || baseMidiDigest.size() != 64 || stateDigest.size() != 64
        || sourceContentHash.size() != 64 || configurationFingerprint.size() != 64
        || baseMidiBytes <= 0 || !std::isfinite(createdAtUnixMs)) {
        if (outError != nullptr) {
            *outError = "the manifest's base MIDI name is missing or unsafe";
        }

        return false;
    }

    if (!proposalMidiName.empty() && (!BatchJob::isSafeBaseName(proposalMidiName)
        || proposalDigest.size() != 64 || proposalBytes <= 0 || !proposalUnaccepted)) {
        if (outError != nullptr) {
            *outError = "the manifest's proposal name is unsafe";
        }

        return false;
    }

    if (stemProvenance.has_value() && !stemProvenance->valid(outError)) {
        return false;
    }

    return true;
}

juce::var toVar(const Manifest& inManifest)
{
    auto* object = new juce::DynamicObject();
    object->setProperty("schemaVersion", inManifest.schemaVersion);
    object->setProperty("jobId", juce::String(inManifest.jobId));
    object->setProperty("attemptId", juce::String(inManifest.attemptId));
    object->setProperty("sourcePath", juce::String(inManifest.sourcePath));
    object->setProperty("sourceContentHash", juce::String(inManifest.sourceContentHash));
    object->setProperty("configurationFingerprint", juce::String(inManifest.configurationFingerprint));
    object->setProperty("configurationJson", juce::String(inManifest.configurationJson));

    if (inManifest.stemProvenance.has_value()) {
        object->setProperty("stemProvenance", BatchJob::toVar(*inManifest.stemProvenance));
    }

    object->setProperty("codeFingerprint", juce::String(inManifest.codeFingerprint));
    object->setProperty("onsetAlgorithmVersion", inManifest.onsetAlgorithmVersion);
    object->setProperty("dynamicsEstimatorVersion", inManifest.dynamicsEstimatorVersion);
    object->setProperty("baseMidiName", juce::String(inManifest.baseMidiName));
    object->setProperty("baseMidiDigest", juce::String(inManifest.baseMidiDigest));
    object->setProperty("baseMidiBytes", static_cast<juce::int64>(inManifest.baseMidiBytes));
    object->setProperty("stateName", juce::String(inManifest.stateName));
    object->setProperty("stateDigest", juce::String(inManifest.stateDigest));
    object->setProperty("proposalMidiName", juce::String(inManifest.proposalMidiName));
    object->setProperty("proposalDigest", juce::String(inManifest.proposalDigest));
    object->setProperty("proposalBytes", static_cast<juce::int64>(inManifest.proposalBytes));
    object->setProperty("proposalUnaccepted", inManifest.proposalUnaccepted);
    object->setProperty("processingMode", juce::String(inManifest.processingMode));
    object->setProperty("zeroNotes", inManifest.zeroNotes);
    object->setProperty("musicalReview", juce::String(inManifest.musicalReview));
    object->setProperty("createdAtUnixMs", inManifest.createdAtUnixMs);
    return var(object);
}

std::optional<Manifest> manifestFromVar(const var& inValue, std::string* outError)
{
    const auto fail = [outError](const char* inReason) -> std::optional<Manifest> {
        if (outError != nullptr) {
            *outError = inReason;
        }

        return std::nullopt;
    };

    if (!inValue.isObject()) {
        return fail("the manifest is not a JSON object");
    }

    Manifest manifest;
    int schema_version = CURRENT_MANIFEST_VERSION;

    if (!(inValue["schemaVersion"].isVoid() || inValue["schemaVersion"].isInt() || inValue["schemaVersion"].isInt64()
          || inValue["schemaVersion"].isDouble())) {
        return fail("the manifest schema version is not an integer");
    }

    if (!inValue["schemaVersion"].isVoid()) {
        schema_version = static_cast<int>(inValue["schemaVersion"]);
    }

    manifest.schemaVersion = schema_version;

    if (!readString(inValue, "jobId", manifest.jobId) || !readString(inValue, "attemptId", manifest.attemptId)
        || !readString(inValue, "sourcePath", manifest.sourcePath)
        || !readString(inValue, "sourceContentHash", manifest.sourceContentHash)
        || !readString(inValue, "configurationFingerprint", manifest.configurationFingerprint)
        || !readString(inValue, "configurationJson", manifest.configurationJson)
        || !readString(inValue, "codeFingerprint", manifest.codeFingerprint)
        || !readString(inValue, "baseMidiName", manifest.baseMidiName)
        || !readString(inValue, "baseMidiDigest", manifest.baseMidiDigest)
        || !readInt64(inValue, "baseMidiBytes", manifest.baseMidiBytes)
        || !readString(inValue, "stateName", manifest.stateName)
        || !readString(inValue, "stateDigest", manifest.stateDigest)
        || !readString(inValue, "proposalMidiName", manifest.proposalMidiName)
        || !readString(inValue, "proposalDigest", manifest.proposalDigest)
        || !readInt64(inValue, "proposalBytes", manifest.proposalBytes)
        || !readBool(inValue, "proposalUnaccepted", manifest.proposalUnaccepted)
        || !readString(inValue, "processingMode", manifest.processingMode)
        || !readBool(inValue, "zeroNotes", manifest.zeroNotes)
        || !readString(inValue, "musicalReview", manifest.musicalReview)
        || !readDouble(inValue, "createdAtUnixMs", manifest.createdAtUnixMs)) {
        return fail("a manifest field has the wrong type");
    }

    if (inValue.hasProperty("stemProvenance")) {
        const var provenance = inValue["stemProvenance"];

        if (!provenance.isObject()) {
            return fail("the saved-stem provenance is malformed");
        }

        BatchJob::StemProvenance parsed;

        if (!readString(provenance, "setId", parsed.setId) || !readString(provenance, "stemId", parsed.stemId)
            || !readString(provenance, "originalSourceHash", parsed.originalSourceHash)
            || !readString(provenance, "stemContentHash", parsed.stemContentHash)
            || !readDouble(provenance, "sourceOffsetSeconds", parsed.sourceOffsetSeconds)) {
            return fail("the saved-stem provenance is malformed");
        }

        manifest.stemProvenance = parsed;
    }

    for (const auto key : {"onsetAlgorithmVersion", "dynamicsEstimatorVersion"}) {
        if (inValue.hasProperty(key) && !inValue[key].isInt()) return fail("Malformed processing algorithm version");
    }
    if (inValue.hasProperty("onsetAlgorithmVersion")) manifest.onsetAlgorithmVersion = static_cast<int>(inValue["onsetAlgorithmVersion"]);
    if (inValue.hasProperty("dynamicsEstimatorVersion")) manifest.dynamicsEstimatorVersion = static_cast<int>(inValue["dynamicsEstimatorVersion"]);
    std::string error;

    if (!manifest.valid(&error)) {
        return fail(error.c_str());
    }

    return manifest;
}

bool writeManifest(const juce::File& inFile, const Manifest& inManifest, std::string* outError)
{
    std::string error;

    if (!inManifest.valid(&error)) {
        if (outError != nullptr) {
            *outError = error;
        }

        return false;
    }

    const juce::Result directory_ok = inFile.getParentDirectory().createDirectory();

    if (directory_ok.failed()) {
        if (outError != nullptr) {
            *outError = "could not create the manifest directory";
        }

        return false;
    }

    const juce::String text = juce::JSON::toString(toVar(inManifest), false, 15);

    if (!inFile.replaceWithText(text, false, false, "\n")) {
        if (outError != nullptr) {
            *outError = "could not write the manifest";
        }

        return false;
    }

    return true;
}

std::optional<Manifest> readManifest(const juce::File& inFile, std::string* outError)
{
    if (!inFile.existsAsFile()) {
        if (outError != nullptr) {
            *outError = "the manifest does not exist";
        }

        return std::nullopt;
    }

    if (inFile.getSize() > 1024 * 1024) {
        if (outError) *outError = "Manifest exceeds the 1 MiB limit";
        return std::nullopt;
    }
    juce::var value;
    const juce::Result result = juce::JSON::parse(inFile.loadFileAsString(), value);

    if (result.failed()) {
        if (outError != nullptr) {
            *outError = result.getErrorMessage().toStdString();
        }

        return std::nullopt;
    }

    return manifestFromVar(value, outError);
}

std::vector<juce::File> stagedArtifacts(const juce::File& inDirectory, const juce::String& inNamePrefix)
{
    std::vector<juce::File> staged;

    if (!inDirectory.isDirectory()) {
        return staged;
    }

    for (const juce::DirectoryEntry& entry: juce::RangedDirectoryIterator(inDirectory, false, "*", juce::File::findFiles)) {
        const juce::File file = entry.getFile();

        if (file.getFileName().endsWith(".part") && file.getFileName().startsWith(inNamePrefix)) {
            staged.push_back(file);
        }
    }

    return staged;
}

juce::String manifestNameFor(const std::string& inBaseName)
{
    return juce::String(inBaseName) + ".manifest.json";
}
} // namespace BatchOutputs
