#include "StemSet.h"
#include "GuitarSplit.h"

#include <algorithm>
#include <cmath>
#include <set>

#include "BatchOutputs.h"

namespace StemSet
{
namespace
{
using juce::Identifier;
using juce::var;

bool isHexDigest(const std::string& inText)
{
    if (inText.size() != 64) {
        return false;
    }

    return std::all_of(inText.begin(), inText.end(), [](const char inCharacter) {
        return (inCharacter >= '0' && inCharacter <= '9') || (inCharacter >= 'a' && inCharacter <= 'f')
               || (inCharacter >= 'A' && inCharacter <= 'F');
    });
}

bool isSafeToken(const std::string& inText, std::size_t inMaxLength)
{
    if (inText.empty() || inText.size() > inMaxLength) {
        return false;
    }

    for (const char character: inText) {
        const bool safe = (character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z')
                          || (character >= '0' && character <= '9') || character == '.' || character == '-'
                          || character == '_';

        if (!safe) {
            return false;
        }
    }

    return true;
}

bool isSafeRepo(const std::string& inText, std::size_t inMaxLength)
{
    if (inText.empty() || inText.size() > inMaxLength || inText.front() == '/' || inText.back() == '/') {
        return false;
    }

    for (std::size_t index = 0; index < inText.size(); ++index) {
        const char character = inText[index];
        const bool safe = (character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z')
                          || (character >= '0' && character <= '9') || character == '.' || character == '-'
                          || character == '_' || character == '/';

        if (!safe || (character == '/' && inText[index - 1] == '/')) {
            return false;
        }
    }

    return true;
}

bool hasNoTraversal(const std::string& inText)
{
    std::size_t start = 0;

    while (start <= inText.size()) {
        const std::size_t end = inText.find('/', start);
        const std::string component =
            inText.substr(start, end == std::string::npos ? std::string::npos : end - start);

        if (component.empty() || component == "." || component == "..") {
            return false;
        }

        if (end == std::string::npos) {
            break;
        }

        start = end + 1;
    }

    return true;
}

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

bool readInt(const var& inObject, const Identifier& inKey, int& outValue)
{
    if (!inObject.hasProperty(inKey)) {
        return true;
    }

    const var& value = inObject[inKey];

    if (!(value.isInt() || value.isInt64() || value.isDouble())) {
        return false;
    }

    outValue = static_cast<int>(value);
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

bool fail(std::string* outError, const char* inReason)
{
    if (outError != nullptr) {
        *outError = inReason;
    }

    return false;
}
} // namespace

bool Checkpoint::valid(std::string* outError) const
{
    if (!isSafeToken(filename, 255) || !isHexDigest(sha256) || sizeBytes <= 0) {
        return fail(outError, "a checkpoint identity is missing or malformed");
    }

    return true;
}

bool Settings::valid(std::string* outError) const
{
    if (guitarSplitMode != "none" && guitarSplitMode != GuitarSplit::ALGORITHM)
        return fail(outError, "unsupported guitar-split algorithm");
    if (!isSafeToken(model, 128) || !isSafeToken(device, 64) || shifts < 0 || shifts > 16 || !std::isfinite(overlap)
        || overlap < 0.0 || overlap > 1.0 || !std::isfinite(segmentSeconds) || segmentSeconds < 0.0
        || segmentSeconds > 120.0
        || (clipMode != "rescale" && clipMode != "clamp" && clipMode != "tanh" && clipMode != "none")) {
        return fail(outError, "the Demucs settings are malformed");
    }

    return true;
}

bool Model::valid(std::string* outError) const
{
    if (!isSafeToken(name, 128) || !isSafeRepo(repo, 255) || revision.empty() || revision.size() > 128
        || checkpoints.empty() || checkpoints.size() > MAX_CHECKPOINTS) {
        return fail(outError, "the model identity is missing or malformed");
    }

    for (const char character: revision) {
        const bool safe = (character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z')
                          || (character >= '0' && character <= '9') || character == '-' || character == '_'
                          || character == '.';

        if (!safe) {
            return fail(outError, "the model revision is malformed");
        }
    }

    for (const Checkpoint& checkpoint: checkpoints) {
        if (!checkpoint.valid(outError)) {
            return false;
        }
    }

    return true;
}

std::string Model::identity() const
{
    std::string identity = name + "|" + repo + "|" + revision;

    for (const Checkpoint& checkpoint: checkpoints) {
        identity += "|" + checkpoint.filename + ":" + checkpoint.sha256 + ":" + std::to_string(checkpoint.sizeBytes);
    }

    return identity;
}

bool Runtime::valid(std::string* outError) const
{
    if (pythonVersion.empty() || pythonVersion.size() > MAX_TEXT_LENGTH || demucsVersion.empty()
        || demucsVersion.size() > MAX_TEXT_LENGTH || torchVersion.empty() || torchVersion.size() > MAX_TEXT_LENGTH) {
        return fail(outError, "the runtime versions are missing");
    }

    return true;
}

bool Source::valid(std::string* outError) const
{
    if (path.empty() || path.size() > MAX_PATH_LENGTH || !juce::File::isAbsolutePath(juce::String(path))
        || !isHexDigest(contentHash) || sizeBytes <= 0 || !std::isfinite(sampleRate) || sampleRate < 8000.0
        || sampleRate > 384000.0 || channels < 1 || channels > 8 || frames <= 0
        || !std::isfinite(durationSeconds) || durationSeconds <= 0.0) {
        return fail(outError, "the source identity is missing or malformed");
    }

    return true;
}

bool Stem::valid(std::string* outError) const
{
    if (!isSafeToken(id, 64) || displayName.empty() || displayName.size() > MAX_TEXT_LENGTH
        || relativePath.empty() || relativePath.size() > MAX_PATH_LENGTH || relativePath.find('\\') != std::string::npos
        || !hasNoTraversal(relativePath) || !juce::String(relativePath).endsWithIgnoreCase(".wav")
        || !isHexDigest(contentHash) || sizeBytes <= 0 || sizeBytes > MAX_STEM_BYTES || !std::isfinite(sampleRate)
        || sampleRate < 8000.0 || sampleRate > 384000.0 || channels < 1 || channels > 8 || frames <= 0) {
        return fail(outError, "a stem identity is missing or malformed");
    }

    return true;
}

bool Manifest::valid(std::string* outError) const
{
    if (schemaVersion < 1 || schemaVersion > CURRENT_SCHEMA_VERSION) {
        return fail(outError, "unsupported stem-set schema version");
    }

    if (!isSafeToken(setId, 128) || !std::isfinite(createdAtUnixMs) || createdAtUnixMs <= 0.0) {
        return fail(outError, "the stem-set identity is missing or malformed");
    }

    if (!source.valid(outError) || !settings.valid(outError) || !model.valid(outError) || !runtime.valid(outError)) {
        return false;
    }
    if (!std::isfinite(guitarSplitGain) || guitarSplitGain <= 0.0 || guitarSplitGain > 1.0)
        return fail(outError, "the common guitar gain is invalid");
    if (settings.guitarSplitMode != "none") {
        if (schemaVersion < 2 || source.channels != 2 || settings.model != "htdemucs_6s")
            return fail(outError, "two-guitar sets require schema 2, stereo input and htdemucs_6s");
        for (const auto* id : {"drums", "bass", "other", "vocals", "guitar", "piano", "guitar_1", "guitar_2"})
            if (!findStem(id)) return fail(outError, "a native or derived guitar stem is missing");
    }

    if (stems.empty() || stems.size() > MAX_STEMS) {
        return fail(outError, "the stem set must contain between 1 and 16 stems");
    }

    std::set<std::string> ids;
    std::set<std::string> paths;

    for (const Stem& stem: stems) {
        if (!stem.valid(outError)) {
            return false;
        }

        if (!ids.insert(stem.id).second || !paths.insert(stem.relativePath).second) {
            return fail(outError, "two stems share an identity or path");
        }
    }

    return true;
}

std::string Manifest::reuseIdentity() const
{
    return model.identity() + "|" + settings.model + "|" + settings.device + "|" + std::to_string(settings.shifts)
           + "|" + juce::String(settings.overlap, 8).toStdString() + "|"
           + juce::String(settings.segmentSeconds, 8).toStdString() + "|" + (settings.int24 ? "24" : "16")
           + "|" + settings.clipMode + "|" + settings.guitarSplitMode;
}

const Stem* Manifest::findStem(const std::string& inId) const
{
    for (const Stem& stem: stems) {
        if (stem.id == inId) {
            return &stem;
        }
    }

    return nullptr;
}

bool probeWav(const juce::File& inFile, double& outSampleRate, int& outChannels, std::int64_t& outFrames,
              std::string* outError)
{
    outSampleRate = 0.0;
    outChannels = 0;
    outFrames = 0;

    if (!inFile.existsAsFile()) {
        return fail(outError, "the WAV file does not exist");
    }

    juce::WavAudioFormat format;
    std::unique_ptr<juce::AudioFormatReader> reader(format.createReaderFor(new juce::FileInputStream(inFile), true));

    if (reader == nullptr) {
        return fail(outError, "the WAV file could not be opened");
    }

    outSampleRate = reader->sampleRate;
    outChannels = static_cast<int>(reader->numChannels);
    outFrames = reader->lengthInSamples;

    if (outSampleRate <= 0.0 || outChannels <= 0 || outFrames <= 0) {
        return fail(outError, "the WAV file has no audio");
    }

    return true;
}

std::string digestFile(const juce::File& inFile, std::string* outError)
{
    bool ok = false;
    const std::string digest = BatchOutputs::digestFile(inFile, ok);

    if (!ok || digest.size() != 64) {
        if (outError != nullptr) {
            *outError = "the file could not be hashed";
        }

        return {};
    }

    return digest;
}

juce::var toVar(const Manifest& inManifest)
{
    auto* object = new juce::DynamicObject();
    object->setProperty("schemaVersion", inManifest.schemaVersion);
    object->setProperty("setId", juce::String(inManifest.setId));
    object->setProperty("createdAtUnixMs", inManifest.createdAtUnixMs);

    auto* source = new juce::DynamicObject();
    source->setProperty("path", juce::String(inManifest.source.path));
    source->setProperty("contentHash", juce::String(inManifest.source.contentHash));
    source->setProperty("sizeBytes", static_cast<juce::int64>(inManifest.source.sizeBytes));
    source->setProperty("sampleRate", inManifest.source.sampleRate);
    source->setProperty("channels", inManifest.source.channels);
    source->setProperty("frames", static_cast<juce::int64>(inManifest.source.frames));
    source->setProperty("durationSeconds", inManifest.source.durationSeconds);
    object->setProperty("source", var(source));

    auto* settings = new juce::DynamicObject();
    settings->setProperty("model", juce::String(inManifest.settings.model));
    settings->setProperty("device", juce::String(inManifest.settings.device));
    settings->setProperty("shifts", inManifest.settings.shifts);
    settings->setProperty("overlap", inManifest.settings.overlap);
    settings->setProperty("segmentSeconds", inManifest.settings.segmentSeconds);
    settings->setProperty("int24", inManifest.settings.int24);
    settings->setProperty("clipMode", juce::String(inManifest.settings.clipMode));
    settings->setProperty("guitarSplitMode", juce::String(inManifest.settings.guitarSplitMode));
    if (inManifest.settings.guitarSplitMode != "none") {
        settings->setProperty("guitarSplitFftSize", GuitarSplit::FFT_SIZE);
        settings->setProperty("guitarSplitHopSize", GuitarSplit::HOP_SIZE);
        settings->setProperty("guitarSplitMaskPower", GuitarSplit::MASK_POWER);
        juce::Array<var> inputs;
        for (const auto* id : {"guitar", "other", "piano", "vocals"}) inputs.add(juce::String(id));
        settings->setProperty("guitarSplitInputs", inputs);
    }
    object->setProperty("guitarSplitGain", inManifest.guitarSplitGain);
    object->setProperty("settings", var(settings));

    auto* model = new juce::DynamicObject();
    model->setProperty("name", juce::String(inManifest.model.name));
    model->setProperty("repo", juce::String(inManifest.model.repo));
    model->setProperty("revision", juce::String(inManifest.model.revision));
    juce::Array<var> checkpoints;

    for (const Checkpoint& checkpoint: inManifest.model.checkpoints) {
        auto* item = new juce::DynamicObject();
        item->setProperty("filename", juce::String(checkpoint.filename));
        item->setProperty("sha256", juce::String(checkpoint.sha256));
        item->setProperty("sizeBytes", static_cast<juce::int64>(checkpoint.sizeBytes));
        checkpoints.add(var(item));
    }

    model->setProperty("checkpoints", checkpoints);
    object->setProperty("model", var(model));

    auto* runtime = new juce::DynamicObject();
    runtime->setProperty("pythonVersion", juce::String(inManifest.runtime.pythonVersion));
    runtime->setProperty("demucsVersion", juce::String(inManifest.runtime.demucsVersion));
    runtime->setProperty("torchVersion", juce::String(inManifest.runtime.torchVersion));
    object->setProperty("runtime", var(runtime));

    juce::Array<var> stems;

    for (const Stem& stem: inManifest.stems) {
        auto* item = new juce::DynamicObject();
        item->setProperty("id", juce::String(stem.id));
        item->setProperty("displayName", juce::String(stem.displayName));
        item->setProperty("relativePath", juce::String(stem.relativePath));
        item->setProperty("contentHash", juce::String(stem.contentHash));
        item->setProperty("sizeBytes", static_cast<juce::int64>(stem.sizeBytes));
        item->setProperty("sampleRate", stem.sampleRate);
        item->setProperty("channels", stem.channels);
        item->setProperty("frames", static_cast<juce::int64>(stem.frames));
        stems.add(var(item));
    }

    object->setProperty("stems", stems);
    return var(object);
}

std::optional<Manifest> manifestFromVar(const var& inValue, std::string* outError)
{
    const auto failParse = [outError](const char* inReason) -> std::optional<Manifest> {
        if (outError != nullptr) {
            *outError = inReason;
        }

        return std::nullopt;
    };

    if (!inValue.isObject()) {
        return failParse("the stem-set manifest is not a JSON object");
    }

    Manifest manifest;

    if (!readInt(inValue, "schemaVersion", manifest.schemaVersion) || !readString(inValue, "setId", manifest.setId)
        || !readDouble(inValue, "createdAtUnixMs", manifest.createdAtUnixMs)) {
        return failParse("a stem-set field has the wrong type");
    }

    const var source = inValue["source"];

    if (!source.isObject()
        || !readString(source, "path", manifest.source.path)
        || !readString(source, "contentHash", manifest.source.contentHash)
        || !readInt64(source, "sizeBytes", manifest.source.sizeBytes)
        || !readDouble(source, "sampleRate", manifest.source.sampleRate)
        || !readInt(source, "channels", manifest.source.channels)
        || !readInt64(source, "frames", manifest.source.frames)
        || !readDouble(source, "durationSeconds", manifest.source.durationSeconds)) {
        return failParse("the source identity is malformed");
    }

    const var settings = inValue["settings"];

    if (!settings.isObject() || !readString(settings, "model", manifest.settings.model)
        || !readString(settings, "device", manifest.settings.device)
        || !readInt(settings, "shifts", manifest.settings.shifts)
        || !readDouble(settings, "overlap", manifest.settings.overlap)
        || !readDouble(settings, "segmentSeconds", manifest.settings.segmentSeconds)
        || !readBool(settings, "int24", manifest.settings.int24)
        || !readString(settings, "clipMode", manifest.settings.clipMode)) {
        return failParse("the Demucs settings are malformed");
    }
    if (settings.hasProperty("guitarSplitMode")
        && !readString(settings, "guitarSplitMode", manifest.settings.guitarSplitMode))
        return failParse("the guitar-split mode is malformed");
    if (inValue.hasProperty("guitarSplitGain")
        && !readDouble(inValue, "guitarSplitGain", manifest.guitarSplitGain))
        return failParse("the common guitar gain is malformed");
    if (manifest.settings.guitarSplitMode != "none") {
        int fft = 0, hop = 0, power = 0;
        const auto inputs = settings["guitarSplitInputs"];
        if (!inValue.hasProperty("guitarSplitGain")
            || !readInt(settings, "guitarSplitFftSize", fft) || fft != GuitarSplit::FFT_SIZE
            || !readInt(settings, "guitarSplitHopSize", hop) || hop != GuitarSplit::HOP_SIZE
            || !readInt(settings, "guitarSplitMaskPower", power) || power != GuitarSplit::MASK_POWER
            || !inputs.isArray() || inputs.getArray()->size() != 4)
            return failParse("the versioned guitar-split recipe is malformed");
        int index = 0;
        for (const auto* id : {"guitar", "other", "piano", "vocals"})
            if (!inputs[index].isString() || inputs[index++].toString() != id)
                return failParse("the guitar-split inputs are malformed");
    }

    const var model = inValue["model"];

    if (!model.isObject() || !readString(model, "name", manifest.model.name)
        || !readString(model, "repo", manifest.model.repo)
        || !readString(model, "revision", manifest.model.revision) || !model["checkpoints"].isArray()
        || model["checkpoints"].getArray()->size() > static_cast<int>(MAX_CHECKPOINTS)) {
        return failParse("the model identity is malformed");
    }

    for (const var& item: *model["checkpoints"].getArray()) {
        if (!item.isObject()) {
            return failParse("a checkpoint identity is malformed");
        }

        Checkpoint checkpoint;

        if (!readString(item, "filename", checkpoint.filename) || !readString(item, "sha256", checkpoint.sha256)
            || !readInt64(item, "sizeBytes", checkpoint.sizeBytes)) {
            return failParse("a checkpoint identity is malformed");
        }

        manifest.model.checkpoints.push_back(checkpoint);
    }

    const var runtime = inValue["runtime"];

    if (!runtime.isObject() || !readString(runtime, "pythonVersion", manifest.runtime.pythonVersion)
        || !readString(runtime, "demucsVersion", manifest.runtime.demucsVersion)
        || !readString(runtime, "torchVersion", manifest.runtime.torchVersion)) {
        return failParse("the runtime identity is malformed");
    }

    const var stems = inValue["stems"];

    if (!stems.isArray() || stems.getArray()->size() > static_cast<int>(MAX_STEMS)) {
        return failParse("the stem list is malformed");
    }

    for (const var& item: *stems.getArray()) {
        if (!item.isObject()) {
            return failParse("a stem record is malformed");
        }

        Stem stem;

        if (!readString(item, "id", stem.id) || !readString(item, "displayName", stem.displayName)
            || !readString(item, "relativePath", stem.relativePath)
            || !readString(item, "contentHash", stem.contentHash) || !readInt64(item, "sizeBytes", stem.sizeBytes)
            || !readDouble(item, "sampleRate", stem.sampleRate) || !readInt(item, "channels", stem.channels)
            || !readInt64(item, "frames", stem.frames)) {
            return failParse("a stem record is malformed");
        }

        manifest.stems.push_back(stem);
    }

    std::string error;

    if (!manifest.valid(&error)) {
        return failParse(error.c_str());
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

    if (inFile.getParentDirectory().createDirectory().failed()) {
        return fail(outError, "the stem-set directory could not be created");
    }

    const juce::File part = inFile.getSiblingFile(inFile.getFileName() + ".part");
    part.deleteFile();

    if (!part.replaceWithText(juce::JSON::toString(toVar(inManifest), false, 15), false, false, "\n")) {
        return fail(outError, "the stem-set manifest could not be written");
    }

    if (inFile.existsAsFile()) {
        inFile.deleteFile();
    }

    if (!part.moveFileTo(inFile)) {
        part.deleteFile();
        return fail(outError, "the stem-set manifest could not be published");
    }

    return true;
}

std::optional<Manifest> readManifest(const juce::File& inFile, std::string* outError)
{
    if (!inFile.existsAsFile()) {
        if (outError != nullptr) {
            *outError = "the stem-set manifest does not exist";
        }

        return std::nullopt;
    }

    if (inFile.getSize() > 1024 * 1024) {
        if (outError != nullptr) {
            *outError = "the stem-set manifest exceeds the 1 MiB limit";
        }

        return std::nullopt;
    }

    juce::var value;
    const juce::Result parsed = juce::JSON::parse(inFile.loadFileAsString(), value);

    if (parsed.failed()) {
        if (outError != nullptr) {
            *outError = parsed.getErrorMessage().toStdString();
        }

        return std::nullopt;
    }

    return manifestFromVar(value, outError);
}

juce::File manifestFileFor(const juce::File& inSetDirectory)
{
    return inSetDirectory.getChildFile("separation.json");
}

std::vector<juce::File> findSetDirectories(const juce::File& inStorageRoot)
{
    std::vector<juce::File> sets;

    if (!inStorageRoot.isDirectory()) {
        return sets;
    }

    for (const juce::DirectoryEntry& entry:
         juce::RangedDirectoryIterator(inStorageRoot, false, "*", juce::File::findDirectories)) {
        const juce::File directory = entry.getFile();

        if (directory.getFileName().startsWith(".")) {
            continue;
        }

        if (manifestFileFor(directory).existsAsFile()) {
            sets.push_back(directory);
        }
    }

    std::sort(sets.begin(), sets.end(), [](const juce::File& inA, const juce::File& inB) {
        return inA.getLastModificationTime() > inB.getLastModificationTime();
    });
    return sets;
}

std::vector<StemStatus> validateStemFiles(const juce::File& inSetDirectory, const Manifest& inManifest,
                                          bool inVerifyHashes)
{
    struct Header
    {
        double sampleRate = 0.0;
        int channels = 0;
        std::int64_t frames = 0;
    };

    std::vector<StemStatus> statuses;
    std::vector<std::optional<Header>> headers(inManifest.stems.size());
    statuses.reserve(inManifest.stems.size());

    for (std::size_t index = 0; index < inManifest.stems.size(); ++index) {
        const Stem& stem = inManifest.stems[index];
        StemStatus status;
        status.id = stem.id;
        const juce::File file = inSetDirectory.getChildFile(juce::String(stem.relativePath));
        status.present = file.existsAsFile();

        if (!status.present) {
            status.error = "missing";
            statuses.push_back(status);
            continue;
        }

        if (file.getSize() != stem.sizeBytes) {
            status.error = "size does not match the manifest";
            statuses.push_back(status);
            continue;
        }

        double sample_rate = 0.0;
        int channels = 0;
        std::int64_t frames = 0;
        std::string error;

        if (!probeWav(file, sample_rate, channels, frames, &error)) {
            status.error = error;
            statuses.push_back(status);
            continue;
        }

        if (!juce::exactlyEqual(sample_rate, stem.sampleRate) || channels != stem.channels || frames != stem.frames) {
            status.error = "the WAV header does not match the manifest";
            statuses.push_back(status);
            continue;
        }

        headers[index] = Header {sample_rate, channels, frames};

        if (inVerifyHashes) {
            const std::string digest = digestFile(file, &error);

            if (digest.empty() || digest != stem.contentHash) {
                status.error = "the WAV contents do not match the manifest";
                statuses.push_back(status);
                continue;
            }
        }

        status.valid = true;
        statuses.push_back(status);
    }

    std::optional<Header> common_header;

    for (std::size_t index = 0; index < statuses.size(); ++index) {
        if (!statuses[index].valid || !headers[index].has_value()) {
            continue;
        }

        const Header header = *headers[index];

        if (!common_header.has_value()) {
            common_header = header;
        } else if (!juce::exactlyEqual(common_header->sampleRate, header.sampleRate)
                   || common_header->channels != header.channels || common_header->frames != header.frames) {
            statuses[index].valid = false;
            statuses[index].error = "the stems do not share a common sample rate, channel count and frame count";
            continue;
        }

        const double stem_duration = static_cast<double>(header.frames) / header.sampleRate;
        const double tolerance = 1.0 / header.sampleRate;

        if (std::abs(stem_duration - inManifest.source.durationSeconds) > tolerance + 1.0e-12) {
            statuses[index].valid = false;
            statuses[index].error = "the stem duration does not match the source duration";
        }
    }

    return statuses;
}

juce::String makeSetDirectoryName(const juce::String& inSourceName, const juce::String& inSetId)
{
    juce::String name;

    for (const juce::juce_wchar character: inSourceName) {
        if (juce::CharacterFunctions::isLetterOrDigit(character) || character == '-' || character == '_') {
            name += character;
        } else if (juce::CharacterFunctions::isWhitespace(character)) {
            name += '-';
        }
    }

    name = name.trimCharactersAtEnd("-");
    name = name.trimCharactersAtStart("-");

    if (name.isEmpty()) {
        name = "recording";
    }

    const juce::String suffix =
        inSetId.length() > 8 ? inSetId.substring(inSetId.length() - 8) : inSetId;
    return name.substring(0, 64) + "-" + suffix;
}

juce::String newSetId(double inUnixMs)
{
    const juce::String timestamp = juce::String(static_cast<juce::int64>(inUnixMs));
    return timestamp + "-" + juce::Uuid().toString().substring(0, 8);
}

juce::String defaultDisplayName(const std::string& inStemId)
{
    if (inStemId == "guitar_1") return "Guitar 1 (left estimate)";
    if (inStemId == "guitar_2") return "Guitar 2 (right estimate)";
    const juce::String id(inStemId);

    if (id == "drums") return "Drums";
    if (id == "bass") return "Bass";
    if (id == "other") return "Other";
    if (id == "vocals") return "Vocals";
    if (id == "guitar") return "Guitar";
    if (id == "piano") return "Piano";
    return id;
}

bool selectByDefault(const Manifest& inManifest, const Stem& inStem)
{
    return inManifest.settings.guitarSplitMode == "none" || inStem.id == "guitar_1"
           || inStem.id == "guitar_2" || inStem.id == "bass" || inStem.id == "drums";
}

bool addGuitarEstimates(const juce::File& inDirectory, Manifest& inManifest,
                        const std::function<bool()>& inCancelled, std::string* outError)
{
    if (inManifest.settings.guitarSplitMode != "none" || inManifest.model.name != "htdemucs_6s"
        || inManifest.source.channels != 2)
        return fail(outError, "guitar derivation requires an unsplit stereo six-source set");
    const auto statuses = validateStemFiles(inDirectory, inManifest, true);
    if (std::any_of(statuses.begin(), statuses.end(), [](const auto& status) { return !status.valid; }))
        return fail(outError, "native stems failed alignment validation before the guitar split");
    std::vector<juce::File> sources;
    for (const auto* id : {"guitar", "other", "piano", "vocals"}) {
        const auto* stem = inManifest.findStem(id);
        if (!stem) return fail(outError, "a native guitar-material stem is missing");
        sources.push_back(inDirectory.getChildFile(juce::String(stem->relativePath)));
    }
    const auto result = GuitarSplit::createEstimates(sources, inDirectory, inCancelled);
    if (!result.succeeded) {
        if (outError) *outError = result.error;
        return false;
    }
    Manifest derived = inManifest;
    derived.schemaVersion = CURRENT_SCHEMA_VERSION;
    derived.settings.guitarSplitMode = GuitarSplit::ALGORITHM;
    derived.guitarSplitGain = result.commonGain;
    for (const auto* id : {"guitar_1", "guitar_2"}) {
        Stem stem;
        stem.id = id;
        stem.displayName = defaultDisplayName(id).toStdString();
        stem.relativePath = std::string(id) + ".wav";
        const auto file = inDirectory.getChildFile(juce::String(stem.relativePath));
        stem.sizeBytes = file.getSize();
        if (!probeWav(file, stem.sampleRate, stem.channels, stem.frames, outError)) return false;
        stem.contentHash = digestFile(file, outError);
        if (stem.contentHash.empty()) return false;
        derived.stems.push_back(stem);
    }
    if (!derived.valid(outError)) return false;
    inManifest = std::move(derived);
    return true;
}
} // namespace StemSet
