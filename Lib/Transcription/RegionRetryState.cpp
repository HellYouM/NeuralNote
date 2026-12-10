#include "RegionRetryState.h"

#include <cmath>
#include <limits>

#include <JuceHeader.h>

namespace
{
juce::String toJsonNumber(double inValue)
{
    return juce::String(inValue, 6);
}

bool readNumber(const juce::var& inValue, double& outNumber)
{
    if (!inValue.isDouble() && !inValue.isInt() && !inValue.isInt64()) {
        return false;
    }

    outNumber = static_cast<double>(inValue);
    return std::isfinite(outNumber);
}

bool readSize(const juce::var& inObject, const juce::Identifier& inName, std::size_t& outValue)
{
    const juce::var value = inObject.getProperty(inName, {});

    if (!value.isInt() && !value.isInt64() && !value.isDouble()) {
        return false;
    }

    const double number = static_cast<double>(value);

    if (!std::isfinite(number) || number < 0.0 || number > static_cast<double>(std::numeric_limits<std::size_t>::max())) {
        return false;
    }

    outValue = static_cast<std::size_t>(number);
    return true;
}

bool readUInt64(const juce::var& inObject, const juce::Identifier& inName, std::uint64_t& outValue)
{
    const juce::var value = inObject.getProperty(inName, {});

    if (!value.isInt() && !value.isInt64() && !value.isDouble()) {
        return false;
    }

    const double number = static_cast<double>(value);

    if (!std::isfinite(number) || number < 0.0) {
        return false;
    }

    outValue = static_cast<std::uint64_t>(number);
    return true;
}

/** Optional field: absent keeps the default rather than rejecting the record. */
void readOptionalNumber(const juce::var& inObject, const juce::Identifier& inName, double& outValue)
{
    const juce::var value = inObject.getProperty(inName, {});

    if (value.isInt() || value.isInt64() || value.isDouble()) {
        const double number = static_cast<double>(value);

        if (std::isfinite(number)) {
            outValue = number;
        }
    }
}

/** Optional field: absent keeps the default rather than rejecting the record. */
void readOptionalSize(const juce::var& inObject, const juce::Identifier& inName, std::size_t& outValue)
{
    const juce::var value = inObject.getProperty(inName, {});

    if (value.isInt() || value.isInt64() || value.isDouble()) {
        const double number = static_cast<double>(value);

        if (std::isfinite(number) && number >= 0.0
            && number <= static_cast<double>(std::numeric_limits<std::size_t>::max())) {
            outValue = static_cast<std::size_t>(number);
        }
    }
}

/** Optional field: absent keeps the default rather than rejecting the record. */
void readOptionalInt(const juce::var& inObject, const juce::Identifier& inName, int& outValue)
{
    const juce::var value = inObject.getProperty(inName, {});

    if (value.isInt() || value.isInt64() || value.isDouble()) {
        const double number = static_cast<double>(value);

        if (std::isfinite(number) && number >= static_cast<double>(std::numeric_limits<int>::min())
            && number <= static_cast<double>(std::numeric_limits<int>::max())) {
            outValue = static_cast<int>(number);
        }
    }
}
} // namespace

std::string RegionRetryState::Provenance::serialize() const
{
    auto* object = new juce::DynamicObject();
    juce::var result(object);

    object->setProperty("formatVersion", formatVersion);
    object->setProperty("selectionStart", selectionStart);
    object->setProperty("selectionEnd", selectionEnd);
    object->setProperty("requestedContextStart", requestedContextStart);
    object->setProperty("requestedContextEnd", requestedContextEnd);
    object->setProperty("effectiveContextStart", effectiveContextStart);
    object->setProperty("effectiveContextEnd", effectiveContextEnd);
    object->setProperty("originSeconds", originSeconds);

    juce::Array<juce::var> groupArray;

    for (const int group: groups) {
        groupArray.add(group);
    }

    object->setProperty("groups", groupArray);
    object->setProperty("modelSize", juce::String(modelSize));
    object->setProperty("device", juce::String(device));
    object->setProperty("profileLabel", juce::String(profileLabel));
    object->setProperty("sourceName", juce::String(sourceName));
    object->setProperty("codeVersion", juce::String(codeVersion));
    object->setProperty("operation", juce::String(operation));
    object->setProperty("replacementMode", juce::String(replacementMode));

    juce::Array<juce::var> replacementGroupArray;

    for (const int group: replacementGroups) {
        replacementGroupArray.add(group);
    }

    object->setProperty("replacementGroups", replacementGroupArray);
    object->setProperty("ignoredByScopeCount", static_cast<juce::int64>(ignoredByScopeCount));
    object->setProperty("algorithmVersion", algorithmVersion);
    object->setProperty("maxDisplacementSeconds", maxDisplacementSeconds);
    object->setProperty("minConfidence", minConfidence);
    object->setProperty("timingChangedCount", static_cast<juce::int64>(timingChangedCount));
    object->setProperty("estimatorVersion", estimatorVersion);
    object->setProperty("strength", strength);
    object->setProperty("minVelocity", minVelocity);
    object->setProperty("maxVelocity", maxVelocity);
    object->setProperty("estimatedCount", static_cast<juce::int64>(estimatedCount));
    object->setProperty("unchangedCount", static_cast<juce::int64>(unchangedCount));
    object->setProperty("unsupportedCount", static_cast<juce::int64>(unsupportedCount));
    object->setProperty("protectedCount", static_cast<juce::int64>(protectedCount));
    object->setProperty("removedCount", static_cast<juce::int64>(removedCount));
    object->setProperty("insertedCount", static_cast<juce::int64>(insertedCount));
    object->setProperty("contextOnlyCount", static_cast<juce::int64>(contextOnlyCount));
    object->setProperty("conflictCount", static_cast<juce::int64>(conflictCount));
    object->setProperty("derivedCount", static_cast<juce::int64>(derivedCount));
    object->setProperty("derivedExcludedCount", static_cast<juce::int64>(derivedExcludedCount));
    object->setProperty("acceptedRevision", static_cast<juce::int64>(acceptedRevision));
    object->setProperty("acceptedAtUnixMs", acceptedAtUnixMs);

    return juce::JSON::toString(result, true).toStdString();
}

std::optional<RegionRetryState::Provenance> RegionRetryState::Provenance::parse(std::string_view inJson)
{
    if (inJson.empty()) {
        return std::nullopt;
    }

    const juce::var parsed = juce::JSON::parse(juce::String(std::string(inJson)));

    if (!parsed.isObject()) {
        return std::nullopt;
    }

    Provenance provenance;
    const juce::var version = parsed.getProperty("formatVersion", {});

    if (!version.isInt() && !version.isInt64() && !version.isDouble()) {
        return std::nullopt;
    }

    provenance.formatVersion = static_cast<int>(version);

    const std::pair<const char*, double*> numbers[] = {
        {"selectionStart", &provenance.selectionStart},
        {"selectionEnd", &provenance.selectionEnd},
        {"requestedContextStart", &provenance.requestedContextStart},
        {"requestedContextEnd", &provenance.requestedContextEnd},
        {"effectiveContextStart", &provenance.effectiveContextStart},
        {"effectiveContextEnd", &provenance.effectiveContextEnd},
        {"originSeconds", &provenance.originSeconds},
        {"acceptedAtUnixMs", &provenance.acceptedAtUnixMs},
    };

    for (const auto& [name, target]: numbers) {
        if (!readNumber(parsed.getProperty(name, {}), *target)) {
            return std::nullopt;
        }
    }

    const std::pair<const char*, std::size_t*> sizes[] = {
        {"protectedCount", &provenance.protectedCount},
        {"removedCount", &provenance.removedCount},
        {"insertedCount", &provenance.insertedCount},
        {"contextOnlyCount", &provenance.contextOnlyCount},
        {"conflictCount", &provenance.conflictCount},
        {"derivedCount", &provenance.derivedCount},
        {"derivedExcludedCount", &provenance.derivedExcludedCount},
    };

    for (const auto& [name, target]: sizes) {
        if (!readSize(parsed, name, *target)) {
            return std::nullopt;
        }
    }

    if (!readUInt64(parsed, "acceptedRevision", provenance.acceptedRevision)) {
        return std::nullopt;
    }

    const juce::var groups = parsed.getProperty("groups", {});

    if (groups.isArray()) {
        for (const juce::var& group: *groups.getArray()) {
            if (!group.isInt()) {
                return std::nullopt;
            }
            provenance.groups.push_back(static_cast<int>(group));
        }
    }

    provenance.modelSize =
        parsed.getProperty("modelSize", juce::String()).toString().toStdString();
    provenance.device = parsed.getProperty("device", juce::String()).toString().toStdString();
    provenance.profileLabel =
        parsed.getProperty("profileLabel", juce::String()).toString().toStdString();
    provenance.sourceName =
        parsed.getProperty("sourceName", juce::String()).toString().toStdString();
    provenance.codeVersion =
        parsed.getProperty("codeVersion", juce::String()).toString().toStdString();

    // Fields a Phase 4-aware session added. Absent in older sessions, where the defaults above keep
    // the retry provenance readable instead of rejecting the whole record.
    provenance.operation =
        parsed.getProperty("operation", juce::String("model-retry")).toString().toStdString();

    // Fields a replacement-scope-aware session added. Old sessions always replaced everything.
    provenance.replacementMode =
        parsed.getProperty("replacementMode", juce::String("all")).toString().toStdString();

    const juce::var replacement_groups = parsed.getProperty("replacementGroups", {});

    if (replacement_groups.isArray()) {
        for (const juce::var& group: *replacement_groups.getArray()) {
            if (!group.isInt()) {
                return std::nullopt;
            }
            provenance.replacementGroups.push_back(static_cast<int>(group));
        }
    }

    readOptionalSize(parsed, "ignoredByScopeCount", provenance.ignoredByScopeCount);

    const juce::var algorithm_version = parsed.getProperty("algorithmVersion", {});

    if (algorithm_version.isInt() || algorithm_version.isInt64() || algorithm_version.isDouble()) {
        provenance.algorithmVersion = static_cast<int>(algorithm_version);
    }

    readOptionalNumber(parsed, "maxDisplacementSeconds", provenance.maxDisplacementSeconds);
    readOptionalNumber(parsed, "minConfidence", provenance.minConfidence);
    readOptionalSize(parsed, "timingChangedCount", provenance.timingChangedCount);

    // Fields a Phase 5-aware session added for the dynamics estimate. Optional for the same reason:
    // a timing or model retry never writes them.
    readOptionalInt(parsed, "estimatorVersion", provenance.estimatorVersion);
    readOptionalNumber(parsed, "strength", provenance.strength);
    readOptionalInt(parsed, "minVelocity", provenance.minVelocity);
    readOptionalInt(parsed, "maxVelocity", provenance.maxVelocity);
    readOptionalSize(parsed, "estimatedCount", provenance.estimatedCount);
    readOptionalSize(parsed, "unchangedCount", provenance.unchangedCount);
    readOptionalSize(parsed, "unsupportedCount", provenance.unsupportedCount);

    return provenance;
}

std::string RegionRetryState::notesToJson(const std::vector<NoteEvent>& inNotes)
{
    juce::String result = "[";

    for (std::size_t index = 0; index < inNotes.size(); ++index) {
        const NoteEvent& note = inNotes[index];

        if (index > 0) {
            result += ",";
        }

        result += "[";
        result += toJsonNumber(note.startTime);
        result += ",";
        result += toJsonNumber(note.endTime);
        result += ",";
        result += juce::String(note.pitch);
        result += ",";
        result += juce::String(note.program);
        result += ",";
        result += toJsonNumber(note.amplitude);
        result += "]";
    }

    result += "]";
    return result.toStdString();
}

std::optional<std::vector<NoteEvent>> RegionRetryState::parseNotes(const std::string& inJson, double inDuration)
{
    if (inJson.empty() || !std::isfinite(inDuration) || inDuration <= 0.0) {
        return std::nullopt;
    }

    const juce::var parsed = juce::JSON::parse(juce::String(inJson));

    if (!parsed.isArray()) {
        return std::nullopt;
    }

    const juce::Array<juce::var>* array = parsed.getArray();

    if (array == nullptr || array->size() > static_cast<int>(RegionRetry::MAX_RETRY_NOTES)) {
        return std::nullopt;
    }

    std::vector<NoteEvent> notes;
    notes.reserve(static_cast<std::size_t>(array->size()));

    for (const juce::var& entry: *array) {
        if (!entry.isArray()) {
            return std::nullopt;
        }

        const juce::Array<juce::var>* fields = entry.getArray();

        if (fields == nullptr || fields->size() != 5) {
            return std::nullopt;
        }

        double start = 0.0;
        double end = 0.0;
        double amplitude = 0.0;

        if (!readNumber(fields->getReference(0), start) || !readNumber(fields->getReference(1), end)
            || !readNumber(fields->getReference(4), amplitude)) {
            return std::nullopt;
        }

        const juce::var pitchValue = fields->getReference(2);
        const juce::var programValue = fields->getReference(3);

        if (!pitchValue.isInt() || !programValue.isInt()) {
            return std::nullopt;
        }

        NoteEvent note;
        note.startTime = start;
        note.endTime = end;
        note.pitch = static_cast<int>(pitchValue);
        note.program = static_cast<int>(programValue);
        note.amplitude = amplitude;

        if (!RegionRetry::isValidNoteEvent(note) || start > inDuration) {
            return std::nullopt;
        }

        notes.push_back(note);
    }

    return notes;
}
