#include "BatchTranscriptionAdapter.h"

#include <cmath>
#include "ComputeDevices.h"
#include "NNFileUtils.h"
#include "BatchOutputs.h"

#include "InstrumentPresetState.h"
#include "InstrumentSelection.h"
#include "MidiFileWriter.h"
#include "NnId.h"
#include "PluginProcessor.h"
#include "RegionRetryState.h"
#include "SourceAudioManager.h"
#include "TranscriptionManager.h"

namespace
{
using juce::Array;
using juce::JSON;
using juce::String;
using juce::var;

// Mirrors TranscriptionManager's saved-notes precision. The reader (TranscriptionManager::parseNotes)
// accepts more decimals; matching the writer keeps a hand-built state tree byte-identical to a real
// one, which is what makes the injected path exercise the same restore code.
constexpr int INJECTED_TIME_DECIMAL_PLACES = 6;

// TranscriptionManager.cpp's TRANSCRIPTION_FORMAT_VERSION, the only finished-format version this
// build writes. Duplicated deliberately: it is a wire constant, not something to reach into a .cpp.
constexpr int INJECTED_FORMAT_VERSION = 1;

String legacyNotesToJson(const std::vector<NoteEvent>& inNotes)
{
    Array<var> entries;
    entries.ensureStorageAllocated(static_cast<int>(inNotes.size()));

    for (const NoteEvent& note: inNotes) {
        entries.add(Array<var> {note.startTime, note.endTime, note.pitch, note.program});
    }

    const auto format =
        JSON::FormatOptions {}.withSpacing(JSON::Spacing::none).withMaxDecimalPlaces(INJECTED_TIME_DECIMAL_PLACES);

    return JSON::toString(entries, format);
}

InstrumentPresetSettings::NoteRangeSettings rangeFrom(const BatchJob::NoteRangeFilter& inRange)
{
    InstrumentPresetSettings::NoteRangeSettings settings;
    settings.enabled = inRange.enabled;
    settings.minimum = inRange.minPitch;
    settings.maximum = inRange.maxPitch;
    return settings;
}

MidiOverflowMode overflowFrom(int inMode)
{
    return inMode == 1 ? MidiOverflowMode::DropExtraInstruments : MidiOverflowMode::ReuseChannels;
}
} // namespace

BatchTranscriptionAdapter::BatchTranscriptionAdapter(NeuralNoteAudioProcessor& inProcessor)
    : mProcessor(inProcessor)
{
}

BatchTranscriptionAdapter::~BatchTranscriptionAdapter() = default;

void BatchTranscriptionAdapter::setInferenceFunction(InferenceFn inInference)
{
    mInference = std::move(inInference);
}

bool BatchTranscriptionAdapter::loadSource(const juce::File& inFile, std::string* outError)
{
    mLastError.clear();

    if (!inFile.existsAsFile()) {
        mLastError = "the source audio file does not exist";
    } else if (!inFile.hasFileExtension("wav")) {
        mLastError = "Batch currently accepts WAV files only.";
    } else if (!mProcessor.getSourceAudioManager()->onFileDrop(inFile, false)) {
        mLastError = "the source audio file could not be loaded";
    }

    if (!mLastError.empty()) {
        if (outError != nullptr) {
            *outError = mLastError;
        }

        return false;
    }

    mLoadedSource = inFile;
    return true;
}

void BatchTranscriptionAdapter::applyConfiguration(const BatchJob::Configuration& inConfiguration)
{
    juce::ValueTree& tree = mProcessor.getValueTree();

    // Conditioning: an empty selection is the explicit Automatic request, never inferred.
    if (inConfiguration.automatic || inConfiguration.groups.empty()) {
        InstrumentSelection::set(tree, {});
    } else {
        std::vector<msl::InstrumentGroup> groups;
        groups.reserve(inConfiguration.groups.size());

        for (const int group: inConfiguration.groups) {
            groups.push_back(static_cast<msl::InstrumentGroup>(group));
        }

        InstrumentSelection::set(tree, groups);
    }

    InstrumentPresetState::applyRange(tree, rangeFrom(inConfiguration.range));

    tree.setProperty(NnId::MidiOverflowModeId, inConfiguration.exportSettings.overflowMode, nullptr);

    tree.setProperty(NnId::ExportTempoId,
                     inConfiguration.exportSettings.useSourceTempo ? 120.0 : inConfiguration.exportSettings.exportTempo,
                     nullptr);
}

bool BatchTranscriptionAdapter::startTranscription(const BatchJob::Configuration& inConfiguration,
                                                   const CancelQuery& inCancelled,
                                                   std::string* outError)
{
    mLastError.clear();

    if (mInference != nullptr) {
        return _runInjected(inConfiguration, inCancelled, outError);
    }

    TranscriptionManager* manager = mProcessor.getTranscriptionManager();

    if (manager == nullptr) {
        mLastError = "the transcription manager is unavailable";
    } else if (mProcessor.getState() != AudioLoaded) {
        mLastError = "the source audio is not loaded";
    } else {
        if (!validateInference(inConfiguration, outError)) return false;
        ComputeDeviceChoice choice;
        const auto* devices = ComputeDevices::tryGet();
        for (std::size_t i = 0; devices != nullptr && i < devices->size(); ++i)
            if (ComputeDevices::label(*devices, i) == inConfiguration.inference.requestedDevice)
                choice = ComputeDevices::choiceFor(*devices, i);
        manager->startBatchTranscription(inConfiguration.inference.modelSize, choice);

        // startTranscription refuses silently (already running, no installed model, too short). A
        // run that did not begin is left for the scheduler to notice via isTranscribing()/isFinished().
        if (manager->getTranscriptionProgress().phase == MuscriptorEngine::Phase::LoadingModel) {
            return true;
        }

        if (mProcessor.getState() == Processing) {
            return true;
        }

        mLastError = "the transcription did not start";
    }

    if (outError != nullptr) {
        *outError = mLastError;
    }

    return false;
}

void BatchTranscriptionAdapter::cancelTranscription()
{
    if (TranscriptionManager* manager = mProcessor.getTranscriptionManager(); manager != nullptr) {
        if (mProcessor.getState() == Processing) {
            manager->discardTranscription();
        }
    }
}

bool BatchTranscriptionAdapter::isTranscribing() const
{
    return mProcessor.getTranscriptionManager()->isJobActive() || mProcessor.getState() == Processing;
}

bool BatchTranscriptionAdapter::isFinished() const
{
    return mProcessor.getState() == PopulatedAudioAndMidiRegions;
}

MuscriptorEngine::Progress BatchTranscriptionAdapter::getProgress() const
{
    if (TranscriptionManager* manager = mProcessor.getTranscriptionManager(); manager != nullptr) {
        return manager->getTranscriptionProgress();
    }

    return {};
}

const std::vector<NoteEvent>& BatchTranscriptionAdapter::notes() const
{
    return mProcessor.getTranscriptionManager()->getNoteEventVector();
}

bool BatchTranscriptionAdapter::hasZeroNotes() const
{
    return notes().empty();
}

bool BatchTranscriptionAdapter::exportMidi(const juce::File& inFile, std::string* outError) const
{
    const double export_bpm = mProcessor.getValueTree().getProperty(NnId::ExportTempoId, 120.0);
    const auto overflow = overflowFrom(static_cast<int>(
        mProcessor.getValueTree().getProperty(NnId::MidiOverflowModeId, static_cast<int>(MidiOverflowMode::ReuseChannels))));

    MidiFileWriter writer;
    const bool success = writer.writeMidiFile(notes(),
                                              inFile,
                                              export_bpm,
                                              mProcessor.getSourceAudioManager()->getExportStartOffsetSeconds(),
                                              overflow);

    if (!success && outError != nullptr) {
        *outError = "the MIDI file could not be written";
    }

    return success;
}

bool BatchTranscriptionAdapter::writeStateFile(const juce::File& inFile, std::string* outError) const
{
    TranscriptionManager* manager = mProcessor.getTranscriptionManager();
    const juce::ValueTree transcription = manager != nullptr ? manager->createStateTree() : juce::ValueTree {};

    if (!transcription.isValid()) {
        if (outError != nullptr) {
            *outError = "there is no finished transcription to save";
        }

        return false;
    }

    juce::ValueTree root(NnId::FullStateId);
    root.setProperty(NnId::NeuralNoteVersionId, JucePlugin_VersionString, nullptr);
    root.addChild(mProcessor.getAPVTS().copyState(), -1, nullptr);
    root.addChild(mProcessor.getValueTree().createCopy(), -1, nullptr);
    auto baseSnapshot = transcription.createCopy();
    // This file is explicitly the accepted base artifact, not an interactive session saved
    // mid-review. The separate manifest/proposal records the unaccepted trial. Clear the notice
    // on the exported copy only; never accept or modify the manager's live candidate.
    auto retry = baseSnapshot.getChildWithName(NnId::RegionRetryStateId);
    if (retry.isValid()) retry.setProperty(NnId::RegionRetryPendingTrialId, false, nullptr);
    root.addChild(baseSnapshot, -1, nullptr);

    if (const std::unique_ptr<juce::XmlElement> xml = root.createXml()) {
        if (xml->writeTo(inFile)) {
            return true;
        }
    }

    if (outError != nullptr) {
        *outError = "the transcription state could not be written";
    }

    return false;
}

void BatchTranscriptionAdapter::clearTranscription()
{
    mProcessor.clearTranscription();
}

bool BatchTranscriptionAdapter::_runInjected(const BatchJob::Configuration& inConfiguration,
                                             const CancelQuery& inCancelled,
                                             std::string* outError)
{
    std::vector<NoteEvent> notes;
    std::string error;

    if (!mInference(inConfiguration, mLoadedSource, inCancelled, notes, error)) {
        // An empty reason is a cancellation, not a failure.
        if (!error.empty()) {
            mLastError = error;
        }

        if (outError != nullptr) {
            *outError = error;
        }

        return false;
    }

    if (inCancelled != nullptr && inCancelled()) {
        if (outError != nullptr) {
            outError->clear();
        }

        return false;
    }

    _installInjectedNotes(notes, inConfiguration.inference.modelSize);

    if (mProcessor.getState() != PopulatedAudioAndMidiRegions) {
        mLastError = "the injected notes could not be installed";
    }

    if (!mLastError.empty()) {
        if (outError != nullptr) {
            *outError = mLastError;
        }

        return false;
    }

    return true;
}

void BatchTranscriptionAdapter::_installInjectedNotes(const std::vector<NoteEvent>& inNotes, ModelSize inModelSize)
{
    juce::ValueTree tree(NnId::TranscriptionId);
    tree.setProperty(NnId::TranscriptionFormatVersionId, INJECTED_FORMAT_VERSION, nullptr);
    tree.setProperty(NnId::TranscriptionModelSizeId, juce::String(modelSizeToString(inModelSize)), nullptr);
    tree.setProperty(NnId::TranscriptionNotesId, legacyNotesToJson(inNotes), nullptr);
    tree.setProperty(NnId::TranscriptionNotesAmplitudeId, juce::String(RegionRetryState::notesToJson(inNotes)), nullptr);

    juce::ValueTree root(NnId::FullStateId);
    root.addChild(tree, -1, nullptr);

    mProcessor.getTranscriptionManager()->restoreFromStateTree(root);
}


bool BatchTranscriptionAdapter::freezeInference(BatchJob::Configuration& config, std::string* error) const
{
    if (hasInjectedInference()) return true;
    const auto* devices = ComputeDevices::tryGet();
    if (devices == nullptr || devices->empty()) {
        ComputeDevices::prepare();
        if (error) *error = "Compute devices are still being detected; retry adding the files.";
        return false;
    }
    if (config.inference.requestedDevice.empty()) {
        const auto requested = NnGlobalSettings::getComputeDevice();
        const auto choice = ComputeDevices::resolve(*devices, requested);
        if (!requested.isAuto() && !choice) {
            if (error) *error = "Selected compute device is unavailable; choose another device explicitly.";
            return false;
        }
        const auto index = choice.value_or(msl::autoDevice(*devices));
        config.inference.requestedDevice = ComputeDevices::label(*devices, index);
    }
    bool ok = false;
    config.inference.modelDigest = BatchOutputs::digestFile(NNFileUtils::getModelFile(config.inference.modelSize), ok);
    if (!ok) { if (error) *error = "The selected model is not installed."; return false; }
    return validateInference(config, error);
}

bool BatchTranscriptionAdapter::validateInference(const BatchJob::Configuration& config, std::string* error) const
{
    if (hasInjectedInference()) return true;
    bool ok = false;
    const auto digest = BatchOutputs::digestFile(NNFileUtils::getModelFile(config.inference.modelSize), ok);
    if (!NNFileUtils::isModelInstalled(config.inference.modelSize) || !ok || digest != config.inference.modelDigest) {
        if (error) *error = "Frozen model is missing or changed; explicitly revise the job settings.";
        return false;
    }
    const auto* devices = ComputeDevices::tryGet();
    if (devices != nullptr) for (std::size_t i = 0; i < devices->size(); ++i)
        if (!config.inference.requestedDevice.empty()
            && ComputeDevices::label(*devices, i) == config.inference.requestedDevice) return true;
    if (error) *error = "Frozen compute device is unavailable; no automatic substitution was made.";
    return false;
}

bool BatchTranscriptionAdapter::isBusy() const
{
    return mProcessor.getTranscriptionManager()->isJobActive();
}

std::uint64_t BatchTranscriptionAdapter::sourceGeneration() const
{
    return mProcessor.getSourceAudioManager()->getSourceGeneration();
}

bool BatchTranscriptionAdapter::startProposal(const BatchJob::Processing& settings, std::string* error)
{
    auto* manager = mProcessor.getTranscriptionManager();
    const RegionRetry::SourceInterval selection {0.0, mProcessor.getSourceAudioManager()->getAudioSampleDuration()};
    if (settings.mode == BatchJob::ProcessingMode::OnsetTiming) {
        TimingRefinement::Parameters p;
        p.enabled = true; p.maxDisplacementSeconds = settings.maxDisplacementSeconds;
        p.minConfidence = settings.minConfidence;
        return manager->startTimingRefinement(selection, 0.0, p, error);
    }
    DynamicsEstimator::Settings p;
    p.strength = settings.strength;
    p.minVelocity = settings.minVelocity; p.maxVelocity = settings.maxVelocity;
    return manager->startDynamics(selection, p, error);
}

bool BatchTranscriptionAdapter::proposalReady() const
{
    return mProcessor.getTranscriptionManager()->getRegionRetryController().isReviewing()
        && mProcessor.getTranscriptionManager()->getRegionRetryComposition().valid;
}

bool BatchTranscriptionAdapter::proposalRunning() const
{
    return mProcessor.getTranscriptionManager()->getRegionRetryController().isWorkerActive();
}

std::string BatchTranscriptionAdapter::proposalError() const
{
    const auto& c = mProcessor.getTranscriptionManager()->getRegionRetryComposition();
    return c.error.empty() ? "Proposal failed or became stale; the base arrangement was preserved." : c.error;
}

void BatchTranscriptionAdapter::discardProposal()
{
    mProcessor.getTranscriptionManager()->cancelRegionRetry();
}

bool BatchTranscriptionAdapter::exportProposal(const juce::File& file, std::string* error) const
{
    if (!proposalReady()) { if (error) *error = proposalError(); return false; }
    auto* manager = mProcessor.getTranscriptionManager();
    MidiFileWriter writer;
    const bool ok = writer.writeMidiFile(manager->getRegionRetryComposition().derivedNotes, file,
        static_cast<double>(mProcessor.getValueTree().getProperty(NnId::ExportTempoId, 120.0)),
        mProcessor.getSourceAudioManager()->getExportStartOffsetSeconds(),
        overflowFrom(static_cast<int>(mProcessor.getValueTree().getProperty(NnId::MidiOverflowModeId, 0))));
    if (!ok && error) *error = "The unaccepted proposal MIDI could not be written.";
    return ok;
}
