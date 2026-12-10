// Modified by HellYouM for the NeuralNote fork.

#include "BatchQueueController.h"
#include "PluginProcessor.h"
#include "PluginEditor.h"
#include "InstrumentPresetState.h"
#include "StemWorkflowController.h"

#include "ComputeDevices.h"

NeuralNoteAudioProcessor::NeuralNoteAudioProcessor()
    : mAPVTS(*this, nullptr, NnId::ParametersId, ParameterHelpers::createParameterLayout())
{
    for (size_t i = 0; i < mParams.size(); i++) {
        auto pid = static_cast<ParameterHelpers::ParamIdEnum>(i);
        mParams[i] = mAPVTS.getParameter(ParameterHelpers::getIdStr(pid));
    }

    mSourceAudioManager = std::make_unique<SourceAudioManager>(this);
    mPlayer = std::make_unique<Player>(this);
    mTranscriptionManager = std::make_unique<TranscriptionManager>(this);

    // After mPlayer: it pushes every fader it holds into that player's synth.
    mInstrumentMixer = std::make_unique<InstrumentMixer>(this);

    NnLogger::write(NnLogger::Level::Info, "NeuralNoteAudioProcessor: instance created");

#ifdef JUCE_STANDALONE_APPLICATION
    // Enable the MCP bridge when the standalone is launched with --mcp.
    if (juce::JUCEApplication::isStandaloneApp())
    {
        const juce::StringArray args = juce::JUCEApplicationBase::getCommandLineParameterArray();
        if (args.contains("--mcp"))
        {
            // Must run on the message thread; the constructor is called there in a standalone build.
            const bool ok = enableMcpBridge();
            NnLogger::write(NnLogger::Level::Info,
                            ok ? "MCP bridge enabled on " + juce::String(mMcpEndpoint->socketPath())
                               : "MCP bridge failed to start (socket occupied?)");
        }
    }
#endif
}

NeuralNoteAudioProcessor::~NeuralNoteAudioProcessor()
{
    // A host deletes every instance before it unloads the binary.
    ComputeDevices::waitForBackgroundWork();

    NnLogger::write(NnLogger::Level::Info, "NeuralNoteAudioProcessor: instance destroyed");
}

void NeuralNoteAudioProcessor::prepareToPlay(double sampleRate, int samplesPerBlock)
{
    NnLogger::write(NnLogger::Level::Debug,
                    "NeuralNoteAudioProcessor: prepareToPlay: " + String(sampleRate) + " Hz, block size "
                        + String(samplesPerBlock));

    mSourceAudioManager->prepareToPlay(sampleRate, samplesPerBlock);
    mPlayer->prepareToPlay(sampleRate, samplesPerBlock);
}

void NeuralNoteAudioProcessor::processBlock(AudioBuffer<float>& buffer, MidiBuffer& midiMessages)
{
    mSourceAudioManager->processBlock(buffer);

    auto is_mute = mParams[ParameterHelpers::MuteId]->getValue() > 0.5f;

    if (is_mute) {
        buffer.clear();
    }

    mPlayer->processBlock(buffer, midiMessages);
}

AudioProcessorEditor* NeuralNoteAudioProcessor::createEditor()
{
    return new NeuralNoteEditor(*this);
}

void NeuralNoteAudioProcessor::getStateInformation(MemoryBlock& destData)
{
    auto full_state_tree = ValueTree(NnId::FullStateId);

    full_state_tree.setProperty(NnId::NeuralNoteVersionId, ProjectInfo::versionString, nullptr);

    // PARAMETERS
    auto apvts = mAPVTS.copyState();
    jassert(apvts.getType() == NnId::ParametersId);

    full_state_tree.appendChild(apvts, nullptr);

    // NEURAL NOTE STATE
    // Update value tree with current state
    mPlayer->saveStateToValueTree();

    full_state_tree.appendChild(mValueTree, nullptr);

    if (auto transcription_tree = mTranscriptionManager->createStateTree(); transcription_tree.isValid()) {
        full_state_tree.appendChild(transcription_tree, nullptr);
    }

    std::unique_ptr<XmlElement> xml(full_state_tree.createXml());

    if (xml != nullptr) {
        copyXmlToBinary(*xml, destData);
    }
}

void NeuralNoteAudioProcessor::setStateInformation(const void* data, int sizeInBytes)
{
    // Create an XmlElement from the binary data
    std::unique_ptr<XmlElement> xmlState(getXmlFromBinary(data, sizeInBytes));

    if (xmlState == nullptr) {
        NnLogger::write(NnLogger::Level::Warning,
                        "NeuralNoteAudioProcessor: state rejected: not XML (" + String(sizeInBytes) + " bytes)");
        return;
    }

    // Convert XmlElement to ValueTree
    ValueTree full_state_tree = ValueTree::fromXml(*xmlState);

    if (!full_state_tree.isValid() || !full_state_tree.hasType(NnId::FullStateId)) {
        NnLogger::write(NnLogger::Level::Warning,
                        "NeuralNoteAudioProcessor: state rejected: unexpected root " + xmlState->getTagName());
        jassertfalse;
        return;
    }

    NnLogger::write(NnLogger::Level::Info,
                    "NeuralNoteAudioProcessor: restoring state: " + String(sizeInBytes) + " bytes, saved by "
                        + full_state_tree.getProperty(NnId::NeuralNoteVersionId).toString());

    ParameterHelpers::updateParametersFromState(full_state_tree.getChildWithName(NnId::ParametersId), mParams);

    _updateValueTree(full_state_tree.getChildWithName(NnId::NeuralNoteStateId));

    // After the value tree, which is what loads the audio the notes belong to.
    mTranscriptionManager->restoreFromStateTree(full_state_tree);
}

void NeuralNoteAudioProcessor::clear()
{
    mPlayer->reset();
    mSourceAudioManager->clear();
    mTranscriptionManager->clear();

    mState.store(EmptyAudioAndMidiRegions);

    // Every clear path has to reset the view too, not just the clear button: a cancelled or failed
    // transcription otherwise leaves the audio region sized and scrolled for audio that is gone.
    if (auto* main_view = getNeuralNoteMainView()) {
        main_view->clear();
    }
}

void NeuralNoteAudioProcessor::clearTranscription()
{
    mPlayer->reset();
    mTranscriptionManager->clear();

    // Falls back to Empty rather than asserting: a run that failed before any audio was acquired
    // has nothing to go back to.
    mState.store(mSourceAudioManager->getNumSamplesDownAcquired() > 0 ? AudioLoaded : EmptyAudioAndMidiRegions);

    // Re-sizes the audio region from the current sample count, which is unchanged here -- so this
    // is the same call as clear()'s and it leaves the waveform where it is.
    if (auto* main_view = getNeuralNoteMainView()) {
        main_view->clear();
    }
}

SourceAudioManager* NeuralNoteAudioProcessor::getSourceAudioManager() const
{
    return mSourceAudioManager.get();
}

Player* NeuralNoteAudioProcessor::getPlayer() const
{
    return mPlayer.get();
}

TranscriptionManager* NeuralNoteAudioProcessor::getTranscriptionManager() const
{
    return mTranscriptionManager.get();
}

InstrumentMixer* NeuralNoteAudioProcessor::getInstrumentMixer() const
{
    return mInstrumentMixer.get();
}

float NeuralNoteAudioProcessor::getParameterValue(ParameterHelpers::ParamIdEnum inParamId) const
{
    return ParameterHelpers::getUnmappedParamValue(mParams[inParamId]);
}

NeuralNoteMainView* NeuralNoteAudioProcessor::getNeuralNoteMainView() const
{
    auto* editor = dynamic_cast<NeuralNoteEditor*>(getActiveEditor());

    if (editor != nullptr) {
        return editor->getMainView();
    }

    return nullptr;
}

AudioProcessorValueTreeState& NeuralNoteAudioProcessor::getAPVTS()
{
    return mAPVTS;
}

ValueTree& NeuralNoteAudioProcessor::getValueTree()
{
    return mValueTree;
}

void NeuralNoteAudioProcessor::addListenerToStateValueTree(ValueTree::Listener* inListener)
{
    mValueTree.addListener(inListener);
}

void NeuralNoteAudioProcessor::removeListenerFromStateValueTree(ValueTree::Listener* inListener)
{
    mValueTree.removeListener(inListener);
}

ValueTree NeuralNoteAudioProcessor::_createDefaultValueTree()
{
    ValueTree default_value_tree(NnId::NeuralNoteStateId);

    for (const auto& [id, default_value]: NnId::OrderedStatePropertiesWithDefault) {
        default_value_tree.setProperty(id, default_value, nullptr);
    }

    return default_value_tree;
}

void NeuralNoteAudioProcessor::_updateValueTree(const ValueTree& inNewState)
{
    jassert(inNewState.getType() == NnId::NeuralNoteStateId);
    jassert(mValueTree.getNumProperties() == static_cast<int>(NnId::OrderedStatePropertiesWithDefault.size()));

    if (inNewState.isValid()) {
        // Set all properties from inNewState to mValueTree, ignoring extra ones if any.
        // If less, missing properties will be left as is -- except the instrument selection and the
        // preset settings, which are applied together below from a single normalized read so an
        // absent property cannot leave this instance's value behind, and so a raw value is never
        // published before it has been reconciled with its groups.
        for (const auto& [prop_id, default_val]: NnId::OrderedStatePropertiesWithDefault) {
            if (prop_id == NnId::SelectedInstrumentGroupsId || prop_id == NnId::InstrumentPresetSettingsId) {
                continue;
            }

            if (inNewState.hasProperty(prop_id)) {
                mValueTree.setProperty(prop_id, inNewState.getProperty(prop_id), nullptr);
            }
        }

        // Children are not covered by the loop above, and the instrument mixer is one. Replaced
        // wholesale rather than merged: the saved set of instruments is the authority, and a stale
        // node left behind would keep muting an instrument the reloaded session no longer has.
        if (const auto saved_mixer = inNewState.getChildWithName(NnId::InstrumentMixerId); saved_mixer.isValid()) {
            mValueTree.removeChild(mValueTree.getChildWithName(NnId::InstrumentMixerId), nullptr);
            mValueTree.appendChild(saved_mixer.createCopy(), nullptr);
        }

        // The canonical groups and the normalized preset settings, applied together. Shared with
        // the tests, and the same code the restore path runs.
        InstrumentPresetState::applyRestoredState(mValueTree, inNewState);
    } else {
        jassertfalse;
    }
}

AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new NeuralNoteAudioProcessor();
}

BatchQueueController& NeuralNoteAudioProcessor::getBatchQueueController()
{
    if (!mBatchQueue) mBatchQueue = std::make_unique<BatchQueueController>(*this);
    return *mBatchQueue;
}

StemWorkflowController& NeuralNoteAudioProcessor::getStemWorkflowController()
{
    if (!mStemWorkflow) mStemWorkflow = std::make_unique<StemWorkflowController>(*this);
    return *mStemWorkflow;
}

#ifdef JUCE_STANDALONE_APPLICATION
bool NeuralNoteAudioProcessor::enableMcpBridge()
{
    jassert(juce::MessageManager::getInstance()->isThisTheMessageThread());

    if (mMcpEndpoint && mMcpEndpoint->isEnabled())
        return true; // already running

    mMcpDispatcher = std::make_unique<McpBridgeDispatcher>(*this);
    mMcpEndpoint   = std::make_unique<McpIpcEndpoint>(*this);

    // Wire the dispatcher as the endpoint's request handler. The generation is
    // threaded through so a reply from a connection that has since been replaced
    // is dropped by sendResponse() rather than delivered to a new client.
    mMcpEndpoint->setRequestHandler(
        [this](const std::string& request, std::uint64_t generation) {
            std::string response = mMcpDispatcher->dispatch(request);
            mMcpEndpoint->sendResponse(response, generation);
        });

    return mMcpEndpoint->enable();
}
#endif

InstrumentPresetState::EditPermissions NeuralNoteAudioProcessor::getInstrumentEditPermissions()
{
    // A batch owns the interactive processor even between its load, decode and export stages.
    if ((mBatchQueue && !mBatchQueue->currentJobId().empty()) || mTranscriptionManager->isJobActive())
        return {};
    const State state = getState();
    const bool selection = state == EmptyAudioAndMidiRegions || state == Recording || state == AudioLoaded;
    return {selection, selection || state == PopulatedAudioAndMidiRegions};
}
