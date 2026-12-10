#include "StemSetPanel.h"

#include <algorithm>

#include "InstrumentPresetState.h"
#include "NNFileUtils.h"
#include "NnGlobalSettings.h"
#include "NnId.h"
#include "NnLook.h"
#include "PluginProcessor.h"
#include "TranscriptionManager.h"

namespace
{
juce::String fractionText(double inFraction)
{
    if (inFraction < 0.0) {
        return {};
    }

    return " " + juce::String(inFraction * 100.0, 1) + "%";
}
} // namespace

StemSetPanel::StemSetPanel(NeuralNoteAudioProcessor& inProcessor)
    : mProcessor(inProcessor)
    , mController(inProcessor.getStemWorkflowController())
    , mQueue(inProcessor.getBatchQueueController())
    , mAlive(std::make_shared<std::atomic<bool>>(true))
{
    for (juce::Component* component:
         std::initializer_list<juce::Component*> {&mTitle, &mStatus, &mRecordingLabel, &mStorageLabel,
                                                   &mPythonLabel, &mAdapterLabel, &mCacheLabel, &mModelLabel,
                                                   &mDeviceLabel, &mRevisionLabel, &mDestinationLabel,
                                                   &mProcessingLabel, &mTwoGuitars, &mRecording, &mStorage, &mPython, &mAdapter,
                                                   &mCache, &mRevision, &mDestination, &mModel, &mDevice,
                                                   &mProcessing, &mBrowseRecording, &mBrowseStorage,
                                                   &mBrowseDestination, &mSeparate, &mCancel, &mFind, &mOpen,
                                                   &mAdd, &mAddStart, &mReveal, &mSplitSaved, &mStemViewport, &mClose}) {
        addAndMakeVisible(component);
    }

    mTitle.setText("Saved Demucs stems - generated results require musical review", juce::dontSendNotification);
    mRecordingLabel.setText("Recording", juce::dontSendNotification);
    mStorageLabel.setText("Saved sets", juce::dontSendNotification);
    mPythonLabel.setText("Python", juce::dontSendNotification);
    mAdapterLabel.setText("Adapter", juce::dontSendNotification);
    mCacheLabel.setText("HF cache", juce::dontSendNotification);
    mModelLabel.setText("MIDI model", juce::dontSendNotification);
    mDeviceLabel.setText("Demucs device", juce::dontSendNotification);
    mRevisionLabel.setText("Pinned revision", juce::dontSendNotification);
    mDestinationLabel.setText("MIDI folder", juce::dontSendNotification);
    mProcessingLabel.setText("Processing", juce::dontSendNotification);

    mRecording.setMultiLine(false);
    mRecording.setTooltip("The original stereo WAV. It is read once; saved stems stay usable without it.");
    mStorage.setTooltip("Each completed set is a folder containing six WAVs and separation.json.");
    mPython.setTooltip("The isolated environment's Python executable. NeuralNote never installs it.");
    mAdapter.setTooltip("Tools/demucs_adapter/demucs_adapter.py");
    mCache.setTooltip("Local Hugging Face cache. A missing pinned revision fails; it is never downloaded here.");
    mRevision.setTooltip("Exact model snapshot revision recorded in every saved set.");
    mTwoGuitars.setTooltip("For the two-guitar/bass/drums workflow: split guitar + other + piano + vocals using stereo energy. Shared material can remain in both parts; player isolation needs listening validation.");
    mStemViewport.setViewedComponent(&mStemRows, false);
    mStemViewport.setScrollBarsShown(true, false);
    mSplitSaved.setTooltip("Create a new set with two guitar estimates from saved native WAVs. The original mix, Python and Demucs are not required; the original set stays unchanged.");
    mDestination.setTooltip("Where each stem's separate MIDI result is written. Existing files are never overwritten.");

    for (std::size_t index = 0; index < ALL_MODEL_SIZES.size(); ++index) {
        mModel.addItem(modelSizeToDisplayName(ALL_MODEL_SIZES[index]), static_cast<int>(index) + 1);
    }

    mModel.setSelectedId(1);
    mProfiles = InstrumentPresetState::availableProfiles(NNFileUtils::getInstrumentProfilesFile()).profiles;
    mProcessing.addItem("Processing OFF", 1);
    mProcessing.addItem("Unaccepted onset proposal", 2);
    mProcessing.addItem("Unaccepted dynamics proposal", 3);
    mProcessing.setSelectedId(1);

    mDevice.addItem("CPU", 1);
    mDevice.addItem("CUDA", 2);
    mDevice.addItem("MPS", 3);
    mDevice.setSelectedId(1);

    mBrowseRecording.onClick = [this] { _chooseRecording(); };
    mBrowseStorage.onClick = [this] { _chooseStorage(); };
    mBrowseDestination.onClick = [this] { _chooseDestination(); };
    mSeparate.onClick = [this] { _separate(); };
    mCancel.onClick = [this] { mController.cancel(); _refresh(); };
    mFind.onClick = [this] { _findMatching(); };
    mOpen.onClick = [this] { _chooseSet(); };
    mSplitSaved.onClick = [this] {
        _savePreferences();
        mUiError.clear();
        std::string error;
        if (!mController.splitSavedGuitars(juce::File(mStorage.getText()), &error)) _showError(juce::String(error));
        _refresh();
    };
    mAdd.onClick = [this] { _enqueueSelected(false); };
    mAddStart.onClick = [this] { _enqueueSelected(true); };
    mReveal.onClick = [this] {
        if (mController.setDirectory().isDirectory()) mController.setDirectory().revealToUser();
    };
    mClose.onClick = [this] { _savePreferences(); if (onClose) onClose(); };

    _loadPreferences();
    mController.setOnChanged([this] { _refresh(); });
    startTimerHz(10);
    _refresh();
}

StemSetPanel::~StemSetPanel()
{
    stopTimer();
    mController.setOnChanged({});
    mStemViewport.setViewedComponent(nullptr, false);
    mAlive->store(false);
    mHashPool.removeAllJobs(true, 10000);
}

void StemSetPanel::paint(juce::Graphics& g)
{
    g.fillAll(nn::colours::bgRoot);
}

void StemSetPanel::resized()
{
    auto bounds = getLocalBounds().reduced(12);
    auto header = bounds.removeFromTop(32);
    mClose.setBounds(header.removeFromRight(90));
    mTitle.setBounds(header);

    const auto field_row = [&bounds](juce::Label& inLabel, juce::Component& inField,
                                     juce::Component* inButton = nullptr) {
        auto row = bounds.removeFromTop(32);
        inLabel.setBounds(row.removeFromLeft(120));
        inField.setBounds(row.reduced(2));

        if (inButton != nullptr) {
            inButton->setBounds(row.removeFromRight(110).reduced(2));
            inField.setBounds(row.reduced(2));
        }
    };

    field_row(mRecordingLabel, mRecording, &mBrowseRecording);
    field_row(mStorageLabel, mStorage, &mBrowseStorage);
    field_row(mPythonLabel, mPython);
    field_row(mAdapterLabel, mAdapter);
    field_row(mCacheLabel, mCache);

    auto model_row = bounds.removeFromTop(32);
    mModelLabel.setBounds(model_row.removeFromLeft(90));
    mModel.setBounds(model_row.removeFromLeft(model_row.getWidth() / 2).reduced(2));
    mDeviceLabel.setBounds(model_row.removeFromLeft(70));
    mDevice.setBounds(model_row.reduced(2));

    field_row(mRevisionLabel, mRevision);
    field_row(mDestinationLabel, mDestination, &mBrowseDestination);

    auto processing_row = bounds.removeFromTop(32);
    mProcessingLabel.setBounds(processing_row.removeFromLeft(120));
    mProcessing.setBounds(processing_row.removeFromLeft(280).reduced(2));
    mTwoGuitars.setBounds(processing_row.reduced(2));

    auto actions = bounds.removeFromTop(34);
    const int action_width = actions.getWidth() / 6;

    for (juce::Component* component:
         {&mSeparate, &mCancel, &mFind, &mOpen, &mAdd, &mAddStart}) {
        component->setBounds(actions.removeFromLeft(action_width).reduced(2));
    }

    mStatus.setBounds(bounds.removeFromTop(32));
    auto bottom = bounds.removeFromBottom(32);
    mReveal.setBounds(bottom.removeFromLeft(160).reduced(2));
    mSplitSaved.setBounds(bottom.removeFromLeft(180).reduced(2));
    mStemViewport.setBounds(bounds);
    mStemRows.setSize(std::max(0, bounds.getWidth() - mStemViewport.getScrollBarThickness()),
                       static_cast<int>(mRows.size()) * 30);
    auto rows = mStemRows.getLocalBounds();

    int row_index = 0;

    for (const auto& row: mRows) {
        if (row_index >= 16) {
            break;
        }

        auto line = rows.removeFromTop(30);
        row->enabled->setBounds(line.removeFromLeft(220).reduced(1));
        row->profile->setBounds(line.removeFromLeft(260).reduced(1));
        row->status->setBounds(line.reduced(1));
        ++row_index;
    }
}

void StemSetPanel::_loadPreferences()
{
    const NnGlobalSettings::DemucsSettings settings = NnGlobalSettings::getDemucsSettings();
    mPython.setText(settings.pythonExecutable, false);
    mAdapter.setText(settings.adapterScript, false);
    mCache.setText(settings.huggingFaceCache, false);
    mStorage.setText(settings.storageDirectory, false);
    mRevision.setText(settings.modelRevision, false);
    mTwoGuitars.setToggleState(settings.twoGuitars, juce::dontSendNotification);

    const auto model_size = NnGlobalSettings::getModelSize();
    for (std::size_t index = 0; index < ALL_MODEL_SIZES.size(); ++index) {
        if (ALL_MODEL_SIZES[index] == model_size) {
            mModel.setSelectedId(static_cast<int>(index) + 1);
            break;
        }
    }

    if (settings.device == "cuda") {
        mDevice.setSelectedId(2);
    } else if (settings.device == "mps") {
        mDevice.setSelectedId(3);
    } else {
        mDevice.setSelectedId(1);
    }

    if (const auto native_path = mProcessor.getValueTree().getProperty(NnId::SourceAudioNativeSrPathId).toString();
        native_path.isNotEmpty()) {
        mRecording.setText(native_path, false);
    }

    mDestination.setText(juce::File::getSpecialLocation(juce::File::userDocumentsDirectory)
                             .getChildFile("NeuralNote Stem MIDI")
                             .getFullPathName(),
                         false);
}

void StemSetPanel::_savePreferences()
{
    NnGlobalSettings::DemucsSettings settings;
    settings.pythonExecutable = mPython.getText().trim().toStdString();
    settings.adapterScript = mAdapter.getText().trim().toStdString();
    settings.huggingFaceCache = mCache.getText().trim().toStdString();
    settings.storageDirectory = mStorage.getText().trim().toStdString();
    settings.model = "htdemucs_6s";
    settings.device = mDevice.getSelectedId() == 2 ? "cuda" : (mDevice.getSelectedId() == 3 ? "mps" : "cpu");
    settings.modelRevision = mRevision.getText().trim().toStdString();
    settings.twoGuitars = mTwoGuitars.getToggleState();
    NnGlobalSettings::setDemucsSettings(settings);
}

void StemSetPanel::timerCallback()
{
    _refresh();
}

void StemSetPanel::_refresh()
{
    if (mController.manifest().has_value() && mShownSetId != juce::String(mController.manifest()->setId)) {
        mShownSetId = juce::String(mController.manifest()->setId);
        _rebuildRows();
    } else if (!mController.manifest().has_value() && !mRows.empty()) {
        mRows.clear();
        mShownSetId.clear();
        resized();
    }

    const bool busy = mController.isBusy();
    const bool ready = mController.state() == StemWorkflowController::State::Ready
                       && mController.manifest().has_value();
    const bool engine_busy = mQueue.ownsEngine() || mProcessor.getState() == Recording
                             || mProcessor.getState() == Processing
                             || mProcessor.getTranscriptionManager()->isJobActive()
                             || mProcessor.getTranscriptionManager()->isRegionRetryActive();

    mSeparate.setEnabled(!busy && !engine_busy);
    mFind.setEnabled(!busy);
    mOpen.setEnabled(!busy);
    mCancel.setEnabled(busy);
    mAdd.setEnabled(ready && !mPreparingJobs);
    mAddStart.setEnabled(ready && !mPreparingJobs && !mQueue.isDispatching());
    mReveal.setEnabled(mController.setDirectory().isDirectory());
    mSplitSaved.setEnabled(ready && !engine_busy && !mPreparingJobs
                           && mController.manifest()->settings.guitarSplitMode == "none"
                           && mController.manifest()->source.channels == 2
                           && mController.manifest()->stems.size() == 6);
    mTwoGuitars.setEnabled(!busy && !mPreparingJobs);

    juce::String status = !mUiError.isEmpty() ? mUiError : mController.message() + fractionText(mController.fraction());

    if (mPreparingJobs) {
        status = "Hashing the selected stems before queuing";
    }

    if (mStatus.getText() != status) {
        mStatus.setText(status, juce::dontSendNotification);
    }
}

void StemSetPanel::_rebuildRows()
{
    mRows.clear();

    if (!mController.manifest().has_value()) {
        resized();
        return;
    }

    for (const StemSet::Stem& stem: mController.manifest()->stems) {
        auto row = std::make_unique<StemRow>();
        row->enabled = std::make_unique<juce::ToggleButton>(juce::String(stem.displayName));
        row->profile = std::make_unique<juce::ComboBox>();
        row->status = std::make_unique<juce::Label>();

        row->enabled->setTooltip(juce::String(stem.relativePath) + " | "
                                 + juce::String(stem.frames / stem.sampleRate, 2) + " s");
        row->profile->addItem("Automatic conditioning", 1);
        int id = 2;

        for (const auto& profile: mProfiles) {
            row->profile->addItem(juce::String(profile.name), id++);
        }

        row->profile->setSelectedId(1);

        const auto status = std::find_if(
            mController.stemStatuses().begin(), mController.stemStatuses().end(),
            [&stem](const StemSet::StemStatus& inStatus) { return inStatus.id == stem.id; });
        const bool available = status != mController.stemStatuses().end() && status->valid;
        row->enabled->setToggleState(available && StemSet::selectByDefault(*mController.manifest(), stem),
                                     juce::dontSendNotification);
        row->enabled->setEnabled(available);
        row->status->setText(available ? "ready" : juce::String(status != mController.stemStatuses().end()
                                                                    ? status->error
                                                                    : "missing"),
                             juce::dontSendNotification);
        row->status->setColour(juce::Label::textColourId,
                               available ? juce::Colours::lightgreen : juce::Colours::orange);
        row->enabled->onClick = [this] { _refresh(); };
        mStemRows.addAndMakeVisible(*row->enabled);
        mStemRows.addAndMakeVisible(*row->profile);
        mStemRows.addAndMakeVisible(*row->status);
        mRows.push_back(std::move(row));
    }

    resized();
}

void StemSetPanel::_chooseRecording()
{
    mChooser = std::make_unique<juce::FileChooser>("Choose the original stereo WAV", juce::File(mRecording.getText()),
                                                   "*.wav");
    juce::Component::SafePointer<StemSetPanel> safe(this);
    mChooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                          [safe](const juce::FileChooser& inChooser) {
                              if (safe && inChooser.getResult().existsAsFile()) {
                                  safe->mRecording.setText(inChooser.getResult().getFullPathName(), false);
                              }
                          });
}

void StemSetPanel::_chooseStorage()
{
    mChooser = std::make_unique<juce::FileChooser>("Choose the saved-stem folder", juce::File(mStorage.getText()));
    juce::Component::SafePointer<StemSetPanel> safe(this);
    mChooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectDirectories,
                          [safe](const juce::FileChooser& inChooser) {
                              if (safe && inChooser.getResult().isDirectory()) {
                                  safe->mStorage.setText(inChooser.getResult().getFullPathName(), false);
                              }
                          });
}

void StemSetPanel::_chooseDestination()
{
    mChooser = std::make_unique<juce::FileChooser>("Choose the stem MIDI folder", juce::File(mDestination.getText()));
    juce::Component::SafePointer<StemSetPanel> safe(this);
    mChooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectDirectories,
                          [safe](const juce::FileChooser& inChooser) {
                              if (safe && inChooser.getResult().isDirectory()) {
                                  safe->mDestination.setText(inChooser.getResult().getFullPathName(), false);
                              }
                          });
}

void StemSetPanel::_chooseSet()
{
    mChooser = std::make_unique<juce::FileChooser>("Open a saved-stem set (contains separation.json)",
                                                   juce::File(mStorage.getText()));
    juce::Component::SafePointer<StemSetPanel> safe(this);
    mChooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectDirectories,
                          [safe](const juce::FileChooser& inChooser) {
                              if (safe && inChooser.getResult().isDirectory()) {
                                  safe->_openSet(inChooser.getResult());
                              }
                          });
}

void StemSetPanel::_openSet(const juce::File& inDirectory)
{
    _savePreferences();
    std::string error;
    mUiError.clear();

    if (!mController.openSet(inDirectory, &error)) {
        _showError(juce::String(error));
    }
}

void StemSetPanel::_separate()
{
    _savePreferences();
    mUiError.clear();
    std::string error;

    if (!mController.startSeparation(juce::File(mRecording.getText()), NnGlobalSettings::getDemucsSettings(), &error)) {
        _showError(juce::String(error));
    }
}

void StemSetPanel::_findMatching()
{
    _savePreferences();
    mUiError.clear();
    std::string error;

    if (!mController.findMatchingSet(juce::File(mRecording.getText()), NnGlobalSettings::getDemucsSettings(), &error)) {
        _showError(juce::String(error));
    }
}

void StemSetPanel::_showError(const juce::String& inMessage)
{
    mUiError = inMessage;
    mStatus.setText(inMessage, juce::dontSendNotification);
}

BatchJob::Configuration StemSetPanel::_configurationFor(const StemSet::Manifest& inManifest,
                                                        const StemSet::Stem& inStem,
                                                        int inProfileIndex) const
{
    BatchJob::Configuration configuration;
    configuration.workflow = BatchJob::Workflow::Individual;

    if (inProfileIndex >= 0 && inProfileIndex < static_cast<int>(mProfiles.size())) {
        const auto& profile = mProfiles[static_cast<std::size_t>(inProfileIndex)];
        configuration.automatic = false;
        configuration.profileId = profile.id;
        configuration.profileName = profile.name;

        for (const auto group: profile.groups) {
            configuration.groups.push_back(static_cast<int>(group));
        }
    } else {
        configuration.profileName = "Automatic";
    }

    configuration.inference.modelSize =
        ALL_MODEL_SIZES[static_cast<std::size_t>(juce::jlimit(1, static_cast<int>(ALL_MODEL_SIZES.size()),
                                                              mModel.getSelectedId())
                                                 - 1)];
    configuration.exportSettings.destinationDirectory = mDestination.getText().trim().toStdString();
    const juce::String base = juce::File(juce::String(inManifest.source.path)).getFileNameWithoutExtension()
                              + "-" + juce::String(inStem.id);
    configuration.exportSettings.baseName = juce::File::createLegalFileName(base).toStdString();

    if (mProcessing.getSelectedId() == 2) {
        configuration.processing = BatchJob::Processing::onsetTiming();
    } else if (mProcessing.getSelectedId() == 3) {
        configuration.processing = BatchJob::Processing::dynamics();
    }

    return configuration;
}

void StemSetPanel::_enqueueSelected(bool inStart)
{
    mUiError.clear();

    if (!mController.manifest().has_value()) {
        _showError("Open or separate a saved set first.");
        return;
    }

    const juce::File destination(mDestination.getText());

    if (destination.createDirectory().failed()) {
        _showError("Choose a writable MIDI destination folder.");
        return;
    }

    struct Item
    {
        BatchJob::Job job;
        juce::File file;
        std::string expectedHash;
        double sampleRate = 0.0;
        double durationSeconds = 0.0;
    };

    std::vector<Item> items;
    const auto& manifest = *mController.manifest();

    for (std::size_t index = 0; index < mRows.size() && index < manifest.stems.size(); ++index) {
        const auto& row = *mRows[index];

        if (!row.enabled->getToggleState() || !row.enabled->isEnabled()) {
            continue;
        }

        const auto& stem = manifest.stems[index];
        Item item;
        item.file = mController.setDirectory().getChildFile(juce::String(stem.relativePath));
        item.expectedHash = stem.contentHash;
        item.sampleRate = stem.sampleRate;
        item.durationSeconds = static_cast<double>(stem.frames) / stem.sampleRate;
        item.job.source.path = item.file.getFullPathName().toStdString();
        item.job.configuration = _configurationFor(manifest, stem, row.profile->getSelectedId() - 2);
        item.job.stemProvenance = BatchJob::StemProvenance {
            .setId = manifest.setId,
            .stemId = stem.id,
            .originalSourceHash = manifest.source.contentHash,
            .stemContentHash = stem.contentHash,
            .sourceOffsetSeconds = 0.0,
        };
        items.push_back(std::move(item));
    }

    if (items.empty()) {
        _showError("Select at least one available stem.");
        return;
    }

    mPreparingJobs = true;
    _refresh();
    const auto alive = mAlive;

    mHashPool.addJob(
        [this, alive, items, inStart] {
            std::vector<PreparedJob> prepared;
            std::string error;

            for (const auto& item: items) {
                const std::string digest = StemSet::digestFile(item.file, &error);

                if (digest.empty() || digest != item.expectedHash) {
                    juce::MessageManager::callAsync([this, alive] {
                        if (alive->load()) {
                            mPreparingJobs = false;
                            _showError("A stem changed since it was validated; open the saved set again.");
                            _refresh();
                        }
                    });
                    return;
                }

                BatchJob::SourceFingerprint fingerprint;
                fingerprint.path = item.job.source.path;
                fingerprint.sizeBytes = item.file.getSize();
                fingerprint.modificationMs = item.file.getLastModificationTime().toMilliseconds();
                fingerprint.contentHash = digest;
                fingerprint.sampleRate = item.sampleRate;
                fingerprint.durationSeconds = item.durationSeconds;
                prepared.push_back(PreparedJob {item.job, fingerprint});
            }

            juce::MessageManager::callAsync([this, alive, prepared, inStart] {
                if (!alive->load()) {
                    return;
                }

                int added = 0;
                std::string error;

                for (auto& item: prepared) {
                    if (!mQueue.addJobWithFingerprint(item.job, item.fingerprint, &error)) {
                        mPreparingJobs = false;
                        _showError(juce::String(error));
                        _refresh();
                        return;
                    }

                    ++added;
                }

                mPreparingJobs = false;

                if (inStart && added > 0) {
                    mQueue.startDispatch();
                }

                mUiError.clear();
                mStatus.setText("Queued " + juce::String(added) + " stem" + (added == 1 ? "" : "s")
                                    + (inStart ? "; batch dispatch requested." : "."),
                                juce::dontSendNotification);
                _refresh();
            });
        });
}
