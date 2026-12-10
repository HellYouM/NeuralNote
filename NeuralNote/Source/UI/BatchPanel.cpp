#include "BatchPanel.h"
#include "PluginProcessor.h"
#include "InstrumentPresetState.h"
#include "NNFileUtils.h"
#include "NnGlobalSettings.h"
#include "NnLook.h"

BatchPanel::BatchPanel(NeuralNoteAudioProcessor& processor)
    : mProcessor(processor), mQueue(processor.getBatchQueueController())
{
    for (juce::Component* c : std::initializer_list<juce::Component*> {
         &mTitle, &mStatus, &mSettingsLabel, &mDestination, &mDetails, &mWorkflow, &mProfile,
         &mProcessing, &mModel, &mAdd, &mFolder, &mClose, &mStart, &mPause, &mCancel,
         &mAfter, &mStop, &mRetry, &mRemove, &mUpdate, &mReveal, &mList}) addAndMakeVisible(c);
    mTitle.setText("Batch transcription — generated results require musical review", juce::dontSendNotification);
    mSettingsLabel.setText("Settings below are captured per file. Applying them again creates a new attempt.", juce::dontSendNotification);
    mWorkflow.addItem("Full mixed WAV", 1); mWorkflow.addItem("Individual instrument / chords", 2);
    mWorkflow.setSelectedId(1);
    mProfile.addItem("Automatic", 1);
    mProfiles = InstrumentPresetState::availableProfiles(NNFileUtils::getInstrumentProfilesFile()).profiles;
    int id = 2;
    for (const auto& p : mProfiles) mProfile.addItem(juce::String(p.name), id++);
    mProfile.setSelectedId(1);
    mProcessing.addItem("Processing OFF", 1);
    mProcessing.addItem("Unaccepted onset proposal", 2);
    mProcessing.addItem("Unaccepted dynamics proposal", 3);
    mProcessing.setSelectedId(1);
    for (std::size_t i = 0; i < ALL_MODEL_SIZES.size(); ++i)
        mModel.addItem(modelSizeToDisplayName(ALL_MODEL_SIZES[i]), static_cast<int>(i) + 1);
    mModel.setSelectedId(static_cast<int>(NnGlobalSettings::getModelSize()) + 1);
    mDestination.setText(juce::File::getSpecialLocation(juce::File::userDocumentsDirectory)
                         .getChildFile("NeuralNote Batch").getFullPathName());
    mDestination.setTooltip("Destination directory. Existing outputs are never overwritten.");
    mDetails.setMultiLine(true); mDetails.setReadOnly(true);
    mDetails.setScrollbarsShown(true);
    mList.setRowHeight(30);
    mAdd.onClick = [this] { chooseFiles(); };
    mFolder.onClick = [this] { chooseDestination(); };
    mStart.onClick = [this] { mUiError.clear(); mQueue.startDispatch(); refresh(); };
    mPause.onClick = [this] { mQueue.pauseDispatch(); refresh(); };
    mCancel.onClick = [this] { mQueue.cancelCurrent(); refresh(); };
    mAfter.onClick = [this] { mQueue.stopAfterCurrent(); refresh(); };
    mStop.onClick = [this] { mQueue.stopQueue(); refresh(); };
    mClose.onClick = [this] { if (!mQueue.ownsEngine() && !mQueue.isDispatching() && onClose) { mQueue.pauseDispatch(); onClose(); } };
    mRetry.onClick = [this] { if (const auto* j = selectedJob()) { std::string error;
        if (!mQueue.retry(j->id, &error)) showError(error); refresh(); } };
    mRemove.onClick = [this] { if (const auto* j = selectedJob()) { std::string error;
        if (!mQueue.removeJob(j->id, &error)) showError(error); refresh(); } };
    mUpdate.onClick = [this] { if (const auto* j = selectedJob()) { std::string error;
        if (!mQueue.updateConfiguration(j->id, configurationFor(juce::File(juce::String(j->source.path))), &error))
            showError(error);
        refresh(); } };
    mReveal.onClick = [this] { if (const auto* j = selectedJob())
        juce::File(juce::String(j->configuration.exportSettings.destinationDirectory)).revealToUser(); };
    refresh(); startTimerHz(5);
}
BatchPanel::~BatchPanel() { stopTimer(); }
void BatchPanel::paint(juce::Graphics& g) { g.fillAll(nn::colours::bgRoot); }
void BatchPanel::resized()
{
    auto b = getLocalBounds().reduced(12);
    auto title = b.removeFromTop(32); mClose.setBounds(title.removeFromRight(120)); mTitle.setBounds(title);
    mSettingsLabel.setBounds(b.removeFromTop(26));
    auto settings = b.removeFromTop(32);
    const int cell = settings.getWidth() / 4;
    for (auto* c : {&mWorkflow, &mProfile, &mModel, &mProcessing}) c->setBounds(settings.removeFromLeft(cell).reduced(2));
    auto destination = b.removeFromTop(34); mFolder.setBounds(destination.removeFromRight(130).reduced(2));
    mAdd.setBounds(destination.removeFromLeft(130).reduced(2)); mDestination.setBounds(destination.reduced(2));
    auto controls = b.removeFromTop(34);
    const int cw = controls.getWidth() / 5;
    for (auto* c : {&mStart, &mPause, &mCancel, &mAfter, &mStop}) c->setBounds(controls.removeFromLeft(cw).reduced(2));
    mStatus.setBounds(b.removeFromTop(34));
    auto bottom = b.removeFromBottom(34);
    const int bw = bottom.getWidth() / 4;
    for (auto* c : {&mRetry, &mRemove, &mUpdate, &mReveal}) c->setBounds(bottom.removeFromLeft(bw).reduced(2));
    mDetails.setBounds(b.removeFromBottom(130).reduced(2));
    mList.setBounds(b.reduced(2));
}
int BatchPanel::getNumRows() { return static_cast<int>(mQueue.document().jobs.size()); }
void BatchPanel::paintListBoxItem(int row, juce::Graphics& g, int width, int height, bool selected)
{
    if (row < 0 || row >= getNumRows()) return;
    const auto& job = mQueue.document().jobs[static_cast<std::size_t>(row)];
    if (selected) g.fillAll(juce::Colours::darkslategrey);
    g.setColour(juce::Colours::white);
    g.drawText(juce::String(BatchJob::stateToString(job.state)) + " | " + juce::String(job.source.path)
        + (job.zeroNotes ? " | zero notes" : ""), 6, 0, width - 12, height, juce::Justification::centredLeft);
}
const BatchJob::Job* BatchPanel::selectedJob() const
{
    const int row = mList.getSelectedRow();
    return row >= 0 && row < static_cast<int>(mQueue.document().jobs.size())
        ? &mQueue.document().jobs[static_cast<std::size_t>(row)] : nullptr;
}
void BatchPanel::selectedRowsChanged(int) { refresh(); }
void BatchPanel::timerCallback() { refresh(); }
void BatchPanel::refresh()
{
    mList.updateContent(); mList.repaint();
    mStatus.setText(!mUiError.empty() ? juce::String(mUiError) : mQueue.lastError().empty()
        ? juce::String(BatchQueueStore::dispatchToString(mQueue.dispatch())) + " | "
            + juce::String(getNumRows()) + " files | all results unreviewed"
        : juce::String(mQueue.lastError()), juce::dontSendNotification);
    const bool active = mQueue.ownsEngine();
    mClose.setEnabled(!active && !mQueue.isDispatching());
    mCancel.setEnabled(active); mAfter.setEnabled(active);
    mStart.setEnabled(!mQueue.isDispatching());
    const auto* job = selectedJob();
    const bool editable = job && job->id != mQueue.currentJobId();
    mRetry.setEnabled(editable); mRemove.setEnabled(editable); mUpdate.setEnabled(editable);
    mReveal.setEnabled(job && job->artifacts.hasBase());
    if (!job) return;
    juce::String text = "Source: " + juce::String(job->source.path) + "\nProfile: "
        + juce::String(job->configuration.profileName) + " | Model: " + modelSizeToDisplayName(job->configuration.inference.modelSize)
        + " | Device: " + juce::String(job->configuration.inference.requestedDevice)
        + "\nPhase: " + juce::String(job->progress.phase);
    if (job->progress.fraction >= 0) text += " " + juce::String(job->progress.fraction * 100.0, 1) + "%";
    text += "\nDestination: " + juce::String(job->configuration.exportSettings.destinationDirectory)
        + "\nBase: " + juce::String(job->artifacts.baseMidiName)
        + "\nUnaccepted proposal: " + juce::String(job->artifacts.proposalMidiName);
    for (const auto& e : job->errors) text += "\nError: " + juce::String(e);
    for (const auto& w : job->warnings) text += "\nWarning: " + juce::String(w);
    if (mDetails.getText() != text) mDetails.setText(text);
}
BatchJob::Configuration BatchPanel::configurationFor(const juce::File& file) const
{
    BatchJob::Configuration c;
    c.workflow = mWorkflow.getSelectedId() == 2 ? BatchJob::Workflow::Individual : BatchJob::Workflow::Mixed;
    const int profile = mProfile.getSelectedId() - 2;
    if (profile >= 0 && profile < static_cast<int>(mProfiles.size())) {
        const auto& p = mProfiles[static_cast<std::size_t>(profile)];
        c.automatic = false; c.profileId = p.id; c.profileName = p.name;
        for (const auto group : p.groups) c.groups.push_back(static_cast<int>(group));
    } else c.profileName = "Automatic";
    c.inference.modelSize = ALL_MODEL_SIZES[static_cast<std::size_t>(mModel.getSelectedId() - 1)];
    c.exportSettings.destinationDirectory = mDestination.getText().toStdString();
    c.exportSettings.baseName = file.getFileNameWithoutExtension().toStdString();
    if (mProcessing.getSelectedId() == 2) c.processing = BatchJob::Processing::onsetTiming();
    if (mProcessing.getSelectedId() == 3) c.processing = BatchJob::Processing::dynamics();
    return c;
}
void BatchPanel::showError(const std::string& error) { mUiError = error; mStatus.setText(juce::String(error), juce::dontSendNotification); }
void BatchPanel::chooseFiles()
{
    mUiError.clear();
    mChooser = std::make_unique<juce::FileChooser>("Add WAV recordings", juce::File{}, "*.wav");
    juce::Component::SafePointer<BatchPanel> safe(this);
    mChooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles
        | juce::FileBrowserComponent::canSelectMultipleItems, [safe](const juce::FileChooser& chooser) {
        if (!safe) return;
        for (const auto& file : chooser.getResults()) {
            BatchJob::Job job; job.source.path = file.getFullPathName().toStdString();
            job.configuration = safe->configurationFor(file);
            std::string error;
            if (!safe->mQueue.addJob(job, &error)) { safe->showError(error); break; }
        }
        safe->refresh();
    });
}
void BatchPanel::chooseDestination()
{
    mChooser = std::make_unique<juce::FileChooser>("Choose batch output directory", juce::File(mDestination.getText()));
    juce::Component::SafePointer<BatchPanel> safe(this);
    mChooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectDirectories,
        [safe](const juce::FileChooser& chooser) { if (safe && chooser.getResult().isDirectory())
            safe->mDestination.setText(chooser.getResult().getFullPathName()); });
}
