#pragma once
#include <JuceHeader.h>
#include "BatchQueueController.h"
#include "InstrumentProfile.h"

/** Standalone queue surface. Controller belongs to the processor so closing an editor loses no job. */
class BatchPanel : public juce::Component, private juce::ListBoxModel, private juce::Timer
{
public:
    explicit BatchPanel(NeuralNoteAudioProcessor& inProcessor);
    ~BatchPanel() override;
    void resized() override;
    void paint(juce::Graphics& g) override;
    std::function<void()> onClose;
private:
    int getNumRows() override;
    void paintListBoxItem(int row, juce::Graphics& g, int width, int height, bool selected) override;
    void selectedRowsChanged(int) override;
    void timerCallback() override;
    BatchJob::Configuration configurationFor(const juce::File& file) const;
    const BatchJob::Job* selectedJob() const;
    void refresh();
    void chooseFiles();
    void chooseDestination();
    void showError(const std::string& error);
    NeuralNoteAudioProcessor& mProcessor;
    BatchQueueController& mQueue;
    std::vector<InstrumentProfile::Profile> mProfiles;
    std::string mUiError;
    juce::Label mTitle, mStatus, mSettingsLabel;
    juce::TextEditor mDestination, mDetails;
    juce::ComboBox mWorkflow, mProfile, mProcessing, mModel;
    juce::TextButton mAdd {"Add WAV files"}, mFolder {"Destination..."}, mClose {"Close Batch"};
    juce::TextButton mStart {"Start / Resume"}, mPause {"Pause dispatch"}, mCancel {"Cancel current"};
    juce::TextButton mAfter {"Stop after current"}, mStop {"Stop queue"};
    juce::TextButton mRetry {"Retry selected"}, mRemove {"Remove selected"}, mUpdate {"Apply settings to selected"};
    juce::TextButton mReveal {"Show output folder"};
    juce::ListBox mList {"Batch files", this};
    std::unique_ptr<juce::FileChooser> mChooser;
};
