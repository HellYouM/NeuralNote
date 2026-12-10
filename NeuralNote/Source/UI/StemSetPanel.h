#ifndef NN_STEMSETPANEL_H
#define NN_STEMSETPANEL_H

#include <atomic>
#include <memory>
#include <vector>

#include <JuceHeader.h>

#include "BatchQueueController.h"
#include "InstrumentProfile.h"
#include "StemSet.h"
#include "StemWorkflowController.h"

class NeuralNoteAudioProcessor;

/**
 * Standalone saved-stem surface: separate once, reopen a saved set without Python or the original
 * mix, inspect per-stem integrity, pick stems and queue them as independent batch jobs.
 *
 * The controller belongs to the processor, so closing this panel does not abandon a separation.
 * Destructive choices stay explicit: opening a saved set never starts inference, and a missing stem
 * is shown as unavailable rather than triggering a new separation.
 */
class StemSetPanel : public juce::Component, private juce::Timer
{
public:
    explicit StemSetPanel(NeuralNoteAudioProcessor& inProcessor);
    ~StemSetPanel() override;

    void resized() override;
    void paint(juce::Graphics& g) override;

    std::function<void()> onClose;

private:
    struct StemRow
    {
        std::unique_ptr<juce::ToggleButton> enabled;
        std::unique_ptr<juce::ComboBox> profile;
        std::unique_ptr<juce::Label> status;
    };

    struct PreparedJob
    {
        BatchJob::Job job;
        BatchJob::SourceFingerprint fingerprint;
    };

    void timerCallback() override;
    void _loadPreferences();
    void _savePreferences();
    void _refresh();
    void _rebuildRows();
    void _chooseRecording();
    void _chooseStorage();
    void _chooseDestination();
    void _chooseSet();
    void _separate();
    void _findMatching();
    void _openSet(const juce::File& inDirectory);
    void _enqueueSelected(bool inStart);
    void _showError(const juce::String& inMessage);
    BatchJob::Configuration _configurationFor(const StemSet::Manifest& inManifest, const StemSet::Stem& inStem,
                                              int inProfileIndex) const;

    NeuralNoteAudioProcessor& mProcessor;
    StemWorkflowController& mController;
    BatchQueueController& mQueue;
    std::vector<InstrumentProfile::Profile> mProfiles;
    std::unique_ptr<juce::FileChooser> mChooser;

    juce::Label mTitle;
    juce::Label mStatus;
    juce::Label mRecordingLabel, mStorageLabel, mPythonLabel, mAdapterLabel, mCacheLabel;
    juce::Label mModelLabel, mDeviceLabel, mRevisionLabel, mDestinationLabel, mProcessingLabel;
    juce::TextEditor mRecording, mStorage, mPython, mAdapter, mCache, mRevision, mDestination;
    juce::ComboBox mModel, mDevice, mProcessing;
    juce::ToggleButton mTwoGuitars {"Two guitar estimates (stereo left/right)"};
    juce::Viewport mStemViewport;
    juce::Component mStemRows;
    juce::TextButton mBrowseRecording {"Recording..."};
    juce::TextButton mBrowseStorage {"Folder..."};
    juce::TextButton mBrowseDestination {"MIDI folder..."};
    juce::TextButton mSeparate {"Separate once"}, mCancel {"Cancel separation"};
    juce::TextButton mFind {"Use saved set..."}, mOpen {"Open set folder..."};
    juce::TextButton mAdd {"Add selected to batch"}, mAddStart {"Add + start batch"};
    juce::TextButton mReveal {"Show set folder"}, mClose {"Close"};
    juce::TextButton mSplitSaved {"Split saved guitars"};

    std::vector<std::unique_ptr<StemRow>> mRows;
    juce::String mShownSetId;
    juce::String mUiError;
    bool mPreparingJobs = false;

    juce::ThreadPool mHashPool {1};
    std::shared_ptr<std::atomic<bool>> mAlive;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(StemSetPanel)
};

#endif // NN_STEMSETPANEL_H
