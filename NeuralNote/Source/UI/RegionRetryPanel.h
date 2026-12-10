#ifndef RegionRetryPanel_h
#define RegionRetryPanel_h

#include <functional>
#include <string>
#include <vector>

#include <JuceHeader.h>

#include "DynamicsEstimator.h"
#include "NnFlatButton.h"
#include "RegionRetry.h"
#include "TimingRefinement.h"

class NeuralNoteAudioProcessor;

/**
 * The passage-retry strip between the toolbar and the timeline.
 *
 * The interval is entered numerically or dragged on the ruler. A retry conditions on an immutable
 * copy of the instrument groups: the choice starts from the current full-song selection, but
 * changing it here never writes the state tree, and the groups are locked while a candidate is
 * being reviewed so the candidate and its audition cannot disagree about what was asked for.
 */
class RegionRetryPanel : public juce::Component
    , private juce::Timer
{
public:
    explicit RegionRetryPanel(NeuralNoteAudioProcessor& inProcessor);

    /** The height the visualization column has to reserve while the strip is visible. */
    static int getPanelHeight();

    /** Re-derives every enablement from the state matrix and the retry controller. */
    void updateEnablements();

    void setSelection(const RegionRetry::SourceInterval& inSelection);

    const RegionRetry::SourceInterval& getSelection() const { return mSelection; }

    /** Called when the numeric fields or a ruler drag change the selection. */
    std::function<void()> onSelectionEdited;

    void paint(juce::Graphics& g) override;

    void resized() override;

private:
    void timerCallback() override;

    void _commitFields();

    void _syncFields();

    void _readCommittedSelection();

    void _refreshFromManager();

    void _start();

    void _cancel();

    void _accept();

    void _reject();

    void _undo();

    void _showGroupsMenu();

    void _showReplaceMenu();

    void _showDisplacementMenu();

    void _showStrengthMenu();

    void _showMinVelocityMenu();

    void _showMaxVelocityMenu();

    juce::String _groupsLabel() const;

    juce::String _replaceLabel() const;

    juce::String _displacementLabel() const;

    juce::String _strengthLabel() const;

    juce::String _minVelocityLabel() const;

    juce::String _maxVelocityLabel() const;

    void _initialiseGroups();

    NeuralNoteAudioProcessor& mProcessor;

    juce::Label mStartLabel;
    juce::Label mEndLabel;
    juce::TextEditor mStartField;
    juce::TextEditor mEndField;

    NnFlatButton mGroupsButton;
    NnFlatButton mReplaceButton;
    NnFlatButton mTimingButton;
    NnFlatButton mDynamicsButton;
    NnFlatButton mDisplacementButton;
    NnFlatButton mStrengthButton;
    NnFlatButton mMinVelocityButton;
    NnFlatButton mMaxVelocityButton;
    NnFlatButton mRetryButton;
    NnFlatButton mCancelButton;
    NnFlatButton mCurrentButton;
    NnFlatButton mCandidateButton;
    NnFlatButton mAcceptButton;
    NnFlatButton mRejectButton;
    NnFlatButton mUndoButton;

    juce::String mStatusText;
    juce::String mErrorText;

    RegionRetry::SourceInterval mSelection;
    std::vector<msl::InstrumentGroup> mGroups;
    bool mGroupsInitialised = false;

    // What the next retry replaces. Empty means every note in the passage (the historic behavior);
    // a non-empty list replaces only these conditioning groups and protects the rest. Only the
    // explicit All notes menu item clears it; toggling off the final group keeps that group.
    std::vector<msl::InstrumentGroup> mReplacementGroups;
    bool mSyncingSelection = false;
    bool mAwaitingEmptyConfirmation = false;

    // Timing refinement is opt-in per session and never persisted, so a recalled profile cannot
    // switch it on. Off means the strip behaves exactly as the model retry it always was.
    bool mTimingMode = false;
    double mDisplacementSeconds = TimingRefinement::DEFAULT_MAX_DISPLACEMENT_SECONDS;

    // Dynamics estimation is likewise opt-in per session and never persisted.
    bool mDynamicsMode = false;
    double mStrength = 1.0;
    int mMinVelocity = 20;
    int mMaxVelocity = 120;

    double mProgress = 0.0;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(RegionRetryPanel)
};

#endif // RegionRetryPanel_h
