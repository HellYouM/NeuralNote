#include "RegionRetryPanel.h"

#include <algorithm>

#include "InstrumentInfo.h"
#include "InstrumentPresetState.h"
#include "InstrumentSelection.h"
#include "NNFileUtils.h"
#include "NnFonts.h"
#include "NnLook.h"
#include "PluginProcessor.h"
#include "RegionRetryController.h"
#include "TranscriptionManager.h"

namespace
{
constexpr int EDGE = 10;
constexpr int FIELD_WIDTH = 72;
constexpr int ROW_HEIGHT = 22;
constexpr int VERTICAL_PADDING = 8;
constexpr int ROW_GAP = 4;
constexpr int STATUS_HEIGHT = 18;
constexpr int PANEL_HEIGHT = 2 * VERTICAL_PADDING + 3 * ROW_HEIGHT + 2 * ROW_GAP + STATUS_HEIGHT;

void styleField(juce::TextEditor& ioField)
{
    ioField.setColour(juce::TextEditor::textColourId, nn::colours::textFile);
    ioField.setColour(juce::TextEditor::backgroundColourId, nn::colours::bgControlSubtle);
    ioField.setColour(juce::TextEditor::outlineColourId, juce::Colours::transparentBlack);
    ioField.setColour(juce::TextEditor::focusedOutlineColourId, nn::colours::accent);
    ioField.setColour(juce::TextEditor::shadowColourId, juce::Colours::transparentBlack);
    ioField.setColour(juce::TextEditor::highlightColourId, nn::colours::accent.withAlpha(0.35f));
    ioField.setColour(juce::TextEditor::highlightedTextColourId, nn::colours::bgControlAlt);
    ioField.setFont(nn::fonts::meta());
    ioField.setJustification(juce::Justification::centredLeft);
    ioField.setIndents(6, 0);
}

void styleSecondary(NnFlatButton& ioButton)
{
    ioButton.setColour(NnFlatButton::backgroundColourId, nn::colours::bgControlSubtle);
    ioButton.setColour(NnFlatButton::backgroundOnColourId, nn::colours::accentFillToggle());
    ioButton.setColour(NnFlatButton::textColourId, nn::colours::textButton);
    ioButton.setColour(NnFlatButton::textOnColourId, nn::colours::accentText);
    ioButton.setColour(NnFlatButton::iconColourId, nn::colours::textIconSoft);
    ioButton.setColour(NnFlatButton::iconOnColourId, nn::colours::accentText);
    ioButton.setPadding(9, 9, 6);
}

void stylePrimary(NnFlatButton& ioButton)
{
    ioButton.setColour(NnFlatButton::backgroundColourId, nn::colours::accentFillButton());
    ioButton.setColour(NnFlatButton::backgroundOnColourId, nn::colours::accentFillActive());
    ioButton.setColour(NnFlatButton::textColourId, nn::colours::accentText);
    ioButton.setColour(NnFlatButton::textOnColourId, nn::colours::textBright);
    ioButton.setColour(NnFlatButton::iconColourId, nn::colours::accentText);
    ioButton.setColour(NnFlatButton::iconOnColourId, nn::colours::textBright);
    ioButton.setPadding(9, 9, 6);
}

juce::String formatSeconds(double inSeconds)
{
    return juce::String(inSeconds, 3);
}
} // namespace

RegionRetryPanel::RegionRetryPanel(NeuralNoteAudioProcessor& inProcessor)
    : mProcessor(inProcessor)
    , mStartLabel("start", "Start")
    , mEndLabel("end", "End")
    , mGroupsButton("groups")
    , mReplaceButton("replace")
    , mTimingButton("timing")
    , mDynamicsButton("dynamics")
    , mDisplacementButton("displacement")
    , mStrengthButton("strength")
    , mMinVelocityButton("minvel")
    , mMaxVelocityButton("maxvel")
    , mRetryButton("retry")
    , mCancelButton("cancel")
    , mCurrentButton("current")
    , mCandidateButton("candidate")
    , mAcceptButton("accept")
    , mRejectButton("reject")
    , mUndoButton("undo")
{
    for (juce::Label* label: {&mStartLabel, &mEndLabel}) {
        label->setFont(nn::fonts::meta());
        label->setColour(juce::Label::textColourId, nn::colours::textLabel);
        label->setJustificationType(juce::Justification::centredRight);
        addAndMakeVisible(*label);
    }

    for (juce::TextEditor* field: {&mStartField, &mEndField}) {
        styleField(*field);
        field->setTitle("Selection boundary in seconds");
        field->setDescription(
            "Start and end of the passage to retry, in seconds from the start of the recording.");
        field->onReturnKey = [this] {
            mStartField.giveAwayKeyboardFocus();
            mEndField.giveAwayKeyboardFocus();
        };
        field->onFocusLost = [this] { _commitFields(); };
        addAndMakeVisible(*field);
    }

    struct ButtonSetup {
        NnFlatButton* button;
        const char* label;
        bool primary;
    };

    const ButtonSetup setups[] = {
        {&mGroupsButton, "All instruments", false},
        {&mReplaceButton, "All notes", false},
        {&mTimingButton, "Timing", false},
        {&mDynamicsButton, "Dynamics", false},
        {&mDisplacementButton, "\u00b1100 ms", false},
        {&mStrengthButton, "100%", false},
        {&mMinVelocityButton, "Min 20", false},
        {&mMaxVelocityButton, "Max 120", false},
        {&mRetryButton, "Retry", true},
        {&mCancelButton, "Cancel", false},
        {&mCurrentButton, "Current", false},
        {&mCandidateButton, "Candidate", false},
        {&mAcceptButton, "Accept", true},
        {&mRejectButton, "Reject", false},
        {&mUndoButton, "Undo", false},
    };

    for (const auto& setup: setups) {
        setup.button->setLabel(setup.label, nn::fonts::buttonLabel());
        setup.button->setClickingTogglesState(false);
        (setup.primary ? stylePrimary : styleSecondary)(*setup.button);
        addAndMakeVisible(*setup.button);
    }

    mTimingButton.setClickingTogglesState(true);
    mDynamicsButton.setClickingTogglesState(true);
    mDisplacementButton.setLabel(_displacementLabel(), nn::fonts::buttonLabel());
    mStrengthButton.setLabel(_strengthLabel(), nn::fonts::buttonLabel());
    mMinVelocityButton.setLabel(_minVelocityLabel(), nn::fonts::buttonLabel());
    mMaxVelocityButton.setLabel(_maxVelocityLabel(), nn::fonts::buttonLabel());

    mCurrentButton.setColour(NnFlatButton::backgroundOnColourId, nn::colours::accentFillToggle());
    mCandidateButton.setColour(NnFlatButton::backgroundOnColourId, nn::colours::accentFillToggle());

    mGroupsButton.setTooltip("Instruments this retry conditions on. Does not change the full-song selection.");
    mReplaceButton.setTooltip(
        "Notes to replace when this retry finishes: by default everything in the passage, or only the chosen instruments, with the others protected.");
    mTimingButton.setTooltip("Refine the onset timing of the selected passage instead of retrying the model.");
    mDynamicsButton.setTooltip("Estimate velocities for the selected passage from the audio instead of retrying the model.");
    mDisplacementButton.setTooltip("How far a note's onset may be moved. Bounded and never persisted.");
    mStrengthButton.setTooltip("How much of the estimated velocity is blended in. Not persisted.");
    mMinVelocityButton.setTooltip("Lower bound the estimated velocity maps onto. Not persisted.");
    mMaxVelocityButton.setTooltip("Upper bound the estimated velocity maps onto. Not persisted.");
    mRetryButton.setTooltip("Transcribe just this passage and review the result before keeping it.");
    mCancelButton.setTooltip("Stop a running retry or discard a candidate.");
    mCurrentButton.setTooltip("Audition the current accepted notes.");
    mCandidateButton.setTooltip("Audition the candidate notes.");
    mAcceptButton.setTooltip("Keep the candidate notes and enable one-step undo.");
    mRejectButton.setTooltip("Discard the candidate without changing the notes.");
    mUndoButton.setTooltip("Restore the notes the last accepted retry replaced.");

    mGroupsButton.onClick = [this] { _showGroupsMenu(); };
    mReplaceButton.onClick = [this] { _showReplaceMenu(); };
    mTimingButton.onClick = [this] {
        mTimingMode = mTimingButton.getToggleState();

        if (mTimingMode) {
            mDynamicsMode = false;
            mDynamicsButton.setToggleState(false, juce::dontSendNotification);
        }

        mErrorText.clear();
        mRetryButton.setLabel(mDynamicsMode ? "Estimate" : (mTimingMode ? "Refine" : "Retry"),
                              nn::fonts::buttonLabel());
        mRetryButton.setTooltip(mDynamicsMode
                                    ? "Estimate this passage's velocities from the audio and review them before keeping."
                                    : (mTimingMode
                                           ? "Move the onsets of this passage to where the audio attacks are."
                                           : "Transcribe just this passage and review the result before keeping it."));
        _refreshFromManager();
    };
    mDynamicsButton.onClick = [this] {
        mDynamicsMode = mDynamicsButton.getToggleState();

        if (mDynamicsMode) {
            mTimingMode = false;
            mTimingButton.setToggleState(false, juce::dontSendNotification);
        }

        mErrorText.clear();
        mRetryButton.setLabel(mDynamicsMode ? "Estimate" : (mTimingMode ? "Refine" : "Retry"),
                              nn::fonts::buttonLabel());
        mRetryButton.setTooltip(mDynamicsMode
                                    ? "Estimate this passage's velocities from the audio and review them before keeping."
                                    : (mTimingMode
                                           ? "Move the onsets of this passage to where the audio attacks are."
                                           : "Transcribe just this passage and review the result before keeping it."));
        _refreshFromManager();
    };
    mDisplacementButton.onClick = [this] { _showDisplacementMenu(); };
    mStrengthButton.onClick = [this] { _showStrengthMenu(); };
    mMinVelocityButton.onClick = [this] { _showMinVelocityMenu(); };
    mMaxVelocityButton.onClick = [this] { _showMaxVelocityMenu(); };
    mRetryButton.onClick = [this] { _start(); };
    mCancelButton.onClick = [this] { _cancel(); };
    mCurrentButton.onClick = [this] {
        mProcessor.getTranscriptionManager()->setRegionRetryPreview(false);
        mAwaitingEmptyConfirmation = false;
        _refreshFromManager();
    };
    mCandidateButton.onClick = [this] {
        mProcessor.getTranscriptionManager()->setRegionRetryPreview(true);
        mAwaitingEmptyConfirmation = false;
        _refreshFromManager();
    };
    mAcceptButton.onClick = [this] { _accept(); };
    mRejectButton.onClick = [this] { _reject(); };
    mUndoButton.onClick = [this] { _undo(); };

    startTimerHz(20);
}

int RegionRetryPanel::getPanelHeight()
{
    return PANEL_HEIGHT;
}

void RegionRetryPanel::setSelection(const RegionRetry::SourceInterval& inSelection)
{
    const double duration = mProcessor.getSourceAudioManager()->getAudioSampleDuration();
    const double start = juce::jlimit(0.0, duration, inSelection.start);
    const double end = juce::jlimit(0.0, duration, inSelection.end);

    // A ruler drag wins over an uncommitted field edit: dropping focus would otherwise commit the
    // typed bounds back over the drag.
    mSyncingSelection = true;
    if (mStartField.hasKeyboardFocus(true)) {
        mStartField.giveAwayKeyboardFocus();
    }
    if (mEndField.hasKeyboardFocus(true)) {
        mEndField.giveAwayKeyboardFocus();
    }
    mSyncingSelection = false;

    mSelection = {juce::jmin(start, end), juce::jmax(start, end)};
    mAwaitingEmptyConfirmation = false;
    mErrorText.clear();
    _syncFields();
}

void RegionRetryPanel::updateEnablements()
{
    const auto state = mProcessor.getState();
    const bool populated = state == PopulatedAudioAndMidiRegions;

    if (!populated) {
        // A new recording or drop starts a new full-song selection; re-read it when one exists
        // again rather than retrying the previous session's instruments.
        mGroupsInitialised = false;
    } else if (!mGroupsInitialised) {
        _initialiseGroups();
    }

    if (populated && mSelection.end <= mSelection.start) {
        const double duration = mProcessor.getSourceAudioManager()->getAudioSampleDuration();
        setSelection({0.0, juce::jmin(5.0, duration)});
    }

    _refreshFromManager();
}

void RegionRetryPanel::_initialiseGroups()
{
    mGroups = InstrumentSelection::get(mProcessor.getValueTree());
    mGroupsInitialised = true;
    // The replacement scope must stay a subset of the conditioning groups (or be empty for
    // all notes); a fresh full-song selection invalidates any previously chosen subset.
    mReplacementGroups.clear();
    mGroupsButton.setLabel(_groupsLabel(), nn::fonts::buttonLabel());
    mReplaceButton.setLabel(_replaceLabel(), nn::fonts::buttonLabel());
}

void RegionRetryPanel::_refreshFromManager()
{
    auto* manager = mProcessor.getTranscriptionManager();
    const auto& controller = manager->getRegionRetryController();
    const auto state = controller.getState();
    const bool worker_active = controller.isWorkerActive();
    const bool populated = mProcessor.getState() == PopulatedAudioAndMidiRegions;
    const bool idle = state == RegionRetryController::State::Idle && !worker_active;
    const bool reviewing = state == RegionRetryController::State::Reviewing;

    mProgress = state == RegionRetryController::State::Running ? controller.getProgress() : 0.0;

    const bool fields_live = populated && idle;
    mStartField.setEnabled(fields_live);
    mEndField.setEnabled(fields_live);
    mGroupsButton.setEnabled(fields_live && !mTimingMode && !mDynamicsMode);
    mReplaceButton.setEnabled(fields_live && !mTimingMode && !mDynamicsMode);
    mReplaceButton.setLabel(_replaceLabel(), nn::fonts::buttonLabel());
    mTimingButton.setEnabled(fields_live);
    mTimingButton.setToggleState(mTimingMode, juce::dontSendNotification);
    mDynamicsButton.setEnabled(fields_live);
    mDynamicsButton.setToggleState(mDynamicsMode, juce::dontSendNotification);
    mDisplacementButton.setEnabled(fields_live && mTimingMode);
    mStrengthButton.setEnabled(fields_live && mDynamicsMode);
    mMinVelocityButton.setEnabled(fields_live && mDynamicsMode);
    mMaxVelocityButton.setEnabled(fields_live && mDynamicsMode);
    mRetryButton.setEnabled(fields_live && mSelection.end > mSelection.start);
    mCancelButton.setEnabled(state == RegionRetryController::State::Running || reviewing);

    const bool timing = manager->getRegionRetryOperation() == TranscriptionManager::RetryOperation::TimingRefinement;
    const bool dynamics = manager->getRegionRetryOperation() == TranscriptionManager::RetryOperation::Dynamics;
    const auto& composition = manager->getRegionRetryComposition();
    const bool can_commit = reviewing && composition.valid;
    mCurrentButton.setEnabled(reviewing);
    mCandidateButton.setEnabled(reviewing);
    mAcceptButton.setEnabled(can_commit);
    mRejectButton.setEnabled(reviewing);
    mUndoButton.setEnabled(idle && manager->canUndoRegionRetry());

    const bool showing_candidate = manager->isRegionRetryPreviewCandidate();
    mCurrentButton.setToggleState(reviewing && !showing_candidate, juce::dontSendNotification);
    mCandidateButton.setToggleState(reviewing && showing_candidate, juce::dontSendNotification);
    mAcceptButton.setToggleState(mAwaitingEmptyConfirmation, juce::dontSendNotification);

    if (state == RegionRetryController::State::Running) {
        mStatusText = (dynamics ? "Estimating " : (timing ? "Refining " : "Retrying "))
            + formatSeconds(mSelection.end - mSelection.start) + " s  |  "
            + juce::String(juce::roundToInt(mProgress * 100.0)) + "%";
    } else if (reviewing) {
        if (timing) {
            const auto& proposal = manager->getTimingRefinementProposal();
            mStatusText = "Move " + juce::String(static_cast<int>(proposal.changedCount)) + " onset(s)  |  Eligible "
                + juce::String(static_cast<int>(proposal.eligibleCount)) + "  |  Abstained "
                + juce::String(static_cast<int>(proposal.abstainedCount));

            if (proposal.changedCount == 0) {
                mStatusText = "No onset moves with clear enough evidence in this passage.";
            }
        } else if (dynamics) {
            const auto& result = manager->getDynamicsResult();
            mStatusText = "Estimate " + juce::String(static_cast<int>(result.estimatedCount))
                + "  |  Unchanged " + juce::String(static_cast<int>(result.unchangedCount))
                + "  |  Unsupported " + juce::String(static_cast<int>(result.unsupportedCount));

            if (result.estimatedCount == 0) {
                mStatusText = "No velocities change with clear enough evidence in this passage.";
            }
        } else {
            mStatusText = "Keep " + juce::String(static_cast<int>(composition.protectedNotes.size()))
                + "  |  Remove " + juce::String(static_cast<int>(composition.removedNotes.size()))
                + "  |  Add " + juce::String(static_cast<int>(composition.insertedNotes.size()))
                + "  |  Context " + juce::String(static_cast<int>(composition.contextOnlyNotes.size()));

            if (!composition.boundaryConflicts.empty()) {
                mStatusText += "  |  " + juce::String(static_cast<int>(composition.boundaryConflicts.size()))
                    + " boundary conflict(s)";
            }

            if (!composition.groupChanges.empty()) {
                mStatusText += "  |  " + juce::String(static_cast<int>(composition.groupChanges.size()))
                    + " group change(s)";
            }

            if (mAwaitingEmptyConfirmation) {
                mStatusText = regionRetryEmptyRemovalMessage(composition);
            }
        }
    } else if (state == RegionRetryController::State::Idle) {
        switch (controller.getOutcome()) {
            case RegionRetryController::Outcome::Accepted:
                mStatusText = dynamics
                    ? "Dynamics estimate accepted. Undo restores the previous velocities."
                    : (timing ? "Timing refinement accepted. Undo restores the previous onsets."
                              : "Accepted. Undo restores the previous notes.");
                break;
            case RegionRetryController::Outcome::Rejected:
                mStatusText = "Candidate rejected.";
                break;
            case RegionRetryController::Outcome::Cancelled:
                mStatusText = "Retry cancelled.";
                break;
            case RegionRetryController::Outcome::Failed:
                mStatusText = "Retry failed.";
                break;
            case RegionRetryController::Outcome::None:
                mStatusText = "Drag on the ruler or type start and end seconds, then Retry.";
                break;
        }
    }

    if (!controller.getError().empty()) {
        mErrorText = juce::String(controller.getError());
    } else if (state != RegionRetryController::State::Idle) {
        mErrorText.clear();
    }

    repaint();
}

void RegionRetryPanel::_syncFields()
{
    if (!mStartField.hasKeyboardFocus(true)) {
        mStartField.setText(formatSeconds(mSelection.start), false);
    }

    if (!mEndField.hasKeyboardFocus(true)) {
        mEndField.setText(formatSeconds(mSelection.end), false);
    }
}

void RegionRetryPanel::_commitFields()
{
    if (mSyncingSelection || !mStartField.isEnabled() || !mEndField.isEnabled()) {
        return;
    }

    const double duration = mProcessor.getSourceAudioManager()->getAudioSampleDuration();
    const double start = mStartField.getText().getDoubleValue();
    const double end = mEndField.getText().getDoubleValue();

    std::string error;
    if (!RegionRetry::isValidInterval({start, end}, duration, &error)) {
        mErrorText = juce::String(error);
        _syncFields();
        repaint();
        return;
    }

    mSelection = {start, end};
    mAwaitingEmptyConfirmation = false;
    mErrorText.clear();

    if (onSelectionEdited != nullptr) {
        onSelectionEdited();
    }

    _refreshFromManager();
}

void RegionRetryPanel::_start()
{
    mErrorText.clear();
    mAwaitingEmptyConfirmation = false;

    auto* manager = mProcessor.getTranscriptionManager();
    std::string error;

    if (mTimingMode) {
        TimingRefinement::Parameters parameters;
        parameters.enabled = true;
        parameters.maxDisplacementSeconds = mDisplacementSeconds;

        if (!manager->startTimingRefinement(
                mSelection, RegionRetry::DEFAULT_CONTEXT_SECONDS, parameters, &error)) {
            mErrorText = juce::String(error);
        }
    } else if (mDynamicsMode) {
        DynamicsEstimator::Settings settings;
        settings.strength = mStrength;
        settings.minVelocity = mMinVelocity;
        settings.maxVelocity = mMaxVelocity;

        if (!manager->startDynamics(mSelection, settings, &error)) {
            mErrorText = juce::String(error);
        }
    } else {
        RegionRetry::ReplacementScope scope;

        if (!mReplacementGroups.empty()) {
            auto selected = RegionRetry::ReplacementScope::selected(mReplacementGroups, &error);

            if (!selected) {
                mErrorText = juce::String(error);
                _refreshFromManager();
                return;
            }

            scope = *selected;
        }

        if (!manager->startRegionRetry(mSelection, RegionRetry::DEFAULT_CONTEXT_SECONDS, mGroups, scope, &error)) {
            mErrorText = juce::String(error);
        }
    }

    _refreshFromManager();
}

void RegionRetryPanel::_cancel()
{
    mProcessor.getTranscriptionManager()->cancelRegionRetry();
    mAwaitingEmptyConfirmation = false;
    _refreshFromManager();
}

void RegionRetryPanel::_accept()
{
    std::string error;
    const bool confirmed = mAwaitingEmptyConfirmation;

    if (!mProcessor.getTranscriptionManager()->acceptRegionRetry(confirmed, &error)) {
        if (!confirmed
            && mProcessor.getTranscriptionManager()->getRegionRetryComposition().requiresEmptyRemovalConfirmation) {
            mAwaitingEmptyConfirmation = true;
        } else {
            mErrorText = juce::String(error);
        }
    } else {
        mAwaitingEmptyConfirmation = false;
    }

    _refreshFromManager();
}

void RegionRetryPanel::_reject()
{
    mProcessor.getTranscriptionManager()->rejectRegionRetry();
    mAwaitingEmptyConfirmation = false;
    _refreshFromManager();
}

void RegionRetryPanel::_undo()
{
    std::string error;
    if (!mProcessor.getTranscriptionManager()->undoRegionRetry(&error)) {
        mErrorText = juce::String(error);
    }

    _refreshFromManager();
}

void RegionRetryPanel::_showDisplacementMenu()
{
    // Bounded presets, all inside TimingRefinement's allowed range. A free drag could be set past
    // the hard cap, which the operation would then refuse.
    static constexpr double options[] = {0.02, 0.05, 0.10, 0.20};

    juce::PopupMenu menu;

    for (int index = 0; index < 4; ++index) {
        menu.addItem(index + 1,
                     juce::String(juce::roundToInt(options[index] * 1000.0)) + " ms",
                     true,
                     std::abs(mDisplacementSeconds - options[index]) < 1e-6);
    }

    menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(&mDisplacementButton), [this](int inResult) {
        if (inResult <= 0 || inResult > 4) {
            return;
        }

        static constexpr double values[] = {0.02, 0.05, 0.10, 0.20};
        mDisplacementSeconds = values[inResult - 1];
        mDisplacementButton.setLabel(_displacementLabel(), nn::fonts::buttonLabel());
        _refreshFromManager();
    });
}

void RegionRetryPanel::_showStrengthMenu()
{
    // Bounded presets, all inside DynamicsEstimator's allowed range.
    static constexpr double options[] = {0.25, 0.5, 0.75, 1.0};

    juce::PopupMenu menu;

    for (int index = 0; index < 4; ++index) {
        menu.addItem(index + 1,
                     juce::String(juce::roundToInt(options[index] * 100.0)) + "%",
                     true,
                     std::abs(mStrength - options[index]) < 1e-6);
    }

    menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(&mStrengthButton), [this](int inResult) {
        if (inResult <= 0 || inResult > 4) {
            return;
        }

        static constexpr double values[] = {0.25, 0.5, 0.75, 1.0};
        mStrength = values[inResult - 1];
        mStrengthButton.setLabel(_strengthLabel(), nn::fonts::buttonLabel());
        _refreshFromManager();
    });
}

void RegionRetryPanel::_showMinVelocityMenu()
{
    static constexpr int options[] = {1, 10, 20, 40};

    juce::PopupMenu menu;

    for (int index = 0; index < 4; ++index) {
        menu.addItem(index + 1,
                     "Min " + juce::String(options[index]),
                     true,
                     mMinVelocity == options[index]);
    }

    menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(&mMinVelocityButton), [this](int inResult) {
        if (inResult <= 0 || inResult > 4) {
            return;
        }

        static constexpr int values[] = {1, 10, 20, 40};
        mMinVelocity = values[inResult - 1];
        mMinVelocityButton.setLabel(_minVelocityLabel(), nn::fonts::buttonLabel());
        _refreshFromManager();
    });
}

void RegionRetryPanel::_showMaxVelocityMenu()
{
    static constexpr int options[] = {80, 100, 120, 127};

    juce::PopupMenu menu;

    for (int index = 0; index < 4; ++index) {
        menu.addItem(index + 1,
                     "Max " + juce::String(options[index]),
                     true,
                     mMaxVelocity == options[index]);
    }

    menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(&mMaxVelocityButton), [this](int inResult) {
        if (inResult <= 0 || inResult > 4) {
            return;
        }

        static constexpr int values[] = {80, 100, 120, 127};
        mMaxVelocity = values[inResult - 1];
        mMaxVelocityButton.setLabel(_maxVelocityLabel(), nn::fonts::buttonLabel());
        _refreshFromManager();
    });
}

void RegionRetryPanel::_showReplaceMenu()
{
    // Only conditioning instruments can be replaced; others are always protected by the scope.
    juce::PopupMenu menu;
    menu.addItem(1, "All notes", true, mReplacementGroups.empty());

    int index = 2;

    for (const auto group: mGroups) {
        const bool is_current = std::find(mReplacementGroups.begin(), mReplacementGroups.end(), group)
            != mReplacementGroups.end();
        menu.addItem(index,
                     instrumentDisplayForGroup(group).name,
                     true,
                     is_current);
        index++;
    }

    menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(&mReplaceButton),
                       [this, base = index](int inResult) {
        if (inResult <= 0 || inResult >= base) {
            return;
        }

        if (inResult == 1) {
            mReplacementGroups.clear();
        } else {
            // Toggle the chosen conditioning group in or out of the replacement subset. The helper
            // refuses to remove the final group, so this menu cannot widen the scope to all notes.
            const auto group = mGroups[static_cast<size_t>(inResult - 2)];
            RegionRetry::toggleReplacementGroup(mReplacementGroups, group);
        }

        mReplaceButton.setLabel(_replaceLabel(), nn::fonts::buttonLabel());
        _refreshFromManager();
    });
}

void RegionRetryPanel::_showGroupsMenu()
{
    const auto profiles = InstrumentPresetState::availableProfiles(NNFileUtils::getInstrumentProfilesFile());

    juce::PopupMenu menu;
    menu.addItem(1, "All instruments", true, mGroups.empty());

    if (!profiles.profiles.empty()) {
        menu.addSeparator();

        for (size_t index = 0; index < profiles.profiles.size(); index++) {
            const auto& profile = profiles.profiles[index];
            const bool is_current = profile.groups == mGroups;
            menu.addItem(static_cast<int>(index) + 2, profile.name, true, is_current);
        }
    }

    menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(&mGroupsButton), [this, profiles](int inResult) {
        if (inResult <= 0) {
            return;
        }

        if (inResult == 1) {
            mGroups.clear();
        } else {
            const size_t index = static_cast<size_t>(inResult - 2);
            if (index >= profiles.profiles.size()) {
                return;
            }
            mGroups = profiles.profiles[index].groups;
        }

        // A conditioning change can invalidate a replacement subset, but it must never widen it to
        // all notes. Keep the groups still offered, or fall back to the new conditioning set.
        if (!mGroups.empty() && !mReplacementGroups.empty()) {
            std::vector<msl::InstrumentGroup> retained;

            for (const msl::InstrumentGroup group: mReplacementGroups) {
                if (std::find(mGroups.begin(), mGroups.end(), group) != mGroups.end()) {
                    retained.push_back(group);
                }
            }

            mReplacementGroups = retained.empty() ? mGroups : retained;
        }

        mGroupsButton.setLabel(_groupsLabel(), nn::fonts::buttonLabel());
        mReplaceButton.setLabel(_replaceLabel(), nn::fonts::buttonLabel());
        _refreshFromManager();
    });
}

juce::String RegionRetryPanel::_groupsLabel() const
{
    if (mGroups.empty()) {
        return "All instruments";
    }

    const auto profiles = InstrumentPresetState::availableProfiles(NNFileUtils::getInstrumentProfilesFile());

    for (const auto& profile: profiles.profiles) {
        if (profile.groups == mGroups) {
            return profile.name;
        }
    }

    return juce::String(static_cast<int>(mGroups.size())) + " instruments";
}

juce::String RegionRetryPanel::_replaceLabel() const
{
    if (mReplacementGroups.empty()) {
        return "All notes";
    }

    if (mReplacementGroups.size() == 1) {
        return instrumentDisplayForGroup(mReplacementGroups.front()).name;
    }

    return juce::String(static_cast<int>(mReplacementGroups.size())) + " instruments";
}

juce::String RegionRetryPanel::_displacementLabel() const
{
    return "\u00b1" + juce::String(juce::roundToInt(mDisplacementSeconds * 1000.0)) + " ms";
}

juce::String RegionRetryPanel::_strengthLabel() const
{
    return juce::String(juce::roundToInt(mStrength * 100.0)) + "%";
}

juce::String RegionRetryPanel::_minVelocityLabel() const
{
    return "Min " + juce::String(mMinVelocity);
}

juce::String RegionRetryPanel::_maxVelocityLabel() const
{
    return "Max " + juce::String(mMaxVelocity);
}

void RegionRetryPanel::paint(juce::Graphics& g)
{
    g.fillAll(nn::colours::bgGutter);
    nn::drawBottomBorder(g, getLocalBounds(), nn::colours::divSoft);

    if (mProgress > 0.0 && mProgress < 1.0) {
        g.setColour(nn::colours::accent.withAlpha(0.35f));
        g.fillRect(0, getHeight() - 2, getWidth(), 2);
        g.setColour(nn::colours::accent);
        g.fillRect(0, getHeight() - 2, juce::roundToInt(mProgress * getWidth()), 2);
    }

    g.setFont(nn::fonts::meta());
    g.setColour(mErrorText.isNotEmpty() ? nn::colours::warn : nn::colours::textFainter);
    g.drawText(mErrorText.isNotEmpty() ? mErrorText : mStatusText,
               getLocalBounds().reduced(EDGE, VERTICAL_PADDING).removeFromBottom(STATUS_HEIGHT),
               juce::Justification::centredLeft,
               true);
}

void RegionRetryPanel::resized()
{
    auto bounds = getLocalBounds().reduced(EDGE, VERTICAL_PADDING);
    bounds.removeFromBottom(STATUS_HEIGHT);

    auto first = bounds.removeFromTop(ROW_HEIGHT);
    mStartLabel.setBounds(first.removeFromLeft(36));
    mStartField.setBounds(first.removeFromLeft(FIELD_WIDTH));
    first.removeFromLeft(8);
    mEndLabel.setBounds(first.removeFromLeft(28));
    mEndField.setBounds(first.removeFromLeft(FIELD_WIDTH));
    first.removeFromLeft(12);

    mRetryButton.setBounds(first.removeFromRight(64));
    first.removeFromLeft(6);
    mCancelButton.setBounds(first.removeFromRight(64));
    first.removeFromLeft(6);

    mTimingButton.setBounds(first.removeFromRight(66));
    first.removeFromLeft(6);
    mDisplacementButton.setBounds(first.removeFromRight(84));
    first.removeFromLeft(6);
    mDynamicsButton.setBounds(first.removeFromRight(78));
    first.removeFromLeft(6);
    mGroupsButton.setBounds(first);

    bounds.removeFromTop(ROW_GAP);

    auto second = bounds.removeFromTop(ROW_HEIGHT);
    mCurrentButton.setBounds(second.removeFromLeft(80));
    second.removeFromLeft(4);
    mCandidateButton.setBounds(second.removeFromLeft(86));
    second.removeFromLeft(12);
    mAcceptButton.setBounds(second.removeFromLeft(66));
    second.removeFromLeft(4);
    mRejectButton.setBounds(second.removeFromLeft(60));
    second.removeFromLeft(4);
    mUndoButton.setBounds(second.removeFromLeft(56));
    second.removeFromLeft(4);
    mStrengthButton.setBounds(second.removeFromLeft(74));
    second.removeFromLeft(4);
    mMinVelocityButton.setBounds(second.removeFromLeft(74));
    second.removeFromLeft(4);
    mMaxVelocityButton.setBounds(second.removeFromLeft(74));

    bounds.removeFromTop(ROW_GAP);

    auto third = bounds.removeFromTop(ROW_HEIGHT);
    mReplaceButton.setBounds(third.removeFromLeft(120));
}

void RegionRetryPanel::timerCallback()
{
    _refreshFromManager();
}
