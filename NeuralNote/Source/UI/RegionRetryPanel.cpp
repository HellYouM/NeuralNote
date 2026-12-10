//
// Created by Damien Ronssin on 18.10.26.
//

#include "RegionRetryPanel.h"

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
constexpr int PANEL_HEIGHT = 66;
constexpr int EDGE = 10;
constexpr int FIELD_WIDTH = 72;
constexpr int ROW_HEIGHT = 22;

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

    mCurrentButton.setColour(NnFlatButton::backgroundOnColourId, nn::colours::accentFillToggle());
    mCandidateButton.setColour(NnFlatButton::backgroundOnColourId, nn::colours::accentFillToggle());

    mGroupsButton.setTooltip("Instruments this retry conditions on. Does not change the full-song selection.");
    mRetryButton.setTooltip("Transcribe just this passage and review the result before keeping it.");
    mCancelButton.setTooltip("Stop a running retry or discard a candidate.");
    mCurrentButton.setTooltip("Audition the current accepted notes.");
    mCandidateButton.setTooltip("Audition the candidate notes.");
    mAcceptButton.setTooltip("Keep the candidate notes and enable one-step undo.");
    mRejectButton.setTooltip("Discard the candidate without changing the notes.");
    mUndoButton.setTooltip("Restore the notes the last accepted retry replaced.");

    mGroupsButton.onClick = [this] { _showGroupsMenu(); };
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
    mGroupsButton.setLabel(_groupsLabel(), nn::fonts::buttonLabel());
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
    mGroupsButton.setEnabled(fields_live);
    mRetryButton.setEnabled(fields_live && mSelection.end > mSelection.start);
    mCancelButton.setEnabled(state == RegionRetryController::State::Running || reviewing);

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
        mStatusText =
            "Retrying " + formatSeconds(mSelection.end - mSelection.start) + " s  |  "
            + juce::String(juce::roundToInt(mProgress * 100.0)) + "%";
    } else if (reviewing) {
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
            mStatusText = "The candidate removes every note. Accept again to confirm.";
        }
    } else if (state == RegionRetryController::State::Idle) {
        switch (controller.getOutcome()) {
            case RegionRetryController::Outcome::Accepted:
                mStatusText = "Accepted. Undo restores the previous notes.";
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

    std::string error;
    if (!mProcessor.getTranscriptionManager()->startRegionRetry(mSelection, RegionRetry::DEFAULT_CONTEXT_SECONDS, mGroups, &error)) {
        mErrorText = juce::String(error);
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
        if (!confirmed && juce::String(error).containsIgnoreCase("confirm")) {
            mAwaitingEmptyConfirmation = true;
            mStatusText = "The candidate removes every note. Accept again to confirm.";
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

        mGroupsButton.setLabel(_groupsLabel(), nn::fonts::buttonLabel());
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
               juce::Rectangle<int>(EDGE, 40, getWidth() - 2 * EDGE, 18),
               juce::Justification::centredLeft,
               true);
}

void RegionRetryPanel::resized()
{
    auto bounds = getLocalBounds().reduced(EDGE, 8);
    bounds.removeFromBottom(18);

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
    mGroupsButton.setBounds(first.removeFromLeft(juce::jmin(220, first.getWidth())));

    bounds.removeFromTop(4);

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
}

void RegionRetryPanel::timerCallback()
{
    _refreshFromManager();
}
