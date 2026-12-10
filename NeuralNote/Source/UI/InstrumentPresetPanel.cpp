//
// Created by Damien Ronssin on 16.10.26.
//

#include "InstrumentPresetPanel.h"

#include "InstrumentPreset.h"
#include "InstrumentPresetState.h"
#include "InstrumentProfile.h"
#include "InstrumentSelection.h"
#include "NeuralNoteTooltips.h"
#include "NNFileUtils.h"
#include "NnFonts.h"
#include "NnIcons.h"
#include "NnLook.h"
#include "PluginProcessor.h"
#include "TranscriptionManager.h"
#include "TranscriptionResult.h"

namespace
{
constexpr int PADDING_SIDE = 14;

// PopupMenu ids for the profile actions, kept clear of the small built-in preset indices.
constexpr int PROFILE_RECALL_BASE = 1000;
constexpr int PROFILE_RENAME_BASE = 2000;
constexpr int PROFILE_DELETE_BASE = 3000;
constexpr int PROFILE_SAVE_ID = 9000;

constexpr int PAD_TOP = 10;
constexpr int PRESET_LABEL_HEIGHT = 12;
constexpr int PRESET_LABEL_GAP = 4;
constexpr int PRESET_BUTTON_HEIGHT = 26;
constexpr int SECTION_GAP = 10;
constexpr int RANGE_ROW_HEIGHT = 20;
constexpr int RANGE_FIELDS_GAP = 7;
constexpr int FIELDS_HEIGHT = 22;
constexpr int HELP_GAP = 6;
constexpr int HELP_HEIGHT = 11;
constexpr int PAD_BOTTOM = 10;

constexpr int MINMAX_LABEL_WIDTH = 24;
constexpr int FIELD_WIDTH = 42;
constexpr int NOTE_WIDTH = 30;

constexpr float HEADER_TRACKING = 0.13f;
constexpr float META_TRACKING = 0.04f;

/** The numeric field, styled to the same flat surface as the rest of the controls. */
void styleField(juce::TextEditor& ioField)
{
    ioField.setColour(juce::TextEditor::textColourId, nn::colours::textFile);
    ioField.setColour(juce::TextEditor::backgroundColourId, nn::colours::bgControlSubtle);
    ioField.setColour(juce::TextEditor::outlineColourId, juce::Colours::transparentBlack);
    ioField.setColour(juce::TextEditor::focusedOutlineColourId, nn::colours::accent);
    ioField.setColour(juce::TextEditor::shadowColourId, juce::Colours::transparentBlack);
    ioField.setColour(juce::TextEditor::highlightColourId, nn::colours::accent.withAlpha(0.35f));
    ioField.setColour(juce::TextEditor::highlightedTextColourId, nn::colours::bgControlAlt);
    ioField.setFont(nn::fonts::tempoValue());
    ioField.setJustification(juce::Justification::centred);
    ioField.setInputRestrictions(3, "0123456789");
    ioField.setSelectAllWhenFocused(true);
    ioField.setClicksOutsideDismissVirtualKeyboard(true);
}
} // namespace

int InstrumentPresetPanel::getPanelHeight()
{
    return PAD_TOP + PRESET_LABEL_HEIGHT + PRESET_LABEL_GAP + PRESET_BUTTON_HEIGHT + SECTION_GAP + RANGE_ROW_HEIGHT
           + RANGE_FIELDS_GAP + FIELDS_HEIGHT + HELP_GAP + HELP_HEIGHT + PAD_BOTTOM;
}

InstrumentPresetPanel::InstrumentPresetPanel(NeuralNoteAudioProcessor& inProcessor)
    : mProcessor(inProcessor)
{
    setTitle("Instrument preset and output range");
    setDescription("Choose the instrument the next transcription is restricted to, and optionally "
                   "limit the melodic range of the resulting notes.");

    mPresetButton.setIcon(nn::icons::triangleDown, NnFlatButton::IconStyle::filled, 8.0f);
    mPresetButton.setCornerRadius(static_cast<float>(nn::metrics::controlCorner));
    mPresetButton.setPadding(10, 10, 7);
    mPresetButton.setColour(NnFlatButton::backgroundColourId, nn::colours::bgControlSubtle);
    mPresetButton.setColour(NnFlatButton::textColourId, nn::colours::textPrimary);
    mPresetButton.setColour(NnFlatButton::textOnColourId, nn::colours::textBright);
    mPresetButton.setColour(NnFlatButton::iconColourId, nn::colours::textIcon);
    mPresetButton.setLabel("Automatic", nn::fonts::menuItem());
    mPresetButton.setTitle("Instrument preset");
    mPresetButton.setWantsKeyboardFocus(true);
    mPresetButton.onClick = [this] { _openPresetMenu(); };
    addAndMakeVisible(mPresetButton);

    mRangeToggle.setClickingTogglesState(true);
    mRangeToggle.setCornerRadius(4.0f);
    mRangeToggle.setPadding(9, 9, 0);
    mRangeToggle.setColour(NnFlatButton::backgroundColourId, nn::colours::bgControlSubtle);
    mRangeToggle.setColour(NnFlatButton::backgroundOnColourId, nn::colours::accentFillToggle());
    mRangeToggle.setColour(NnFlatButton::textColourId, nn::colours::textDim);
    mRangeToggle.setColour(NnFlatButton::textOnColourId, nn::colours::accentText);
    mRangeToggle.setLabel("Limit range", nn::fonts::metaStrong());
    mRangeToggle.setTitle("Limit output note range");
    mRangeToggle.setWantsKeyboardFocus(true);
    mRangeToggle.onClick = [this] {
        InstrumentPresetSettings::NoteRangeSettings range =
            InstrumentPresetState::getRangeSettings(mProcessor.getValueTree());
        range.enabled = mRangeToggle.getToggleState();
        if (!_applyRange(range)) {
            updateEnablements();
        }
    };
    addAndMakeVisible(mRangeToggle);

    styleField(mMinField);
    mMinField.setTitle("Minimum MIDI note");
    mMinField.setDescription("Lowest MIDI note kept when the range is on. Inclusive, 0 to 127.");
    mMinField.onTextChange = [this] {
        mFields.noteEdit(mMinField.getText().getIntValue(), mMaxField.getText().getIntValue());
        mMinValue = mFields.minimum;
        mMaxValue = mFields.maximum;
        repaint();
    };
    mMinField.onReturnKey = [this] {
        _commitRangeFromFields();
        mMinField.giveAwayKeyboardFocus();
    };
    mMinField.onFocusLost = [this] { _commitRangeFromFields(); };
    addAndMakeVisible(mMinField);

    styleField(mMaxField);
    mMaxField.setTitle("Maximum MIDI note");
    mMaxField.setDescription("Highest MIDI note kept when the range is on. Inclusive, 0 to 127.");
    mMaxField.onTextChange = [this] {
        mFields.noteEdit(mMinField.getText().getIntValue(), mMaxField.getText().getIntValue());
        mMinValue = mFields.minimum;
        mMaxValue = mFields.maximum;
        repaint();
    };
    mMaxField.onReturnKey = [this] {
        _commitRangeFromFields();
        mMaxField.giveAwayKeyboardFocus();
    };
    mMaxField.onFocusLost = [this] { _commitRangeFromFields(); };
    addAndMakeVisible(mMaxField);

    mProcessor.addListenerToStateValueTree(this);

    // The count and the all-excluded flag come from the published result, which changes per decoded
    // chunk while the processor stays in Processing: no value-tree or mixer notification covers
    // that, so the result itself is what says the status line is stale.
    mProcessor.getTranscriptionManager()->getTranscriptionResult().addChangeListener(this);

    updateEnablements();
}

InstrumentPresetPanel::~InstrumentPresetPanel()
{
    mProcessor.getTranscriptionManager()->getTranscriptionResult().removeChangeListener(this);
    mProcessor.removeListenerFromStateValueTree(this);
}

void InstrumentPresetPanel::updateEnablements()
{
    _refresh(false);
}

void InstrumentPresetPanel::_refresh(bool inForceFieldSync)
{
    // The profiles offered for recall, reloaded so a new/renamed/deleted profile is reflected and a
    // manual picker change can be reconciled against the current list.
    mProfiles = InstrumentPresetState::availableProfiles(NNFileUtils::getInstrumentProfilesFile());

    // A picker change (or a profile removed/edited in the store) leaves a remembered id that no
    // longer matches its groups: clear it to Custom, keeping the groups. Guarded as a self-write so
    // the induced notification is not mistaken for a restore, and it settles after one extra pass.
    mSelfWrite = true;
    const bool reconciled =
        InstrumentPresetState::reconcileProfileIdentity(mProcessor.getValueTree(), mProfiles.profiles, mProfiles.storeReadable);
    mSelfWrite = false;
    juce::ignoreUnused(reconciled);

    const InstrumentPresetSettings::Settings settings = InstrumentPresetState::getSettings(mProcessor.getValueTree());

    mRangeEnabled = settings.range.enabled;

    const InstrumentPreset::Definition* const definition = InstrumentPreset::find(settings.presetId);
    const bool built_in = definition != nullptr && definition->group.has_value();
    mRangeModified =
        built_in && (mRangeEnabled || settings.range.minimum != MIN_MIDI_NOTE || settings.range.maximum != MAX_MIDI_NOTE);

    const InstrumentPresetState::EditPermissions permissions = _permissions();
    mDrumsOnly = InstrumentPresetState::isDrumsOnly(mProcessor.getValueTree());
    mPresetLocked = !permissions.selectionEditable;

    const bool fields_live = permissions.rangeEditable && !mDrumsOnly && mRangeEnabled;

    mPresetButton.setEnabled(permissions.selectionEditable);
    mRangeToggle.setEnabled(permissions.rangeEditable && !mDrumsOnly);
    mRangeToggle.setToggleState(mRangeEnabled, juce::dontSendNotification);
    mMinField.setEnabled(fields_live);
    mMaxField.setEnabled(fields_live);

    // Ordinary refreshes leave a field the user is typing in alone; a restore forces the committed
    // bounds back in, discarding the edit, so it cannot overwrite what was restored.
    _updateFields(inForceFieldSync);

    _refreshStatus();

    mPresetButton.setLabel(_presetLabel(), nn::fonts::menuItem());

    // The lock is the one state a tooltip is the only place to explain, so it says why and what to
    // do; otherwise the preset is the picker's shortcut and says so.
    mPresetButton.setTooltip(permissions.selectionEditable ? NeuralNoteTooltips::instrument_preset
                                                           : NeuralNoteTooltips::instrument_preset_locked);
    mRangeToggle.setTooltip(NeuralNoteTooltips::limit_range);
    mMinField.setTooltip(mDrumsOnly ? NeuralNoteTooltips::range_not_for_drums : NeuralNoteTooltips::range_min);
    mMaxField.setTooltip(mDrumsOnly ? NeuralNoteTooltips::range_not_for_drums : NeuralNoteTooltips::range_max);

    repaint();
}

void InstrumentPresetPanel::changeListenerCallback(juce::ChangeBroadcaster* inSource)
{
    if (inSource != &mProcessor.getTranscriptionManager()->getTranscriptionResult()) {
        return;
    }

    // Only the published status is re-read: the settings are untouched, so a chunk landing while a
    // field edit is pending cannot commit it, discard it or move the focus.
    _refreshStatus();
    repaint();
}

void InstrumentPresetPanel::_refreshStatus()
{
    if (mRangeEnabled && mProcessor.hasTranscription()) {
        TranscriptionResult& result = mProcessor.getTranscriptionManager()->getTranscriptionResult();
        mExcludedCount = result.getExcludedCount();
        mAllExcluded = result.isAllExcluded();
    } else {
        mExcludedCount = 0;
        mAllExcluded = false;
    }
}

void InstrumentPresetPanel::_updateFields(bool inForceFieldSync)
{
    const InstrumentPresetSettings::NoteRangeSettings committed =
        InstrumentPresetState::getRangeSettings(mProcessor.getValueTree());

    if (inForceFieldSync) {
        mFields.syncFromCommitted(committed);
        _writeFieldsFromModel();
        return;
    }

    mFields.committed = committed;

    if (!mMinField.hasKeyboardFocus(true)) {
        mFields.minimum = committed.minimum;
        mMinField.setText(juce::String(committed.minimum), false);
    }

    if (!mMaxField.hasKeyboardFocus(true)) {
        mFields.maximum = committed.maximum;
        mMaxField.setText(juce::String(committed.maximum), false);
    }

    mMinValue = mFields.minimum;
    mMaxValue = mFields.maximum;
}

void InstrumentPresetPanel::_resetFieldsToCommitted()
{
    mFields.syncFromCommitted(InstrumentPresetState::getRangeSettings(mProcessor.getValueTree()));
    _writeFieldsFromModel();
}

void InstrumentPresetPanel::_writeFieldsFromModel()
{
    // Moving focus away fires onFocusLost; the guard stops that from committing, and the model's
    // pending flag is already clear, so nothing is written from a sync.
    mSuppressFieldCommits = true;

    if (mMinField.hasKeyboardFocus(true)) {
        mMinField.giveAwayKeyboardFocus();
    }

    if (mMaxField.hasKeyboardFocus(true)) {
        mMaxField.giveAwayKeyboardFocus();
    }

    mMinField.setText(juce::String(mFields.minimum), false);
    mMaxField.setText(juce::String(mFields.maximum), false);
    mMinValue = mFields.minimum;
    mMaxValue = mFields.maximum;

    mSuppressFieldCommits = false;
}

void InstrumentPresetPanel::resized()
{
    auto bounds = getLocalBounds().reduced(PADDING_SIDE, 0);

    bounds.removeFromTop(PAD_TOP);

    mPresetLabelBounds = bounds.removeFromTop(PRESET_LABEL_HEIGHT);
    bounds.removeFromTop(PRESET_LABEL_GAP);
    mPresetButton.setBounds(bounds.removeFromTop(PRESET_BUTTON_HEIGHT));

    bounds.removeFromTop(SECTION_GAP);

    auto range_row = bounds.removeFromTop(RANGE_ROW_HEIGHT);
    const int toggle_width = juce::jmin(range_row.getWidth(), mRangeToggle.getIdealWidth());
    mRangeToggle.setBounds(range_row.removeFromLeft(toggle_width));
    mRangeCountBounds = range_row;

    bounds.removeFromTop(RANGE_FIELDS_GAP);

    auto fields_row = bounds.removeFromTop(FIELDS_HEIGHT);
    const int chunk_width = MINMAX_LABEL_WIDTH + FIELD_WIDTH + NOTE_WIDTH;

    auto left_chunk = fields_row.removeFromLeft(chunk_width);
    mMinLabelBounds = left_chunk.removeFromLeft(MINMAX_LABEL_WIDTH);
    mMinField.setBounds(left_chunk.removeFromLeft(FIELD_WIDTH).reduced(0, 1));
    mMinNoteBounds = left_chunk;

    auto right_chunk = fields_row.removeFromRight(chunk_width);
    mMaxLabelBounds = right_chunk.removeFromLeft(MINMAX_LABEL_WIDTH);
    mMaxField.setBounds(right_chunk.removeFromLeft(FIELD_WIDTH).reduced(0, 1));
    mMaxNoteBounds = right_chunk;

    bounds.removeFromTop(HELP_GAP);
    mHelpBounds = bounds.removeFromTop(HELP_HEIGHT);
}

void InstrumentPresetPanel::paint(juce::Graphics& g)
{
    g.fillAll(nn::colours::bgSidebar);
    nn::drawBottomBorder(g, getLocalBounds(), nn::colours::divSoft);

    g.setColour(nn::colours::textLabel);
    nn::drawTrackedText(g,
                        "PRESET",
                        nn::fonts::sectionHeader(),
                        mPresetLabelBounds.toFloat(),
                        juce::Justification::centredLeft,
                        HEADER_TRACKING);

    // The one marker the preset row has room for: locked first, because it explains the disabled
    // control, then the modified flag for a built-in whose range was changed.
    const juce::String marker = mPresetLocked ? "LOCKED" : (mRangeModified ? "MODIFIED" : juce::String());
    if (marker.isNotEmpty()) {
        g.setColour(nn::colours::textFainter);
        nn::drawTrackedText(
            g, marker, nn::fonts::meta(), mPresetLabelBounds.toFloat(), juce::Justification::centredRight, META_TRACKING);
    }

    const juce::String count = _rangeCountText();
    if (count.isNotEmpty()) {
        g.setColour(mAllExcluded ? nn::colours::warn : nn::colours::textFainter);
        nn::drawTrackedText(
            g, count, nn::fonts::meta(), mRangeCountBounds.toFloat(), juce::Justification::centredRight, META_TRACKING);
    }

    g.setFont(nn::fonts::meta());
    g.setColour(nn::colours::textFainter);
    g.drawText("MIN", mMinLabelBounds, juce::Justification::centredLeft);
    g.drawText("MAX", mMaxLabelBounds, juce::Justification::centredLeft);

    g.setColour(nn::colours::textDim);
    g.drawText(nn::midiNoteName(mMinValue), mMinNoteBounds, juce::Justification::centredLeft);
    g.drawText(nn::midiNoteName(mMaxValue), mMaxNoteBounds, juce::Justification::centredLeft);

    g.setColour(nn::colours::textFainter);
    g.drawText(_helpText(), mHelpBounds, juce::Justification::centredLeft, true);
}

void InstrumentPresetPanel::valueTreePropertyChanged(juce::ValueTree& inTree, const juce::Identifier& inProperty)
{
    juce::ignoreUnused(inTree);

    if (inProperty == NnId::SelectedInstrumentGroupsId) {
        _scheduleReconcile(false);
    } else if (inProperty == NnId::InstrumentPresetSettingsId) {
        // A settings write this panel did not make is a restore (or another actor): the fields must
        // follow it, discarding a pending edit, rather than let the edit overwrite it later.
        _scheduleReconcile(!mSelfWrite);
    }
}

void InstrumentPresetPanel::_scheduleReconcile(bool inForceFieldSync)
{
    mReconcileForceFieldSync = mReconcileForceFieldSync || inForceFieldSync;

    if (mReconcilePending) {
        return;
    }

    mReconcilePending = true;

    juce::Component::SafePointer<InstrumentPresetPanel> self(this);
    juce::MessageManager::callAsync([self]() mutable {
        if (auto* panel = self.getComponent()) {
            const bool force_field_sync = panel->mReconcileForceFieldSync;
            panel->mReconcilePending = false;
            panel->mReconcileForceFieldSync = false;
            panel->_refresh(force_field_sync);
        }
    });
}

void InstrumentPresetPanel::_openPresetMenu()
{
    const InstrumentPresetSettings::Settings settings = InstrumentPresetState::getSettings(mProcessor.getValueTree());
    const std::span<const InstrumentPreset::Definition> presets = InstrumentPreset::all();

    // Snapshotted so an async choice acts on exactly the list that was shown.
    const std::vector<InstrumentProfile::Profile> profiles = mProfiles.profiles;
    const int factory_count = static_cast<int>(InstrumentProfile::factoryProfiles().size());
    const int user_count = static_cast<int>(profiles.size()) - factory_count;

    juce::PopupMenu menu;

    for (std::size_t i = 0; i < presets.size(); ++i) {
        const InstrumentPreset::Definition& definition = presets[i];
        // A profile identity wins the tick when one is active; otherwise the built-in does.
        const bool ticked = settings.profileId.empty() && std::string_view(settings.presetId) == definition.id;
        menu.addItem(static_cast<int>(i) + 1, juce::String(std::string(definition.label)), true, ticked);
    }

    menu.addSeparator();
    menu.addSectionHeader("Profiles");

    for (int i = 0; i < static_cast<int>(profiles.size()); ++i) {
        menu.addItem(PROFILE_RECALL_BASE + i, juce::String(profiles[i].name), true, settings.profileId == profiles[i].id);
    }

    menu.addSeparator();

    const bool has_selection = !InstrumentSelection::get(mProcessor.getValueTree()).empty();
    menu.addItem(PROFILE_SAVE_ID, "Save selection as profile...", _permissions().selectionEditable && has_selection);

    if (user_count > 0) {
        juce::PopupMenu manage;

        for (int j = 0; j < user_count; ++j) {
            juce::PopupMenu actions;
            actions.addItem(PROFILE_RENAME_BASE + j, "Rename...");
            actions.addItem(PROFILE_DELETE_BASE + j, "Delete");
            manage.addSubMenu(juce::String(profiles[factory_count + j].name), actions);
        }

        menu.addSubMenu("Manage profiles", manage);
    }

    juce::Component::SafePointer<InstrumentPresetPanel> self(this);

    menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(&mPresetButton),
                       [self, profiles, factory_count, user_count](int inResult) {
                           auto* panel = self.getComponent();

                           if (panel == nullptr || inResult <= 0) {
                               return;
                           }

                           const std::span<const InstrumentPreset::Definition> all_presets = InstrumentPreset::all();

                           if (inResult <= static_cast<int>(all_presets.size())) {
                               const std::size_t index = static_cast<std::size_t>(inResult - 1);

                               // The menu is async: the state may have locked since it was opened, so
                               // permission is sampled now and a refused choice changes nothing.
                               panel->mSelfWrite = true;
                               const bool applied = InstrumentPresetState::tryApplyPreset(
                                   panel->mProcessor.getValueTree(), all_presets[index].id, panel->_permissions());
                               panel->mSelfWrite = false;

                               if (applied) {
                                   panel->updateEnablements();
                               }

                               return;
                           }

                           if (inResult == PROFILE_SAVE_ID) {
                               panel->_saveSelectionAsProfile();
                               return;
                           }

                           if (inResult >= PROFILE_RECALL_BASE
                               && inResult < PROFILE_RECALL_BASE + static_cast<int>(profiles.size())) {
                               const int index = inResult - PROFILE_RECALL_BASE;

                               panel->mSelfWrite = true;
                               const bool applied = InstrumentPresetState::tryApplyProfile(
                                   panel->mProcessor.getValueTree(), profiles[index].id, profiles, panel->_permissions());
                               panel->mSelfWrite = false;

                               if (applied) {
                                   panel->updateEnablements();
                               }

                               return;
                           }

                           if (inResult >= PROFILE_RENAME_BASE && inResult < PROFILE_RENAME_BASE + user_count) {
                               const int index = factory_count + (inResult - PROFILE_RENAME_BASE);
                               panel->_renameProfile(profiles[index].id, juce::String(profiles[index].name));
                               return;
                           }

                           if (inResult >= PROFILE_DELETE_BASE && inResult < PROFILE_DELETE_BASE + user_count) {
                               const int index = factory_count + (inResult - PROFILE_DELETE_BASE);
                               panel->_confirmDeleteProfile(profiles[index].id, juce::String(profiles[index].name));
                           }
                       });
}

void InstrumentPresetPanel::_saveSelectionAsProfile()
{
    if (!_permissions().selectionEditable) {
        return;
    }

    juce::Component::SafePointer<InstrumentPresetPanel> self(this);

    _promptForName("Save instrument profile", "Profile", [self](const juce::String& inName) {
        auto* panel = self.getComponent();

        if (panel == nullptr || inName.isEmpty()) {
            return;
        }

        const InstrumentPresetState::ProfileMutation mutation = InstrumentPresetState::saveSelectionAsProfile(
            panel->mProcessor.getValueTree(), inName.toStdString(), NNFileUtils::getInstrumentProfilesFile());

        if (!mutation.ok) {
            // The write is what matters; the label only moves once it is confirmed.
            juce::NativeMessageBox::showMessageBoxAsync(
                juce::MessageBoxIconType::WarningIcon, "Could not save the profile", mutation.error);
            return;
        }

        panel->updateEnablements();
    });
}

void InstrumentPresetPanel::_renameProfile(const std::string& inId, const juce::String& inName)
{
    juce::Component::SafePointer<InstrumentPresetPanel> self(this);

    _promptForName("Rename profile", inName, [self, inId](const juce::String& inNewName) {
        auto* panel = self.getComponent();

        if (panel == nullptr || inNewName.isEmpty()) {
            return;
        }

        const InstrumentPresetState::ProfileMutation mutation =
            InstrumentPresetState::renameProfile(inId, inNewName.toStdString(), NNFileUtils::getInstrumentProfilesFile());

        if (!mutation.ok) {
            juce::NativeMessageBox::showMessageBoxAsync(
                juce::MessageBoxIconType::WarningIcon, "Could not rename the profile", mutation.error);
            return;
        }

        panel->updateEnablements();
    });
}

void InstrumentPresetPanel::_confirmDeleteProfile(const std::string& inId, const juce::String& inName)
{
    juce::Component::SafePointer<InstrumentPresetPanel> self(this);

    _confirm(
        "Delete profile",
        "Delete \"" + inName + "\"? This cannot be undone.",
        "Delete",
        [self, inId] {
            auto* panel = self.getComponent();

            if (panel == nullptr) {
                return;
            }

            const InstrumentPresetState::ProfileMutation mutation =
                InstrumentPresetState::deleteProfile(inId, NNFileUtils::getInstrumentProfilesFile());

            if (!mutation.ok) {
                juce::NativeMessageBox::showMessageBoxAsync(
                    juce::MessageBoxIconType::WarningIcon, "Could not delete the profile", mutation.error);
                return;
            }

            panel->updateEnablements();
        });
}

void InstrumentPresetPanel::_promptForName(const juce::String& inTitle,
                                           const juce::String& inInitial,
                                           std::function<void(const juce::String&)> inOnAccept)
{
    auto window = std::make_unique<juce::AlertWindow>(inTitle, juce::String(), juce::MessageBoxIconType::NoIcon);
    window->addTextEditor("name", inInitial, "Name:");
    window->addButton("Save", 1, juce::KeyPress(juce::KeyPress::returnKey));
    window->addButton("Cancel", 0, juce::KeyPress(juce::KeyPress::escapeKey));

    juce::AlertWindow* raw = window.get();
    mDialog = std::move(window);

    juce::Component::SafePointer<InstrumentPresetPanel> self(this);

    raw->enterModalState(
        true,
        juce::ModalCallbackFunction::create([self, raw, inOnAccept](int inResult) {
            auto* panel = self.getComponent();

            // Read the text only while this is still the panel's current dialog, so a replaced or
            // already-destroyed window is never dereferenced.
            const bool is_current = panel != nullptr && panel->mDialog.get() == raw;
            const juce::String name = (inResult == 1 && is_current) ? raw->getTextEditorContents("name").trim() : juce::String();

            if (panel != nullptr) {
                panel->mDialog.reset();
            }

            if (inResult == 1 && panel != nullptr) {
                inOnAccept(name);
            }
        }),
        false);
}

void InstrumentPresetPanel::_confirm(const juce::String& inTitle,
                                     const juce::String& inMessage,
                                     const juce::String& inConfirmLabel,
                                     std::function<void()> inOnConfirm)
{
    auto window = std::make_unique<juce::AlertWindow>(inTitle, inMessage, juce::MessageBoxIconType::WarningIcon);
    window->addButton(inConfirmLabel, 1, juce::KeyPress(juce::KeyPress::returnKey));
    window->addButton("Cancel", 0, juce::KeyPress(juce::KeyPress::escapeKey));

    juce::AlertWindow* raw = window.get();
    mDialog = std::move(window);

    juce::Component::SafePointer<InstrumentPresetPanel> self(this);

    raw->enterModalState(
        true,
        juce::ModalCallbackFunction::create([self, raw, inOnConfirm](int inResult) {
            auto* panel = self.getComponent();
            const bool confirmed = inResult == 1 && panel != nullptr && panel->mDialog.get() == raw;

            if (panel != nullptr) {
                panel->mDialog.reset();
            }

            if (confirmed) {
                inOnConfirm();
            }
        }),
        false);
}

void InstrumentPresetPanel::_commitRangeFromFields()
{
    // A sync is writing the fields, or there is nothing pending (for example right after a restore):
    // either way this focus loss has nothing to write.
    if (mSuppressFieldCommits || !mFields.dirty) {
        return;
    }

    const juce::String minimum_text = mMinField.getText().trim();
    const juce::String maximum_text = mMaxField.getText().trim();

    // Reject anything that is not a plain in-range number, and a reversed pair: the last valid
    // settings are kept and the fields are put back to them, rather than writing a range the user
    // did not mean.
    const bool both_numeric = minimum_text.isNotEmpty() && minimum_text.containsOnly("0123456789")
                              && maximum_text.isNotEmpty() && maximum_text.containsOnly("0123456789");

    if (both_numeric) {
        const int minimum = minimum_text.getIntValue();
        const int maximum = maximum_text.getIntValue();

        if (minimum >= MIN_MIDI_NOTE && maximum <= MAX_MIDI_NOTE && minimum <= maximum) {
            InstrumentPresetSettings::NoteRangeSettings range =
                InstrumentPresetState::getRangeSettings(mProcessor.getValueTree());
            range.minimum = minimum;
            range.maximum = maximum;

            // _applyRange re-checks the state: a commit that arrives after the range locked, or for a
            // drums-only selection, is refused and the fields fall back to the committed bounds.
            if (_applyRange(range)) {
                mFields.commitSucceeded();
                return;
            }
        }
    }

    _resetFieldsToCommitted();
}

bool InstrumentPresetPanel::_applyRange(const InstrumentPresetSettings::NoteRangeSettings& inRange)
{
    mSelfWrite = true;
    const bool changed = InstrumentPresetState::tryApplyRange(mProcessor.getValueTree(), inRange, _permissions());
    mSelfWrite = false;

    if (!changed) {
        return false;
    }

    // A finished result can be reprocessed without inference; anything earlier only has to remember
    // the range for the next run.
    if (mProcessor.getState() == PopulatedAudioAndMidiRegions) {
        mProcessor.getTranscriptionManager()->refreshPostProcessing();
    }

    updateEnablements();

    return true;
}

InstrumentPresetState::EditPermissions InstrumentPresetPanel::_permissions() const
{
    const State state = mProcessor.getState();

    InstrumentPresetState::EditPermissions permissions;

    // Recording is grouped with the pre-transcription states: the manual picker is still live there,
    // and the selection only takes effect on the next run either way.
    permissions.selectionEditable =
        state == EmptyAudioAndMidiRegions || state == Recording || state == AudioLoaded;
    permissions.rangeEditable = permissions.selectionEditable || state == PopulatedAudioAndMidiRegions;

    return permissions;
}

juce::String InstrumentPresetPanel::_presetLabel() const
{
    const InstrumentPresetSettings::Settings settings = InstrumentPresetState::getSettings(mProcessor.getValueTree());

    // A remembered profile names itself; the built-in catalog has no label for a saved combination.
    if (!settings.profileId.empty() && !settings.profileLabel.empty()) {
        return juce::String(settings.profileLabel);
    }

    const InstrumentPreset::Definition* const definition = InstrumentPreset::find(settings.presetId);

    return definition != nullptr ? juce::String(std::string(definition->label)) : juce::String("Custom");
}

juce::String InstrumentPresetPanel::_rangeCountText() const
{
    if (!mRangeEnabled || !mProcessor.hasTranscription()) {
        return {};
    }

    if (mAllExcluded) {
        return "all notes excluded";
    }

    if (mExcludedCount == 0) {
        return "no notes excluded";
    }

    const int count = static_cast<int>(mExcludedCount);

    return juce::String(count) + (count == 1 ? " note excluded" : " notes excluded");
}

juce::String InstrumentPresetPanel::_helpText() const
{
    const State state = mProcessor.getState();

    if (state == Processing || state == Paused) {
        return "Locked while transcribing";
    }

    if (state == PopulatedAudioAndMidiRegions) {
        return "Clear transcription to change instrument";
    }

    if (mDrumsOnly) {
        return "Pitch range does not apply to drums";
    }

    if (mRangeEnabled) {
        return "Output filter; not a model search limit";
    }

    return "Off; every transcribed pitch is kept";
}
