//
// Created by Damien Ronssin on 16.10.26.
//

#ifndef InstrumentPresetPanel_h
#define InstrumentPresetPanel_h

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <JuceHeader.h>

#include "InstrumentPresetSettings.h"
#include "InstrumentPresetState.h"
#include "InstrumentProfile.h"
#include "NnFlatButton.h"

class NeuralNoteAudioProcessor;

/**
 * The instrument preset selector and the optional melodic output range, sitting in the sidebar just
 * below the header and the manual instrument picker.
 *
 * The preset is a shortcut onto the picker, not a second selection: choosing one writes the same
 * canonical SelectedInstrumentGroupsId the picker does, and a manual change in the picker shows here
 * as Custom. The range is an output filter over the derived notes, described as such in place, so it
 * is never mistaken for a constraint on what the model listens for.
 *
 * Every control follows the processor's state matrix: the preset and the groups are locked once a
 * transcription exists -- running, paused or finished -- and the range is additionally locked while
 * one is running or paused. A range edit on a finished result reprocesses the raw notes instead of
 * rerunning inference.
 */
class InstrumentPresetPanel
    : public juce::Component
    , private juce::ValueTree::Listener
    , private juce::ChangeListener
{
public:
    explicit InstrumentPresetPanel(NeuralNoteAudioProcessor& inProcessor);

    ~InstrumentPresetPanel() override;

    /** The height the sidebar has to reserve for this panel. */
    static int getPanelHeight();

    /** Re-derives the preset identity, the range and every enablement from the processor's state. */
    void updateEnablements();

    void paint(juce::Graphics& g) override;

    void resized() override;

private:
    void valueTreePropertyChanged(juce::ValueTree& inTree, const juce::Identifier& inProperty) override;

    /**
     * The published result changed -- a streamed chunk, a finished run, a restore or a range edit.
     * Status only: it re-reads the exclusion count and repaints, without touching the settings,
     * the fields, the focus or any pending edit. The notification arrives on the message thread
     * and coalesces, so a chunk cannot commit or discard a field edit mid-typing.
     */
    void changeListenerCallback(juce::ChangeBroadcaster* inSource) override;

    /** Re-reads just the published exclusion status from the transcription manager. */
    void _refreshStatus();

    /**
     * Coalesces the two property writes of a restore or a preset change into one update. The groups
     * and the settings are written one after the other, not atomically, so reacting to each write
     * would draw an identity that is still being reconciled; deferring to the next message turn sees
     * the pair as it settles, without ever writing a property from a listener.
     *
     * `inForceFieldSync` is set for a settings change this panel did not make -- a restore -- so the
     * deferred update discards a field edit that was typed but not committed instead of leaving it
     * to overwrite the restored bounds on the next focus loss.
     */
    void _scheduleReconcile(bool inForceFieldSync);

    /** The whole refresh, with an explicit choice about whether a pending field edit survives. */
    void _refresh(bool inForceFieldSync);

    void _openPresetMenu();

    /** Applies the range the fields and the toggle currently describe, after validating it. */
    void _commitRangeFromFields();

    /** Applies the range if the current state permits it; @return whether it was written. */
    bool _applyRange(const InstrumentPresetSettings::NoteRangeSettings& inRange);

    /** What the processor's state currently allows, sampled now rather than when a control was used. */
    InstrumentPresetState::EditPermissions _permissions() const;

    /** Puts the fields back to the committed bounds and drops any pending edit. */
    void _resetFieldsToCommitted();

    /** Writes the model's bounds into the fields, suppressing the focus loss this causes. */
    void _writeFieldsFromModel();

    void _updateFields(bool inForceFieldSync);

    juce::String _presetLabel() const;

    /** Saves the current selection as a named user profile, prompting for the name. */
    void _saveSelectionAsProfile();

    /** Renames a user profile, prompting for the new name. */
    void _renameProfile(const std::string& inId, const juce::String& inName);

    /** Confirms and deletes a user profile. */
    void _confirmDeleteProfile(const std::string& inId, const juce::String& inName);

    /**
     * A modal single-line text prompt owned by the panel, so closing the panel closes the prompt.
     * The callback receives the trimmed text on Save, or is not called on Cancel.
     */
    void _promptForName(const juce::String& inTitle, const juce::String& inInitial,
                        std::function<void(const juce::String&)> inOnAccept);

    /** A modal confirmation owned by the panel; the callback runs only when Delete is chosen. */
    void _confirm(const juce::String& inTitle, const juce::String& inMessage,
                  const juce::String& inConfirmLabel, std::function<void()> inOnConfirm);

    juce::String _rangeCountText() const;

    juce::String _helpText() const;

    NeuralNoteAudioProcessor& mProcessor;

    NnFlatButton mPresetButton {"Preset"};
    NnFlatButton mRangeToggle {"Limit range"};

    juce::TextEditor mMinField;
    juce::TextEditor mMaxField;

    // The value behind the two fields: what is committed, what is shown, and whether an edit is
    // pending. A restore overwrites the shown bounds and clears the pending flag.
    InstrumentPresetState::RangeFieldModel mFields;

    // The profiles offered for recall, refreshed with the state: factory definitions plus whatever
    // the store holds now. `storeReadable` is false when the file is corrupt, which suspends identity
    // reconciliation rather than treating the profiles as deleted.
    InstrumentPresetState::AvailableProfiles mProfiles;

    // The one profile dialog open at a time (name prompt or delete confirmation), owned so it cannot
    // outlive this panel.
    std::unique_ptr<juce::AlertWindow> mDialog;

    juce::Rectangle<int> mPresetLabelBounds;
    juce::Rectangle<int> mRangeCountBounds;
    juce::Rectangle<int> mMinLabelBounds;
    juce::Rectangle<int> mMaxLabelBounds;
    juce::Rectangle<int> mMinNoteBounds;
    juce::Rectangle<int> mMaxNoteBounds;
    juce::Rectangle<int> mHelpBounds;

    // What updateEnablements last read, so paint() draws the same thing the fields show.
    int mMinValue = MIN_MIDI_NOTE;
    int mMaxValue = MAX_MIDI_NOTE;
    bool mRangeEnabled = false;
    bool mRangeModified = false;
    bool mPresetLocked = false;
    bool mDrumsOnly = false;
    std::size_t mExcludedCount = 0;
    bool mAllExcluded = false;

    // True while this panel is the writer, so its own property write is not mistaken for a restore.
    bool mSelfWrite = false;
    // Set while _writeFieldsFromModel moves focus away, so the induced focus loss does not commit.
    bool mSuppressFieldCommits = false;

    bool mReconcilePending = false;
    bool mReconcileForceFieldSync = false;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(InstrumentPresetPanel)
};

#endif // InstrumentPresetPanel_h
