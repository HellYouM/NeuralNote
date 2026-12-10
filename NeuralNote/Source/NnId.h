// Modified by HellYouM for the NeuralNote fork.

//
// Created by Damien Ronssin on 13.07.2024.
//

#ifndef NNID_H
#define NNID_H

#include <JuceHeader.h>

#include "InstrumentPresetSettings.h"

namespace NnId
{
inline static Identifier ValueId = "value";

inline static Identifier IdId = "id";

inline static Identifier FullStateId = "NEURAL_NOTE_FULL_STATE";

inline static Identifier ParametersId = "PARAMETERS";

inline static Identifier NeuralNoteStateId = "NEURAL_NOTE_STATE";

inline static Identifier NeuralNoteVersionId = "NEURAL_NOTE_VERSION";

inline static Identifier SourceAudioNativeSrPathId = "SOURCE_AUDIO_NATIVE_SR_PATH";

inline static Identifier PlayheadPositionSecId = "PLAYHEAD_POSITION_SEC";

inline static Identifier PlayheadCenteredId = "PLAYHEAD_CENTERED";

inline static Identifier LoopEnabledId = "LOOP_ENABLED";

inline static Identifier MidiOut = "MIDI_OUT";

inline static Identifier ExportTempoId = "EXPORT_TEMPO";

// A MidiOverflowMode, for transcriptions with more melodic instruments than there are channels.
inline static Identifier MidiOverflowModeId = "MIDI_OVERFLOW_MODE";

inline static Identifier ZoomLevelId = "ZOOM_LEVEL";

// The piano roll's vertical zoom, as the slider's normalised position. Negative means the view has
// not been told what to show and picks the zoom that fits the transcription; moving the slider is
// what takes it off that, and Reset piano roll zoom is what puts it back.
inline static Identifier VerticalZoomId = "VERTICAL_ZOOM";

// --------------- Instrument mixer -----------------
// A child tree, one node per program, holding the per-instrument fader, mute and solo.
inline static Identifier InstrumentMixerId = "INSTRUMENT_MIXER";

inline static Identifier InstrumentId = "INSTRUMENT";

inline static Identifier ProgramId = "PROGRAM";

inline static Identifier GainDbId = "GAIN_DB";

inline static Identifier MutedId = "MUTED";

inline static Identifier SoloedId = "SOLOED";

// --------------- Instrument selection -------------
// Which instruments the next transcription should look for, as comma-separated msl group ids.
// Empty lets the model choose. A flat property rather than a child tree, so it rides along with
// every other property through save, restore and defaulting. This stays the canonical engine
// selection; the preset settings below only remember how it was chosen.
inline static Identifier SelectedInstrumentGroupsId = "SELECTED_INSTRUMENT_GROUPS";

// The selected preset and its optional melodic output range, as a versioned JSON object. A flat
// property for the same reason as the group list above. Restoring normalizes it against the
// restored groups, so an older session with no such property cannot inherit the instance's preset.
inline static Identifier InstrumentPresetSettingsId = "INSTRUMENT_PRESET_SETTINGS";

// --------------- Transcription --------------------
// Children of the full state, not of NEURAL_NOTE_STATE, written only by getStateInformation and read
// only by setStateInformation. At most one of the two is present: the finished transcription, or
// a paused one, which has the same properties plus FINALIZED_THROUGH and RESUME_POINT.
inline static Identifier TranscriptionId = "TRANSCRIPTION";

inline static Identifier PartialTranscriptionId = "PARTIAL_TRANSCRIPTION";

inline static Identifier TranscriptionFormatVersionId = "FORMAT_VERSION";

// The checkpoint that produced the notes, as modelSizeToString writes it.
inline static Identifier TranscriptionModelSizeId = "MODEL_SIZE";

// The model's raw notes, as a JSON array of [onset_sec, offset_sec, pitch, program], with times to
// the microsecond.
inline static Identifier TranscriptionNotesId = "NOTES";

// The same notes with an explicit fifth amplitude field, [onset_sec, offset_sec, pitch, program,
// amplitude], written alongside NOTES whenever an operation leaves notes at a velocity other than
// the fixed default. Optional and additive: a reader that knows only NOTES still loads the
// transcription at the fixed default, which is why the format version does not change.
inline static Identifier TranscriptionNotesAmplitudeId = "NOTES_AMPLITUDE";

// Seconds of audio the notes cover, from the start.
inline static Identifier FinalizedThroughId = "FINALIZED_THROUGH";

// The library's resume point, passed back to it unread.
inline static Identifier ResumePointId = "RESUME_POINT";

// The run's progress at the resume point, in [0, 1].
inline static Identifier ResumeProgressId = "RESUME_PROGRESS";

// Optional child of TRANSCRIPTION for the selected-passage retry history. The working notes stay in
// TranscriptionNotesId so a reader that does not know this child still sees the accepted result.
inline static Identifier RegionRetryStateId = "REGION_RETRY";

inline static Identifier RegionRetryFormatVersionId = "FORMAT_VERSION";
inline static Identifier RegionRetryRevisionId = "REVISION";
inline static Identifier RegionRetryOriginalNotesId = "ORIGINAL_NOTES";
inline static Identifier RegionRetryUndoNotesId = "UNDO_NOTES";
inline static Identifier RegionRetryUndoRevisionId = "UNDO_REVISION";
inline static Identifier RegionRetryProvenanceId = "PROVENANCE";

// True when the session was saved while a retry was running or waiting for review. The candidate
// itself is transient; on restore this only drives the explanation that it was not saved.
inline static Identifier RegionRetryPendingTrialId = "PENDING_TRIAL";

// To be set in this specific order
const std::vector<std::pair<Identifier, var>> OrderedStatePropertiesWithDefault = {
    {ExportTempoId, 120.0},
    {MidiOverflowModeId, 0}, // MidiOverflowMode::ReuseChannels
    {SourceAudioNativeSrPathId, String()},
    {PlayheadPositionSecId, 0.0},
    {PlayheadCenteredId, true},
    {LoopEnabledId, false},
    {ZoomLevelId, 1.0},
    {VerticalZoomId, -1.0},
    {SelectedInstrumentGroupsId, String()},
    {InstrumentPresetSettingsId, String(InstrumentPresetSettings::DEFAULT_SERIALIZED)}};

} // namespace NnId

#endif //NNID_H
