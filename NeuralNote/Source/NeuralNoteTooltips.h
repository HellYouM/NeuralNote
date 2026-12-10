// Modified by HellYouM for the NeuralNote fork.

//
// Created by Damien Ronssin on 01/12/2024.
//

#ifndef NEURALNOTETOOLTIPS_H
#define NEURALNOTETOOLTIPS_H

#include <JuceHeader.h>

namespace NeuralNoteTooltips
{
// Controls

const String record = "Record | r";

const String clear = "Clear transcription, then audio | Shift + Backspace\nDiscards a running transcription";

const String play_pause = "Play / Pause | Space";

const String back = "Go to start | Shift + Space";

const String center = "Center playhead | c";

const String loop = "Loop | l";

const String settings = "Settings";

const String mute = "Mute / Unmute input | m";

const String pause_transcription = "Pause transcription. What is transcribed so far is kept";

const String resume_transcription = "Resume transcription";

const String model = "Choose the transcription model, or download another";

const String stop_model_download = "Stop the download. Starting it again resumes where it stopped";

const String transcribe = "Transcribe the loaded audio";

const String load_audio = "Load an audio file";

const String add_instrument = "Restrict the transcription to chosen instruments";

const String instrument_preset =
    "Instrument preset | Restricts what the model listens for on the next transcription";

const String instrument_preset_locked =
    "Instrument is fixed once a transcription exists. Clear the transcription to choose another";

const String limit_range =
    "Limit output note range | An output filter over the transcribed notes, not a model search limit. "
    "Drums are never removed";

const String range_min = "Lowest MIDI note kept. Inclusive, 0 to 127";

const String range_max = "Highest MIDI note kept. Inclusive, 0 to 127";

const String range_not_for_drums =
    "Drum key numbers name pieces of a kit, not a melodic register, so the pitch range does not apply";

const String export_tempo = "Set export tempo for midi file";

const String source_audio_level = "Set source audio level";

const String internal_synth_level = "Set internal synth level";

} // namespace NeuralNoteTooltips

#endif //NEURALNOTETOOLTIPS_H
