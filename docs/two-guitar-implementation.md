# Experimental stereo guitar estimates

This workflow keeps the six native Demucs stems and uses stereo energy to
derive two guitar estimates. Identifying different performers remains an open
problem.

## Demucs runtime

Configure the Python interpreter, adapter path, local Hugging Face cache, and
saved-set location in **Settings > Saved Demucs stems**. Development builds
search for the adapter under `Tools/demucs_adapter/` in an ancestor directory.
Set the adapter path explicitly if the executable is installed outside the
source tree.

Use `NEURALNOTE_DEMUCS_PYTHON` for the interpreter or let the app use `python3`.
The cache default uses `NEURALNOTE_DEMUCS_HF_HOME`, then `HF_HOME`, then
`$XDG_CACHE_HOME/huggingface` or `~/.cache/huggingface`. The app uses the
configured local cache and does not download the pinned model revision.

## Usage

In the saved-stem panel, enable **Two guitar estimates (stereo left/right)** before
starting separation of an original stereo WAV. The workflow retains the six native
Demucs WAVs and adds `guitar_1.wav` and `guitar_2.wav` to the saved set.

For an existing native stereo six-source saved set, open that set and choose
**Split saved guitars**. This creates a new saved set from the native WAVs without
running Demucs or requiring Python, the model cache, or the original mixed WAV.
The existing set remains intact.

The default transcription selection is Guitar 1, Guitar 2, Bass, and Drums. The
remaining native stems remain available but are deselected to avoid automatically
transcribing the same guitar material again. Each selected source enters the
existing batch queue independently. Simultaneous identical notes from different
sources are retained in their respective MIDI files.

## Reproducible recipe

The versioned recipe is `stereo-softmask-v1`:

1. Sum aligned stereo `guitar`, `other`, `piano`, and `vocals` native stems. This
   recipe assumes the recording is the two-guitar/bass/drums arrangement for which
   guitar material can leak into those residual stems.
2. Use a 4096-sample Hann-window FFT with a 1024-sample hop. For each time-frequency
   bin, calculate a left-energy mask `L² / (L² + R²)` and apply it to both channels.
3. Reconstruct the first stereo estimate with overlap-add. The second estimate
   is the exact time-domain residual of the combined material before output
   quantization. Use a single common attenuation for both outputs if required
   to keep their peaks below 0.99; otherwise the gain is 1.
4. Write two stereo 24-bit WAVs with the original frame count and sample rate.
   No trimming, time shifting, or independent output normalization occurs.

The implementation streams through bounded audio buffers and a temporary float
spool rather than loading an entire song into memory. Native inputs are validated
before processing. Cancelled/failed DSP removes its partial derived files and spool;
the controller can retain an unpublished hidden staging directory for diagnosis.
Publication and cancellation share the existing operation commit guard.

Schema 2 records the algorithm, FFT size, hop, mask power, input stem IDs, common
gain, and derived WAV metadata/hashes. Schema 1 native sets remain readable.
Saved-set matching distinguishes native and two-guitar recipes. Native stems are
retained alongside the derived estimates.

## Verification

The standalone, UnitTests, and IntegrationTests targets built successfully with
both plugin-copy options disabled. Both test executables exited successfully.
Tests cover panned overlapping parts with changing pitches, common centered
material retained in both estimates, leading silence, non-hop-aligned lengths,
reconstruction, anti-clipping gain, cancellation, overwrite rejection, mono
rejection, legacy schema loading, recipe validation, and saved-set reuse.

Controller tests use a fake native separator. Batch integration uses injected
notes to verify that two independent guitar sources preserve a simultaneous
identical note and its onset in separate MIDI exports. These tests do not run
Demucs or MuScriptor inference.

To rerun the DSP on already-separated stereo stems without model inference:

```sh
build-dev/Tests/UnitTests_artefacts/Release/UnitTests \
  --verify-guitar-split /absolute/path/to/native-six-stem-directory \
  /absolute/path/to/new-output-directory
```

## Acceptance limits

This is separation by stereo energy. If two performances have the same spatial
position, the masks cannot identify their player identities; centered material
can appear in both outputs. Genuine vocals or piano in the input arrangement can
also enter these estimates. Output names express left/right estimates, not verified
performer identities. This new recipe is not claimed to reproduce an unavailable
earlier external separation script exactly.
