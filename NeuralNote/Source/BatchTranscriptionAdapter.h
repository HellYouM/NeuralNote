#ifndef NN_BATCHTRANSCRIPTIONADAPTER_H
#define NN_BATCHTRANSCRIPTIONADAPTER_H

#include <functional>
#include <string>
#include <vector>

#include <JuceHeader.h>

#include "BatchJob.h"
#include "MuscriptorEngine.h"
#include "NoteEvent.h"

class NeuralNoteAudioProcessor;

/**
 * The one place the queue talks to the real transcription services: the source loader, the
 * conditioning snapshot, the transcription manager and the MIDI/state export path. Everything the
 * scheduler needs, expressed as plain calls with a reason on failure, so the scheduler itself owns
 * no engine and no file service.
 *
 * Inference is a seam. Left unset, a run goes through the real engine exactly as the Transcribe
 * button does. Set, it is replaced by a caller-supplied function that still runs through the real
 * restore, post-processing, range and export path -- so a test can exercise production code without
 * the model, and a cancelled run is honoured through the same path.
 *
 * Message thread only: source loading, conditioning, the manager and the exporter all are.
 */
class BatchTranscriptionAdapter
{
public:
    /** Whether the caller has asked the current run to stop. Polled inside an injected run. */
    using CancelQuery = std::function<bool()>;

    /**
     * Runs one inference and returns the raw notes. Returns false with a reason on failure; a
     * cancelled request returns false with an empty reason.
     */
    using InferenceFn = std::function<bool(const BatchJob::Configuration& inConfiguration,
                                           const juce::File& inSource,
                                           const CancelQuery& inCancelled,
                                           std::vector<NoteEvent>& outNotes,
                                           std::string& outError)>;

    explicit BatchTranscriptionAdapter(NeuralNoteAudioProcessor& inProcessor);
    ~BatchTranscriptionAdapter();

    /** Installs an injected inference, or clears it with an empty function to use the real engine. */
    void setInferenceFunction(InferenceFn inInference);

    /** @return Whether an injected inference is installed. */
    bool hasInjectedInference() const { return mInference != nullptr; }

    /**
     * Clears any interactive work and loads inFile as the source. Synchronous. @return false with a
     * reason when the file cannot be loaded.
     */
    bool loadSource(const juce::File& inFile, std::string* outError);

    /**
     * Writes the frozen conditioning, melodic range and export policy onto the live state, so the
     * run and the export see exactly the configuration this job captured and nothing it did not.
     */
    void applyConfiguration(const BatchJob::Configuration& inConfiguration);

    /**
     * Starts the run. With an injected inference it completes synchronously; otherwise it hands off
     * to the manager and returns immediately, and isFinished()/isTranscribing() report progress.
     */
    bool startTranscription(const BatchJob::Configuration& inConfiguration,
                            const CancelQuery& inCancelled,
                            std::string* outError);

    /** Asks a running real transcription to stop and drop its partial result. No-op otherwise. */
    void cancelTranscription();

    bool freezeInference(BatchJob::Configuration& inOut, std::string* outError) const;
    bool validateInference(const BatchJob::Configuration& inConfiguration, std::string* outError) const;
    bool isBusy() const;
    bool startProposal(const BatchJob::Processing& inSettings, std::string* outError);
    bool proposalReady() const;
    bool proposalRunning() const;
    bool exportProposal(const juce::File& inFile, std::string* outError) const;
    std::string proposalError() const;
    void discardProposal();
    std::uint64_t sourceGeneration() const;
    bool isTranscribing() const;
    bool isFinished() const;

    MuscriptorEngine::Progress getProgress() const;

    /** The post-processed, range-filtered notes the export path would write. */
    const std::vector<NoteEvent>& notes() const;

    /** Whether the current arrangement contains no notes at all. */
    bool hasZeroNotes() const;

    /**
     * Writes the complete arrangement to inFile through the same writer the Export button uses,
     * with the frozen tempo, overflow and shared origin. @return false with a reason.
     */
    bool exportMidi(const juce::File& inFile, std::string* outError) const;

    /**
     * Writes the amplitude-bearing transcription state beside the MIDI so a finished arrangement can
     * be reopened. @return false with a reason.
     */
    bool writeStateFile(const juce::File& inFile, std::string* outError) const;

    /** Drops the current transcription, keeping the loaded source. */
    void clearTranscription();

    /** @return The last failure reason recorded by this adapter, or empty. */
    const std::string& lastError() const { return mLastError; }

private:
    bool _runInjected(const BatchJob::Configuration& inConfiguration,
                      const CancelQuery& inCancelled,
                      std::string* outError);

    void _installInjectedNotes(const std::vector<NoteEvent>& inNotes, ModelSize inModelSize);

    NeuralNoteAudioProcessor& mProcessor;
    InferenceFn mInference;
    juce::File mLoadedSource;
    std::string mLastError;
};

#endif // NN_BATCHTRANSCRIPTIONADAPTER_H
