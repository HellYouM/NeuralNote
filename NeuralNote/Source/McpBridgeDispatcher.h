#pragma once

//
// McpBridgeDispatcher – JSON request dispatcher for the MCP bridge.
//
// Parses each JSON-RPC 2.0 request string from the IPC endpoint, dispatches it
// to the appropriate NeuralNote app method (always on the message thread), and
// returns the serialised JSON-RPC response.
//
// All tool handlers run on the message thread.  The dispatcher owns no threads
// and no state beyond a pointer to the processor.  Candidate handle tracking
// (a bridge-local revision counter) lives here to satisfy `get_candidate`
// identification without adding a second history to the app.
//

#ifndef JUCE_STANDALONE_APPLICATION
// Only compiled into the Standalone target.
#else

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <utility>
#include <string>
#include <vector>

#include <JuceHeader.h>
#include "NoteEvent.h"
#include "RegionRetry.h"

class NeuralNoteAudioProcessor;

class McpBridgeDispatcher
{
public:
    explicit McpBridgeDispatcher(NeuralNoteAudioProcessor& inProcessor, juce::File inProfileStore = {});

    /**
     * Parse inRequest (JSON-RPC 2.0), call the named tool, and return the
     * JSON-RPC response string.  Called on the message thread.
     */
    std::string dispatch(const std::string& inRequest);

    /**
     * Returns the JSON-RPC 2.0 "initialize" response listing all available
     * tools and their schemas.  Called when the companion sends its first
     * message (method "initialize").
     */
    std::string makeInitializeResponse(const juce::var& inId) const;

private:
    // ── Tool handlers ─────────────────────────────────────────────────────
    // Each returns a juce::var that becomes the "result" field of the response.
    // On error they throw a ToolError.

    struct ToolError {
        ToolError(int inCode, std::string inMessage, juce::var inData = {})
            : code(inCode), message(std::move(inMessage)), data(std::move(inData)) {}
        int    code;
        std::string message;
        juce::var data; // effective settings on refused mutations
    };

    juce::var _getInstrumentSettings(const juce::var& args);
    juce::var _listInstrumentPresets(const juce::var& args);
    juce::var _selectInstrumentPreset(const juce::var& args);
    juce::var _setInstrumentGroups(const juce::var& args);
    juce::var _setOutputRange(const juce::var& args);
    juce::var _listInstrumentProfiles(const juce::var& args);
    juce::var _saveInstrumentProfile(const juce::var& args);
    juce::var _recallInstrumentProfile(const juce::var& args);
    juce::var _instrumentMutationResult(bool changed);
    void _requireInstrumentEdit(bool range);
    static void _validateInstrumentArgs(const juce::var& args, std::initializer_list<const char*> allowed);
    juce::File mProfileStore;

    juce::var _getStatus        (const juce::var& args);
    juce::var _listProfiles     (const juce::var& args);
    juce::var _listRuntimeOptions(const juce::var& args);

    juce::var _loadAudio        (const juce::var& args);
    juce::var _startTranscription(const juce::var& args);
    juce::var _controlTranscription(const juce::var& args);
    juce::var _getNotes         (const juce::var& args);
    juce::var _exportMidi       (const juce::var& args);

    juce::var _prepareRegionRetry     (const juce::var& args);
    juce::var _prepareTimingRefinement(const juce::var& args);
    juce::var _prepareDynamics        (const juce::var& args);
    juce::var _getCandidate           (const juce::var& args);
    juce::var _acceptCandidate        (const juce::var& args);
    juce::var _rejectCandidate        (const juce::var& args);
    juce::var _undoLastCorrection     (const juce::var& args);

    juce::var _getBatchQueue    (const juce::var& args);
    juce::var _addBatchJob      (const juce::var& args);
    juce::var _updateBatchJob   (const juce::var& args);
    juce::var _removeBatchJob   (const juce::var& args);
    juce::var _controlBatch     (const juce::var& args);

    // ── Helpers ────────────────────────────────────────────────────────────

    /** Build a JSON-RPC success response. */
    static std::string _successResponse(const juce::var& id, const juce::var& result);

    /** Build a JSON-RPC error response. */
    static std::string _errorResponse(const juce::var& id, int code, const std::string& message, const juce::var& data = {});

    /** Require a string property; throw ToolError(-32602) if missing. */
    static juce::String _requireString(const juce::var& args, const char* key);

    /** Return a string property, or def if absent. */
    static juce::String _optString(const juce::var& args, const char* key,
                                   const juce::String& def = {});

    /** Return a double property, or def if absent. */
    static double _optDouble(const juce::var& args, const char* key, double def = 0.0);

    /** Return a bool property, or def if absent. */
    static bool _optBool(const juce::var& args, const char* key, bool def = false);

    /**
     * Serialize a notes sub-range as a JSON array.  Bounded by time range and count.
     * Notes must be sorted by startTime.
     */
    static juce::var _serializeNotes(const std::vector<NoteEvent>& inNotes,
                                     double inStartSecs, double inEndSecs,
                                     int inMaxCount);

    // Test-only seam at the production manager call boundary. Null in production; tests use it to
    // verify the validated selection, current conditioning and replacement scope without inference.
    using RetryStartOverride = std::function<bool(const RegionRetry::SourceInterval&,
                                                  double,
                                                  const std::vector<msl::InstrumentGroup>&,
                                                  const RegionRetry::ReplacementScope&,
                                                  std::string&)>;
    RetryStartOverride mRetryStartOverride;
    friend struct McpBridgeTestAccess;

    NeuralNoteAudioProcessor& mProcessor;

    // Bridge-local handle incremented each time a new candidate lands in Reviewing.
    // Sent to the caller as "candidate_handle" and matched on accept/reject so a
    // stale handle is rejected early without touching the app state.
    std::uint64_t mCandidateHandle = 0;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(McpBridgeDispatcher)
};

#endif // JUCE_STANDALONE_APPLICATION
