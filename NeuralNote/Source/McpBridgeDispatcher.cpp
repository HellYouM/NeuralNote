//
// McpBridgeDispatcher.cpp  –  tool handlers for the MCP bridge.
//
// Every handler is called on the message thread by McpIpcEndpoint → callAsync.
// Return a juce::var on success; throw ToolError on a recoverable error.
// Unrecoverable parse failures use the -32700 / -32600 / -32601 JSON-RPC codes.
//

#include "McpBridgeDispatcher.h"

#ifndef JUCE_STANDALONE_APPLICATION
#else

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "PluginProcessor.h"
#include "SourceAudioManager.h"
#include "TranscriptionManager.h"
#include "BatchQueueController.h"
#include "BatchTranscriptionAdapter.h"
#include "BatchJob.h"
#include "BatchQueueStore.h"
#include "RegionRetry.h"
#include "TimingRefinement.h"
#include "DynamicsEstimator.h"
#include "InstrumentPresetSettings.h"
#include "InstrumentPresetState.h"
#include "InstrumentSelection.h"
#include "InstrumentInfo.h"
#include "NNFileUtils.h"
#include "ComputeDevices.h"
#include "TranscriptionConstants.h"
#include "MuscriptorEngine.h"
#include "ModelDownloader.h"
#include "NnLogger.h"

// ── JSON-RPC error codes ──────────────────────────────────────────────────────
static constexpr int kParseError     = -32700;
static constexpr int kInvalidRequest = -32600;
static constexpr int kMethodNotFound = -32601;
static constexpr int kInvalidParams  = -32602;
static constexpr int kAppError       = -32000; // custom: app-level error

// ── Utility: build a var object from initializer list ────────────────────────

static juce::var obj(std::initializer_list<std::pair<juce::Identifier, juce::var>> pairs)
{
    auto* o = new juce::DynamicObject();
    for (auto& [k, v] : pairs)
        o->setProperty(k, v);
    return juce::var(o);
}

static juce::var groupIds(std::span<const msl::InstrumentGroup> groups)
{
    juce::Array<juce::var> ids;
    for (const auto group : groups) ids.add(static_cast<int>(group));
    return ids;
}

static juce::var replacementScopeJson(const RegionRetry::ReplacementScope& inScope)
{
    return obj({
        {"mode", juce::var(inScope.mode == RegionRetry::ReplacementScope::Mode::SelectedInstruments
                               ? "selected"
                               : "all")},
        {"group_ids", groupIds(inScope.groups)},
    });
}

static juce::var scopeGroupReportsJson(const std::vector<RegionRetry::ScopeGroupReport>& inReports)
{
    juce::Array<juce::var> reports;

    for (const auto& report : inReports)
    {
        reports.add(obj({
            {"group_id",               juce::var(static_cast<int>(report.group))},
            {"group_label",            instrumentDisplayForGroup(report.group).name},
            {"replaceable_count",      juce::var(static_cast<int>(report.replaceableCount))},
            {"removed_count",          juce::var(static_cast<int>(report.removedCount))},
            {"inserted_count",         juce::var(static_cast<int>(report.insertedCount))},
            {"ignored_candidate_count",juce::var(static_cast<int>(report.ignoredCandidateCount))},
            {"would_empty",            juce::var(report.wouldEmpty)},
            {"zero_result",            juce::var(report.zeroResult)},
        }));
    }

    return juce::var(reports);
}

// ── Correction diagnostics ───────────────────────────────────────────────────

static const char* correctionOutcomeString(RegionRetryController::Outcome inOutcome)
{
    switch (inOutcome)
    {
        case RegionRetryController::Outcome::None:      return "none";
        case RegionRetryController::Outcome::Accepted:  return "accepted";
        case RegionRetryController::Outcome::Rejected:  return "rejected";
        case RegionRetryController::Outcome::Cancelled: return "cancelled";
        case RegionRetryController::Outcome::Failed:    return "failed";
    }
    return "none";
}

static const char* correctionOperationString(TranscriptionManager::RetryOperation inOperation)
{
    switch (inOperation)
    {
        case TranscriptionManager::RetryOperation::ModelRetry:       return "model_retry";
        case TranscriptionManager::RetryOperation::TimingRefinement: return "timing_refinement";
        case TranscriptionManager::RetryOperation::Dynamics:         return "dynamics";
    }
    return "";
}

// Reads only what the controller and manager already publish on the message thread. It never
// polls, reaps or mutates either of them.
static juce::var correctionDiagnostics(const TranscriptionManager* inManager)
{
    if (inManager == nullptr)
        return obj({{"correction_state",   juce::var("idle")},
                    {"correction_outcome", juce::var("none")},
                    {"correction_error",   juce::var("")},
                    {"correction_operation", juce::var("")}});

    const auto& ctrl = inManager->getRegionRetryController();
    const auto state = ctrl.getState();
    const auto outcome = ctrl.getOutcome();

    const char* stateString = "idle";
    if (state == RegionRetryController::State::Running)
        stateString = "running";
    else if (state == RegionRetryController::State::Reviewing)
        stateString = "reviewing";

    // The operation label belongs to a live transaction or its terminal outcome. A fresh manager
    // defaults to ModelRetry internally, so without this gate it would name an operation that
    // never ran.
    const bool hasOperation = state == RegionRetryController::State::Running
                              || state == RegionRetryController::State::Reviewing
                              || outcome != RegionRetryController::Outcome::None;

    return obj({
        {"correction_state",     juce::var(stateString)},
        {"correction_outcome",   juce::var(correctionOutcomeString(outcome))},
        {"correction_error",     juce::var(outcome == RegionRetryController::Outcome::Failed
                                              ? juce::String(ctrl.getError())
                                              : juce::String())},
        {"correction_operation", juce::var(hasOperation
                                              ? correctionOperationString(inManager->getRegionRetryOperation())
                                              : "")},
    });
}

// ── McpBridgeDispatcher ───────────────────────────────────────────────────────

McpBridgeDispatcher::McpBridgeDispatcher(NeuralNoteAudioProcessor& inProcessor, juce::File inProfileStore)
    : mProfileStore(inProfileStore == juce::File() ? NNFileUtils::getInstrumentProfilesFile() : inProfileStore),
      mProcessor(inProcessor)
{
}

// ── dispatch ──────────────────────────────────────────────────────────────────

std::string McpBridgeDispatcher::dispatch(const std::string& inRequest)
{
    jassert(juce::MessageManager::getInstance()->isThisTheMessageThread());

    // Parse.
    juce::var root;
    {
        auto result = juce::JSON::parse(juce::String(inRequest), root);
        if (result.failed())
            return _errorResponse(juce::var(), kParseError, "Parse error");
    }

    auto* obj_ = root.getDynamicObject();
    if (!obj_)
        return _errorResponse(juce::var(), kInvalidRequest, "Not a JSON object");

    juce::var id      = obj_->getProperty("id");
    juce::String method = obj_->getProperty("method").toString();
    juce::var    params = obj_->getProperty("params");

    // MCP uses params.arguments for tool calls; fall back to params itself.
    juce::var args;
    if (auto* paramsObj = params.getDynamicObject())
    {
        if (paramsObj->hasProperty("arguments"))
            args = paramsObj->getProperty("arguments");
        else
            args = params;
    }

    if (method.isEmpty())
        return _errorResponse(id, kInvalidRequest, "Missing method");

    // ── Initialize / tools/list ────────────────────────────────────────────
    if (method == "initialize" || method == "tools/list")
        return makeInitializeResponse(id);

    // ── Tool dispatch ──────────────────────────────────────────────────────
    if (method != "tools/call")
        return _errorResponse(id, kMethodNotFound, "Method not found: " + method.toStdString());

    juce::String toolName;
    if (auto* callObj = params.getDynamicObject())
        toolName = callObj->getProperty("name").toString();

    if (toolName.isEmpty())
        return _errorResponse(id, kInvalidParams, "Missing tool name");

    try
    {
        juce::var result;

        if      (toolName == "get_status")               result = _getStatus(args);
        else if (toolName == "list_profiles")             result = _listProfiles(args);
        else if (toolName == "list_runtime_options")      result = _listRuntimeOptions(args);
        else if (toolName == "load_audio")                result = _loadAudio(args);
        else if (toolName == "start_transcription")       result = _startTranscription(args);
        else if (toolName == "control_transcription")     result = _controlTranscription(args);
        else if (toolName == "get_notes")                 result = _getNotes(args);
        else if (toolName == "export_midi")               result = _exportMidi(args);
        else if (toolName == "prepare_region_retry")      result = _prepareRegionRetry(args);
        else if (toolName == "prepare_timing_refinement") result = _prepareTimingRefinement(args);
        else if (toolName == "prepare_dynamics")          result = _prepareDynamics(args);
        else if (toolName == "get_candidate")             result = _getCandidate(args);
        else if (toolName == "accept_candidate")          result = _acceptCandidate(args);
        else if (toolName == "reject_candidate")          result = _rejectCandidate(args);
        else if (toolName == "undo_last_correction")      result = _undoLastCorrection(args);
        else if (toolName == "get_batch_queue")           result = _getBatchQueue(args);
        else if (toolName == "add_batch_job")             result = _addBatchJob(args);
        else if (toolName == "update_batch_job")          result = _updateBatchJob(args);
        else if (toolName == "remove_batch_job")          result = _removeBatchJob(args);
        else if (toolName == "control_batch")             result = _controlBatch(args);
        else if (toolName == "get_instrument_settings") result = _getInstrumentSettings(args);
        else if (toolName == "list_instrument_presets") result = _listInstrumentPresets(args);
        else if (toolName == "select_instrument_preset") result = _selectInstrumentPreset(args);
        else if (toolName == "set_instrument_groups") result = _setInstrumentGroups(args);
        else if (toolName == "set_output_range") result = _setOutputRange(args);
        else if (toolName == "list_instrument_profiles") result = _listInstrumentProfiles(args);
        else if (toolName == "save_instrument_profile") result = _saveInstrumentProfile(args);
        else if (toolName == "recall_instrument_profile") result = _recallInstrumentProfile(args);
        else
            return _errorResponse(id, kMethodNotFound, "Unknown tool: " + toolName.toStdString());

        return _successResponse(id, result);
    }
    catch (const ToolError& e)
    {
        const bool instrumentTool = toolName == "get_instrument_settings" || toolName == "list_instrument_presets"
            || toolName == "select_instrument_preset" || toolName == "set_instrument_groups"
            || toolName == "set_output_range" || toolName == "list_instrument_profiles"
            || toolName == "save_instrument_profile" || toolName == "recall_instrument_profile";
        return _errorResponse(id, e.code, e.message,
                              instrumentTool && e.data.isVoid() ? _getInstrumentSettings({}) : e.data);
    }
    catch (const std::exception& e)
    {
        return _errorResponse(id, kAppError, std::string("Unexpected error: ") + e.what());
    }
}

// ── initialize / tools list ───────────────────────────────────────────────────

std::string McpBridgeDispatcher::makeInitializeResponse(const juce::var& inId) const
{
    // Build the flat tool list the companion publishes to MCP clients.
    auto* tools = new juce::DynamicObject();

    auto addTool = [&](const char* name, const char* description) {
        auto* entry = new juce::DynamicObject();
        entry->setProperty("name", juce::String(name));
        entry->setProperty("description", juce::String(description));
        entry->setProperty("inputSchema", obj({{"type", juce::var("object")}}));
        tools->setProperty(name, juce::var(entry));
    };

    addTool("get_status",               "Get app state, loaded source, transcription progress and correction/batch state.");
    addTool("list_profiles",            "List model sizes (small/medium/large), not saved instrument profiles; use list_instrument_profiles for those.");
    addTool("list_runtime_options",     "List available models and compute devices.");
    addTool("load_audio",               "Load an audio file. Set replace=true to replace a loaded source.");
    addTool("start_transcription",      "Start transcription with optional model/device settings.");
    addTool("control_transcription",    "Control a running transcription: action = pause | resume | discard.");
    addTool("get_notes",                "Get notes in a time range (start_secs, end_secs, max_count).");
    addTool("export_midi",              "Export the current transcription to a MIDI file.");
    addTool("prepare_region_retry",     "Start a model retry for a selected passage, optionally replacing only selected instrument groups. The replacement scope does not change inference conditioning; selected groups must be part of nonempty conditioning. Omit it for all instruments.");
    addTool("prepare_timing_refinement","Refine onset timing for a selected passage.");
    addTool("prepare_dynamics",         "Estimate note dynamics for a selected passage.");
    addTool("get_candidate",            "Get the current candidate proposal (if in Reviewing state).");
    addTool("accept_candidate",         "Accept the current candidate, replacing the selected region.");
    addTool("reject_candidate",         "Reject the current candidate without changing accepted notes.");
    addTool("undo_last_correction",     "Undo the last accepted region correction.");
    addTool("get_batch_queue",          "Get the current batch queue document.");
    addTool("add_batch_job",            "Add a job to the batch queue.");
    addTool("update_batch_job",         "Update the configuration of a queued job.");
    addTool("remove_batch_job",         "Remove a job from the batch queue.");
    addTool("control_batch",            "Control batch dispatch: action = start | pause | stop_after_current | stop_queue | cancel_current | retry_job.");

    tools->getProperty("prepare_region_retry").getDynamicObject()->setProperty("inputSchema", juce::JSON::parse(R"schema({"type":"object","properties":{"start_secs":{"type":"number"},"end_secs":{"type":"number"},"context_secs":{"type":"number","default":5.0},"replacement_scope":{"type":"object","description":"Omit for all instruments. selected group_ids are named IDs from list_instrument_presets.groups, the same IDs set_instrument_groups accepts; duplicates are sorted and deduplicated.","properties":{"mode":{"type":"string","enum":["all","selected"]},"group_ids":{"type":"array","items":{"type":"integer"},"minItems":1,"description":"Named instrument-group IDs from list_instrument_presets.groups; duplicates are normalized."}},"required":["mode"],"additionalProperties":false,"allOf":[{"if":{"properties":{"mode":{"const":"all"}},"required":["mode"]},"then":{"not":{"required":["group_ids"]}}},{"if":{"properties":{"mode":{"const":"selected"}},"required":["mode"]},"then":{"required":["group_ids"]}}]}},"required":["start_secs","end_secs"],"additionalProperties":false})schema"));

    addTool("get_instrument_settings", "Read inference conditioning selection, preset/profile identity, inclusive melodic output range and current edit permissions.");
    tools->getProperty("get_instrument_settings").getDynamicObject()->setProperty("inputSchema", juce::JSON::parse(R"schema({"type":"object","properties":{},"additionalProperties":false})schema"));

    addTool("list_instrument_presets", "List existing presets and supported instrument group IDs. Presets condition inference and reset the output range; Custom preserves it.");
    tools->getProperty("list_instrument_presets").getDynamicObject()->setProperty("inputSchema", juce::JSON::parse(R"schema({"type":"object","properties":{},"additionalProperties":false})schema"));

    addTool("select_instrument_preset", "Select a preset by stable preset_id using UI guards. Group-backed presets and Automatic reset the output range.");
    tools->getProperty("select_instrument_preset").getDynamicObject()->setProperty("inputSchema", juce::JSON::parse(R"schema({"type":"object","properties":{"preset_id":{"type":"string"}},"required":["preset_id"],"additionalProperties":false})schema"));

    addTool("set_instrument_groups", "Replace inference conditioning groups; empty means Automatic. Preserves output range; does not filter existing notes.");
    tools->getProperty("set_instrument_groups").getDynamicObject()->setProperty("inputSchema", juce::JSON::parse(R"schema({"type":"object","properties":{"group_ids":{"type":"array","items":{"type":"integer"},"uniqueItems":true}},"required":["group_ids"],"additionalProperties":false})schema"));

    addTool("set_output_range", "Set inclusive melodic output MIDI filter without inference. Drums are unaffected. Omitted fields retain current values; at least one is required.");
    tools->getProperty("set_output_range").getDynamicObject()->setProperty("inputSchema", juce::JSON::parse(R"schema({"type":"object","properties":{"enabled":{"type":"boolean"},"minimum":{"type":"integer","minimum":0,"maximum":127},"maximum":{"type":"integer","minimum":0,"maximum":127}},"required":[],"additionalProperties":false,"minProperties":1})schema"));

    addTool("list_instrument_profiles", "List real factory/user instrument profiles with stable IDs and profile-store readability/error status. Profiles contain conditioning groups only.");
    tools->getProperty("list_instrument_profiles").getDynamicObject()->setProperty("inputSchema", juce::JSON::parse(R"schema({"type":"object","properties":{},"additionalProperties":false})schema"));

    addTool("save_instrument_profile", "Save current nonempty conditioning selection as a new named user profile. Requires editable selection; preserves range. Returns effective settings and stable profile_id.");
    tools->getProperty("save_instrument_profile").getDynamicObject()->setProperty("inputSchema", juce::JSON::parse(R"schema({"type":"object","properties":{"name":{"type":"string","minLength":1}},"required":["name"],"additionalProperties":false})schema"));

    addTool("recall_instrument_profile", "Recall an instrument profile by stable profile_id. Requires editable selection; always preserves output range.");
    tools->getProperty("recall_instrument_profile").getDynamicObject()->setProperty("inputSchema", juce::JSON::parse(R"schema({"type":"object","properties":{"profile_id":{"type":"string"}},"required":["profile_id"],"additionalProperties":false})schema"));

    auto result = obj({
        {"protocolVersion", juce::var("2024-11-05")},
        {"serverInfo",      obj({{"name",    juce::var("neuralnote-mcp-bridge")},
                                 {"version", juce::var("1.0.0")}})},
        {"capabilities",    obj({{"tools", juce::var(tools)}})},
    });

    return _successResponse(inId, result);
}

// ── Tool handlers: Status / profiles / options ────────────────────────────────

juce::var McpBridgeDispatcher::_getStatus(const juce::var& /*args*/)
{
    const State appState = mProcessor.getState();

    const char* stateStr = [appState]() -> const char* {
        switch (appState) {
            case EmptyAudioAndMidiRegions:     return "empty";
            case Recording:                    return "recording";
            case AudioLoaded:                  return "audio_loaded";
            case Processing:                   return "processing";
            case Paused:                       return "paused";
            case PopulatedAudioAndMidiRegions: return "populated";
        }
        return "unknown";
    }();

    auto* mgr = mProcessor.getTranscriptionManager();
    auto* src = mProcessor.getSourceAudioManager();

    // Source info.
    juce::String sourcePath;
    double       sourceDuration = 0.0;
    if (src)
    {
        sourcePath    = src->getDroppedFilename();
        sourceDuration = src->getAudioSampleDuration();
    }

    // Transcription progress.
    double    progress     = 0.0;
    juce::String progressPhase;
    juce::String transcriptionError;
    if (mgr)
    {
        auto p = mgr->getTranscriptionProgress();
        progress      = static_cast<double>(p.fraction < 0.0f ? 0.0f : p.fraction);
        progressPhase = (p.phase == MuscriptorEngine::Phase::LoadingModel) ? "loading_model" : "transcribing";
        if (!mgr->getBatchError().empty())
            transcriptionError = juce::String(mgr->getBatchError());
    }

    // Batch state.
    auto& bq = mProcessor.getBatchQueueController();
    const char* batchDispatch = (bq.dispatch() == BatchQueueStore::Dispatch::Running) ? "running" : "paused";

    auto result = obj({
        {"state",              juce::var(stateStr)},
        {"source_path",        juce::var(sourcePath)},
        {"source_duration",    juce::var(sourceDuration)},
        {"progress",           juce::var(progress)},
        {"progress_phase",     juce::var(progressPhase)},
        {"transcription_error",juce::var(transcriptionError)},
        {"batch_dispatch",     juce::var(batchDispatch)},
        {"batch_active_job_id",juce::var(juce::String(bq.currentJobId()))},
    });

    // Correction diagnostics are additive: a failed correction stays a successful status call.
    auto* resultObj = result.getDynamicObject();
    auto diagnostics = correctionDiagnostics(mgr);
    if (auto* diagnosticsObj = diagnostics.getDynamicObject())
    {
        resultObj->setProperty("correction_state",     diagnosticsObj->getProperty("correction_state"));
        resultObj->setProperty("correction_outcome",   diagnosticsObj->getProperty("correction_outcome"));
        resultObj->setProperty("correction_error",     diagnosticsObj->getProperty("correction_error"));
        resultObj->setProperty("correction_operation", diagnosticsObj->getProperty("correction_operation"));
    }

    return result;
}

juce::var McpBridgeDispatcher::_listProfiles(const juce::var& /*args*/)
{
    juce::Array<juce::var> profiles;
    for (ModelSize ms : ALL_MODEL_SIZES)
    {
        profiles.add(obj({
            {"id",           juce::var(modelSizeToString(ms))},
            {"display_name", juce::var(modelSizeToDisplayName(ms))},
        }));
    }
    return juce::var(profiles);
}

juce::var McpBridgeDispatcher::_listRuntimeOptions(const juce::var& /*args*/)
{
    juce::Array<juce::var> models;
    for (ModelSize ms : ALL_MODEL_SIZES)
    {
        models.add(obj({
            {"id",           juce::var(modelSizeToString(ms))},
            {"display_name", juce::var(modelSizeToDisplayName(ms))},
        }));
    }

    juce::Array<juce::var> devices;
    devices.add(obj({{"id", juce::var("auto")}, {"label", juce::var("Auto")}}));

    if (const auto* devs = ComputeDevices::tryGet())
    {
        for (std::size_t i = 0; i < devs->size(); ++i)
        {
            devices.add(obj({
                {"id",    juce::var(juce::String(ComputeDevices::label(*devs, i)))},
                {"label", juce::var(juce::String(ComputeDevices::label(*devs, i)))},
            }));
        }
    }

    return obj({
        {"models",  juce::var(models)},
        {"devices", juce::var(devices)},
    });
}

// ── Tool handlers: Audio / transcription ─────────────────────────────────────

juce::var McpBridgeDispatcher::_loadAudio(const juce::var& args)
{
    juce::String path    = _requireString(args, "path");
    bool         replace = _optBool(args, "replace", false);

    auto* src = mProcessor.getSourceAudioManager();
    if (!src)
        throw ToolError {kAppError, "SourceAudioManager not available"};

    if (mProcessor.canPlay() && !replace)
        throw ToolError {kInvalidParams,
            "Audio already loaded. Set replace=true to replace it."};

    if (replace && mProcessor.isTranscriptionUnfinished())
        mProcessor.getTranscriptionManager()->discardTranscription();

    juce::File file(path);
    if (!file.existsAsFile())
        throw ToolError {kInvalidParams, "File not found: " + path.toStdString()};

    bool ok = src->onFileDrop(file, /*inShowErrors=*/false);
    if (!ok)
        throw ToolError {kAppError, "Failed to load audio file: " + path.toStdString()};

    return obj({
        {"loaded",   juce::var(true)},
        {"path",     juce::var(path)},
        {"duration", juce::var(src->getAudioSampleDuration())},
    });
}

juce::var McpBridgeDispatcher::_startTranscription(const juce::var& args)
{
    if (mProcessor.getState() != AudioLoaded)
        throw ToolError {kAppError, "Audio must be loaded (state=audio_loaded) to start transcription"};

    auto* mgr = mProcessor.getTranscriptionManager();
    if (!mgr)
        throw ToolError {kAppError, "TranscriptionManager not available"};

    // Apply optional model/device.  Absent → keep current defaults.
    juce::String modelStr  = _optString(args, "model");
    juce::String deviceStr = _optString(args, "device");

    if (modelStr.isNotEmpty())
    {
        auto ms = modelSizeFromString(modelStr.toStdString());
        if (!ms)
            throw ToolError {kInvalidParams, "Unknown model: " + modelStr.toStdString()};

        // Use the batch transcription path so we can supply a model+device.
        ComputeDeviceChoice device {};
        if (deviceStr.isNotEmpty() && deviceStr != "auto")
        {
            if (const auto* devs = ComputeDevices::tryGet())
            {
                bool found = false;
                for (std::size_t i = 0; i < devs->size(); ++i)
                {
                    if (ComputeDevices::label(*devs, i) == deviceStr.toStdString())
                    {
                        device = ComputeDevices::choiceFor(*devs, i);
                        found  = true;
                        break;
                    }
                }
                if (!found)
                    throw ToolError {kInvalidParams, "Unknown device: " + deviceStr.toStdString()};
            }
        }
        mgr->startBatchTranscription(*ms, device);
    }
    else
    {
        mgr->startTranscription();
    }

    return obj({{"started", juce::var(true)}});
}

juce::var McpBridgeDispatcher::_controlTranscription(const juce::var& args)
{
    juce::String action = _requireString(args, "action");

    auto* mgr = mProcessor.getTranscriptionManager();
    if (!mgr)
        throw ToolError {kAppError, "TranscriptionManager not available"};

    if (action == "pause")
    {
        if (mProcessor.getState() != Processing)
            throw ToolError {kAppError, "No transcription running (state must be processing)"};
        mgr->pauseTranscription();
    }
    else if (action == "resume")
    {
        if (mProcessor.getState() != Paused)
            throw ToolError {kAppError, "No paused transcription (state must be paused)"};
        mgr->resumeTranscription();
    }
    else if (action == "discard")
    {
        if (!mProcessor.isTranscriptionUnfinished())
            throw ToolError {kAppError, "No unfinished transcription to discard"};
        mgr->discardTranscription();
    }
    else
    {
        throw ToolError {kInvalidParams, "Unknown action: " + action.toStdString()
            + ". Valid: pause, resume, discard"};
    }

    return obj({{"action", juce::var(action)}, {"ok", juce::var(true)}});
}

juce::var McpBridgeDispatcher::_getNotes(const juce::var& args)
{
    auto* mgr = mProcessor.getTranscriptionManager();
    if (!mgr)
        throw ToolError {kAppError, "TranscriptionManager not available"};

    if (!mProcessor.hasTranscription())
        throw ToolError {kAppError, "No transcription available"};

    double startSecs = _optDouble(args, "start_secs", 0.0);
    double endSecs   = _optDouble(args, "end_secs",   1e12);
    int    maxCount  = static_cast<int>(_optDouble(args, "max_count", 500.0));
    if (maxCount <= 0 || maxCount > 10000) maxCount = 500;

    const auto& notes    = mgr->getTranscriptionResult().getNotes();
    double finalizedThru = mgr->getFinalizedThrough();

    auto serialized = _serializeNotes(notes, startSecs, endSecs, maxCount);

    return obj({
        {"notes",           serialized},
        {"finalized_through", juce::var(finalizedThru)},
        {"total_count",     juce::var(static_cast<int>(notes.size()))},
    });
}

juce::var McpBridgeDispatcher::_exportMidi(const juce::var& args)
{
    if (!mProcessor.hasTranscription())
        throw ToolError {kAppError, "No transcription to export"};

    juce::String destPath = _requireString(args, "path");
    bool         overwrite = _optBool(args, "overwrite", false);

    juce::File dest(destPath);
    if (dest.existsAsFile() && !overwrite)
        throw ToolError {kInvalidParams,
            "File exists. Set overwrite=true to replace it: " + destPath.toStdString()};

    if (!dest.getParentDirectory().isDirectory())
        throw ToolError {kInvalidParams,
            "Parent directory does not exist: "
            + dest.getParentDirectory().getFullPathName().toStdString()};

    // Use the adapter's export path (same writer as the Export button).
    BatchTranscriptionAdapter adapter(mProcessor);
    std::string err;
    bool ok = adapter.exportMidi(dest, &err);
    if (!ok)
        throw ToolError {kAppError, "MIDI export failed: " + err};

    return obj({
        {"exported", juce::var(true)},
        {"path",     juce::var(destPath)},
    });
}

// ── Tool handlers: Corrections ────────────────────────────────────────────────

juce::var McpBridgeDispatcher::_prepareRegionRetry(const juce::var& args)
{
    auto* mgr = mProcessor.getTranscriptionManager();
    if (!mgr)
        throw ToolError {kAppError, "TranscriptionManager not available"};

    auto* argsObj = args.getDynamicObject();
    if (!argsObj)
        throw ToolError {kInvalidParams, "arguments must be an object."};

    for (const auto& property : argsObj->getProperties())
    {
        const juce::String name = property.name.toString();
        const bool known = name == "start_secs" || name == "end_secs"
                           || name == "context_secs" || name == "replacement_scope";
        if (!known)
            throw ToolError {kInvalidParams, "Unknown argument: " + name.toStdString()};
    }

    const auto finiteNumber = [argsObj](const char* key, double def) {
        if (!argsObj->hasProperty(key))
            return def;

        const auto value = argsObj->getProperty(key);
        if (value.isBool() || (!value.isDouble() && !value.isInt() && !value.isInt64()))
            throw ToolError {kInvalidParams, std::string(key) + " must be a finite number."};

        const double result = static_cast<double>(value);
        if (!std::isfinite(result))
            throw ToolError {kInvalidParams, std::string(key) + " must be a finite number."};
        return result;
    };

    const double selStart    = finiteNumber("start_secs", 0.0);
    const double selEnd      = finiteNumber("end_secs", 0.0);
    const double contextSecs = finiteNumber("context_secs", RegionRetry::DEFAULT_CONTEXT_SECONDS);

    if (selEnd <= selStart)
        throw ToolError {kInvalidParams, "end_secs must be > start_secs"};

    RegionRetry::ReplacementScope scope;

    if (argsObj->hasProperty("replacement_scope"))
    {
        const auto scopeValue = argsObj->getProperty("replacement_scope");
        auto* scopeObj = scopeValue.getDynamicObject();
        if (!scopeObj)
            throw ToolError {kInvalidParams, "replacement_scope must be an object."};

        for (const auto& property : scopeObj->getProperties())
        {
            const juce::String name = property.name.toString();
            const bool known = name == "mode" || name == "group_ids";
            if (!known)
                throw ToolError {kInvalidParams,
                    "Unknown replacement_scope argument: " + name.toStdString()};
        }

        if (!scopeObj->hasProperty("mode"))
            throw ToolError {kInvalidParams, "replacement_scope.mode is required."};

        const auto modeValue = scopeObj->getProperty("mode");
        if (!modeValue.isString())
            throw ToolError {kInvalidParams, "replacement_scope.mode must be 'all' or 'selected'."};

        const juce::String mode = modeValue.toString();

        if (mode == "all")
        {
            if (scopeObj->hasProperty("group_ids"))
                throw ToolError {kInvalidParams,
                    "replacement_scope.group_ids must be omitted when mode is 'all'."};
        }
        else if (mode == "selected")
        {
            if (!scopeObj->hasProperty("group_ids"))
                throw ToolError {kInvalidParams,
                    "replacement_scope.group_ids is required when mode is 'selected'."};

            const auto* ids = scopeObj->getProperty("group_ids").getArray();
            if (ids == nullptr)
                throw ToolError {kInvalidParams,
                    "replacement_scope.group_ids must be an array of integer IDs from list_instrument_presets."};
            if (ids->isEmpty())
                throw ToolError {kInvalidParams,
                    "replacement_scope.group_ids must contain at least one instrument group."};

            std::vector<msl::InstrumentGroup> groups;
            groups.reserve(static_cast<std::size_t>(ids->size()));

            for (const auto& id : *ids)
            {
                if (id.isBool() || (!id.isInt() && !id.isInt64()))
                    throw ToolError {kInvalidParams,
                        "Each replacement_scope.group_ids entry must be an integer ID from list_instrument_presets."};

                const juce::int64 raw = static_cast<juce::int64>(id);
                if (raw < 0 || raw > 127)
                    throw ToolError {kInvalidParams,
                        "Each replacement_scope.group_ids entry must be a supported integer ID from list_instrument_presets."};

                const auto group = static_cast<msl::InstrumentGroup>(static_cast<int>(raw));
                if (!InstrumentProfile::isSupportedGroup(group))
                    throw ToolError {kInvalidParams,
                        "Unknown replacement_scope.group_ids entry; use list_instrument_presets."};

                groups.push_back(group);
            }

            std::string scope_error;
            std::optional<RegionRetry::ReplacementScope> normalized =
                RegionRetry::ReplacementScope::selected(groups, &scope_error);
            if (!normalized.has_value())
                throw ToolError {kInvalidParams, scope_error};

            scope = *normalized;
        }
        else
        {
            throw ToolError {kInvalidParams,
                "replacement_scope.mode must be 'all' or 'selected'."};
        }
    }

    RegionRetry::SourceInterval sel {selStart, selEnd};
    const std::vector<msl::InstrumentGroup> conditioning =
        InstrumentSelection::get(mProcessor.getValueTree());

    std::string err;
    const bool ok = mRetryStartOverride
                        ? mRetryStartOverride(sel, contextSecs, conditioning, scope, err)
                        : mgr->startRegionRetry(sel, contextSecs, conditioning, scope, &err);
    if (!ok)
        throw ToolError {kAppError, "prepare_region_retry failed: " + err};

    return obj({{"started", juce::var(true)}, {"start_secs", juce::var(selStart)}, {"end_secs", juce::var(selEnd)}});
}

juce::var McpBridgeDispatcher::_prepareTimingRefinement(const juce::var& args)
{
    auto* mgr = mProcessor.getTranscriptionManager();
    if (!mgr)
        throw ToolError {kAppError, "TranscriptionManager not available"};

    double selStart    = _optDouble(args, "start_secs", 0.0);
    double selEnd      = _optDouble(args, "end_secs", 0.0);
    double contextSecs = _optDouble(args, "context_secs", RegionRetry::DEFAULT_CONTEXT_SECONDS);

    if (selEnd <= selStart)
        throw ToolError {kInvalidParams, "end_secs must be > start_secs"};

    RegionRetry::SourceInterval sel {selStart, selEnd};

    TimingRefinement::Parameters params {};
    // All parameters optional; defaults match the struct defaults (disabled).
    params.enabled               = _optBool  (args, "enabled",                 false);
    params.maxDisplacementSeconds = _optDouble(args, "max_displacement_seconds", params.maxDisplacementSeconds);
    params.minConfidence          = _optDouble(args, "min_confidence",           params.minConfidence);

    std::string err;
    bool ok = mgr->startTimingRefinement(sel, contextSecs, params, &err);
    if (!ok)
        throw ToolError {kAppError, "prepare_timing_refinement failed: " + err};

    return obj({{"started", juce::var(true)}});
}

juce::var McpBridgeDispatcher::_prepareDynamics(const juce::var& args)
{
    auto* mgr = mProcessor.getTranscriptionManager();
    if (!mgr)
        throw ToolError {kAppError, "TranscriptionManager not available"};

    double selStart = _optDouble(args, "start_secs", 0.0);
    double selEnd   = _optDouble(args, "end_secs", 0.0);

    if (selEnd <= selStart)
        throw ToolError {kInvalidParams, "end_secs must be > start_secs"};

    RegionRetry::SourceInterval sel {selStart, selEnd};

    DynamicsEstimator::Settings settings {};
    settings.strength    = _optDouble(args, "strength",     settings.strength);
    settings.minVelocity = static_cast<int>(_optDouble(args, "min_velocity", static_cast<double>(settings.minVelocity)));
    settings.maxVelocity = static_cast<int>(_optDouble(args, "max_velocity", static_cast<double>(settings.maxVelocity)));

    std::string err;
    bool ok = mgr->startDynamics(sel, settings, &err);
    if (!ok)
        throw ToolError {kAppError, "prepare_dynamics failed: " + err};

    return obj({{"started", juce::var(true)}});
}

juce::var McpBridgeDispatcher::_getCandidate(const juce::var& args)
{
    auto* mgr = mProcessor.getTranscriptionManager();
    if (!mgr)
        throw ToolError {kAppError, "TranscriptionManager not available"};

    auto& ctrl = mgr->getRegionRetryController();
    if (ctrl.getState() != RegionRetryController::State::Reviewing)
    {
        if (ctrl.getOutcome() == RegionRetryController::Outcome::Failed)
        {
            const std::string message = ctrl.getError().empty() ? "The retry failed." : ctrl.getError();
            throw ToolError {kAppError, message, correctionDiagnostics(mgr)};
        }

        throw ToolError {kAppError, "No candidate available (not in Reviewing state)"};
    }

    // Bump handle if the composition changed since the last call.
    // We track this by checking the composition object identity isn't stale.
    const auto& comp = mgr->getRegionRetryComposition();

    // Emit current handle; caller passes it back for accept/reject.
    double startSecs = _optDouble(args, "start_secs", 0.0);
    double endSecs   = _optDouble(args, "end_secs",   1e12);
    int    maxCount  = static_cast<int>(_optDouble(args, "max_count", 500.0));
    if (maxCount <= 0 || maxCount > 10000) maxCount = 500;

    auto notesVar = _serializeNotes(comp.derivedNotes, startSecs, endSecs, maxCount);

    return obj({
        {"candidate_handle",  juce::var(static_cast<juce::int64>(mCandidateHandle))},
        {"note_count",        juce::var(static_cast<int>(comp.derivedNotes.size()))},
        {"notes",             notesVar},
        {"operation",         juce::var([mgr]() -> const char* {
            switch (mgr->getRegionRetryOperation()) {
                case TranscriptionManager::RetryOperation::ModelRetry:       return "model_retry";
                case TranscriptionManager::RetryOperation::TimingRefinement: return "timing_refinement";
                case TranscriptionManager::RetryOperation::Dynamics:         return "dynamics";
            }
            return "unknown";
        }())},
        {"replacement_scope", replacementScopeJson(comp.scope)},
        {"scope_group_reports", scopeGroupReportsJson(comp.scopeGroupReports)},
        {"ignored_by_scope_count", juce::var(static_cast<int>(comp.ignoredByScopeNotes.size()))},
        {"requires_empty_removal_confirmation", juce::var(comp.requiresEmptyRemovalConfirmation)},
    });
}

juce::var McpBridgeDispatcher::_acceptCandidate(const juce::var& args)
{
    auto* mgr = mProcessor.getTranscriptionManager();
    if (!mgr)
        throw ToolError {kAppError, "TranscriptionManager not available"};

    if (mgr->getRegionRetryController().getState() != RegionRetryController::State::Reviewing)
        throw ToolError {kAppError, "No candidate to accept"};

    // Validate bridge handle.
    if (args.getDynamicObject() && args.getDynamicObject()->hasProperty("candidate_handle"))
    {
        auto givenHandle = static_cast<std::uint64_t>(
            static_cast<juce::int64>(args["candidate_handle"]));
        if (givenHandle != mCandidateHandle)
            throw ToolError {kInvalidParams,
                "candidate_handle is stale. Call get_candidate first."};
    }

    bool confirmEmpty = _optBool(args, "confirm_empty_removal", false);
    std::string err;
    bool ok = mgr->acceptRegionRetry(confirmEmpty, &err);
    if (!ok)
        throw ToolError {kAppError, "accept_candidate failed: " + err};

    ++mCandidateHandle;
    return obj({{"accepted", juce::var(true)}});
}

juce::var McpBridgeDispatcher::_rejectCandidate(const juce::var& /*args*/)
{
    auto* mgr = mProcessor.getTranscriptionManager();
    if (!mgr)
        throw ToolError {kAppError, "TranscriptionManager not available"};

    if (mgr->getRegionRetryController().getState() != RegionRetryController::State::Reviewing)
        throw ToolError {kAppError, "No candidate to reject"};

    mgr->rejectRegionRetry();
    ++mCandidateHandle;
    return obj({{"rejected", juce::var(true)}});
}

juce::var McpBridgeDispatcher::_undoLastCorrection(const juce::var& /*args*/)
{
    auto* mgr = mProcessor.getTranscriptionManager();
    if (!mgr)
        throw ToolError {kAppError, "TranscriptionManager not available"};

    if (!mgr->canUndoRegionRetry())
        throw ToolError {kAppError, "Nothing to undo"};

    std::string err;
    bool ok = mgr->undoRegionRetry(&err);
    if (!ok)
        throw ToolError {kAppError, "undo_last_correction failed: " + err};

    ++mCandidateHandle;
    return obj({{"undone", juce::var(true)}});
}

// ── Tool handlers: Batch queue ────────────────────────────────────────────────

juce::var McpBridgeDispatcher::_getBatchQueue(const juce::var& /*args*/)
{
    auto& bq  = mProcessor.getBatchQueueController();
    auto& doc = bq.document();

    juce::Array<juce::var> jobs;
    for (const auto& job : doc.jobs)
    {
        const char* stateStr = BatchJob::stateToString(job.state);

        jobs.add(obj({
            {"id",          juce::var(juce::String(job.id))},
            {"source",      juce::var(juce::String(job.source.path))},
            {"state",       juce::var(stateStr)},
            {"model",       juce::var(juce::String(modelSizeToString(job.configuration.inference.modelSize)))},
        }));
    }

    const char* dispatchStr =
        (doc.dispatch == BatchQueueStore::Dispatch::Running) ? "running" : "paused";

    return obj({
        {"dispatch", juce::var(dispatchStr)},
        {"jobs",     juce::var(jobs)},
        {"active_job_id", juce::var(juce::String(bq.currentJobId()))},
    });
}

juce::var McpBridgeDispatcher::_addBatchJob(const juce::var& args)
{
    juce::String sourcePath = _requireString(args, "source_path");
    juce::String outputDir  = _requireString(args, "output_dir");

    juce::File src(sourcePath);
    if (!src.existsAsFile())
        throw ToolError {kInvalidParams, "source_path not found: " + sourcePath.toStdString()};

    juce::File outDir(outputDir);
    if (!outDir.isDirectory())
        throw ToolError {kInvalidParams, "output_dir not found: " + outputDir.toStdString()};

    BatchJob::Job job {};
    job.source.path = sourcePath.toStdString();

    // Optional model.
    juce::String modelStr = _optString(args, "model");
    if (modelStr.isNotEmpty())
    {
        auto ms = modelSizeFromString(modelStr.toStdString());
        if (!ms)
            throw ToolError {kInvalidParams, "Unknown model: " + modelStr.toStdString()};
        job.configuration.inference.modelSize = *ms;
    }

    job.configuration.exportSettings.destinationDirectory = outputDir.toStdString();

    std::string err;
    bool ok = mProcessor.getBatchQueueController().addJob(std::move(job), &err);
    if (!ok)
        throw ToolError {kAppError, "add_batch_job failed: " + err};

    return obj({{"added", juce::var(true)}});
}

juce::var McpBridgeDispatcher::_updateBatchJob(const juce::var& args)
{
    juce::String jobId = _requireString(args, "job_id");

    auto& bq = mProcessor.getBatchQueueController();
    const BatchJob::Job* existing = bq.findJob(jobId.toStdString());
    if (!existing)
        throw ToolError {kInvalidParams, "Unknown job_id: " + jobId.toStdString()};

    BatchJob::Configuration cfg = existing->configuration;

    juce::String modelStr = _optString(args, "model");
    if (modelStr.isNotEmpty())
    {
        auto ms = modelSizeFromString(modelStr.toStdString());
        if (!ms)
            throw ToolError {kInvalidParams, "Unknown model: " + modelStr.toStdString()};
        cfg.inference.modelSize = *ms;
    }

    juce::String outputDir = _optString(args, "output_dir");
    if (outputDir.isNotEmpty())
        cfg.exportSettings.destinationDirectory = outputDir.toStdString();

    std::string err;
    bool ok = bq.updateConfiguration(jobId.toStdString(), std::move(cfg), &err);
    if (!ok)
        throw ToolError {kAppError, "update_batch_job failed: " + err};

    return obj({{"updated", juce::var(true)}, {"job_id", juce::var(jobId)}});
}

juce::var McpBridgeDispatcher::_removeBatchJob(const juce::var& args)
{
    juce::String jobId = _requireString(args, "job_id");

    std::string err;
    bool ok = mProcessor.getBatchQueueController().removeJob(jobId.toStdString(), &err);
    if (!ok)
        throw ToolError {kAppError, "remove_batch_job failed: " + err};

    return obj({{"removed", juce::var(true)}, {"job_id", juce::var(jobId)}});
}

juce::var McpBridgeDispatcher::_controlBatch(const juce::var& args)
{
    juce::String action = _requireString(args, "action");
    auto& bq = mProcessor.getBatchQueueController();

    if (action == "start")
        bq.startDispatch();
    else if (action == "pause")
        bq.pauseDispatch();
    else if (action == "stop_after_current")
        bq.stopAfterCurrent();
    else if (action == "stop_queue")
        bq.stopQueue();
    else if (action == "cancel_current")
        bq.cancelCurrent();
    else if (action == "retry_job")
    {
        juce::String jobId = _requireString(args, "job_id");
        std::string err;
        bool ok = bq.retry(jobId.toStdString(), &err);
        if (!ok)
            throw ToolError {kAppError, "retry_job failed: " + err};
    }
    else
    {
        throw ToolError {kInvalidParams,
            "Unknown action: " + action.toStdString()
            + ". Valid: start, pause, stop_after_current, stop_queue, cancel_current, retry_job"};
    }

    return obj({{"action", juce::var(action)}, {"ok", juce::var(true)}});
}

// ── Static helpers ────────────────────────────────────────────────────────────

std::string McpBridgeDispatcher::_successResponse(const juce::var& id, const juce::var& result)
{
    auto* root = new juce::DynamicObject();
    root->setProperty("jsonrpc", "2.0");
    root->setProperty("id",      id);
    root->setProperty("result",  result);
    return juce::JSON::toString(juce::var(root), /*allOnOneLine=*/true).toStdString();
}

std::string McpBridgeDispatcher::_errorResponse(const juce::var& id, int code, const std::string& message, const juce::var& data)
{
    auto* errObj = new juce::DynamicObject();
    errObj->setProperty("code",    code);
    errObj->setProperty("message", juce::String(message));
    if (!data.isVoid()) errObj->setProperty("data", data);

    auto* root = new juce::DynamicObject();
    root->setProperty("jsonrpc", "2.0");
    root->setProperty("id",      id);
    root->setProperty("error",   juce::var(errObj));
    return juce::JSON::toString(juce::var(root), /*allOnOneLine=*/true).toStdString();
}

juce::String McpBridgeDispatcher::_requireString(const juce::var& args, const char* key)
{
    auto* o = args.getDynamicObject();
    if (!o || !o->hasProperty(key))
        throw ToolError {kInvalidParams, std::string("Missing required parameter: ") + key};
    juce::String v = o->getProperty(key).toString();
    if (v.isEmpty())
        throw ToolError {kInvalidParams, std::string("Parameter must not be empty: ") + key};
    return v;
}

juce::String McpBridgeDispatcher::_optString(const juce::var& args, const char* key,
                                             const juce::String& def)
{
    auto* o = args.getDynamicObject();
    if (!o || !o->hasProperty(key))
        return def;
    return o->getProperty(key).toString();
}

double McpBridgeDispatcher::_optDouble(const juce::var& args, const char* key, double def)
{
    auto* o = args.getDynamicObject();
    if (!o || !o->hasProperty(key))
        return def;
    return static_cast<double>(o->getProperty(key));
}

bool McpBridgeDispatcher::_optBool(const juce::var& args, const char* key, bool def)
{
    auto* o = args.getDynamicObject();
    if (!o || !o->hasProperty(key))
        return def;
    return static_cast<bool>(o->getProperty(key));
}

juce::var McpBridgeDispatcher::_serializeNotes(const std::vector<NoteEvent>& inNotes,
                                               double inStartSecs, double inEndSecs,
                                               int inMaxCount)
{
    juce::Array<juce::var> arr;
    int count = 0;
    for (const auto& n : inNotes)
    {
        if (n.endTime < inStartSecs) continue;
        if (n.startTime > inEndSecs) break; // notes are sorted by startTime
        if (count >= inMaxCount) break;

        arr.add(obj({
            {"start",     juce::var(n.startTime)},
            {"end",       juce::var(n.endTime)},
            {"pitch",     juce::var(n.pitch)},
            {"amplitude", juce::var(n.amplitude)},
            {"program",   juce::var(n.program)},
            {"is_drum",   juce::var(n.isDrum())},
        }));
        ++count;
    }
    return juce::var(arr);
}

// Instrument settings use the same state helpers and bounded, locked profile store as the UI.
juce::var McpBridgeDispatcher::_getInstrumentSettings(const juce::var& args)
{
    if (!args.isVoid()) _validateInstrumentArgs(args, {});
    const auto settings = InstrumentPresetState::getSettings(mProcessor.getValueTree());
    const auto permissions = mProcessor.getInstrumentEditPermissions();
    const bool drums = InstrumentPresetState::isDrumsOnly(mProcessor.getValueTree());
    const bool batch = !mProcessor.getBatchQueueController().currentJobId().empty();
    const auto* preset = InstrumentPreset::find(settings.presetId);
    return obj({
        {"group_ids", groupIds(InstrumentSelection::get(mProcessor.getValueTree()))},
        {"preset_id", juce::String(settings.presetId)},
        {"preset_label", preset ? juce::String(preset->label.data()) : juce::String()},
        {"profile_id", juce::String(settings.profileId)},
        {"profile_label", juce::String(settings.profileLabel)},
        {"selection_editable", permissions.selectionEditable},
        {"profile_save_editable", permissions.selectionEditable && !InstrumentSelection::get(mProcessor.getValueTree()).empty()},
        {"batch_owned", batch},
        {"selection_restriction", permissions.selectionEditable ? "" :
            (batch ? "An active batch job owns the settings. Wait for it to settle." :
                     "Selection is editable only before transcription (empty, recording or audio_loaded), with no active worker.")},
        {"range", obj({{"enabled", settings.range.enabled}, {"minimum", settings.range.minimum},
            {"maximum", settings.range.maximum}, {"inclusive", true}, {"drums_affected", false},
            {"editable", permissions.rangeEditable && !drums},
            {"bounds_editable_in_ui", permissions.rangeEditable && !drums && settings.range.enabled},
            {"restriction", drums ? "Melodic output range is unavailable for a drums-only selection." :
                (permissions.rangeEditable ? "" : (batch ? "An active batch job owns the settings. Wait for it to settle." :
                 "Range is locked while processing, paused or an inference worker is active."))}})},
    });
}

void McpBridgeDispatcher::_requireInstrumentEdit(bool range)
{
    const auto permissions = mProcessor.getInstrumentEditPermissions();
    if ((range ? permissions.rangeEditable : permissions.selectionEditable)
        && (!range || !InstrumentPresetState::isDrumsOnly(mProcessor.getValueTree()))) return;
    const auto settings = _getInstrumentSettings({});
    const auto reason = range ? settings["range"]["restriction"] : settings["selection_restriction"];
    throw ToolError {kAppError, reason.toString().toStdString(), settings};
}

juce::var McpBridgeDispatcher::_instrumentMutationResult(bool changed)
{
    return obj({{"changed", changed}, {"settings", _getInstrumentSettings({})}});
}

juce::var McpBridgeDispatcher::_listInstrumentPresets(const juce::var& args)
{
    _validateInstrumentArgs(args, {});
    juce::Array<juce::var> presets, groups;
    for (const auto& preset : InstrumentPreset::all())
        presets.add(obj({{"id", juce::String(preset.id.data())}, {"label", juce::String(preset.label.data())},
            {"group_ids", preset.group ? groupIds(std::vector{*preset.group}) : groupIds({})},
            {"resets_range", preset.id != InstrumentPreset::CUSTOM_ID}}));
    for (const auto group : msl::allInstrumentGroups())
        groups.add(obj({{"id", static_cast<int>(group)}, {"label", instrumentDisplayForGroup(group).name},
                        {"program", msl::programFor(group)}}));
    return obj({{"presets", presets}, {"groups", groups}, {"settings", _getInstrumentSettings({})}});
}

juce::var McpBridgeDispatcher::_selectInstrumentPreset(const juce::var& args)
{
    _validateInstrumentArgs(args, {"preset_id"});
    if (!args["preset_id"].isString()) throw ToolError {kInvalidParams, "preset_id must be a string."};
    const auto id = _requireString(args, "preset_id").toStdString();
    if (!InstrumentPreset::find(id)) throw ToolError {kInvalidParams, "Unknown preset_id; use list_instrument_presets."};
    _requireInstrumentEdit(false);
    auto& state = mProcessor.getValueTree();
    const auto before = InstrumentPresetState::getSettings(state);
    const auto groups = InstrumentSelection::get(state);
    if (!InstrumentPresetState::tryApplyPreset(state, id, mProcessor.getInstrumentEditPermissions()))
        throw ToolError {kAppError, "Preset selection refused; read get_instrument_settings."};
    return _instrumentMutationResult(before != InstrumentPresetState::getSettings(state) || groups != InstrumentSelection::get(state));
}

juce::var McpBridgeDispatcher::_setInstrumentGroups(const juce::var& args)
{
    _validateInstrumentArgs(args, {"group_ids"});
    const auto* ids = args["group_ids"].getArray();
    if (!ids) throw ToolError {kInvalidParams, "group_ids must be an array of integer IDs from list_instrument_presets."};
    std::vector<msl::InstrumentGroup> groups;
    for (const auto& id : *ids) {
        if ((!id.isInt() && !id.isInt64()) || static_cast<juce::int64>(id) < 0 || static_cast<juce::int64>(id) > 127)
            throw ToolError {kInvalidParams, "Each group_id must be a supported integer ID from list_instrument_presets."};
        const auto group = static_cast<msl::InstrumentGroup>(static_cast<int>(id));
        if (!InstrumentProfile::isSupportedGroup(group))
            throw ToolError {kInvalidParams, "Unknown group_id; use list_instrument_presets."};
        groups.push_back(group);
    }
    _requireInstrumentEdit(false);
    const auto before = InstrumentSelection::get(mProcessor.getValueTree());
    if (!InstrumentPresetState::trySetGroups(mProcessor.getValueTree(), groups, mProcessor.getInstrumentEditPermissions()))
        throw ToolError {kAppError, "Instrument selection refused; read get_instrument_settings."};
    return _instrumentMutationResult(before != InstrumentSelection::get(mProcessor.getValueTree()));
}

juce::var McpBridgeDispatcher::_setOutputRange(const juce::var& args)
{
    _validateInstrumentArgs(args, {"enabled", "minimum", "maximum"});
    auto range = InstrumentPresetState::getRangeSettings(mProcessor.getValueTree());
    const auto before = range;
    bool any = false;
    for (const char* key : {"enabled", "minimum", "maximum"}) {
        if (!args.hasProperty(key)) continue;
        any = true;
        const auto value = args[key];
        if (juce::String(key) == "enabled") {
            if (!value.isBool()) throw ToolError {kInvalidParams, "enabled must be a boolean."};
            range.enabled = static_cast<bool>(value);
        } else {
            if ((!value.isInt() && !value.isInt64()) || static_cast<juce::int64>(value) < 0 || static_cast<juce::int64>(value) > 127)
                throw ToolError {kInvalidParams, "minimum and maximum must be integers in 0..127."};
            if (juce::String(key) == "minimum") range.minimum = static_cast<int>(value);
            else range.maximum = static_cast<int>(value);
        }
    }
    if (!any || range.minimum > range.maximum)
        throw ToolError {kInvalidParams, "Supply enabled, minimum or maximum, with minimum <= maximum (inclusive)."};
    _requireInstrumentEdit(true);
    if (!InstrumentPresetState::tryApplyRange(mProcessor.getValueTree(), range, mProcessor.getInstrumentEditPermissions()))
        throw ToolError {kAppError, "Range edit refused; read get_instrument_settings."};
    if (before != range && mProcessor.getState() == PopulatedAudioAndMidiRegions)
        mProcessor.getTranscriptionManager()->refreshPostProcessing();
    return _instrumentMutationResult(before != range);
}

juce::var McpBridgeDispatcher::_listInstrumentProfiles(const juce::var& args)
{
    _validateInstrumentArgs(args, {});
    const auto available = InstrumentPresetState::availableProfiles(mProfileStore);
    juce::Array<juce::var> profiles;
    for (const auto& profile : available.profiles)
        profiles.add(obj({{"id", juce::String(profile.id)}, {"name", juce::String(profile.name)},
                         {"factory", profile.factory}, {"group_ids", groupIds(profile.groups)}}));
    return obj({{"profiles", profiles}, {"store_readable", available.storeReadable},
                {"store_existed", available.storeExisted}, {"store_error", available.storeError}});
}

juce::var McpBridgeDispatcher::_saveInstrumentProfile(const juce::var& args)
{
    _validateInstrumentArgs(args, {"name"});
    if (!args["name"].isString()) throw ToolError {kInvalidParams, "name must be a string."};
    const auto name = _requireString(args, "name").toStdString();
    _requireInstrumentEdit(false);
    const auto result = InstrumentPresetState::saveSelectionAsProfile(mProcessor.getValueTree(), name, mProfileStore);
    if (!result.ok) throw ToolError {kAppError, result.error.toStdString(), _getInstrumentSettings({})};
    auto effective = _instrumentMutationResult(true);
    effective.getDynamicObject()->setProperty("profile_id", juce::String(result.profileId));
    return effective;
}

juce::var McpBridgeDispatcher::_recallInstrumentProfile(const juce::var& args)
{
    _validateInstrumentArgs(args, {"profile_id"});
    if (!args["profile_id"].isString()) throw ToolError {kInvalidParams, "profile_id must be a string."};
    const auto id = _requireString(args, "profile_id").toStdString();
    _requireInstrumentEdit(false);
    const auto available = InstrumentPresetState::availableProfiles(mProfileStore);
    // Factory profiles remain available even when user storage is unreadable/locked.
    const auto* profile = InstrumentProfile::find(available.profiles, id);
    if (!profile) {
        if (!available.storeReadable) throw ToolError {kAppError, available.storeError.toStdString()};
        throw ToolError {kInvalidParams, "Unknown profile_id; refresh list_instrument_profiles."};
    }
    const auto before = InstrumentPresetState::getSettings(mProcessor.getValueTree());
    const auto groups = InstrumentSelection::get(mProcessor.getValueTree());
    if (!InstrumentPresetState::tryApplyProfile(mProcessor.getValueTree(), id, available.profiles, mProcessor.getInstrumentEditPermissions()))
        throw ToolError {kAppError, "Profile recall refused; read get_instrument_settings."};
    return _instrumentMutationResult(before != InstrumentPresetState::getSettings(mProcessor.getValueTree())
                                    || groups != InstrumentSelection::get(mProcessor.getValueTree()));
}

void McpBridgeDispatcher::_validateInstrumentArgs(const juce::var& args, std::initializer_list<const char*> allowed)
{
    const auto* object = args.getDynamicObject();
    if (!object) throw ToolError {kInvalidParams, "arguments must be an object."};
    for (const auto& property : object->getProperties()) {
        const bool known = std::any_of(allowed.begin(), allowed.end(), [&](const char* key) { return property.name == juce::Identifier(key); });
        if (!known) throw ToolError {kInvalidParams, "Unknown argument: " + property.name.toString().toStdString()};
    }
}

#endif // JUCE_STANDALONE_APPLICATION
