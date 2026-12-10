//
// TestMcpBridge.cpp – MCP bridge boundary tests.
//
// Tests MCP initialization, tool discovery, argument dispatch, error paths,
// response serialization and the IPC endpoint lifecycle. No inference is run:
// the dispatcher is exercised through a real NeuralNoteAudioProcessor with an
// injected (stub) batch adapter exactly as the integration tests do.
//

#include <JuceHeader.h>

#include <algorithm>
#include <chrono>
#include <bit>
#include <thread>
#include <tuple>
#include <memory>
#include <optional>
#include <cstdint>
#include "InstrumentPresetState.h"
#include "InstrumentSelection.h"
#include "BatchQueueController.h"
#include <sys/socket.h>
#include <sys/un.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>
#include <string>
#include <vector>

#include "PluginProcessor.h"
#include "McpIpcEndpoint.h"
#include "McpBridgeDispatcher.h"
#include "NNFileUtils.h"
#include "ComputeDevices.h"
#include <cstdlib>
#include <stdexcept>

// ─── Test utilities ────────────────────────────────────────────────────────

static int gPassed = 0;
static int gFailed = 0;

static void checkTrue(bool condition, const char* testName, const char* detail = "")
{
    if (condition) {
        ++gPassed;
        std::fprintf(stderr, "  PASS: %s\n", testName);
    } else {
        ++gFailed;
        std::fprintf(stderr, "  FAIL: %s  %s\n", testName, detail);
    }
}

static juce::var parseOrNull(const std::string& json)
{
    juce::var root;
    auto r = juce::JSON::parse(juce::String(json), root);
    if (r.failed()) return juce::var();
    return root;
}

static juce::var getResult(const std::string& responseJson)
{
    auto root = parseOrNull(responseJson);
    auto* obj = root.getDynamicObject();
    if (!obj) return juce::var();
    return obj->getProperty("result");
}

static juce::var getError(const std::string& responseJson)
{
    auto root = parseOrNull(responseJson);
    auto* obj = root.getDynamicObject();
    if (!obj) return juce::var();
    return obj->getProperty("error");
}

static bool hasErrorCode(const std::string& responseJson, int code)
{
    auto err = getError(responseJson);
    auto* errObj = err.getDynamicObject();
    if (!errObj) return false;
    return static_cast<int>(errObj->getProperty("code")) == code;
}

static bool hasResultField(const std::string& responseJson, const char* field)
{
    auto result = getResult(responseJson);
    auto* obj = result.getDynamicObject();
    return obj && obj->hasProperty(field);
}

// ─── Test groups ──────────────────────────────────────────────────────────

// ── 1. Serialization / JSON-RPC boundary ──────────────────────────────────

static void testSerialization()
{
    std::fprintf(stderr, "\n=== Serialization ===\n");
    NeuralNoteAudioProcessor proc;
    McpBridgeDispatcher dispatcher(proc);

    // 1a. Parse error: malformed JSON
    {
        std::string resp = dispatcher.dispatch("not-json{{{");
        checkTrue(hasErrorCode(resp, -32700), "parse_error malformed input");
    }

    // 1b. Invalid request: not an object
    {
        std::string resp = dispatcher.dispatch("[1,2,3]");
        checkTrue(hasErrorCode(resp, -32600), "invalid_request array input");
    }

    // 1c. Missing method
    {
        std::string resp = dispatcher.dispatch(R"({"jsonrpc":"2.0","id":1})");
        checkTrue(hasErrorCode(resp, -32600), "invalid_request missing method");
    }

    // 1d. Unknown method
    {
        std::string resp = dispatcher.dispatch(R"({"jsonrpc":"2.0","id":1,"method":"unknown_method"})");
        checkTrue(hasErrorCode(resp, -32601), "method_not_found unknown method");
    }

    // 1e. Known method tools/call, unknown tool name
    {
        std::string resp = dispatcher.dispatch(R"({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"does_not_exist","arguments":{}}})");
        checkTrue(hasErrorCode(resp, -32601), "method_not_found unknown tool");
    }

    // 1f. ID is echoed back in responses
    {
        std::string req = R"({"jsonrpc":"2.0","id":42,"method":"tools/call","params":{"name":"get_status","arguments":{}}})";
        auto root = parseOrNull(dispatcher.dispatch(req));
        auto* obj = root.getDynamicObject();
        bool idOk = obj && static_cast<int>(obj->getProperty("id")) == 42;
        checkTrue(idOk, "id_echoed id=42 reflected");
    }

    // 1g. Null ID is accepted
    {
        std::string req = R"({"jsonrpc":"2.0","id":null,"method":"tools/call","params":{"name":"get_status","arguments":{}}})";
        auto root = parseOrNull(dispatcher.dispatch(req));
        checkTrue(root.getDynamicObject() != nullptr, "null_id accepted");
    }
}

// ── 2. Tool discovery (initialize) ────────────────────────────────────────

static void testToolDiscovery()
{
    std::fprintf(stderr, "\n=== Tool discovery ===\n");
    NeuralNoteAudioProcessor proc;
    McpBridgeDispatcher dispatcher(proc);

    // 2a. initialize returns capabilities.tools
    {
        std::string resp = dispatcher.dispatch(R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})");
        auto result = getResult(resp);
        auto* obj   = result.getDynamicObject();
        bool hasCap = obj && obj->hasProperty("capabilities");
        checkTrue(hasCap, "initialize has capabilities");
        if (hasCap)
        {
            auto* caps = obj->getProperty("capabilities").getDynamicObject();
            checkTrue(caps && caps->hasProperty("tools"), "capabilities.tools exists");
        }
    }

    // 2b. tools/list also works
    {
        std::string resp = dispatcher.dispatch(R"({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}})");
        auto result = getResult(resp);
        auto* obj   = result.getDynamicObject();
        checkTrue(obj && obj->hasProperty("protocolVersion"), "tools/list protocolVersion");
    }

    // 2c. Exact tool set (reject missing and extra entries)
    {
        juce::var id = 3;
        std::string resp = dispatcher.makeInitializeResponse(id);
        auto result = getResult(resp);
        auto* obj   = result.getDynamicObject();
        auto* caps  = obj ? obj->getProperty("capabilities").getDynamicObject() : nullptr;
        auto* tools = caps ? caps->getProperty("tools").getDynamicObject() : nullptr;

        const char* toolNames[] = {
            "get_status", "list_profiles", "list_runtime_options",
            "get_instrument_settings", "list_instrument_presets", "select_instrument_preset",
            "set_instrument_groups", "set_output_range", "list_instrument_profiles",
            "save_instrument_profile", "recall_instrument_profile",
            "load_audio", "start_transcription", "control_transcription",
            "get_notes", "export_midi",
            "prepare_region_retry", "prepare_timing_refinement", "prepare_dynamics",
            "get_candidate", "accept_candidate", "reject_candidate", "undo_last_correction",
            "get_batch_queue", "add_batch_job", "update_batch_job", "remove_batch_job", "control_batch",
        };
        bool allPresent = tools && tools->getProperties().size() == static_cast<int>(std::size(toolNames));
        if (tools)
        {
            for (const char* name : toolNames)
            {
                if (!tools->hasProperty(name))
                {
                    std::fprintf(stderr, "    MISSING tool: %s\n", name);
                    allPresent = false;
                }
            }
        }
        else { allPresent = false; }
        checkTrue(allPresent, "complete_expected_tool_set");
    }
}

// ── 3. Dispatch: status + list tools ──────────────────────────────────────

static void testStatusAndListTools()
{
    std::fprintf(stderr, "\n=== Status / list tools ===\n");
    NeuralNoteAudioProcessor proc;
    McpBridgeDispatcher dispatcher(proc);

    // 3a. get_status returns state=empty on a fresh processor
    {
        std::string resp = dispatcher.dispatch(R"({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"get_status","arguments":{}}})");
        auto result = getResult(resp);
        auto* obj   = result.getDynamicObject();
        bool stateEmpty = obj && obj->getProperty("state").toString() == "empty";
        checkTrue(stateEmpty, "get_status fresh state=empty");
        checkTrue(obj && obj->hasProperty("source_path"),        "get_status has source_path");
        checkTrue(obj && obj->hasProperty("correction_state"),   "get_status has correction_state");
        checkTrue(obj && obj->hasProperty("batch_dispatch"),     "get_status has batch_dispatch");
    }

    // 3b. list_profiles returns at least one profile
    {
        std::string resp = dispatcher.dispatch(R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"list_profiles","arguments":{}}})");
        auto result = getResult(resp);
        auto* arr   = result.getArray();
        checkTrue(arr && arr->size() >= 1, "list_profiles non-empty");
        if (arr && arr->size() > 0)
        {
            auto first = (*arr)[0].getDynamicObject();
            checkTrue(first && first->hasProperty("id"), "list_profiles first entry has id");
        }
    }

    // 3c. list_runtime_options has models and devices
    {
        std::string resp = dispatcher.dispatch(R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"list_runtime_options","arguments":{}}})");
        checkTrue(hasResultField(resp, "models"),  "list_runtime_options has models");
        checkTrue(hasResultField(resp, "devices"), "list_runtime_options has devices");
    }
}

// ── 4. Error propagation from app guards ──────────────────────────────────

static void testAppGuardErrors()
{
    std::fprintf(stderr, "\n=== App guard errors ===\n");
    NeuralNoteAudioProcessor proc;
    McpBridgeDispatcher dispatcher(proc);

    // 4a. load_audio without a file → app error (file not found)
    {
        std::string resp = dispatcher.dispatch(R"({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"load_audio","arguments":{"path":"/nonexistent/path.wav"}}})");
        checkTrue(!getError(resp).isVoid(), "load_audio nonexistent file → error");
    }

    // 4b. start_transcription in empty state → app error
    {
        std::string resp = dispatcher.dispatch(R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"start_transcription","arguments":{}}})");
        checkTrue(!getError(resp).isVoid(), "start_transcription empty state → error");
    }

    // 4c. get_notes with no transcription → app error
    {
        std::string resp = dispatcher.dispatch(R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"get_notes","arguments":{}}})");
        checkTrue(!getError(resp).isVoid(), "get_notes no transcription → error");
    }

    // 4d. export_midi with no transcription → app error
    {
        std::string resp = dispatcher.dispatch(R"({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"export_midi","arguments":{"path":"/tmp/test.mid"}}})");
        checkTrue(!getError(resp).isVoid(), "export_midi no transcription → error");
    }

    // 4e. load_audio with replace=false, nothing loaded – fine (audio not loaded, replace flag irrelevant)
    //     The important case: replace=false with audio already loaded should be an error.
    //     We can't load here without a real file, so just verify missing required arg gives -32602.
    {
        std::string resp = dispatcher.dispatch(R"({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"load_audio","arguments":{}}})");
        checkTrue(hasErrorCode(resp, -32602), "load_audio missing path → -32602");
    }

    // 4f. control_transcription unknown action → -32602
    {
        std::string resp = dispatcher.dispatch(R"({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"control_transcription","arguments":{"action":"explode"}}})");
        checkTrue(hasErrorCode(resp, -32602), "control_transcription bad action → -32602");
    }

    // 4g. prepare_region_retry inverted interval → -32602
    {
        std::string resp = dispatcher.dispatch(R"({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"prepare_region_retry","arguments":{"start_secs":10.0,"end_secs":5.0}}})");
        checkTrue(hasErrorCode(resp, -32602), "prepare_region_retry inverted interval → -32602");
    }

    // 4h. get_candidate in idle state → -32000
    {
        std::string resp = dispatcher.dispatch(R"({"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"get_candidate","arguments":{}}})");
        checkTrue(!getError(resp).isVoid(), "get_candidate idle state → error");
    }

    // 4i. accept_candidate in idle state → -32000
    {
        std::string resp = dispatcher.dispatch(R"({"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"accept_candidate","arguments":{}}})");
        checkTrue(!getError(resp).isVoid(), "accept_candidate idle state → error");
    }

    // 4j. undo_last_correction when nothing to undo → error
    {
        std::string resp = dispatcher.dispatch(R"({"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"undo_last_correction","arguments":{}}})");
        checkTrue(!getError(resp).isVoid(), "undo_last_correction nothing to undo → error");
    }

    // 4k. control_batch unknown action → -32602
    {
        std::string resp = dispatcher.dispatch(R"({"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"control_batch","arguments":{"action":"fly"}}})");
        checkTrue(hasErrorCode(resp, -32602), "control_batch unknown action → -32602");
    }

    // 4l. export_midi missing path → -32602
    {
        std::string resp = dispatcher.dispatch(R"({"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"export_midi","arguments":{}}})");
        checkTrue(!getError(resp).isVoid(), "export_midi missing path → error");
    }
}

// ── 5. Batch queue operations ─────────────────────────────────────────────

static void testBatchQueue()
{
    std::fprintf(stderr, "\n=== Batch queue ===\n");
    NeuralNoteAudioProcessor proc;
    McpBridgeDispatcher dispatcher(proc);

    // 5a. get_batch_queue on empty queue
    {
        std::string resp = dispatcher.dispatch(R"({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"get_batch_queue","arguments":{}}})");
        checkTrue(hasResultField(resp, "jobs"),     "get_batch_queue has jobs");
        checkTrue(hasResultField(resp, "dispatch"), "get_batch_queue has dispatch");
    }

    // 5b. add_batch_job with nonexistent source → error
    {
        std::string resp = dispatcher.dispatch(R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"add_batch_job","arguments":{"source_path":"/no/such.wav","output_dir":"/tmp"}}})");
        checkTrue(!getError(resp).isVoid(), "add_batch_job nonexistent source → error");
    }

    // 5c. remove_batch_job unknown id → error
    {
        std::string resp = dispatcher.dispatch(R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"remove_batch_job","arguments":{"job_id":"no-such-id"}}})");
        checkTrue(!getError(resp).isVoid(), "remove_batch_job unknown id → error");
    }

    // 5d. control_batch start/pause round-trip
    {
        auto startResp = dispatcher.dispatch(R"({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"control_batch","arguments":{"action":"start"}}})");
        checkTrue(!getError(startResp).isVoid() == false, "control_batch start ok");
        auto pauseResp = dispatcher.dispatch(R"({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"control_batch","arguments":{"action":"pause"}}})");
        checkTrue(!getError(pauseResp).isVoid() == false, "control_batch pause ok");
    }
}

// Test-only access installs raw notes directly, never a saved session or inference result.
struct McpSettingsTestAccess
{
    static void populate(NeuralNoteAudioProcessor& p, std::vector<NoteEvent> notes) {
        auto& m = *p.getTranscriptionManager();
        m.mRawNotes = std::move(notes);
        p.setStateToPopulatedAudioAndMidiRegions();
        m.refreshPostProcessing();
        m.mRetryHistory.reset(m.mRawNotes);
    }
    static void populate(NeuralNoteAudioProcessor& p) {
        std::vector<NoteEvent> notes;
        for (auto [pitch, program, start, amplitude] : std::vector<std::tuple<int,int,double,float>>{
                 {40,33,0.75,0.3f}, {60,0,1.25,0.5f}, {72,27,2.0,0.8f}, {38,128,2.5,0.65f}}) {
            NoteEvent n; n.pitch=pitch; n.program=program; n.startTime=start;
            n.endTime=start+0.25; n.amplitude=amplitude; notes.push_back(n);
        }
        populate(p, std::move(notes));
    }
    static std::vector<NoteEvent> raw(NeuralNoteAudioProcessor& p) { return p.getTranscriptionManager()->mRawNotes; }
    static std::uint64_t retryRevision(NeuralNoteAudioProcessor& p) {
        return p.getTranscriptionManager()->mRetryHistory.getRevision();
    }
    static void retryOperation(NeuralNoteAudioProcessor& p, TranscriptionManager::RetryOperation op) {
        p.getTranscriptionManager()->mRetryOperation = op;
    }
    static void batchOwned(NeuralNoteAudioProcessor& p, bool owned) {
        auto& q = p.getBatchQueueController();
        q.stopTimer();
        if (owned) { q.mActive.emplace(); q.mActive->jobId="fixture-active"; }
        else q.mActive.reset();
    }
};

// Narrow test seam at the dispatcher's production manager-call boundary. It records the validated
// request without starting a worker; production leaves the override empty.
struct McpBridgeTestAccess
{
    using RetryStartOverride = McpBridgeDispatcher::RetryStartOverride;

    static void setRetryStartOverride(McpBridgeDispatcher& inDispatcher, RetryStartOverride inOverride) {
        inDispatcher.mRetryStartOverride = std::move(inOverride);
    }
};

static std::string call(McpBridgeDispatcher& d, const char* name, const juce::String& args = "{}")
{
    return d.dispatch(("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\""
                       + juce::String(name) + "\",\"arguments\":" + args + "}}").toStdString());
}

static void testInstrumentTools()
{
    const auto dir = juce::File::getSpecialLocation(juce::File::tempDirectory).getNonexistentChildFile("nn_settings", "");
    dir.createDirectory();
    {
        NeuralNoteAudioProcessor p;
        McpBridgeDispatcher d(p, dir.getChildFile("profiles.json"));
        auto settings = getResult(call(d,"get_instrument_settings"));
        checkTrue(settings["preset_id"].toString()=="automatic" && bool(settings["selection_editable"]), "settings report Automatic and editable selection");
        checkTrue(bool(settings["range"]["inclusive"]) && !bool(settings["range"]["drums_affected"]), "range contract inclusive and melodic only");
        auto catalog=getResult(call(d,"list_instrument_presets"));
        checkTrue(catalog["presets"].size()==int(InstrumentPreset::all().size()) && catalog["groups"].size()==int(msl::allInstrumentGroups().size()), "real preset and group catalogs");
        checkTrue(hasErrorCode(call(d,"select_instrument_preset",R"({"preset_id":"missing"})"),-32602), "unknown preset rejected");
        checkTrue(hasErrorCode(call(d,"save_instrument_profile",R"({"name":"empty"})"),-32000), "Automatic cannot be saved as profile");
        checkTrue(hasErrorCode(call(d,"select_instrument_preset",R"({"preset_id":true})"),-32602), "native rejects non-string preset ID");
        checkTrue(hasErrorCode(call(d,"save_instrument_profile",R"({"name":42})"),-32602), "native rejects non-string profile name");
        checkTrue(hasErrorCode(call(d,"recall_instrument_profile",R"({"profile_id":42})"),-32602), "native rejects non-string profile ID");
        checkTrue(hasErrorCode(call(d,"set_output_range",R"({"enabled":true,"typo":40})"),-32602), "native rejects unknown range arguments");
        auto selected=getResult(call(d,"select_instrument_preset",R"({"preset_id":"electric_bass"})"));
        checkTrue(bool(selected["changed"]) && selected["settings"]["group_ids"][0]==juce::var(8), "preset uses canonical group and returns effective state");
        checkTrue(!bool(getResult(call(d,"select_instrument_preset",R"({"preset_id":"electric_bass"})"))["changed"]), "same preset is successful unchanged");
        const auto before=InstrumentPresetState::getSettings(p.getValueTree());
        for (const char* args : {R"({"minimum":-1})",R"({"maximum":128})",R"({"minimum":65,"maximum":64})",R"({"minimum":true})",R"({"minimum":"40"})",R"({"minimum":40.5})",R"({"minimum":4294967296})",R"({"enabled":1})",R"({})"})
            checkTrue(hasErrorCode(call(d,"set_output_range",args),-32602), "invalid range/type rejected");
        checkTrue(InstrumentPresetState::getSettings(p.getValueTree())==before, "invalid ranges leave settings untouched");
        checkTrue(bool(getResult(call(d,"set_output_range",R"({"enabled":true,"minimum":40,"maximum":72})"))["changed"]), "range enable and bounds applied atomically");
        checkTrue(!bool(getResult(call(d,"set_output_range",R"({"enabled":true})"))["changed"]), "range no-op distinguished from refusal");
        checkTrue(getError(call(d,"set_output_range",R"({"minimum":0,"maximum":127})")).isVoid(), "MIDI 0 and 127 accepted");
        call(d,"set_output_range",R"({"minimum":40,"maximum":72})");
        for (const char* args : {R"({"group_ids":[34]})",R"({"group_ids":[true]})",R"({"group_ids":[5.5]})",R"({"group_ids":"5"})"})
            checkTrue(hasErrorCode(call(d,"set_instrument_groups",args),-32602), "invalid group/type rejected");
        auto groups=getResult(call(d,"set_instrument_groups",R"({"group_ids":[36,8,5]})"));
        checkTrue(groups["settings"]["group_ids"][0]==juce::var(5) && bool(groups["settings"]["range"]["enabled"]), "manual groups canonicalized without changing range");
        auto saved=getResult(call(d,"save_instrument_profile",R"({"name":"  Bridge   band  "})"));
        const auto id=saved["profile_id"].toString();
        checkTrue(id.startsWith("user_") && saved["settings"]["profile_label"].toString()=="Bridge band", "save normalizes label and returns stable user identity");
        checkTrue(hasErrorCode(call(d,"save_instrument_profile",R"({"name":"   "})"),-32000), "blank profile name refused");
        auto profiles=getResult(call(d,"list_instrument_profiles"));
        checkTrue(bool(profiles["store_readable"]) && profiles["profiles"].size()==int(InstrumentProfile::factoryProfiles().size()+1), "real factory and isolated user profile catalog");
        call(d,"select_instrument_preset",R"({"preset_id":"acoustic_piano"})");
        checkTrue(!InstrumentPresetState::getRangeSettings(p.getValueTree()).enabled, "preset resets existing range");
        call(d,"set_output_range",R"({"enabled":true,"minimum":60,"maximum":60})");
        auto recalled=getResult(call(d,"recall_instrument_profile","{\"profile_id\":\""+id+"\"}"));
        checkTrue(bool(recalled["changed"]) && recalled["settings"]["range"]["minimum"]==juce::var(60) && recalled["settings"]["range"]["maximum"]==juce::var(60), "recall preserves enabled singleton inclusive range");
        checkTrue(!bool(getResult(call(d,"recall_instrument_profile","{\"profile_id\":\""+id+"\"}"))["changed"]), "same profile is successful unchanged");
        checkTrue(hasErrorCode(call(d,"recall_instrument_profile",R"({"profile_id":"user_missing"})"),-32602), "unknown profile ID rejected");
        call(d,"set_instrument_groups",R"({"group_ids":[8]})");
        checkTrue(InstrumentPresetState::getSettings(p.getValueTree()).profileId.empty(), "manual group change clears profile identity");
        call(d,"select_instrument_preset",R"({"preset_id":"drums"})");
        checkTrue(!bool(getResult(call(d,"get_instrument_settings"))["range"]["editable"]) && hasErrorCode(call(d,"set_output_range",R"({"enabled":false})"),-32000), "drums-only range refuses even a requested no-op");
        call(d,"set_instrument_groups",R"({"group_ids":[]})");
        checkTrue(InstrumentSelection::get(p.getValueTree()).empty(), "empty manual groups select Automatic");
        // A readable identity is only updated after the locked store write succeeds.
        call(d,"select_instrument_preset",R"({"preset_id":"electric_bass"})");
        const auto failureBefore=InstrumentPresetState::getSettings(p.getValueTree());
        dir.getChildFile("blocked").replaceWithText("file instead of folder");
        McpBridgeDispatcher bad(p,dir.getChildFile("blocked/profiles.json"));
        const auto failed=call(bad,"save_instrument_profile",R"({"name":"must fail"})");
        checkTrue(hasErrorCode(failed,-32000) && getError(failed)["message"].toString().contains("lock"), "store lock failure actionable");
        checkTrue(InstrumentPresetState::getSettings(p.getValueTree())==failureBefore, "store failure leaves active identity untouched");
        const auto directoryStore=dir.getChildFile("directory-store");
        directoryStore.createDirectory();
        McpBridgeDispatcher writeFailure(p,directoryStore);
        const auto writeFailed=call(writeFailure,"save_instrument_profile",R"({"name":"must not write"})");
        checkTrue(hasErrorCode(writeFailed,-32000) && getError(writeFailed)["message"].toString().contains("write"), "profile write failure surfaced separately from lock failure");
        checkTrue(InstrumentPresetState::getSettings(p.getValueTree())==failureBefore, "write failure preserves effective identity and range");
        auto partial=getResult(call(bad,"list_instrument_profiles"));
        checkTrue(!bool(partial["store_readable"]) && partial["store_error"].toString().isNotEmpty() && partial["profiles"].size()==int(InstrumentProfile::factoryProfiles().size()), "failed store lists factory catalog with explicit error");
        checkTrue(hasErrorCode(call(bad,"recall_instrument_profile",R"({"profile_id":"user_1"})"),-32000), "unreadable store recall reports store error rather than missing ID");
        auto factoryId=InstrumentProfile::factoryProfiles()[0].id;
        checkTrue(getError(call(bad,"recall_instrument_profile","{\"profile_id\":\""+juce::String(factoryId)+"\"}")).isVoid(), "factory recall survives unavailable user store");
        dir.getChildFile("profiles.json").replaceWithText("corrupt");
        checkTrue(!bool(getResult(call(d,"list_instrument_profiles"))["store_readable"]), "corrupt profile store reported");
        checkTrue(getError(call(d,"save_instrument_profile",R"({"name":"after corrupt"})")).isVoid() && dir.getChildFile("profiles.json.corrupt").loadFileAsString()=="corrupt", "explicit save preserves corrupt store backup");
        // State restrictions apply to every mutation, even if the requested value is already set.
        for (int mode=0;mode<4;++mode) {
            if(mode==0) p.setStateToProcessing();
            if(mode==1) p.setStateToPaused();
            if(mode==2) p.setStateToPopulatedAudioAndMidiRegions();
            if(mode==3) {p.setStateToAudioLoaded();McpSettingsTestAccess::batchOwned(p,true);}
            for (auto [name,args] : std::vector<std::pair<const char*,const char*>>{
                {"select_instrument_preset",R"({"preset_id":"electric_bass"})"},
                {"set_instrument_groups",R"({"group_ids":[8]})"},
                {"save_instrument_profile",R"({"name":"locked"})"},
                {"recall_instrument_profile",R"({"profile_id":"user_1"})"}})
                checkTrue(hasErrorCode(call(d,name,args),-32000), "selection mutation guarded in locked state");
            if(mode!=2) checkTrue(hasErrorCode(call(d,"set_output_range",R"({"enabled":false})"),-32000), "range mutation guarded while processing/paused/batch-owned");
            if(mode==3) McpSettingsTestAccess::batchOwned(p,false);
        }
        p.setStateToAudioLoaded();
        call(d,"set_output_range",R"({"enabled":false})");
        McpSettingsTestAccess::populate(p);
        auto raw=McpSettingsTestAccess::raw(p);
        const auto initial=getResult(call(d,"get_notes"));
        checkTrue(int(initial["total_count"])==4, "fixture notes installed without inference/session restore");
        const auto baseline=dir.getChildFile("baseline.mid");
        const auto filtered=dir.getChildFile("filtered.mid");
        const auto recovered=dir.getChildFile("recovered.mid");
        auto exportTo=[&](const juce::File& f) { return getError(call(d,"export_midi","{\"path\":\""+f.getFullPathName()+"\"}")).isVoid(); };
        checkTrue(exportTo(baseline), "baseline export through real dispatcher/writer");
        call(d,"set_output_range",R"({"enabled":true,"minimum":60,"maximum":60})");
        auto notes=getResult(call(d,"get_notes"));
        checkTrue(int(notes["total_count"])==2, "finished range refresh updates inspection immediately, retaining drums");
        checkTrue(exportTo(filtered) && filtered.getSize()<baseline.getSize(), "range filters MIDI export");
        call(d,"set_output_range",R"({"enabled":false})");
        checkTrue(juce::JSON::toString(getResult(call(d,"get_notes")))==juce::JSON::toString(initial), "range disable recovers pitches timing grouping and amplitudes exactly");
        juce::MemoryBlock baseBytes, recoveredBytes;
        const bool recoveredOk=exportTo(recovered);
        baseline.loadFileAsData(baseBytes); recovered.loadFileAsData(recoveredBytes);
        checkTrue(recoveredOk && baseBytes==recoveredBytes, "MIDI recovery byte-identical including timing velocities and track grouping");
        auto rawAfter=McpSettingsTestAccess::raw(p);
        // Bit equality is intentional: filtering must not rewrite any raw numeric value.
        auto sameBits = [](double a, double b) {
            return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
        };
        bool identical = raw.size() == rawAfter.size();
        for (size_t i = 0; i < raw.size() && identical; ++i) {
            identical = raw[i].pitch == rawAfter[i].pitch && raw[i].program == rawAfter[i].program
                && sameBits(raw[i].startTime, rawAfter[i].startTime)
                && sameBits(raw[i].endTime, rawAfter[i].endTime)
                && sameBits(raw[i].amplitude, rawAfter[i].amplitude);
        }
        checkTrue(identical,"raw notes never changed by output filtering");
    }
    dir.deleteRecursively();
}

// ── 6. Endpoint creation and shutdown ─────────────────────────────────────

static void testEndpointLifecycle()
{
    std::fprintf(stderr, "\n=== Endpoint lifecycle ===\n");
    NeuralNoteAudioProcessor proc;
    auto endpoint = std::make_unique<McpIpcEndpoint>(proc,
        juce::File::getSpecialLocation(juce::File::tempDirectory)
            .getNonexistentChildFile("nn_mcp_test", ".sock").getFullPathName().toStdString());

    // 6a. Not enabled on creation
    checkTrue(!endpoint->isEnabled(), "endpoint_not_enabled_on_creation");

    // 6b. Socket path empty before enable
    McpIpcEndpoint defaultEndpoint(proc);
    checkTrue(defaultEndpoint.socketPath().empty(), "default_socket_path_empty_before_enable");

    // 6c. enable() opens the socket
    bool enabled = endpoint->enable();
    checkTrue(enabled, "endpoint_enable_succeeds");
    if (enabled)
    {
        checkTrue(endpoint->isEnabled(), "endpoint_is_enabled_after_enable");
        checkTrue(!endpoint->socketPath().empty(), "socket_path_set_after_enable");

        // 6d. Socket file exists on disk
        juce::File sockFile(juce::String(endpoint->socketPath()));
        checkTrue(sockFile.exists(), "socket_file_exists_on_disk");
    }

    // 6e. shutdown cleans up
    endpoint->shutdown();
    checkTrue(!endpoint->isEnabled(), "endpoint_not_enabled_after_shutdown");

    // 6f. Socket file removed after shutdown
    if (enabled)
    {
        juce::File sockFile(juce::String(endpoint->socketPath()));
        checkTrue(!sockFile.exists(), "socket_file_removed_after_shutdown");
    }
}

// ── 7. enableMcpBridge wires dispatcher through processor ─────────────────

static void testProcessorBridgeWiring()
{
    std::fprintf(stderr, "\n=== Processor bridge wiring ===\n");

    NeuralNoteAudioProcessor proc;

    // 7a. enableMcpBridge returns true
    bool ok = proc.enableMcpBridge();
    checkTrue(ok, "enableMcpBridge returns true");

    if (ok)
    {
        checkTrue(proc.getMcpEndpoint()->socketPath()
                      == NNFileUtils::getNeuralNoteDirectory().getChildFile("mcp_bridge.sock").getFullPathName().toStdString(),
                  "processor endpoint uses private test storage");
        // 7b. Second call is a no-op, still true
        bool ok2 = proc.enableMcpBridge();
        checkTrue(ok2, "enableMcpBridge second call is no-op");

        // 7c. Endpoint is accessible via getMcpEndpoint
        checkTrue(proc.getMcpEndpoint() != nullptr, "getMcpEndpoint non-null");
        checkTrue(proc.getMcpEndpoint()->isEnabled(), "getMcpEndpoint is enabled");

        {
            NeuralNoteAudioProcessor contender;
            checkTrue(!contender.enableMcpBridge(), "second processor refuses occupied private endpoint");
        }
        checkTrue(proc.getMcpEndpoint()->isEnabled()
                      && juce::File(juce::String(proc.getMcpEndpoint()->socketPath())).exists(),
                  "failed contender teardown preserves original endpoint");

        proc.getMcpEndpoint()->shutdown();
        checkTrue(!juce::File(juce::String(proc.getMcpEndpoint()->socketPath())).exists(),
                  "processor shutdown removes only private endpoint");
    }
}

// Focused endpoint tests use socketpair and short per-instance deadlines. The
// production defaults remain 60 seconds. No app, model or shared socket needed.
struct McpEndpointTestAccess
{
    static void setup(McpIpcEndpoint& e, int fd)
    {
        e.mAlive = std::make_shared<std::atomic<bool>>(true);
        e.mShutdown = false;
        e.mEnabled = true;
        e.mClientFd = fd;
        e.mGeneration = 1;
        ::pipe(e.mWakePipe);
        for (int f : {fd, e.mWakePipe[0], e.mWakePipe[1]})
            ::fcntl(f, F_SETFL, ::fcntl(f, F_GETFL, 0) | O_NONBLOCK);
        e.mReadDeadlineMs = 200;
        e.mWriteDeadlineMs = 150;
    }
    static void run(McpIpcEndpoint& e, int fd, std::atomic<bool>& done)
    {
        e.mIoThread = std::thread([&e, fd, &done] {
            e._serviceClient(fd);
            done = true;
        });
    }
    static bool pending(McpIpcEndpoint& e)
    {
        std::lock_guard<std::mutex> lock(e.mOutboxMutex);
        return !e.mOutbox.empty();
    }
    static bool resumeKeepsDeadline(McpIpcEndpoint& e, int fd, int peer)
    {
        const auto deadline = e.mWriteDeadline;
        if (!e._flushOutbox(fd)) return false;
        char bytes[4096];
        if (::recv(peer, bytes, sizeof(bytes), 0) <= 0) return false;
        return e._flushOutbox(fd) && e.mWriteDeadline == deadline && pending(e);
    }
    static void queue(McpIpcEndpoint& e) { e._dispatchRequest("queued"); }
    static void disconnect(McpIpcEndpoint& e) { ++e.mGeneration; }
};

static bool waitUntil(const std::function<bool()>& predicate, int ms = 1500)
{
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (!predicate() && std::chrono::steady_clock::now() < end)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    return predicate();
}

static void pumpCallbacks()
{
    juce::MessageManager::getInstance()->runDispatchLoopUntil(30);
}

// ── 8. Correction diagnostics ──────────────────────────────────────────────

struct RetryRunnerHarness
{
    std::atomic<bool> started {false};
    std::atomic<bool> release {false};
    bool ignoreCancel = false;
    RegionRetryController::RunStatus status = RegionRetryController::RunStatus::Succeeded;
    std::string error;
    std::vector<NoteEvent> notes;

    RegionRetryController::Runner makeRunner()
    {
        return [this](const RegionRetry::CropPlan&,
                      const InstrumentPresetSettings::Settings&,
                      const std::vector<msl::InstrumentGroup>&,
                      const std::atomic<bool>& cancel,
                      std::vector<NoteEvent>& outNotes,
                      std::string& outError) {
            started.store(true);

            while (!release.load() && !cancel.load())
                juce::Thread::sleep(2);

            if (!ignoreCancel && cancel.load())
                return RegionRetryController::RunStatus::Cancelled;

            outNotes = notes;
            outError = error;
            return status;
        };
    }
};

static RegionRetry::CropPlan deterministicRetryCrop()
{
    RegionRetry::CropPlan crop;
    crop.valid = true;
    crop.selection = {0.0, 1.0};
    crop.requestedContext = {0.0, 1.0};
    crop.effectiveContext = {0.0, 1.0};
    crop.firstSample = 0;
    crop.lastSampleExclusive = 48000;
    crop.numSamples = 48000;
    crop.sampleRate = 48000.0;
    crop.originSeconds = 0.0;
    return crop;
}

static juce::var retryErrorData(const std::string& response)
{
    auto error = getError(response);
    auto* errorObj = error.getDynamicObject();
    return errorObj ? errorObj->getProperty("data") : juce::var();
}

static bool sameNoteValues(const std::vector<NoteEvent>& inA, const std::vector<NoteEvent>& inB)
{
    if (inA.size() != inB.size())
        return false;

    for (std::size_t i = 0; i < inA.size(); ++i)
    {
        if (inA[i].pitch != inB[i].pitch || inA[i].program != inB[i].program
            || std::bit_cast<std::uint64_t>(inA[i].startTime) != std::bit_cast<std::uint64_t>(inB[i].startTime)
            || std::bit_cast<std::uint64_t>(inA[i].endTime) != std::bit_cast<std::uint64_t>(inB[i].endTime)
            || std::bit_cast<std::uint64_t>(inA[i].amplitude) != std::bit_cast<std::uint64_t>(inB[i].amplitude))
            return false;
    }

    return true;
}

static bool sameNoteFields(const NoteEvent& inA, const NoteEvent& inB)
{
    return inA.pitch == inB.pitch && inA.program == inB.program
           && std::bit_cast<std::uint64_t>(inA.startTime) == std::bit_cast<std::uint64_t>(inB.startTime)
           && std::bit_cast<std::uint64_t>(inA.endTime) == std::bit_cast<std::uint64_t>(inB.endTime)
           && std::bit_cast<std::uint64_t>(inA.amplitude) == std::bit_cast<std::uint64_t>(inB.amplitude);
}

static const NoteEvent* findNote(const std::vector<NoteEvent>& inNotes, int inPitch, int inProgram)
{
    for (const NoteEvent& note: inNotes)
        if (note.pitch == inPitch && note.program == inProgram)
            return &note;
    return nullptr;
}

static NoteEvent scopedFixtureNote(double inStart, double inEnd, int inPitch, int inProgram, float inAmplitude)
{
    NoteEvent note;
    note.startTime = inStart;
    note.endTime = inEnd;
    note.pitch = inPitch;
    note.program = inProgram;
    note.amplitude = inAmplitude;
    return note;
}

static juce::File writeScopedRetryWav(const juce::String& inName)
{
    constexpr double sample_rate = 16000.0;
    constexpr double seconds = 4.0;

    const juce::File file =
        juce::File::getSpecialLocation(juce::File::tempDirectory).getChildFile(inName);
    file.deleteFile();

    std::vector<float> samples(static_cast<std::size_t>(std::llround(sample_rate * seconds)), 0.0f);
    for (std::size_t i = static_cast<std::size_t>(std::llround(sample_rate * 0.5)); i < samples.size(); ++i)
        samples[i] = 0.4f;

    juce::WavAudioFormat format;
    std::unique_ptr<juce::OutputStream> stream = std::make_unique<juce::FileOutputStream>(file);
    auto writer = format.createWriterFor(stream,
                                         juce::AudioFormatWriterOptions()
                                             .withSampleRate(sample_rate)
                                             .withNumChannels(1)
                                             .withBitsPerSample(16));
    if (writer == nullptr)
        return {};

    juce::AudioBuffer<float> buffer(1, static_cast<int>(samples.size()));
    std::copy(samples.begin(), samples.end(), buffer.getWritePointer(0));
    writer->writeFromAudioSampleBuffer(buffer, 0, buffer.getNumSamples());
    writer.reset();

    return file;
}

static std::optional<RegionRetry::ScopeGroupReport> findScopeReport(
    const juce::var& inReports, msl::InstrumentGroup inGroup)
{
    const auto* reports = inReports.getArray();
    if (reports == nullptr)
        return std::nullopt;

    for (const auto& report: *reports)
    {
        if (static_cast<int>(report["group_id"]) == static_cast<int>(inGroup))
        {
            RegionRetry::ScopeGroupReport stored;
            stored.group = inGroup;
            stored.replaceableCount = static_cast<std::size_t>(static_cast<int>(report["replaceable_count"]));
            stored.removedCount = static_cast<std::size_t>(static_cast<int>(report["removed_count"]));
            stored.insertedCount = static_cast<std::size_t>(static_cast<int>(report["inserted_count"]));
            stored.ignoredCandidateCount =
                static_cast<std::size_t>(static_cast<int>(report["ignored_candidate_count"]));
            stored.wouldEmpty = static_cast<bool>(report["would_empty"]);
            stored.zeroResult = static_cast<bool>(report["zero_result"]);
            return stored;
        }
    }

    return std::nullopt;
}

static juce::MemoryBlock fileBytes(const juce::File& inFile)
{
    juce::MemoryBlock bytes;
    inFile.loadFileAsData(bytes);
    return bytes;
}

static void testScopedRetryMcp()
{
    std::fprintf(stderr, "\n=== Scoped retry through MCP ===\n");

    NeuralNoteAudioProcessor proc;
    McpBridgeDispatcher dispatcher(proc);
    auto* manager = proc.getTranscriptionManager();
    auto& controller = manager->getRegionRetryController();

    struct RetryRoute
    {
        RegionRetry::SourceInterval selection;
        double contextSeconds = 0.0;
        std::vector<msl::InstrumentGroup> conditioning;
        RegionRetry::ReplacementScope scope;
    };

    std::vector<RetryRoute> routes;
    McpBridgeTestAccess::setRetryStartOverride(
        dispatcher,
        [&routes](const RegionRetry::SourceInterval& inSelection,
                  double inContextSeconds,
                  const std::vector<msl::InstrumentGroup>& inConditioning,
                  const RegionRetry::ReplacementScope& inScope,
                  std::string&) {
            routes.push_back({inSelection, inContextSeconds, inConditioning, inScope});
            return true;
        });

    InstrumentSelection::set(proc.getValueTree(),
                             {msl::InstrumentGroup::ElectricBass, msl::InstrumentGroup::AcousticPiano});

    auto expectRejected = [&](const char* inArguments, const char* inLabel) {
        const auto before = routes.size();
        const auto response = call(dispatcher, "prepare_region_retry", inArguments);
        checkTrue(hasErrorCode(response, -32602), inLabel);
        checkTrue(routes.size() == before, (std::string(inLabel) + " never reaches the manager").c_str());
    };

    // Legacy omission keeps the historic all-instrument scope and the current conditioning.
    {
        const auto response = call(dispatcher, "prepare_region_retry",
                                   R"({"start_secs":0.5,"end_secs":2.0,"context_secs":1.25})");
        checkTrue(getError(response).isVoid(), "prepare_region_retry omission succeeds");
        checkTrue(routes.size() == 1, "omission reaches the manager exactly once");
        if (routes.size() == 1)
        {
            checkTrue(routes[0].selection.start == 0.5 && routes[0].selection.end == 2.0,
                      "omission preserves the selection");
            checkTrue(routes[0].contextSeconds == 1.25, "omission preserves context");
            checkTrue(routes[0].conditioning
                          == std::vector<msl::InstrumentGroup> {msl::InstrumentGroup::AcousticPiano,
                                                                msl::InstrumentGroup::ElectricBass},
                      "omission passes the current conditioning");
            checkTrue(routes[0].scope.mode == RegionRetry::ReplacementScope::Mode::AllInstruments
                          && routes[0].scope.groups.empty(),
                      "omission remains all-instrument replacement");
        }
    }

    // Explicit all.
    {
        const auto response = call(dispatcher, "prepare_region_retry",
                                   R"({"start_secs":0.5,"end_secs":2.0,"replacement_scope":{"mode":"all"}})");
        checkTrue(getError(response).isVoid(), "explicit all succeeds");
        checkTrue(routes.size() == 2
                      && routes[1].scope.mode == RegionRetry::ReplacementScope::Mode::AllInstruments
                      && routes[1].scope.groups.empty(),
                  "explicit all reaches the manager as all-instrument replacement");
    }

    // Selected: unsorted duplicates are normalized by ReplacementScope::selected.
    {
        const auto response = call(
            dispatcher, "prepare_region_retry",
            R"({"start_secs":0.5,"end_secs":2.0,"replacement_scope":{"mode":"selected","group_ids":[8,0,8]}})");
        checkTrue(getError(response).isVoid(), "selected scope succeeds");
        checkTrue(routes.size() == 3, "selected scope reaches the manager exactly once");
        if (routes.size() == 3)
        {
            checkTrue(routes[2].scope.mode == RegionRetry::ReplacementScope::Mode::SelectedInstruments,
                      "selected scope keeps its mode");
            checkTrue(routes[2].scope.groups
                          == std::vector<msl::InstrumentGroup> {msl::InstrumentGroup::AcousticPiano,
                                                                msl::InstrumentGroup::ElectricBass},
                      "selected scope sorts and deduplicates IDs");
            checkTrue(routes[2].conditioning
                          == std::vector<msl::InstrumentGroup> {msl::InstrumentGroup::AcousticPiano,
                                                                msl::InstrumentGroup::ElectricBass},
                      "selected scope keeps current conditioning unchanged");
        }
    }

    // Automatic/empty conditioning permits any valid selected group.
    {
        InstrumentSelection::clear(proc.getValueTree());
        const auto response = call(
            dispatcher, "prepare_region_retry",
            R"({"start_secs":0.5,"end_secs":2.0,"replacement_scope":{"mode":"selected","group_ids":[0]}})");
        checkTrue(getError(response).isVoid(), "selected scope with Automatic conditioning succeeds");
        checkTrue(routes.size() == 4 && routes[3].conditioning.empty()
                      && routes[3].scope.groups == std::vector<msl::InstrumentGroup> {msl::InstrumentGroup::AcousticPiano},
                  "Automatic conditioning is passed through without changing the scope");
        InstrumentSelection::set(proc.getValueTree(),
                                 {msl::InstrumentGroup::ElectricBass, msl::InstrumentGroup::AcousticPiano});
    }

    // Every malformed category is a -32602 and never reaches the manager.
    expectRejected("null", "arguments null rejected");
    expectRejected("[]", "arguments array rejected");
    expectRejected(R"("text")", "arguments string rejected");
    expectRejected("true", "arguments boolean rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":2.0,"bogus":1})", "unknown top-level field rejected");
    expectRejected(R"({"start_secs":true,"end_secs":2.0})", "boolean start rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":false})", "boolean end rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":2.0,"context_secs":true})", "boolean context rejected");
    expectRejected(R"({"start_secs":"0.5","end_secs":2.0})", "string start rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":null})", "null end rejected");
    expectRejected(R"({"start_secs":[0.5],"end_secs":2.0})", "array start rejected");
    expectRejected(R"({"start_secs":1e400,"end_secs":2.0})", "non-finite start rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":2.0,"replacement_scope":null})", "null scope rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":2.0,"replacement_scope":[]})", "array scope rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":2.0,"replacement_scope":"all"})", "string scope rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":2.0,"replacement_scope":true})", "boolean scope rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":2.0,"replacement_scope":1})", "number scope rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":2.0,"replacement_scope":{}})", "missing mode rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":2.0,"replacement_scope":{"mode":"bogus"}})",
                   "unknown mode rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":2.0,"replacement_scope":{"mode":true}})",
                   "non-string mode rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":2.0,"replacement_scope":{"mode":"all","x":1}})",
                   "unknown nested field rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":2.0,"replacement_scope":{"mode":"all","group_ids":[]}})",
                   "group_ids with all rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":2.0,"replacement_scope":{"mode":"selected"}})",
                   "selected without group_ids rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":2.0,"replacement_scope":{"mode":"selected","group_ids":null}})",
                   "null group_ids rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":2.0,"replacement_scope":{"mode":"selected","group_ids":{}}})",
                   "object group_ids rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":2.0,"replacement_scope":{"mode":"selected","group_ids":0}})",
                   "non-array group_ids rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":2.0,"replacement_scope":{"mode":"selected","group_ids":[]}})",
                   "empty selected list rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":2.0,"replacement_scope":{"mode":"selected","group_ids":[true]}})",
                   "boolean group ID rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":2.0,"replacement_scope":{"mode":"selected","group_ids":[1.5]}})",
                   "fractional group ID rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":2.0,"replacement_scope":{"mode":"selected","group_ids":["0"]}})",
                   "string group ID rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":2.0,"replacement_scope":{"mode":"selected","group_ids":[-1]}})",
                   "negative group ID rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":2.0,"replacement_scope":{"mode":"selected","group_ids":[255]}})",
                   "unknown group ID rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":2.0,"replacement_scope":{"mode":"selected","group_ids":[37]}})",
                   "unsupported group ID rejected");
    expectRejected(R"({"start_secs":0.5,"end_secs":2.0,"replacement_scope":{"mode":"selected","group_ids":[null]}})",
                   "null group ID rejected");

    // Discovery advertises the same schema as the Python companion.
    {
        const auto init = getResult(dispatcher.makeInitializeResponse(juce::var(1)));
        auto* tools = init["capabilities"]["tools"].getDynamicObject();
        checkTrue(tools != nullptr && tools->getProperties().size() == 28,
                  "discovery keeps the 28-tool surface");
        const auto prepare = tools ? tools->getProperty("prepare_region_retry") : juce::var();
        const auto schema = prepare["inputSchema"];
        const auto scope = schema["properties"]["replacement_scope"];
        const auto groupIdsSchema = scope["properties"]["group_ids"];
        checkTrue(schema["type"].toString() == "object"
                      && !static_cast<bool>(schema["additionalProperties"]),
                  "prepare schema is a closed object");
        checkTrue(scope["type"].toString() == "object"
                      && !static_cast<bool>(scope["additionalProperties"]),
                  "scope schema is a closed object");
        checkTrue(scope["properties"]["mode"]["enum"].size() == 2
                      && scope["properties"]["mode"]["enum"][0].toString() == "all"
                      && scope["properties"]["mode"]["enum"][1].toString() == "selected",
                  "scope mode enum is all/selected");
        checkTrue(groupIdsSchema["type"].toString() == "array"
                      && static_cast<int>(groupIdsSchema["items"]["type"].toString() == "integer")
                      && static_cast<int>(groupIdsSchema["minItems"]) == 1,
                  "scope group_ids schema requires integer IDs");
        checkTrue(!groupIdsSchema.getDynamicObject()->hasProperty("uniqueItems")
                      && groupIdsSchema["description"].toString().containsIgnoreCase("duplicate"),
                  "scope schema advertises duplicate normalization rather than rejection");
        checkTrue(schema["required"].size() == 2, "prepare schema still requires start/end");
        checkTrue(prepare["description"].toString().containsIgnoreCase("conditioning"),
                  "prepare description separates scope from conditioning");
    }

    // ── Real manager composition and review through the dispatcher ─────────────
    McpBridgeTestAccess::setRetryStartOverride(dispatcher, {});

    const juce::File audio = writeScopedRetryWav(
        "nn_mcp_scoped_retry_" + juce::String(static_cast<juce::int64>(juce::Time::currentTimeMillis())) + ".wav");
    checkTrue(audio.existsAsFile(), "scoped retry fixture audio exists");
    proc.prepareToPlay(48000.0, 512);
    checkTrue(proc.getSourceAudioManager()->onFileDrop(audio),
              "scoped retry fixture audio loads");
    auto* source = proc.getSourceAudioManager();

    const std::vector<NoteEvent> baseline {
        scopedFixtureNote(0.10, 0.30, 62, 0, 0.20f),   // before the selection
        scopedFixtureNote(0.60, 0.90, 60, 0, 0.50f),   // selected piano, emptied
        scopedFixtureNote(0.90, 1.20, 40, 33, 0.30f),  // selected bass, replaced
        scopedFixtureNote(1.50, 1.70, 64, 24, 0.40f),  // out-of-scope acoustic guitar
        scopedFixtureNote(2.00, 2.20, 38, 128, 0.65f), // out-of-scope drums
    };
    McpSettingsTestAccess::populate(proc, baseline);

    const auto scope = RegionRetry::ReplacementScope::selected(
        {msl::InstrumentGroup::AcousticPiano,
         msl::InstrumentGroup::ElectricBass,
         msl::InstrumentGroup::Violin});
    checkTrue(scope.has_value(), "the MCP scoped fixture has a valid selected scope");

    const std::vector<NoteEvent> candidate {
        scopedFixtureNote(1.00, 1.25, 41, 33, 0.55f),  // in-scope bass replacement
        scopedFixtureNote(1.55, 1.65, 65, 24, 0.45f),  // out-of-scope guitar candidate
        scopedFixtureNote(2.05, 2.15, 39, 128, 0.70f), // out-of-scope drum candidate
        scopedFixtureNote(2.30, 2.40, 70, 27, 0.60f),  // unnamed program candidate
    };

    const RegionRetry::CropPlan crop = RegionRetry::planCrop(
        {0.5, 3.0}, RegionRetry::DEFAULT_CONTEXT_SECONDS, TRANSCRIPTION_SAMPLE_RATE,
        source->getNumSamplesDownAcquired());
    checkTrue(crop.valid, "the MCP scoped retry crop is valid");

    controller.setRunner(
        [&candidate](const RegionRetry::CropPlan&,
                     const InstrumentPresetSettings::Settings&,
                     const std::vector<msl::InstrumentGroup>&,
                     const std::atomic<bool>&,
                     std::vector<NoteEvent>& outNotes,
                     std::string&) {
            outNotes = candidate;
            return RegionRetryController::RunStatus::Succeeded;
        });

    auto waitForComposition = [&] {
        return waitUntil([&] {
            manager->timerCallback();
            return manager->getRegionRetryComposition().valid;
        });
    };
    auto waitForControllerReview = [&] {
        return waitUntil([&] {
            controller.poll();
            return controller.isReviewing();
        });
    };

    std::string startError;
    checkTrue(controller.start(crop, {}, {msl::InstrumentGroup::AcousticPiano,
                                          msl::InstrumentGroup::ElectricBass},
                               *scope, "", McpSettingsTestAccess::retryRevision(proc),
                               source->getSourceGeneration(), &startError),
              ("the scoped retry starts with an injected runner: " + startError).c_str());
    checkTrue(waitForComposition(), "the scoped candidate reaches a valid composition");

    const auto baselineNotes = manager->getNoteEventVector();
    const auto midiBaseline = juce::File::getSpecialLocation(juce::File::tempDirectory)
                                  .getNonexistentChildFile("nn_mcp_scoped_baseline", ".mid");
    const auto midiRefused = juce::File::getSpecialLocation(juce::File::tempDirectory)
                                 .getNonexistentChildFile("nn_mcp_scoped_refused", ".mid");
    const auto midiAccepted = juce::File::getSpecialLocation(juce::File::tempDirectory)
                                  .getNonexistentChildFile("nn_mcp_scoped_accepted", ".mid");
    const auto midiUndone = juce::File::getSpecialLocation(juce::File::tempDirectory)
                                .getNonexistentChildFile("nn_mcp_scoped_undone", ".mid");
    const auto midiRejected = juce::File::getSpecialLocation(juce::File::tempDirectory)
                                  .getNonexistentChildFile("nn_mcp_scoped_rejected", ".mid");
    auto exportTo = [&](const juce::File& inFile) {
        return getError(call(dispatcher, "export_midi",
                             "{\"path\":\"" + inFile.getFullPathName() + "\"}")).isVoid();
    };
    checkTrue(exportTo(midiBaseline), "the scoped baseline exports");

    const auto candidateResponse = call(dispatcher, "get_candidate");
    checkTrue(getError(candidateResponse).isVoid(), "scoped get_candidate succeeds");
    const auto candidateResult = getResult(candidateResponse);
    const auto candidateHandle = candidateResult["candidate_handle"];
    checkTrue(candidateResult["operation"].toString() == "model_retry",
              "scoped candidate reports the model retry operation");
    checkTrue(candidateResult["replacement_scope"]["mode"].toString() == "selected"
                  && candidateResult["replacement_scope"]["group_ids"].size() == 3
                  && static_cast<int>(candidateResult["replacement_scope"]["group_ids"][0]) == 0
                  && static_cast<int>(candidateResult["replacement_scope"]["group_ids"][1]) == 8
                  && static_cast<int>(candidateResult["replacement_scope"]["group_ids"][2]) == 9,
              "get_candidate reports the normalized selected scope");
    checkTrue(static_cast<bool>(candidateResult["requires_empty_removal_confirmation"]),
              "get_candidate reports the per-group empty-removal confirmation");
    checkTrue(static_cast<int>(candidateResult["ignored_by_scope_count"]) == 3,
              "get_candidate counts every out-of-scope candidate, including unnamed programs");

    const auto piano = findScopeReport(candidateResult["scope_group_reports"],
                                      msl::InstrumentGroup::AcousticPiano);
    const auto guitar = findScopeReport(candidateResult["scope_group_reports"],
                                       msl::InstrumentGroup::AcousticGuitar);
    const auto bass = findScopeReport(candidateResult["scope_group_reports"],
                                     msl::InstrumentGroup::ElectricBass);
    const auto violin = findScopeReport(candidateResult["scope_group_reports"],
                                       msl::InstrumentGroup::Violin);
    const auto drums = findScopeReport(candidateResult["scope_group_reports"],
                                      msl::InstrumentGroup::Drums);
    checkTrue(piano && piano->replaceableCount == 1 && piano->removedCount == 1
                  && piano->insertedCount == 0 && piano->ignoredCandidateCount == 0
                  && piano->wouldEmpty && !piano->zeroResult,
              "piano report asks for confirmation");
    checkTrue(guitar && guitar->replaceableCount == 1 && guitar->removedCount == 0
                  && guitar->insertedCount == 0 && guitar->ignoredCandidateCount == 1
                  && !guitar->wouldEmpty && guitar->zeroResult,
              "out-of-scope guitar report protects its baseline and counts ignored notes");
    checkTrue(bass && bass->replaceableCount == 1 && bass->removedCount == 1
                  && bass->insertedCount == 1 && bass->ignoredCandidateCount == 0
                  && !bass->wouldEmpty && !bass->zeroResult,
              "bass report records its replacement");
    checkTrue(violin && violin->replaceableCount == 0 && violin->removedCount == 0
                  && violin->insertedCount == 0 && violin->ignoredCandidateCount == 0
                  && !violin->wouldEmpty && violin->zeroResult,
              "empty selected violin group keeps its zero report");
    checkTrue(drums && drums->replaceableCount == 1 && drums->removedCount == 0
                  && drums->insertedCount == 0 && drums->ignoredCandidateCount == 1
                  && !drums->wouldEmpty && drums->zeroResult,
              "out-of-scope drums report protects the kit and counts the ignored hit");
    checkTrue(candidateResult["scope_group_reports"].size() == 5,
              "reports contain named groups only, with no invented unnamed entry");

    // Pagination changes only the notes array, never the composition totals/reports.
    const auto totalNoteCount = static_cast<int>(candidateResult["note_count"]);
    const auto pagedResponse = call(dispatcher, "get_candidate",
                                    R"({"start_secs":0.0,"end_secs":0.05,"max_count":1})");
    const auto pagedResult = getResult(pagedResponse);
    checkTrue(getError(pagedResponse).isVoid(), "paged scoped get_candidate succeeds");
    checkTrue(pagedResult["notes"].size() == 0
                  && static_cast<int>(pagedResult["note_count"]) == totalNoteCount
                  && static_cast<int>(pagedResult["ignored_by_scope_count"]) == 3
                  && pagedResult["scope_group_reports"].size() == 5
                  && static_cast<bool>(pagedResult["requires_empty_removal_confirmation"]),
              "pagination preserves candidate counts and reports");

    checkTrue(sameNoteValues(manager->getNoteEventVector(), baselineNotes),
              "review leaves accepted notes unchanged");
    const auto baselineBytes = fileBytes(midiBaseline);
    checkTrue(baselineBytes.getSize() > 14
                  && std::memcmp(baselineBytes.getData(), "MThd", 4) == 0,
              "baseline MIDI is a readable standard MIDI file");

    // Unconfirmed per-group emptying is refused and names only the emptied group.
    {
        const auto response = call(dispatcher, "accept_candidate",
                                   "{\"candidate_handle\":" + candidateHandle.toString()
                                       + ",\"confirm_empty_removal\":false}");
        const auto error = getError(response);
        checkTrue(hasErrorCode(response, -32000), "unconfirmed scoped acceptance keeps -32000");
        const auto message = error["message"].toString();
        checkTrue(message.contains("Piano"), "unconfirmed refusal names the emptied piano");
        checkTrue(!message.contains("Bass"), "unconfirmed refusal does not name the retained bass");
        checkTrue(!message.contains("Drums"), "unconfirmed refusal does not name protected drums");
        checkTrue(sameNoteValues(manager->getNoteEventVector(), baselineNotes),
                  "unconfirmed refusal changes no accepted note");
        checkTrue(exportTo(midiRefused), "the refused scoped state exports");
        checkTrue(fileBytes(midiBaseline) == fileBytes(midiRefused),
                  "unconfirmed refusal leaves MIDI byte-identical");
    }

    // Confirmed acceptance commits through the manager.
    checkTrue(getError(call(dispatcher, "accept_candidate",
                            "{\"candidate_handle\":" + candidateHandle.toString()
                                + ",\"confirm_empty_removal\":true}")).isVoid(),
              "confirmed scoped acceptance succeeds");

    const auto accepted = manager->getNoteEventVector();
    checkTrue(findNote(accepted, 60, 0) == nullptr, "the emptied piano is gone");
    checkTrue(findNote(accepted, 40, 33) == nullptr, "the old bass note is replaced");
    const auto* newBass = findNote(accepted, 41, 33);
    checkTrue(newBass && newBass->startTime == 1.00 && newBass->endTime == 1.25,
              "the in-scope bass replacement is committed");
    const auto* acceptedGuitar = findNote(accepted, 64, 24);
    const auto* acceptedDrums = findNote(accepted, 38, 128);
    const auto* beforeSelection = findNote(accepted, 62, 0);
    checkTrue(acceptedGuitar && sameNoteFields(*acceptedGuitar, baseline[3]),
              "out-of-scope guitar retains pitch, program, timing and amplitude");
    checkTrue(acceptedDrums && sameNoteFields(*acceptedDrums, baseline[4]),
              "out-of-scope drums retain pitch, program, timing and amplitude");
    checkTrue(beforeSelection && sameNoteFields(*beforeSelection, baseline[0]),
              "a protected note outside the selection is byte-identical");
    checkTrue(findNote(accepted, 65, 24) == nullptr && findNote(accepted, 39, 128) == nullptr
                  && findNote(accepted, 70, 27) == nullptr,
              "ignored out-of-scope candidate notes never enter the arrangement");
    checkTrue(exportTo(midiAccepted), "the accepted scoped arrangement exports");
    checkTrue(fileBytes(midiAccepted) != fileBytes(midiBaseline),
              "confirmed scoped acceptance changes MIDI");

    // Undo restores the exact baseline/MIDI.
    checkTrue(getError(call(dispatcher, "undo_last_correction")).isVoid(),
              "scoped undo succeeds");
    checkTrue(sameNoteValues(manager->getNoteEventVector(), baseline),
              "undo restores every baseline note field exactly");
    checkTrue(exportTo(midiUndone), "the undone scoped arrangement exports");
    checkTrue(fileBytes(midiUndone) == fileBytes(midiBaseline),
              "undo restores byte-identical MIDI");

    // Reject leaves accepted notes and MIDI untouched.
    checkTrue(controller.start(crop, {}, {msl::InstrumentGroup::AcousticPiano,
                                          msl::InstrumentGroup::ElectricBass},
                               *scope, "", McpSettingsTestAccess::retryRevision(proc),
                               source->getSourceGeneration(), &startError),
              ("the second scoped retry starts: " + startError).c_str());
    checkTrue(waitForComposition(), "the second scoped candidate is reviewed");
    const auto rejectedResponse = call(dispatcher, "reject_candidate");
    checkTrue(getError(rejectedResponse).isVoid(), "scoped reject succeeds");
    checkTrue(sameNoteValues(manager->getNoteEventVector(), baseline),
              "reject leaves accepted notes unchanged");
    checkTrue(exportTo(midiRejected), "the rejected scoped state exports");
    checkTrue(fileBytes(midiRejected) == fileBytes(midiBaseline),
              "reject leaves MIDI byte-identical");

    // Stale-source guard: a controller fixture started from an old source generation is refused
    // during accept validation, before any note or MIDI change.
    checkTrue(controller.start(crop, {}, {msl::InstrumentGroup::AcousticPiano},
                               *scope, "", McpSettingsTestAccess::retryRevision(proc),
                               source->getSourceGeneration() + 1, &startError),
              ("the stale-source fixture starts: " + startError).c_str());
    checkTrue(waitForControllerReview(), "the stale-source fixture reaches controller review");
    {
        const auto response = call(dispatcher, "accept_candidate", "{}");
        checkTrue(hasErrorCode(response, -32000), "stale source keeps -32000");
        checkTrue(getError(response)["message"].toString().containsIgnoreCase("audio changed"),
                  "stale source refusal is actionable");
        checkTrue(sameNoteValues(manager->getNoteEventVector(), baseline),
                  "stale source refusal changes no accepted note");
    }
    waitUntil([&] { manager->timerCallback(); return !controller.isWorkerActive(); });

    // Stale-range guard: a reviewed fixture whose saved range no longer matches the state tree is
    // refused through the same manager validation.
    InstrumentPresetSettings::Settings staleSettings;
    staleSettings.range.enabled = true;
    staleSettings.range.minimum = 40;
    staleSettings.range.maximum = 80;
    checkTrue(controller.start(crop, staleSettings, {msl::InstrumentGroup::AcousticPiano},
                               *scope, "", McpSettingsTestAccess::retryRevision(proc),
                               source->getSourceGeneration(), &startError),
              ("the stale-settings fixture starts: " + startError).c_str());
    checkTrue(waitForControllerReview(), "the stale-settings fixture reaches controller review");
    {
        const auto response = call(dispatcher, "accept_candidate", "{}");
        checkTrue(hasErrorCode(response, -32000), "stale settings keeps -32000");
        checkTrue(getError(response)["message"].toString().containsIgnoreCase("range changed"),
                  "stale settings refusal is actionable");
        checkTrue(sameNoteValues(manager->getNoteEventVector(), baseline),
                  "stale settings refusal changes no accepted note");
    }
    waitUntil([&] { manager->timerCallback(); return !controller.isWorkerActive(); });

    for (const auto& file: {midiBaseline, midiRefused, midiAccepted, midiUndone, midiRejected})
        file.deleteFile();
    audio.deleteFile();
}

static void testCorrectionDiagnostics()
{
    std::fprintf(stderr, "\n=== Correction diagnostics ===\n");

    NeuralNoteAudioProcessor proc;
    McpBridgeDispatcher dispatcher(proc);
    auto* manager = proc.getTranscriptionManager();
    auto& controller = manager->getRegionRetryController();

    auto status = [&] { return getResult(call(dispatcher, "get_status")); };
    auto waitForState = [&](RegionRetryController::State inState) {
        return waitUntil([&] {
            controller.poll();
            return controller.getState() == inState;
        });
    };
    auto checkDiagnostics = [&](const juce::var& inData,
                                const char* inState,
                                const char* inOutcome,
                                const char* inError,
                                const char* inOperation,
                                const char* inLabel) {
        checkTrue(inData["correction_state"].toString() == inState,
                  (std::string(inLabel) + " state").c_str());
        checkTrue(inData["correction_outcome"].toString() == inOutcome,
                  (std::string(inLabel) + " outcome").c_str());
        checkTrue(inData["correction_error"].toString() == inError,
                  (std::string(inLabel) + " error").c_str());
        checkTrue(inData["correction_operation"].toString() == inOperation,
                  (std::string(inLabel) + " operation").c_str());
    };

    // Initial idle: no transaction has run, so no operation is named.
    checkDiagnostics(status(), "idle", "none", "", "", "initial status");
    {
        const auto response = call(dispatcher, "get_candidate");
        checkTrue(hasErrorCode(response, -32000), "idle get_candidate keeps -32000");
        checkTrue(retryErrorData(response).isVoid(),
                  "non-failed get_candidate keeps its generic error payload");
    }

    // A real accepted/raw fixture lets us prove a later correction failure mutates neither notes nor MIDI.
    McpSettingsTestAccess::populate(proc);
    const auto rawBefore = McpSettingsTestAccess::raw(proc);
    const auto notesBefore = juce::JSON::toString(getResult(call(dispatcher, "get_notes")));
    const auto midiBefore = juce::File::getSpecialLocation(juce::File::tempDirectory)
                                .getNonexistentChildFile("nn_mcp_retry_before", ".mid");
    const auto midiAfter = juce::File::getSpecialLocation(juce::File::tempDirectory)
                               .getNonexistentChildFile("nn_mcp_retry_after", ".mid");
    auto exportTo = [&](const juce::File& inFile) {
        return getError(call(dispatcher, "export_midi",
                             "{\"path\":\"" + inFile.getFullPathName() + "\"}")).isVoid();
    };
    checkTrue(exportTo(midiBefore), "fixture exports before the correction failure");

    // Running, then a returned worker failure with a known message.
    McpSettingsTestAccess::retryOperation(proc, TranscriptionManager::RetryOperation::ModelRetry);
    RetryRunnerHarness returning;
    returning.status = RegionRetryController::RunStatus::Failed;
    returning.error = "worker exploded";
    controller.setRunner(returning.makeRunner());

    std::string startError;
    checkTrue(controller.start(deterministicRetryCrop(), {}, {}, {}, "", 0, 0, &startError),
              "deterministic retry starts");
    checkTrue(waitUntil([&] { return returning.started.load(); }), "worker reached its injected runner");
    checkDiagnostics(status(), "running", "none", "", "model_retry", "running status");
    {
        const auto response = call(dispatcher, "get_candidate");
        checkTrue(hasErrorCode(response, -32000), "running get_candidate keeps the generic app error");
        checkTrue(retryErrorData(response).isVoid(), "running get_candidate has no failure payload");
    }

    returning.release.store(true);
    checkTrue(waitForState(RegionRetryController::State::Idle), "returned failure reaches idle");
    auto failedStatus = status();
    checkDiagnostics(failedStatus, "idle", "failed", "worker exploded", "model_retry", "returned failure");
    checkTrue(juce::JSON::toString(status()) == juce::JSON::toString(failedStatus),
              "repeated status is stable after failure");

    {
        const auto response = call(dispatcher, "get_candidate");
        checkTrue(hasErrorCode(response, -32000), "failed get_candidate keeps -32000");
        checkTrue(getError(response)["message"].toString() == "worker exploded",
                  "failed get_candidate returns the actionable worker message");
        checkDiagnostics(retryErrorData(response), "idle", "failed", "worker exploded",
                         "model_retry", "failed get_candidate data");
    }

    // A rejected start must preserve the previous failure and its operation label.
    checkTrue(!controller.start(RegionRetry::CropPlan {}, {}, {}, {}, "", 0, 0, &startError),
              "invalid crop start is rejected");
    checkDiagnostics(status(), "idle", "failed", "worker exploded", "model_retry",
                     "status after rejected start");

    // A thrown runner exception is reported through the same failed outcome.
    controller.setRunner([&](const RegionRetry::CropPlan&,
                             const InstrumentPresetSettings::Settings&,
                             const std::vector<msl::InstrumentGroup>&,
                             const std::atomic<bool>&,
                             std::vector<NoteEvent>&,
                             std::string&) -> RegionRetryController::RunStatus {
        throw std::runtime_error("exception boom");
    });
    checkTrue(controller.start(deterministicRetryCrop(), {}, {}, {}, "", 0, 0, &startError),
              "throwing retry starts");
    checkTrue(waitForState(RegionRetryController::State::Idle), "thrown exception reaches idle");
    checkDiagnostics(status(), "idle", "failed", "exception boom", "model_retry", "thrown exception");

    const auto rawAfter = McpSettingsTestAccess::raw(proc);
    checkTrue(sameNoteValues(rawBefore, rawAfter), "correction failure leaves raw notes untouched");
    checkTrue(juce::JSON::toString(getResult(call(dispatcher, "get_notes"))) == notesBefore,
              "correction failure leaves accepted/inspected notes untouched");
    checkTrue(exportTo(midiAfter), "fixture exports after the correction failure");

    if (midiBefore.existsAsFile() && midiAfter.existsAsFile())
    {
        juce::MemoryBlock beforeBytes;
        juce::MemoryBlock afterBytes;
        midiBefore.loadFileAsData(beforeBytes);
        midiAfter.loadFileAsData(afterBytes);
        checkTrue(beforeBytes == afterBytes, "correction failure leaves MIDI byte-identical");
    }
    else
    {
        checkTrue(false, "correction failure MIDI comparison has both files");
    }

    // Cancellation is its own outcome, not a failed correction.
    McpSettingsTestAccess::retryOperation(proc, TranscriptionManager::RetryOperation::ModelRetry);
    RetryRunnerHarness cancelling;
    cancelling.status = RegionRetryController::RunStatus::Succeeded;
    controller.setRunner(cancelling.makeRunner());
    checkTrue(controller.start(deterministicRetryCrop(), {}, {}, {}, "", 0, 0, &startError),
              "cancellable retry starts");
    checkTrue(waitUntil([&] { return cancelling.started.load(); }), "cancelling worker started");
    controller.cancel();
    checkTrue(waitForState(RegionRetryController::State::Idle), "cancelled worker reaches idle");
    checkDiagnostics(status(), "idle", "cancelled", "", "model_retry", "cancelled status");
    {
        const auto response = call(dispatcher, "get_candidate");
        checkTrue(hasErrorCode(response, -32000), "cancelled get_candidate keeps -32000");
        checkTrue(retryErrorData(response).isVoid(), "cancelled get_candidate has no failure payload");
    }

    // Successful recovery into review, then accepted and rejected outcomes.
    McpSettingsTestAccess::retryOperation(proc, TranscriptionManager::RetryOperation::TimingRefinement);
    RetryRunnerHarness reviewing;
    reviewing.status = RegionRetryController::RunStatus::Succeeded;
    reviewing.notes = {NoteEvent {.startTime = 0.1, .endTime = 0.5, .pitch = 60, .amplitude = 0.5}};
    reviewing.release.store(true);
    controller.setRunner(reviewing.makeRunner());
    checkTrue(controller.start(deterministicRetryCrop(), {}, {}, {}, "", 0, 0, &startError),
              "successful retry starts");
    checkTrue(waitForState(RegionRetryController::State::Reviewing), "successful retry reaches review");
    checkDiagnostics(status(), "reviewing", "none", "", "timing_refinement", "reviewing status");
    {
        const auto response = call(dispatcher, "get_candidate");
        checkTrue(getError(response).isVoid(), "reviewing get_candidate succeeds");
        const auto result = getResult(response);
        checkTrue(result["operation"].toString() == "timing_refinement",
                  "reviewing get_candidate reports its operation");
    }
    controller.markAccepted();
    checkDiagnostics(status(), "idle", "accepted", "", "timing_refinement", "accepted status");

    McpSettingsTestAccess::retryOperation(proc, TranscriptionManager::RetryOperation::Dynamics);
    reviewing.release.store(true);
    reviewing.status = RegionRetryController::RunStatus::Succeeded;
    controller.setRunner(reviewing.makeRunner());
    checkTrue(controller.start(deterministicRetryCrop(), {}, {}, {}, "", 0, 0, &startError),
              "dynamics retry starts");
    checkTrue(waitForState(RegionRetryController::State::Reviewing), "dynamics retry reaches review");
    checkDiagnostics(status(), "reviewing", "none", "", "dynamics", "dynamics reviewing status");
    controller.reject();
    checkDiagnostics(status(), "idle", "rejected", "", "dynamics", "rejected status");

    // An explicit manager clear during the worker must not let its stale failure reappear.
    McpSettingsTestAccess::retryOperation(proc, TranscriptionManager::RetryOperation::ModelRetry);
    RetryRunnerHarness stale;
    stale.ignoreCancel = true;
    stale.status = RegionRetryController::RunStatus::Failed;
    stale.error = "stale error";
    controller.setRunner(stale.makeRunner());
    checkTrue(controller.start(deterministicRetryCrop(), {}, {}, {}, "", 0, 0, &startError),
              "stale-completion retry starts");
    checkTrue(waitUntil([&] { return stale.started.load(); }), "stale-completion worker started");
    manager->clear();
    checkDiagnostics(status(), "idle", "none", "", "", "status after manager clear");
    stale.release.store(true);
    checkTrue(waitUntil([&] {
                  manager->timerCallback();
                  return !controller.isWorkerActive();
              }), "stale worker is reaped after clear");
    manager->timerCallback();
    checkDiagnostics(status(), "idle", "none", "", "", "status after stale completion");
    {
        const auto response = call(dispatcher, "get_candidate");
        checkTrue(hasErrorCode(response, -32000), "cleared get_candidate keeps the generic app error");
        checkTrue(retryErrorData(response).isVoid(), "stale failure never creates a payload");
    }

    midiBefore.deleteFile();
    midiAfter.deleteFile();
}

static void testEndpointRobustness()
{
    std::fprintf(stderr, "\n=== Native endpoint robustness ===\n");
    NeuralNoteAudioProcessor proc;
    {
        int fds[2];
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) {
            checkTrue(false, "socketpair setup"); return;
        }
        McpIpcEndpoint e(proc);
        McpEndpointTestAccess::setup(e, fds[0]);
        std::atomic<bool> done {false};
        McpEndpointTestAccess::run(e, fds[0], done);
        // Header trickles for 120ms; payload then stalls. One deadline must
        // cover BOTH parts, rather than restarting for the payload.
        const auto begin = std::chrono::steady_clock::now();
        const char header[] = {0, 0, 0, 10};
        ::send(fds[1], header, 1, 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(120));
        ::send(fds[1], header + 1, 3, 0);
        ::send(fds[1], "x", 1, 0);
        checkTrue(waitUntil([&] { return done.load(); }), "partial frame read deadline expires");
        const auto elapsed = std::chrono::steady_clock::now() - begin;
        checkTrue(elapsed < std::chrono::milliseconds(300), "header and payload share one deadline");
        e.shutdown();
        ::close(fds[1]);
    }
    {
        int fds[2]; ::socketpair(AF_UNIX, SOCK_STREAM, 0, fds);
        McpIpcEndpoint e(proc);
        McpEndpointTestAccess::setup(e, fds[0]);
        const int size = 4096;
        ::setsockopt(fds[0], SOL_SOCKET, SO_SNDBUF, &size, sizeof(size));
        std::atomic<bool> done {false};
        e.sendResponse(std::string(1 << 20, 'x'), 1);
        checkTrue(McpEndpointTestAccess::resumeKeepsDeadline(e, fds[0], fds[1]),
                  "partial write resumes retain the original deadline");
        McpEndpointTestAccess::run(e, fds[0], done);
        checkTrue(waitUntil([&] { return done.load(); }), "stalled reader expires without further POLLOUT");
        checkTrue(McpEndpointTestAccess::pending(e), "deadline fired with unsent output still queued");
        e.shutdown();
        ::close(fds[1]);
    }
    {
        int fds[2]; ::socketpair(AF_UNIX, SOCK_STREAM, 0, fds);
        auto e = std::make_unique<McpIpcEndpoint>(proc,
            juce::File::getSpecialLocation(juce::File::tempDirectory)
                .getNonexistentChildFile("nn_callbacks", ".sock").getFullPathName().toStdString());
        McpEndpointTestAccess::setup(*e, fds[0]);
        int calls = 0;
        e->setRequestHandler([&](const std::string&, std::uint64_t) { ++calls; });
        McpEndpointTestAccess::queue(*e);
        pumpCallbacks();
        checkTrue(calls == 1, "current generation invokes handler");
        McpEndpointTestAccess::queue(*e);
        McpEndpointTestAccess::disconnect(*e);
        pumpCallbacks();
        checkTrue(calls == 1, "queued old-session modifying request never invokes handler");
        e->sendResponse("stale", 1);
        checkTrue(!McpEndpointTestAccess::pending(*e), "stale response never enters new-session outbox");
        McpEndpointTestAccess::queue(*e);
        e->shutdown();
        ::close(fds[1]);
        checkTrue(e->enable(), "endpoint re-enables after shutdown");
        pumpCallbacks();
        checkTrue(calls == 1, "re-enable does not revive queued shutdown callbacks");
        e->shutdown();
        ::socketpair(AF_UNIX, SOCK_STREAM, 0, fds);
        McpEndpointTestAccess::setup(*e, fds[0]);
        McpEndpointTestAccess::queue(*e);
        e.reset();
        pumpCallbacks();
        checkTrue(calls == 1, "destroyed endpoint callbacks are safe");
        ::close(fds[1]);
    }
    {
        const auto path = juce::File::getSpecialLocation(juce::File::tempDirectory)
            .getNonexistentChildFile("nn_owner", ".sock").getFullPathName().toStdString();
        McpIpcEndpoint e(proc, path);
        checkTrue(e.enable(), "isolated listener starts");
        McpIpcEndpoint second(proc, path);
        checkTrue(!second.enable(), "second listener preserves live owner");
        ::unlink(path.c_str());
        // Replace the pathname while e still owns its original open socket.
        const int replacement = ::socket(AF_UNIX, SOCK_STREAM, 0);
        sockaddr_un addr {}; addr.sun_family = AF_UNIX;
        ::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
        checkTrue(::bind(replacement, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0,
                  "replacement socket bound");
        e.shutdown();
        checkTrue(::access(path.c_str(), F_OK) == 0, "shutdown preserves replacement socket identity");
        ::close(replacement);
        ::unlink(path.c_str());
    }
}

// Bounded real-processor endpoint for SDK/local-app fixture checks. Test binary only.
// The marker installs raw notes directly: no .nnstate or saved-session API is used.
static int serveSettingsFixture(const juce::File& directory)
{
    NeuralNoteAudioProcessor processor;
    processor.prepareToPlay(48000.0, 512);
    McpBridgeDispatcher dispatcher(processor, directory.getChildFile("fixture-profiles.json"));
    McpIpcEndpoint endpoint(processor, directory.getChildFile("fixture.sock").getFullPathName().toStdString());
    endpoint.setRequestHandler([&](const std::string& request, std::uint64_t generation) {
        endpoint.sendResponse(dispatcher.dispatch(request), generation);
    });
    if (!endpoint.enable()) return 1;
    directory.getChildFile("ready").replaceWithText("ready");
    const auto deadline = juce::Time::getMillisecondCounterHiRes() + 180000.0;
    bool populated=false;
    while (!directory.getChildFile("stop").exists() && juce::Time::getMillisecondCounterHiRes()<deadline) {
        if (!populated && directory.getChildFile("populate").exists()) {
            McpSettingsTestAccess::populate(processor);
            populated=true;
            directory.getChildFile("populated").replaceWithText("populated");
        }
        juce::MessageManager::getInstance()->runDispatchLoopUntil(10);
    }
    endpoint.shutdown();
    return 0;
}

// ─── main ──────────────────────────────────────────────────────────────────

int main(int argc, char** argv)
{
    // Keep every default service (queue, profiles, settings, logs and socket) away from the
    // running app. HOME/CFFIXED_USER_HOME do not reliably redirect JUCE paths on macOS.
    struct TestStorage
    {
        juce::File directory;
        TestStorage()
        {
            char pattern[] = "/tmp/nn-mcp-tests-XXXXXX";
            const char* created = ::mkdtemp(pattern);
            if (created == nullptr) throw std::runtime_error("Cannot create private MCP test storage");
            directory = juce::File(juce::String(created));
            NNFileUtils::setNeuralNoteDirectoryForTests(directory);
        }
        ~TestStorage() { directory.deleteRecursively(); }
    } storage;

    if (argc == 2 && std::string(argv[1]) == "--device-listing-shutdown")
    {
        {
            juce::ScopedJuceInitialiser_GUI scopedInit;
            ComputeDevices::prepare();
        }
        checkTrue(ComputeDevices::tryGet() != nullptr, "device listing finished before JUCE shutdown returned");
        return gFailed == 0 ? 0 : 1;
    }

    // JUCE message manager is needed for processor construction.
    juce::ScopedJuceInitialiser_GUI scopedInit;

    if (argc == 3 && std::string(argv[1]) == "--settings-fixture")
        return serveSettingsFixture(juce::File(juce::String(argv[2])));

    std::fprintf(stderr, "NeuralNote MCP Bridge Tests\n");
    std::fprintf(stderr, "===========================\n");

    testSerialization();
    testToolDiscovery();
    testStatusAndListTools();
    testAppGuardErrors();
    testBatchQueue();
    testInstrumentTools();
    testCorrectionDiagnostics();
    testScopedRetryMcp();
    testEndpointLifecycle();
    testEndpointRobustness();
    testProcessorBridgeWiring();

    std::fprintf(stderr, "\n===========================\n");
    std::fprintf(stderr, "Results: %d passed, %d failed\n\n", gPassed, gFailed);

    return (gFailed == 0) ? 0 : 1;
}
