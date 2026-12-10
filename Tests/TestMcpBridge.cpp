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
    static void populate(NeuralNoteAudioProcessor& p) {
        auto& m = *p.getTranscriptionManager();
        m.mRawNotes.clear();
        for (auto [pitch, program, start, amplitude] : std::vector<std::tuple<int,int,double,float>>{
                 {40,33,0.75,0.3f}, {60,0,1.25,0.5f}, {72,27,2.0,0.8f}, {38,128,2.5,0.65f}}) {
            NoteEvent n; n.pitch=pitch; n.program=program; n.startTime=start;
            n.endTime=start+0.25; n.amplitude=amplitude; m.mRawNotes.push_back(n);
        }
        p.setStateToPopulatedAudioAndMidiRegions();
        m.refreshPostProcessing();
    }
    static std::vector<NoteEvent> raw(NeuralNoteAudioProcessor& p) { return p.getTranscriptionManager()->mRawNotes; }
    static void batchOwned(NeuralNoteAudioProcessor& p, bool owned) {
        auto& q = p.getBatchQueueController();
        q.stopTimer();
        if (owned) { q.mActive.emplace(); q.mActive->jobId="fixture-active"; }
        else q.mActive.reset();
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
        // 7b. Second call is a no-op, still true
        bool ok2 = proc.enableMcpBridge();
        checkTrue(ok2, "enableMcpBridge second call is no-op");

        // 7c. Endpoint is accessible via getMcpEndpoint
        checkTrue(proc.getMcpEndpoint() != nullptr, "getMcpEndpoint non-null");
        checkTrue(proc.getMcpEndpoint()->isEnabled(), "getMcpEndpoint is enabled");

        // Explicit shutdown before processor destruction to avoid teardown race.
        proc.getMcpEndpoint()->shutdown();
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
    testEndpointLifecycle();
    testEndpointRobustness();
    testProcessorBridgeWiring();

    std::fprintf(stderr, "\n===========================\n");
    std::fprintf(stderr, "Results: %d passed, %d failed\n\n", gPassed, gFailed);

    return (gFailed == 0) ? 0 : 1;
}
