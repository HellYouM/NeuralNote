# Modified by HellYouM for the NeuralNote fork.

project(UnitTests VERSION 1.0)

juce_add_console_app(${PROJECT_NAME} PRODUCT_NAME "Unit Tests")

juce_generate_juce_header(${PROJECT_NAME})

file(GLOB_RECURSE SOURCES_TESTS ${CMAKE_CURRENT_LIST_DIR}/../Lib/*.cpp)
file(GLOB_RECURSE HEADERS_TESTS ${CMAKE_CURRENT_LIST_DIR}/../Lib/*.h)

# The selected-groups encoding, the restore helper and the MIDI exporter live in the application
# sources. They are small and self-contained (they, NnId, InstrumentPresetSettings and InstrumentInfo
# only), and the restore and export tests need to run the exact code the plugin does.
file(GLOB SOURCES_APP
        ${CMAKE_CURRENT_LIST_DIR}/../NeuralNote/Source/InstrumentInfo.cpp
        ${CMAKE_CURRENT_LIST_DIR}/../NeuralNote/Source/InstrumentSelection.cpp
        ${CMAKE_CURRENT_LIST_DIR}/../NeuralNote/Source/InstrumentPresetState.cpp
        ${CMAKE_CURRENT_LIST_DIR}/../NeuralNote/Source/RegionRetryController.cpp
        ${CMAKE_CURRENT_LIST_DIR}/../NeuralNote/Source/MidiFile/MidiFileWriter.cpp)

target_sources(${PROJECT_NAME} PRIVATE Tests.cpp ${SOURCES_TESTS} ${HEADERS_TESTS} ${SOURCES_APP})

target_include_directories(${PROJECT_NAME} PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/../NeuralNote/Source
        ${CMAKE_CURRENT_LIST_DIR}/../NeuralNote/Source/MidiFile)

file(GLOB_RECURSE lib_sources LIST_DIRECTORIES true ${CMAKE_CURRENT_LIST_DIR}/../Lib/*)

foreach (dir ${lib_sources})
    IF (IS_DIRECTORY ${dir})
        target_include_directories(${PROJECT_NAME} PRIVATE ${dir})
    ELSE ()
        CONTINUE()
    ENDIF ()
endforeach ()

target_compile_definitions(${PROJECT_NAME} PRIVATE
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        # The transcription result notifies asynchronously through JUCE's message queue, and this
        # console target has no main loop to run it. Modal loops are off by default; enabling them
        # is what makes MessageManager::runDispatchLoopUntil available to the notification test.
        JUCE_MODAL_LOOPS_PERMITTED=1)

target_link_libraries(${PROJECT_NAME} PRIVATE
        juce::juce_audio_utils
        juce::juce_cryptography
        juce::juce_dsp
        muscriptor_ggml
        tinysoundfont
        minimp3
        bin_data
        soundfont_data
        PUBLIC
        juce_recommended_config_flags
        juce_recommended_lto_flags
        juce_recommended_warning_flags)

# -------------------------------------------------------------------------------------------------
# Integration tests: drive the real NeuralNoteAudioProcessor and TranscriptionManager, which the
# unit test target above deliberately avoids (it only links a hand-picked subset of the app). A
# console app has none of the JucePlugin_* macros juce_add_plugin injects, so they are defined here
# with the plugin target's values; the whole application source set is compiled in so every symbol
# the processor and its managers pull in is present.
project(IntegrationTests VERSION 1.0)

juce_add_console_app(${PROJECT_NAME} PRODUCT_NAME "Integration Tests")

juce_generate_juce_header(${PROJECT_NAME})

file(GLOB_RECURSE SOURCES_APP_ALL ${CMAKE_CURRENT_LIST_DIR}/../NeuralNote/*.cpp)

target_sources(${PROJECT_NAME} PRIVATE IntegrationTests.cpp ${SOURCES_TESTS} ${HEADERS_TESTS} ${SOURCES_APP_ALL})

target_include_directories(${PROJECT_NAME} PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/../NeuralNote/Source
        ${CMAKE_CURRENT_LIST_DIR}/../NeuralNote/Source/MidiFile
        ${CMAKE_CURRENT_LIST_DIR}/../NeuralNote/PluginSources
        ${CMAKE_CURRENT_LIST_DIR}/../NeuralNote/Source/UI)

file(GLOB_RECURSE nn_dirs LIST_DIRECTORIES true ${CMAKE_CURRENT_LIST_DIR}/../NeuralNote/*)

foreach (dir ${nn_dirs})
    IF (IS_DIRECTORY ${dir})
        target_include_directories(${PROJECT_NAME} PRIVATE ${dir})
    ENDIF ()
endforeach ()

foreach (dir ${lib_sources})
    IF (IS_DIRECTORY ${dir})
        target_include_directories(${PROJECT_NAME} PRIVATE ${dir})
    ELSE ()
        CONTINUE()
    ENDIF ()
endforeach ()

target_compile_definitions(${PROJECT_NAME} PRIVATE
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_MODAL_LOOPS_PERMITTED=1
        JucePlugin_Name="NeuralNote"
        JucePlugin_IsMidiEffect=0
        JucePlugin_IsSynth=0
        JucePlugin_WantsMidiInput=0
        JucePlugin_ProducesMidiOutput=1
        JucePlugin_VersionString="2.1.0")

target_link_libraries(${PROJECT_NAME} PRIVATE
        juce::juce_audio_utils
        juce::juce_cryptography
        juce::juce_dsp
        muscriptor_ggml
        tinysoundfont
        minimp3
        bin_data
        soundfont_data
        PUBLIC
        juce_recommended_config_flags
        juce_recommended_warning_flags)

# -------------------------------------------------------------------------------------------------
# MCP Bridge tests: exercise the dispatcher and endpoint serialisation without running inference.
# Compiled with JUCE_STANDALONE_APPLICATION=1 so the bridge source files are included.
project(McpBridgeTests VERSION 1.0)

juce_add_console_app(${PROJECT_NAME} PRODUCT_NAME "MCP Bridge Tests")

juce_generate_juce_header(${PROJECT_NAME})

# All NeuralNote sources (includes McpIpcEndpoint.cpp and McpBridgeDispatcher.cpp via the glob).
file(GLOB_RECURSE SOURCES_APP_BRIDGE ${CMAKE_CURRENT_LIST_DIR}/../NeuralNote/*.cpp)

target_sources(${PROJECT_NAME} PRIVATE
        TestMcpBridge.cpp
        ${SOURCES_TESTS}
        ${HEADERS_TESTS}
        ${SOURCES_APP_BRIDGE})

target_include_directories(${PROJECT_NAME} PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/../NeuralNote/Source
        ${CMAKE_CURRENT_LIST_DIR}/../NeuralNote/Source/MidiFile
        ${CMAKE_CURRENT_LIST_DIR}/../NeuralNote/PluginSources
        ${CMAKE_CURRENT_LIST_DIR}/../NeuralNote/Source/UI)

file(GLOB_RECURSE nn_bridge_dirs LIST_DIRECTORIES true ${CMAKE_CURRENT_LIST_DIR}/../NeuralNote/*)
foreach (dir ${nn_bridge_dirs})
    IF (IS_DIRECTORY ${dir})
        target_include_directories(${PROJECT_NAME} PRIVATE ${dir})
    ENDIF ()
endforeach ()

foreach (dir ${lib_sources})
    IF (IS_DIRECTORY ${dir})
        target_include_directories(${PROJECT_NAME} PRIVATE ${dir})
    ENDIF ()
endforeach ()

target_compile_definitions(${PROJECT_NAME} PRIVATE
        NEURALNOTE_TEST_STORAGE=1
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_MODAL_LOOPS_PERMITTED=1
        # Enable the bridge code (normally set by the JUCE standalone wrapper).
        JUCE_STANDALONE_APPLICATION=1
        JucePlugin_Name="NeuralNote"
        JucePlugin_IsMidiEffect=0
        JucePlugin_IsSynth=0
        JucePlugin_WantsMidiInput=0
        JucePlugin_ProducesMidiOutput=1
        JucePlugin_VersionString="2.1.0")

target_link_libraries(${PROJECT_NAME} PRIVATE
        juce::juce_audio_utils
        juce::juce_cryptography
        juce::juce_dsp
        muscriptor_ggml
        tinysoundfont
        minimp3
        bin_data
        soundfont_data
        PUBLIC
        juce_recommended_config_flags
        juce_recommended_warning_flags)



