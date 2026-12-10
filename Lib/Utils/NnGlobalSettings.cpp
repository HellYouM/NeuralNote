// Modified by HellYouM for the NeuralNote fork.

//
// Created by Damien Ronssin on 29.08.26.
//

#include "NnGlobalSettings.h"

#include <JuceHeader.h>

#include "NNFileUtils.h"

namespace NnGlobalSettings
{

namespace
{

    const char* MODEL_SIZE_KEY = "modelSize";
    const char* EDITOR_SCALE_KEY = "editorScale";
    const char* TOOLTIPS_VISIBLE_KEY = "tooltipsVisible";
    const char* COMPUTE_DEVICE_KEY = "computeDevice";
    const char* COMPUTE_DEVICE_ORDINAL_KEY = "computeDeviceOrdinal";
    const char* CRASH_REPORTS_ENABLED_KEY = "crashReportsEnabled";
    const char* LOG_LEVEL_KEY = "logLevel";
    const char* DEMUCS_PYTHON_KEY = "demucsPython";
    const char* DEMUCS_ADAPTER_KEY = "demucsAdapter";
    const char* DEMUCS_CACHE_KEY = "demucsHuggingFaceCache";
    const char* DEMUCS_STORAGE_KEY = "demucsStemStorage";
    const char* DEMUCS_MODEL_KEY = "demucsModel";
    const char* DEMUCS_DEVICE_KEY = "demucsDevice";
    const char* DEMUCS_REVISION_KEY = "demucsModelRevision";
    const char* DEMUCS_TWO_GUITARS_KEY = "demucsTwoGuitars";

    const char* DEFAULT_DEMUCS_REVISION = "3c5ee475be622df764938de97e4281a7b07ffa58";
    const char* AUDIO_LOAD_DIRECTORY_KEY = "audioLoadDirectory";
    const char* MIDI_EXPORT_DIRECTORY_KEY = "midiExportDirectory";

    /**
     * Deleted by JUCE's own shutdown, while the message manager still exists: the file is a Timer,
     * and a timer must not outlive it.
     */
    struct Store : juce::DeletedAtShutdown {
        // Declared first so that it outlives the file, which takes a pointer to it and uses it while
        // saving from its own destructor.
        juce::InterProcessLock lock {"NeuralNoteGlobalSettings"};
        juce::PropertiesFile file;

        Store()
            : file(NNFileUtils::getGlobalSettingsFile(), _makeOptions(&lock))
        {
        }

        ~Store() override { clearSingletonInstance(); }

        static juce::PropertiesFile::Options _makeOptions(juce::InterProcessLock* inLock)
        {
            juce::PropertiesFile::Options options;

            // Negative leaves saving to us: a change is a set of keys, and _saveAllSettings
            // writes them in one go rather than one file write per setValue.
            options.millisecondsBeforeSaving = -1;
            options.storageFormat = juce::PropertiesFile::storeAsXML;

            // Several instances, in several hosts, can write at once.
            options.processLock = inLock;
            return options;
        }

        JUCE_DECLARE_SINGLETON_INLINE(Store, false)
    };

    juce::PropertiesFile& properties()
    {
        return Store::getInstance()->file;
    }

    /** Looks beside the executable and in the repository layout used by development builds. */
    juce::File _findAdapterScript()
    {
        juce::File directory = juce::File::getSpecialLocation(juce::File::currentExecutableFile).getParentDirectory();

        for (int depth = 0; depth < 8 && directory.isDirectory(); ++depth) {
            const juce::File candidate = directory.getChildFile("Tools/demucs_adapter/demucs_adapter.py");

            if (candidate.existsAsFile()) {
                return candidate;
            }

            directory = directory.getParentDirectory();
        }

        return {};
    }

    juce::String _defaultPython()
    {
        const juce::String configured =
            juce::SystemStats::getEnvironmentVariable("NEURALNOTE_DEMUCS_PYTHON", {});

        return configured.isNotEmpty() ? configured : juce::String("python3");
    }

    juce::String _defaultCache()
    {
        const juce::String configured =
            juce::SystemStats::getEnvironmentVariable("NEURALNOTE_DEMUCS_HF_HOME", {});

        if (configured.isNotEmpty()) {
            return configured;
        }

        const juce::String hfHome = juce::SystemStats::getEnvironmentVariable("HF_HOME", {});
        if (hfHome.isNotEmpty()) {
            return hfHome;
        }

        const juce::String xdgCache = juce::SystemStats::getEnvironmentVariable("XDG_CACHE_HOME", {});
        const juce::File cacheRoot = juce::File::isAbsolutePath(xdgCache)
            ? juce::File(xdgCache)
            : juce::File::getSpecialLocation(juce::File::userHomeDirectory).getChildFile(".cache");
        return cacheRoot.getChildFile("huggingface").getFullPathName();
    }

    DemucsSettings _defaultDemucsSettings()
    {
        DemucsSettings settings;
        settings.pythonExecutable = _defaultPython().toStdString();
        settings.adapterScript = _findAdapterScript().getFullPathName().toStdString();
        settings.huggingFaceCache = _defaultCache().toStdString();
        settings.storageDirectory = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory)
                                        .getChildFile("NeuralNote Stems")
                                        .getFullPathName()
                                        .toStdString();
        settings.model = "htdemucs_6s";
        settings.device = "cpu";
        settings.modelRevision = DEFAULT_DEMUCS_REVISION;
        return settings;
    }

    /** The stored directory, or empty if it is unset or no longer exists. The key is left as is,
        so a folder on an unmounted drive comes back once the drive does. */
    juce::File _getExistingDirectory(const char* inKey)
    {
        const juce::String path = properties().getValue(inKey);

        if (!juce::File::isAbsolutePath(path)) {
            return {};
        }

        const juce::File directory(path);
        return directory.isDirectory() ? directory : juce::File {};
    }

    /** Each getter means "what is stored, or the default in force", so writing them all back
        fills in the keys nobody has touched. The directory keys are left out: writing back their
        fallbacks would pin them, and only their own setters store them. */
    void _saveAllSettings()
    {
        auto& props = properties();

        props.setValue(MODEL_SIZE_KEY, modelSizeToString(getModelSize()));
        props.setValue(EDITOR_SCALE_KEY, getEditorScale());
        props.setValue(TOOLTIPS_VISIBLE_KEY, getTooltipsVisible());

        const ComputeDeviceChoice device = getComputeDevice();
        props.setValue(COMPUTE_DEVICE_KEY, juce::String(device.name));
        props.setValue(COMPUTE_DEVICE_ORDINAL_KEY, device.ordinal);
        props.setValue(CRASH_REPORTS_ENABLED_KEY, getCrashReportsEnabled());
        props.setValue(LOG_LEVEL_KEY, NnLogger::levelToString(getLogLevel()));

        const DemucsSettings demucs = getDemucsSettings();
        props.setValue(DEMUCS_PYTHON_KEY, juce::String(demucs.pythonExecutable));
        props.setValue(DEMUCS_ADAPTER_KEY, juce::String(demucs.adapterScript));
        props.setValue(DEMUCS_CACHE_KEY, juce::String(demucs.huggingFaceCache));
        props.setValue(DEMUCS_STORAGE_KEY, juce::String(demucs.storageDirectory));
        props.setValue(DEMUCS_MODEL_KEY, juce::String(demucs.model));
        props.setValue(DEMUCS_DEVICE_KEY, juce::String(demucs.device));
        props.setValue(DEMUCS_REVISION_KEY, juce::String(demucs.modelRevision));
        props.setValue(DEMUCS_TWO_GUITARS_KEY, demucs.twoGuitars);

        props.save();
    }

} // namespace

void reload()
{
    properties().reload();
}

ModelSize getModelSize()
{
    const juce::String name = properties().getValue(MODEL_SIZE_KEY);
    return modelSizeFromString(name.toRawUTF8(), DEFAULT_MODEL_SIZE);
}

void setModelSize(ModelSize inModelSize)
{
    NnLogger::write(NnLogger::Level::Info,
                    "NnGlobalSettings: model size: " + juce::String(modelSizeToString(inModelSize)));
    properties().setValue(MODEL_SIZE_KEY, modelSizeToString(inModelSize));
    _saveAllSettings();
}

double getEditorScale()
{
    return properties().getDoubleValue(EDITOR_SCALE_KEY, 1.0);
}

void setEditorScale(double inScale)
{
    properties().setValue(EDITOR_SCALE_KEY, inScale);
    _saveAllSettings();
}

bool getTooltipsVisible()
{
    return properties().getBoolValue(TOOLTIPS_VISIBLE_KEY, true);
}

void setTooltipsVisible(bool inVisible)
{
    properties().setValue(TOOLTIPS_VISIBLE_KEY, inVisible);
    _saveAllSettings();
}

ComputeDeviceChoice getComputeDevice()
{
    return {.name = properties().getValue(COMPUTE_DEVICE_KEY).toStdString(),
            .ordinal = std::max(0, properties().getIntValue(COMPUTE_DEVICE_ORDINAL_KEY, 0))};
}

void setComputeDevice(const ComputeDeviceChoice& inChoice)
{
    NnLogger::write(NnLogger::Level::Info,
                    "NnGlobalSettings: compute device: "
                        + (inChoice.isAuto() ? juce::String("auto")
                                             : juce::String(inChoice.name) + " #" + juce::String(inChoice.ordinal)));
    properties().setValue(COMPUTE_DEVICE_KEY, juce::String(inChoice.name));
    properties().setValue(COMPUTE_DEVICE_ORDINAL_KEY, inChoice.ordinal);
    _saveAllSettings();
}

bool getCrashReportsEnabled()
{
    return properties().getBoolValue(CRASH_REPORTS_ENABLED_KEY, false);
}

void setCrashReportsEnabled(bool inEnabled)
{
    properties().setValue(CRASH_REPORTS_ENABLED_KEY, inEnabled);
    _saveAllSettings();
}

NnLogger::Level getLogLevel()
{
    return NnLogger::levelFromString(properties().getValue(LOG_LEVEL_KEY), NnLogger::Level::Info);
}

void setLogLevel(NnLogger::Level inLevel)
{
    properties().setValue(LOG_LEVEL_KEY, NnLogger::levelToString(inLevel));
    _saveAllSettings();
}

DemucsSettings getDemucsSettings()
{
    const DemucsSettings defaults = _defaultDemucsSettings();
    auto& props = properties();
    DemucsSettings settings;
    settings.pythonExecutable =
        props.getValue(DEMUCS_PYTHON_KEY, juce::String(defaults.pythonExecutable)).toStdString();
    settings.adapterScript =
        props.getValue(DEMUCS_ADAPTER_KEY, juce::String(defaults.adapterScript)).toStdString();
    settings.huggingFaceCache =
        props.getValue(DEMUCS_CACHE_KEY, juce::String(defaults.huggingFaceCache)).toStdString();
    settings.storageDirectory =
        props.getValue(DEMUCS_STORAGE_KEY, juce::String(defaults.storageDirectory)).toStdString();
    settings.model = props.getValue(DEMUCS_MODEL_KEY, juce::String(defaults.model)).toStdString();
    settings.device = props.getValue(DEMUCS_DEVICE_KEY, juce::String(defaults.device)).toStdString();
    settings.modelRevision =
        props.getValue(DEMUCS_REVISION_KEY, juce::String(defaults.modelRevision)).toStdString();
    settings.twoGuitars = props.getBoolValue(DEMUCS_TWO_GUITARS_KEY, false);

    if (settings.modelRevision.empty()) {
        settings.modelRevision = defaults.modelRevision;
    }

    return settings;
}

void setDemucsSettings(const DemucsSettings& inSettings)
{
    auto& props = properties();
    props.setValue(DEMUCS_PYTHON_KEY, juce::String(inSettings.pythonExecutable));
    props.setValue(DEMUCS_ADAPTER_KEY, juce::String(inSettings.adapterScript));
    props.setValue(DEMUCS_CACHE_KEY, juce::String(inSettings.huggingFaceCache));
    props.setValue(DEMUCS_STORAGE_KEY, juce::String(inSettings.storageDirectory));
    props.setValue(DEMUCS_MODEL_KEY, juce::String(inSettings.model));
    props.setValue(DEMUCS_DEVICE_KEY, juce::String(inSettings.device));
    props.setValue(DEMUCS_REVISION_KEY, juce::String(inSettings.modelRevision));
    props.setValue(DEMUCS_TWO_GUITARS_KEY, inSettings.twoGuitars);
    _saveAllSettings();
}

juce::File getAudioLoadDirectory()
{
    return _getExistingDirectory(AUDIO_LOAD_DIRECTORY_KEY);
}

void setAudioLoadDirectory(const juce::File& inDirectory)
{
    properties().setValue(AUDIO_LOAD_DIRECTORY_KEY, inDirectory.getFullPathName());
    _saveAllSettings();
}

juce::File getMidiExportDirectory()
{
    const juce::File directory = _getExistingDirectory(MIDI_EXPORT_DIRECTORY_KEY);
    return directory == juce::File {} ? NNFileUtils::getDefaultMidiExportDirectory() : directory;
}

void setMidiExportDirectory(const juce::File& inDirectory)
{
    properties().setValue(MIDI_EXPORT_DIRECTORY_KEY, inDirectory.getFullPathName());
    _saveAllSettings();
}

} // namespace NnGlobalSettings
