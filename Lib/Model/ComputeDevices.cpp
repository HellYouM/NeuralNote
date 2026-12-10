// Modified by HellYouM for the NeuralNote fork.

//
// Created by Damien Ronssin on 28.09.26.
//

#include "ComputeDevices.h"

#include <algorithm>
#include <chrono>
#include <future>

#include "NnLogger.h"

namespace ComputeDevices
{

namespace
{
    std::vector<msl::Device> listDevices()
    {
        NnLogger::write(NnLogger::Level::Info, "ComputeDevices: listing devices");

        std::vector<msl::Device> devices = msl::availableDevices();

        for (const msl::Device& device: devices) {
            NnLogger::write(NnLogger::Level::Info,
                            "ComputeDevices: " + juce::String(device.name) + " (" + juce::String(device.backend)
                                + (device.integrated ? ", integrated" : "") + "), "
                                + (device.memory_total > 0 ? juce::File::descriptionOfSizeInBytes(
                                                                 static_cast<juce::int64>(device.memory_total))
                                                           : juce::String("memory unknown")));
        }

        return devices;
    }

    struct ListingShutdown final : juce::DeletedAtShutdown
    {
        explicit ListingShutdown(std::shared_future<std::vector<msl::Device>> inFuture)
            : future(std::move(inFuture)) {}

        ~ListingShutdown() override { future.wait(); }

        std::shared_future<std::vector<msl::Device>> future;
    };

    /**
     * A copy per caller: a shared_future is safe across threads only through separate copies.
     * Join at JUCE shutdown, before C++ static teardown. Waiting only in the static future's
     * destructor is too late: GPU backend statics created by the worker can be destroyed first.
     */
    std::shared_future<std::vector<msl::Device>> listing()
    {
        static const std::shared_future<std::vector<msl::Device>> future = [] {
            auto pending = std::async(std::launch::async, listDevices).share();
            new ListingShutdown(pending); // Owned and deleted by JUCE before backend static teardown.
            return pending;
        }();
        return future;
    }

    /** @return How many devices before inIndex share its name. */
    int ordinalOf(const std::vector<msl::Device>& inDevices, std::size_t inIndex)
    {
        const std::string& name = inDevices[inIndex].name;
        return static_cast<int>(std::count_if(inDevices.begin(),
                                              inDevices.begin() + static_cast<std::ptrdiff_t>(inIndex),
                                              [&name](const msl::Device& inDevice) { return inDevice.name == name; }));
    }
} // namespace

void prepare()
{
    listing();
}

const std::vector<msl::Device>* tryGet()
{
    const auto future = listing();

    if (future.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        return nullptr;
    }

    return &future.get();
}

const std::vector<msl::Device>& get()
{
    return listing().get();
}

std::optional<std::size_t> resolve(const std::vector<msl::Device>& inDevices, const ComputeDeviceChoice& inChoice)
{
    if (inChoice.isAuto()) {
        return std::nullopt;
    }

    for (std::size_t i = 0; i < inDevices.size(); ++i) {
        if (choiceFor(inDevices, i) == inChoice) {
            return i;
        }
    }

    return std::nullopt;
}

ComputeDeviceChoice choiceFor(const std::vector<msl::Device>& inDevices, std::size_t inIndex)
{
    return {.name = inDevices[inIndex].name, .ordinal = ordinalOf(inDevices, inIndex)};
}

std::string label(const std::vector<msl::Device>& inDevices, std::size_t inIndex)
{
    const msl::Device& device = inDevices[inIndex];

    // Metal names the GPU after the chip, which is also what Apple calls the CPU.
    const std::string name = device.backend == "Metal" ? device.name + " GPU" : device.name;

    const int ordinal = ordinalOf(inDevices, inIndex);
    return ordinal == 0 ? name : name + " (" + std::to_string(ordinal + 1) + ")";
}

} // namespace ComputeDevices
