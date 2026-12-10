#include "GuitarSplit.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace GuitarSplit
{
Result createEstimates(const std::vector<juce::File>& inSources, const juce::File& inDirectory,
                       const std::function<bool()>& inCancelled)
{
    Result result;
    const auto cancelled = [&] { return inCancelled && inCancelled(); };
    const auto fail = [&](const char* message) { result.error = message; return result; };
    if (inSources.size() != 4 || !inDirectory.isDirectory()) return fail("Four native guitar-material stems are required.");

    juce::WavAudioFormat format;
    std::vector<std::unique_ptr<juce::AudioFormatReader>> readers;
    for (const auto& file : inSources) {
        std::unique_ptr<juce::InputStream> stream = file.createInputStream();
        if (!stream) return fail("A guitar-material stem could not be opened.");
        std::unique_ptr<juce::AudioFormatReader> reader(format.createReaderFor(stream.release(), true));
        if (!reader || reader->numChannels != 2 || reader->lengthInSamples <= 0)
            return fail("Two-guitar spatial separation requires stereo WAV stems.");
        if (!readers.empty() && (reader->sampleRate != readers.front()->sampleRate
                                || reader->lengthInSamples != readers.front()->lengthInSamples))
            return fail("The guitar-material stems are not aligned.");
        readers.push_back(std::move(reader));
    }
    const auto frames = readers.front()->lengthInSamples;
    const double sampleRate = readers.front()->sampleRate;
    const std::array<juce::File, 2> outputs {inDirectory.getChildFile("guitar_1.wav"),
                                           inDirectory.getChildFile("guitar_2.wav")};
    if (outputs[0].exists() || outputs[1].exists()) return fail("Guitar estimates already exist; they were not overwritten.");
    const auto spool = inDirectory.getNonexistentChildFile(".guitar-split", ".f32", false);
    bool published = false;
    const auto cleanup = juce::ScopeGuard([&] {
        spool.deleteFile();
        if (!published) for (const auto& output : outputs) output.deleteFile();
    });
    auto stream = spool.createOutputStream();
    if (!stream || !stream->openedOk()) return fail("The guitar-split spool could not be created.");

    juce::dsp::FFT fft(12);
    std::array<float, FFT_SIZE> window {}, weights {};
    std::array<std::array<float, FFT_SIZE * 2>, 2> spectra {};
    std::array<std::array<float, FFT_SIZE>, 2> accumulated {};
    std::array<float, HOP_SIZE * 4> interleaved {};
    juce::AudioBuffer<float> mixture(2, FFT_SIZE), scratch(2, FFT_SIZE), original(2, HOP_SIZE);
    for (int i = 0; i < FFT_SIZE; ++i)
        window[static_cast<std::size_t>(i)] = static_cast<float>(0.5 - 0.5 * std::cos(juce::MathConstants<double>::twoPi * i / FFT_SIZE));
    float peak = 0.0f;

    // Negative starts provide full overlap at sample zero, preserving leading silence and phase.
    for (juce::int64 start = -FFT_SIZE + HOP_SIZE; start < frames; start += HOP_SIZE) {
        if (cancelled()) return fail("Two-guitar separation cancelled.");
        mixture.clear();
        const int offset = static_cast<int>(std::max<juce::int64>(0, -start));
        const auto readStart = std::max<juce::int64>(0, start);
        const int count = static_cast<int>(std::min<juce::int64>(FFT_SIZE - offset, frames - readStart));
        for (const auto& reader : readers) {
            scratch.clear();
            if (count > 0 && !reader->read(&scratch, offset, count, readStart, true, true))
                return fail("A guitar-material stem could not be decoded.");
            for (int channel = 0; channel < 2; ++channel)
                mixture.addFrom(channel, 0, scratch, channel, 0, FFT_SIZE);
        }
        if (start >= 0)
            for (int ch = 0; ch < 2; ++ch) original.copyFrom(ch, 0, mixture, ch, 0, HOP_SIZE);
        for (int ch = 0; ch < 2; ++ch) {
            spectra[static_cast<std::size_t>(ch)].fill(0.0f);
            for (int i = 0; i < FFT_SIZE; ++i) {
                const float sample = mixture.getSample(ch, i);
                if (!std::isfinite(sample)) return fail("A guitar-material stem contains non-finite samples.");
                spectra[static_cast<std::size_t>(ch)][static_cast<std::size_t>(i)] = sample * window[static_cast<std::size_t>(i)];
            }
            fft.performRealOnlyForwardTransform(spectra[static_cast<std::size_t>(ch)].data(), true);
        }
        for (int bin = 0; bin <= FFT_SIZE / 2; ++bin) {
            const auto i = static_cast<std::size_t>(2 * bin);
            const double left = static_cast<double>(spectra[0][i]) * spectra[0][i]
                                + static_cast<double>(spectra[0][i + 1]) * spectra[0][i + 1];
            const double right = static_cast<double>(spectra[1][i]) * spectra[1][i]
                                 + static_cast<double>(spectra[1][i + 1]) * spectra[1][i + 1];
            const float mask = left + right > 1.0e-30 ? static_cast<float>(left / (left + right)) : 0.5f;
            for (auto& channel : spectra) { channel[i] *= mask; channel[i + 1] *= mask; }
        }
        for (int ch = 0; ch < 2; ++ch) {
            fft.performRealOnlyInverseTransform(spectra[static_cast<std::size_t>(ch)].data());
            for (int i = 0; i < FFT_SIZE; ++i)
                accumulated[static_cast<std::size_t>(ch)][static_cast<std::size_t>(i)] +=
                    spectra[static_cast<std::size_t>(ch)][static_cast<std::size_t>(i)] * window[static_cast<std::size_t>(i)];
        }
        for (int i = 0; i < FFT_SIZE; ++i) weights[static_cast<std::size_t>(i)] += window[static_cast<std::size_t>(i)] * window[static_cast<std::size_t>(i)];
        if (start >= 0) {
            const int emit = static_cast<int>(std::min<juce::int64>(HOP_SIZE, frames - start));
            for (int i = 0; i < emit; ++i)
                for (int ch = 0; ch < 2; ++ch) {
                    const auto index = static_cast<std::size_t>(i);
                    const bool silent = original.getSample(0, i) == 0.0f && original.getSample(1, i) == 0.0f;
                    const float one = silent ? 0.0f : accumulated[static_cast<std::size_t>(ch)][index] / weights[index];
                    const float two = original.getSample(ch, i) - one;
                    if (!std::isfinite(one) || !std::isfinite(two)) return fail("Guitar separation produced non-finite samples.");
                    interleaved[static_cast<std::size_t>(i * 4 + ch)] = one;
                    interleaved[static_cast<std::size_t>(i * 4 + 2 + ch)] = two;
                    peak = std::max({peak, std::abs(one), std::abs(two)});
                }
            if (!stream->write(interleaved.data(), static_cast<std::size_t>(emit * 4) * sizeof(float)))
                return fail("The guitar-split spool could not be written.");
        }
        for (auto& channel : accumulated) {
            std::move(channel.begin() + HOP_SIZE, channel.end(), channel.begin());
            std::fill(channel.end() - HOP_SIZE, channel.end(), 0.0f);
        }
        std::move(weights.begin() + HOP_SIZE, weights.end(), weights.begin());
        std::fill(weights.end() - HOP_SIZE, weights.end(), 0.0f);
    }
    stream->flush();
    if (stream->getStatus().failed()) return fail("The guitar-split spool could not be flushed.");
    stream.reset();
    result.commonGain = peak > 0.99f ? 0.99 / peak : 1.0;
    std::array<std::unique_ptr<juce::AudioFormatWriter>, 2> writers;
    for (int part = 0; part < 2; ++part) {
        std::unique_ptr<juce::OutputStream> out = outputs[static_cast<std::size_t>(part)].createOutputStream();
        if (!out) return fail("A guitar estimate could not be created.");
        writers[static_cast<std::size_t>(part)] = format.createWriterFor(out,
            juce::AudioFormatWriterOptions().withSampleRate(sampleRate).withNumChannels(2).withBitsPerSample(24));
        if (!writers[static_cast<std::size_t>(part)]) return fail("A guitar estimate could not be written.");
    }
    auto input = spool.createInputStream();
    if (!input) return fail("The guitar-split spool could not be reopened.");
    juce::AudioBuffer<float> block(2, HOP_SIZE);
    for (juce::int64 start = 0; start < frames; start += HOP_SIZE) {
        if (cancelled()) return fail("Two-guitar separation cancelled.");
        const int count = static_cast<int>(std::min<juce::int64>(HOP_SIZE, frames - start));
        const int bytes = count * 4 * static_cast<int>(sizeof(float));
        if (input->read(interleaved.data(), bytes) != bytes) return fail("The guitar-split spool is incomplete.");
        for (int part = 0; part < 2; ++part) {
            for (int ch = 0; ch < 2; ++ch)
                for (int i = 0; i < count; ++i)
                    block.setSample(ch, i, interleaved[static_cast<std::size_t>(i * 4 + part * 2 + ch)] * static_cast<float>(result.commonGain));
            if (!writers[static_cast<std::size_t>(part)]->writeFromAudioSampleBuffer(block, 0, count))
                return fail("A guitar estimate could not be written.");
        }
    }
    for (auto& writer : writers) writer.reset();
    published = result.succeeded = true;
    return result;
}
}
