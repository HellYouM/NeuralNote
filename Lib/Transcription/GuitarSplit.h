#ifndef NN_GUITARSPLIT_H
#define NN_GUITARSPLIT_H

#include <functional>
#include <string>
#include <vector>
#include <JuceHeader.h>

/** Stereo spatial estimates, not trained performer separation. No inference or Python involved. */
namespace GuitarSplit
{
inline constexpr const char* ALGORITHM = "stereo-softmask-v1";
inline constexpr int FFT_SIZE = 4096;
inline constexpr int HOP_SIZE = 1024;
inline constexpr int MASK_POWER = 2;

struct Result
{
    bool succeeded = false;
    std::string error;
    double commonGain = 1.0;
};

/**
 * Sum aligned stereo guitar/other/piano/vocals WAVs, then apply complementary left/right
 * energy masks to both channels. Uses bounded FFT/overlap-add buffers and a temporary float
 * spool; both 24-bit outputs get the same gain to avoid independent rescaling or clipping.
 * Preserves frame count, stereo, silence and timing. Existing outputs are never overwritten.
 * Call on a worker thread. Partial outputs and the spool are removed on failure/cancellation.
 */
Result createEstimates(const std::vector<juce::File>& inSources, const juce::File& inDirectory,
                       const std::function<bool()>& inCancelled = {});
}
#endif
