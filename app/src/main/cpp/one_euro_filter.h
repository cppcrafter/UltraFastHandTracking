#pragma once

#include <cmath>

/**
 * One Euro Filter (Casiez, Roussel, Vogel 2012) for a single scalar signal.
 *
 * Smooths jitter when the hand is almost still, but opens the cutoff
 * frequency with velocity, so fast strokes pass through with virtually no
 * lag. Timestamps are in seconds.
 */
class OneEuroFilter {
public:
    OneEuroFilter() = default;
    OneEuroFilter(float minCutoff, float beta, float dCutoff)
        : minCutoff_(minCutoff), beta_(beta), dCutoff_(dCutoff) {}

    void reset() {
        initialized_ = false;
        lastValue_ = 0.0f;
        lastDerivative_ = 0.0f;
        lastTimestamp_ = 0.0;
    }

    float filter(float value, double timestampSec) {
        if (!initialized_) {
            initialized_ = true;
            lastValue_ = value;
            lastTimestamp_ = timestampSec;
            return value;
        }
        double dt = timestampSec - lastTimestamp_;
        if (dt <= 0.0) dt = 1e-3;
        lastTimestamp_ = timestampSec;

        const float dx = (value - prevRaw_) / static_cast<float>(dt);
        const float alphaD = alpha(dCutoff_, dt);
        const float dHat = alphaD * dx + (1.0f - alphaD) * lastDerivative_;
        lastDerivative_ = dHat;

        const float cutoff = minCutoff_ + beta_ * std::fabs(dHat);
        const float alphaX = alpha(cutoff, dt);
        const float filtered = alphaX * value + (1.0f - alphaX) * lastValue_;
        lastValue_ = filtered;
        prevRaw_ = value;
        return filtered;
    }

private:
    static float alpha(float cutoff, double dt) {
        const double tau = 1.0 / (2.0 * 3.14159265358979323846 * cutoff);
        return static_cast<float>(1.0 / (1.0 + tau / dt));
    }

    float minCutoff_ = 1.0f;
    float beta_ = 0.03f;
    float dCutoff_ = 1.0f;

    bool initialized_ = false;
    float lastValue_ = 0.0f;
    float prevRaw_ = 0.0f;
    float lastDerivative_ = 0.0f;
    double lastTimestamp_ = 0.0;
};
