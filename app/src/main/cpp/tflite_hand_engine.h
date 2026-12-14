#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include "one_euro_filter.h"

/** Rotated square ROI in image pixel coordinates (origin top-left, y down),
 *  MediaPipe NormalizedRect convention. `w == h == side` after square_long. */
struct RoiRect {
    float cx = 0.0f;
    float cy = 0.0f;
    float w = 0.0f;
    float h = 0.0f;
    float rotation = 0.0f;  // radians, NormalizedRect convention
};

struct HandPoints {
    bool present = false;
    float presence = 0.0f;
    // Normalized image coordinates: x right, y down (top-left origin), z from
    // the landmark model (relative depth, same scale as MediaPipe outputs).
    float lm[21][3] = {};
    char label[8] = {};  // "Left" / "Right" / ""
};

/** Immutable view of the tracker state, published by the inference thread
 *  through a seqlock and consumed by the render thread. */
struct TrackingSnapshot {
    bool tracking = false;  // true = ROI tracking of >=1 hand, false = palm search
    uint64_t sequence = 0;
    HandPoints hands[2] = {};
    RoiRect handRoi[2] = {};
    bool slotActive[2] = {false, false};
    float lastInferenceMs = 0.0f;
    float lastPalmMs = 0.0f;
    float inputLagMs = 0.0f;
};

/**
 * MediaPipe-free hand tracking engine on the raw TensorFlow Lite C API.
 *
 * Threading (3 async threads, lock-free data path):
 *  - capture: NDK Camera2 looper thread (camera2_ndk.cpp) -> SurfaceTexture
 *  - render/preprocess: GLSurfaceView thread (gl_preprocessor.cpp) pushes
 *    preprocessed tensors into a lock-free SPSC ring (one job in flight per
 *    stream: palm, or hand slot 0/1)
 *  - inference: this class' own thread with its own EGL context (needed by
 *    the GL backend of the GPU delegate); owns the SEARCH/TRACK state
 *    machine and publishes TrackingSnapshot through a seqlock.
 *
 * Pipeline constants are copied from the official MediaPipe graphs:
 *  - palm_detection_cpu.pbtxt: 192x192 letterboxed input, SSD anchors
 *    (4 layers, strides 8/16/16/16, min/max scale 0.1484375/0.75,
 *    fixed anchor size), TensorsToDetections (num_boxes=2016, num_coords=18,
 *    7 keypoints, sigmoid, score clip 100, reverse_output_order, scales 192,
 *    min score 0.5), NMS IoU 0.3 weighted.
 *  - palm_detection_detection_to_roi.pbtxt: wrist(0)->middle MCP(2) rotation
 *    target 90deg, RectTransformation scale 2.6/2.6 shift_y -0.5 square_long.
 *  - hand_landmark_cpu.pbtxt: 224x224 letterboxed ROI input, presence
 *    threshold 0.5, TensorsToLandmarks num=21 normalize_z 0.4.
 *  - hand_landmark_landmarks_to_roi.pbtxt: HandLandmarksToRect (wrist ->
 *    mean PIP rotation) + scale 2.0/2.0 shift_y -0.1 square_long.
 */
class TFLiteHandEngine {
public:
    struct Settings {
        bool useFp16Gpu = true;    // TfLiteGpuDelegateOptionsV2.is_precision_loss_allowed
        bool useOneEuro = true;
        int numThreads = 2;        // CPU fallback only
    };

    TFLiteHandEngine() = default;
    ~TFLiteHandEngine();

    TFLiteHandEngine(const TFLiteHandEngine&) = delete;
    TFLiteHandEngine& operator=(const TFLiteHandEngine&) = delete;

    /** Starts the inference thread. Model buffers must stay alive until stop(). */
    bool start(const uint8_t* palmModelData, size_t palmModelSize,
               const uint8_t* handModelData, size_t handModelSize,
               const Settings& settings);
    void stop();

    bool ready() const { return ready_.load(std::memory_order_acquire); }

    /**
     * Push one preprocessed frame. `input` is NHWC float32 0..1.
     * Returns false (frame dropped) if that stream already has a job
     * in flight or the ring is full — this is what prevents latency buildup.
     * slot: -1 = palm detection, 0/1 = hand landmark for that tracking slot.
     */
    bool submitPalm(std::vector<float>&& input, const RoiRect& fullFrameRoi,
                    int frameW, int frameH, int64_t captureNs);
    bool submitHand(int slot, std::vector<float>&& input, const RoiRect& roi,
                    int frameW, int frameH, int64_t captureNs);

    TrackingSnapshot snapshot() const;

private:
    struct Job {
        int type = 0;  // 0 palm, 1 hand
        int slot = -1;
        int64_t captureNs = 0;
        int frameW = 0;
        int frameH = 0;
        RoiRect roi{};
        std::vector<float> input;
    };

    struct Slot {
        bool active = false;
        RoiRect roi{};
        int lostFrames = 0;
        HandPoints last{};
        OneEuroFilter filters[63] = {};
    };

    void threadMain();
    bool initInterpretersOnThread();
    void shutdownInterpretersOnThread();
    void processJob(const Job& job);
    void processPalm(const float* boxes, const float* scores, int frameW, int frameH);
    void processHand(int slot, const Job& job);
    void publishSnapshot();

    static int64_t nowNs();

    Settings settings_{};
    std::atomic<bool> ready_{false};
    std::atomic<bool> stopRequested_{false};
    std::atomic<bool> palmBusy_{false};
    std::atomic<bool> handBusy_[2] = {false, false};

    // SPSC ring (render thread -> inference thread), 4 slots, lock-free.
    static constexpr int kRingSize = 4;
    Job ring_[kRingSize];
    std::atomic<uint32_t> ringHead_{0};  // producer index
    std::atomic<uint32_t> ringTail_{0};  // consumer index

    std::thread threadStorage_;

    // Telemetry (written by inference thread, read when publishing).
    std::atomic<float> lastInferenceMs_{0.0f};
    std::atomic<float> lastPalmMs_{0.0f};
    std::atomic<float> inputLagMs_{0.0f};

    // Seqlock-protected snapshot (inference thread -> render thread).
    mutable std::atomic<uint64_t> snapshotSeq_{0};
    mutable TrackingSnapshot snapshotStorage_{};
    Slot slots_[2];

    void* palmModel_ = nullptr;
    void* handModel_ = nullptr;
    void* palmInterp_ = nullptr;
    void* handInterp_ = nullptr;
    void* palmDelegate_ = nullptr;
    void* handDelegate_ = nullptr;
    void* eglDisplay_ = nullptr;
    void* eglContext_ = nullptr;
    void* eglSurface_ = nullptr;
    bool gpuActive_ = false;

    int palmBoxesTensor_ = -1;
    int palmScoresTensor_ = -1;
    int handLandmarksTensor_ = -1;
    int handFlagTensor_ = -1;
    int handHandednessTensor_ = -1;
    int handWorldTensor_ = -1;

    struct Anchor { float x, y; };
    std::vector<Anchor> anchors_;
};
