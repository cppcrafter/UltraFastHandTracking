#include "tflite_hand_engine.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <thread>

#include <EGL/egl.h>
#include <android/log.h>
#include <time.h>

#include "tensorflow/lite/core/c/c_api.h"
#include "tensorflow/lite/delegates/gpu/delegate.h"
#include "tensorflow/lite/delegates/gpu/delegate_options.h"

#define LOG_TAG "UltraFastEngine"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

constexpr float kPi = 3.14159265358979323846f;

// ---- Constants copied from the official MediaPipe graphs (see header) ----
constexpr int kPalmInputSize = 192;
constexpr int kHandInputSize = 224;
constexpr int kNumBoxes = 2016;
constexpr int kNumCoords = 18;       // box(4) + 7 keypoints * 2
constexpr int kNumKeypoints = 7;
constexpr float kScoreClip = 100.0f;
constexpr float kMinScore = 0.5f;    // palm_detection_cpu.pbtxt min_score_thresh
constexpr float kNmsIouThresh = 0.3f;
constexpr float kHandPresenceThresh = 0.5f;
constexpr float kNormalizeZ = 0.4f;  // hand_landmark_cpu.pbtxt normalize_z
constexpr int kMaxLostFrames = 3;    // consecutive hand_flag misses -> re-detect

float sigmoid(float x) {
    x = std::clamp(x, -kScoreClip, kScoreClip);
    return 1.0f / (1.0f + std::exp(-x));
}

float normalizeRadians(float a) {
    while (a > kPi) a -= 2.0f * kPi;
    while (a < -kPi) a += 2.0f * kPi;
    return a;
}

// RectTransformationCalculator::TransformRect ported to pixel space
// (NormalizedRect width/height multiplied by image size first, exactly as
// TransformNormalizedRect does internally). shift_* are applied with the
// pre-scale width/height, then square_long, then scale_x/scale_y.
RoiRect transformRect(const RoiRect& in, float scaleX, float scaleY,
                      float shiftY) {
    RoiRect rect = in;
    const float w = in.w;
    const float h = in.h;
    const float rot = in.rotation;
    const float xShift = -h * shiftY * std::sin(rot);
    const float yShift = h * shiftY * std::cos(rot);
    rect.cx += xShift;
    rect.cy += yShift;
    const float longSide = std::max(w, h);  // square_long: true
    rect.w = longSide * scaleX;
    rect.h = longSide * scaleY;
    return rect;
}

// DetectionsToRectsCalculator rotation: wrist keypoint (0) -> middle-finger
// MCP keypoint (2), target angle 90 degrees. Coordinates here are normalized
// image coords (y down); the atan2 argument uses -(dy) like upstream.
float palmDetectionRotation(float wristX, float wristY, float mcpX, float mcpY,
                            int frameW, int frameH) {
    const float x0 = wristX * frameW;
    const float y0 = wristY * frameH;
    const float x1 = mcpX * frameW;
    const float y1 = mcpY * frameH;
    return normalizeRadians(kPi * 0.5f - std::atan2(-(y1 - y0), x1 - x0));
}

struct PalmDetection {
    float xmin, ymin, w, h;
    float score = 0.0f;
    float kp[7][2] = {};  // normalized image coords (y down)
};

float boxIou(const PalmDetection& a, const PalmDetection& b) {
    const float x0 = std::max(a.xmin, b.xmin);
    const float y0 = std::max(a.ymin, b.ymin);
    const float x1 = std::min(a.xmin + a.w, b.xmin + b.w);
    const float y1 = std::min(a.ymin + a.h, b.ymin + b.h);
    const float inter = std::max(0.0f, x1 - x0) * std::max(0.0f, y1 - y0);
    const float areaA = std::max(0.0f, a.w) * std::max(0.0f, a.h);
    const float areaB = std::max(0.0f, b.w) * std::max(0.0f, b.h);
    const float uni = areaA + areaB - inter;
    return uni > 0.0f ? inter / uni : 0.0f;
}

// Weighted NMS (NonMaxSuppressionCalculator, algorithm: WEIGHTED, IoU > 0.3):
// suppressed boxes are merged into the winner weighted by score.
std::vector<PalmDetection> weightedNms(std::vector<PalmDetection> dets, int maxKeep) {
    std::sort(dets.begin(), dets.end(),
              [](const PalmDetection& a, const PalmDetection& b) { return a.score > b.score; });
    std::vector<PalmDetection> kept;
    std::vector<char> suppressed(dets.size(), 0);
    for (size_t i = 0; i < dets.size() && static_cast<int>(kept.size()) < maxKeep; ++i) {
        if (suppressed[i]) continue;
        PalmDetection best = dets[i];
        float weightSum = best.score;
        for (size_t j = i + 1; j < dets.size(); ++j) {
            if (suppressed[j]) continue;
            if (boxIou(best, dets[j]) > kNmsIouThresh) {
                suppressed[j] = 1;
                const float w = dets[j].score;
                const float total = weightSum + w;
                if (total > 0.0f) {
                    const float a = weightSum / total;
                    const float b = w / total;
                    best.xmin = best.xmin * a + dets[j].xmin * b;
                    best.ymin = best.ymin * a + dets[j].ymin * b;
                    best.w = best.w * a + dets[j].w * b;
                    best.h = best.h * a + dets[j].h * b;
                    for (int k = 0; k < 7; ++k) {
                        best.kp[k][0] = best.kp[k][0] * a + dets[j].kp[k][0] * b;
                        best.kp[k][1] = best.kp[k][1] * a + dets[j].kp[k][1] * b;
                    }
                }
                weightSum = total;
            }
        }
        kept.push_back(best);
    }
    return kept;
}

// PalmDetection -> ROI (palm_detection_detection_to_roi.pbtxt):
// DetectionsToRects (rotation wrist->middle MCP, target 90deg), then
// RectTransformation scale 2.6 / shift_y -0.5 / square_long.
RoiRect palmToRoi(const PalmDetection& det, int frameW, int frameH) {
    RoiRect rect;
    rect.cx = (det.xmin + det.w * 0.5f) * frameW;
    rect.cy = (det.ymin + det.h * 0.5f) * frameH;
    rect.w = det.w * frameW;
    rect.h = det.h * frameH;
    rect.rotation = palmDetectionRotation(det.kp[0][0], det.kp[0][1],
                                          det.kp[2][0], det.kp[2][1], frameW, frameH);
    return transformRect(rect, 2.6f, 2.6f, -0.5f);
}

// HandLandmarksToRectCalculator port (rotation from wrist to the mean of
// index-PIP(4), middle-PIP(6), ring-PIP(8) — see ComputeRotation upstream),
// then RectTransformation scale 2.0 / shift_y -0.1 / square_long
// (hand_landmark_landmarks_to_roi.pbtxt).
// landmarks are normalized image coords (y down) for this hand.
RoiRect landmarksToRoi(const HandPoints& hand, int frameW, int frameH) {
    const float x0 = hand.lm[0][0] * frameW;
    const float y0 = hand.lm[0][1] * frameH;
    float x1 = (hand.lm[4][0] + hand.lm[8][0]) * 0.5f;
    float y1 = (hand.lm[4][1] + hand.lm[8][1]) * 0.5f;
    x1 = (x1 + hand.lm[6][0]) * 0.5f * frameW;
    y1 = (y1 + hand.lm[6][1]) * 0.5f * frameH;
    const float rotation = normalizeRadians(kPi * 0.5f - std::atan2(-(y1 - y0), x1 - x0));
    const float reverse = -rotation;

    float minX = 1e30f, maxX = -1e30f, minY = 1e30f, maxY = -1e30f;
    for (int i = 0; i < 21; ++i) {
        minX = std::min(minX, hand.lm[i][0]);
        maxX = std::max(maxX, hand.lm[i][0]);
        minY = std::min(minY, hand.lm[i][1]);
        maxY = std::max(maxY, hand.lm[i][1]);
    }
    const float centerNormX = (minX + maxX) * 0.5f;
    const float centerNormY = (minY + maxY) * 0.5f;

    float pMinX = 1e30f, pMaxX = -1e30f, pMinY = 1e30f, pMaxY = -1e30f;
    const float cosR = std::cos(reverse);
    const float sinR = std::sin(reverse);
    for (int i = 0; i < 21; ++i) {
        const float ox = (hand.lm[i][0] - centerNormX) * frameW;
        const float oy = (hand.lm[i][1] - centerNormY) * frameH;
        const float px = ox * cosR - oy * sinR;
        const float py = ox * sinR + oy * cosR;
        pMinX = std::min(pMinX, px); pMaxX = std::max(pMaxX, px);
        pMinY = std::min(pMinY, py); pMaxY = std::max(pMaxY, py);
    }
    const float projCx = (pMinX + pMaxX) * 0.5f;
    const float projCy = (pMinY + pMaxY) * 0.5f;
    const float cosF = std::cos(rotation);
    const float sinF = std::sin(rotation);
    RoiRect rect;
    rect.cx = projCx * cosF - projCy * sinF + centerNormX * frameW;
    rect.cy = projCx * sinF + projCy * cosF + centerNormY * frameH;
    rect.w = pMaxX - pMinX;
    rect.h = pMaxY - pMinY;
    rect.rotation = rotation;
    return transformRect(rect, 2.0f, 2.0f, -0.1f);
}

int tensorElementCount(const TfLiteTensor* tensor) {
    int count = 1;
    const int dims = TfLiteTensorNumDims(tensor);
    for (int i = 0; i < dims; ++i) count *= TfLiteTensorDim(tensor, i);
    return count;
}

int lastDim(const TfLiteTensor* tensor) {
    const int dims = TfLiteTensorNumDims(tensor);
    return dims > 0 ? TfLiteTensorDim(tensor, dims - 1) : 0;
}

}  // namespace

TFLiteHandEngine::~TFLiteHandEngine() { stop(); }

int64_t TFLiteHandEngine::nowNs() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

bool TFLiteHandEngine::start(const uint8_t* palmModelData, size_t palmModelSize,
                             const uint8_t* handModelData, size_t handModelSize,
                             const Settings& settings) {
    settings_ = settings;
    palmModel_ = TfLiteModelCreate(palmModelData, palmModelSize);
    handModel_ = TfLiteModelCreate(handModelData, handModelSize);
    if (!palmModel_ || !handModel_) {
        LOGE("TfLiteModelCreate failed (palm=%p hand=%p)", palmModel_, handModel_);
        return false;
    }
    stopRequested_.store(false, std::memory_order_release);
    threadStorage_ = std::thread(&TFLiteHandEngine::threadMain, this);
    return true;
}

void TFLiteHandEngine::stop() {
    if (!threadStorage_.joinable()) {
        // Still clean up models if the thread never started.
        if (palmModel_) { TfLiteModelDelete(static_cast<TfLiteModel*>(palmModel_)); palmModel_ = nullptr; }
        if (handModel_) { TfLiteModelDelete(static_cast<TfLiteModel*>(handModel_)); handModel_ = nullptr; }
        return;
    }
    stopRequested_.store(true, std::memory_order_release);
    threadStorage_.join();
    if (palmModel_) { TfLiteModelDelete(static_cast<TfLiteModel*>(palmModel_)); palmModel_ = nullptr; }
    if (handModel_) { TfLiteModelDelete(static_cast<TfLiteModel*>(handModel_)); handModel_ = nullptr; }
}

bool TFLiteHandEngine::submitPalm(std::vector<float>&& input, const RoiRect& fullFrameRoi,
                                  int frameW, int frameH, int64_t captureNs) {
    if (palmBusy_.load(std::memory_order_acquire)) return false;
    const uint32_t head = ringHead_.load(std::memory_order_relaxed);
    const uint32_t tail = ringTail_.load(std::memory_order_acquire);
    if (head - tail >= static_cast<uint32_t>(kRingSize)) return false;
    Job& job = ring_[head % kRingSize];
    job.type = 0;
    job.slot = -1;
    job.captureNs = captureNs;
    job.frameW = frameW;
    job.frameH = frameH;
    job.roi = fullFrameRoi;
    job.input = std::move(input);
    palmBusy_.store(true, std::memory_order_release);
    ringHead_.store(head + 1, std::memory_order_release);
    return true;
}

bool TFLiteHandEngine::submitHand(int slot, std::vector<float>&& input, const RoiRect& roi,
                                  int frameW, int frameH, int64_t captureNs) {
    if (slot < 0 || slot > 1) return false;
    if (handBusy_[slot].load(std::memory_order_acquire)) return false;
    const uint32_t head = ringHead_.load(std::memory_order_relaxed);
    const uint32_t tail = ringTail_.load(std::memory_order_acquire);
    if (head - tail >= static_cast<uint32_t>(kRingSize)) return false;
    Job& job = ring_[head % kRingSize];
    job.type = 1;
    job.slot = slot;
    job.captureNs = captureNs;
    job.frameW = frameW;
    job.frameH = frameH;
    job.roi = roi;
    job.input = std::move(input);
    handBusy_[slot].store(true, std::memory_order_release);
    ringHead_.store(head + 1, std::memory_order_release);
    return true;
}

TrackingSnapshot TFLiteHandEngine::snapshot() const {
    TrackingSnapshot out;
    for (;;) {
        const uint64_t before = snapshotSeq_.load(std::memory_order_acquire);
        if (before & 1ULL) {
            std::this_thread::yield();
            continue;
        }
        out = snapshotStorage_;
        const uint64_t after = snapshotSeq_.load(std::memory_order_acquire);
        if (before == after) break;
    }
    return out;
}

void TFLiteHandEngine::publishSnapshot() {
    TrackingSnapshot next;
    next.tracking = slots_[0].active || slots_[1].active;
    next.slotActive[0] = slots_[0].active;
    next.slotActive[1] = slots_[1].active;
    next.handRoi[0] = slots_[0].roi;
    next.handRoi[1] = slots_[1].roi;
    for (int i = 0; i < 2; ++i) {
        next.hands[i] = slots_[i].last;
        next.hands[i].present = slots_[i].active && slots_[i].last.present;
    }
    next.lastInferenceMs = lastInferenceMs_.load(std::memory_order_relaxed);
    next.lastPalmMs = lastPalmMs_.load(std::memory_order_relaxed);
    next.inputLagMs = inputLagMs_.load(std::memory_order_relaxed);

    uint64_t seq = snapshotSeq_.load(std::memory_order_relaxed);
    snapshotSeq_.store(seq + 1, std::memory_order_relaxed);  // odd: write in progress
    snapshotStorage_ = next;
    snapshotSeq_.store(seq + 2, std::memory_order_release);  // even: stable
}

void TFLiteHandEngine::threadMain() {
    if (!initInterpretersOnThread()) {
        LOGE("interpreter init failed");
        stopRequested_.store(true, std::memory_order_release);
        ready_.store(false, std::memory_order_release);
        return;
    }
    ready_.store(true, std::memory_order_release);
    publishSnapshot();

    while (!stopRequested_.load(std::memory_order_acquire)) {
        const uint32_t tail = ringTail_.load(std::memory_order_relaxed);
        const uint32_t head = ringHead_.load(std::memory_order_acquire);
        if (tail == head) {
            std::this_thread::sleep_for(std::chrono::microseconds(500));
            continue;
        }
        // Process in place: the SPSC ring guarantees the producer cannot
        // overwrite this slot until tail advances below.
        Job& job = ring_[tail % kRingSize];
        const int jobType = job.type;
        const int jobSlot = job.slot;
        const int64_t captureNs = job.captureNs;

        const int64_t t0 = nowNs();
        processJob(job);
        const int64_t t1 = nowNs();
        const float inferMs = static_cast<float>(t1 - t0) / 1e6f;
        lastInferenceMs_.store(inferMs, std::memory_order_relaxed);
        if (jobType == 0) lastPalmMs_.store(inferMs, std::memory_order_relaxed);
        inputLagMs_.store(
            captureNs > 0 ? static_cast<float>(t1 - captureNs) / 1e6f : 0.0f,
            std::memory_order_relaxed);

        if (jobType == 0) {
            palmBusy_.store(false, std::memory_order_release);
        } else if (jobSlot >= 0 && jobSlot < 2) {
            handBusy_[jobSlot].store(false, std::memory_order_release);
        }
        publishSnapshot();
        ringTail_.store(tail + 1, std::memory_order_release);
    }
    shutdownInterpretersOnThread();
}

bool TFLiteHandEngine::initInterpretersOnThread() {
    // Dedicated EGL context on this thread: the GPU delegate's GL backend
    // requires a current GL context on the invoking thread.
    EGLDisplay display = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if (display != EGL_NO_DISPLAY && eglInitialize(display, nullptr, nullptr) == EGL_TRUE) {
        const EGLint configAttribs[] = {
            EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
            EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
            EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
            EGL_NONE,
        };
        EGLConfig config = nullptr;
        EGLint numConfigs = 0;
        if (eglChooseConfig(display, configAttribs, &config, 1, &numConfigs) == EGL_TRUE && numConfigs > 0) {
            const EGLint ctxAttribs[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
            EGLContext context = eglCreateContext(display, config, EGL_NO_CONTEXT, ctxAttribs);
            const EGLint pbufAttribs[] = {EGL_WIDTH, 64, EGL_HEIGHT, 64, EGL_NONE};
            EGLSurface surface = eglCreatePbufferSurface(display, config, pbufAttribs);
            if (context != EGL_NO_CONTEXT && surface != EGL_NO_SURFACE &&
                eglMakeCurrent(display, surface, surface, context) == EGL_TRUE) {
                eglDisplay_ = display;
                eglContext_ = context;
                eglSurface_ = surface;
            } else {
                if (surface != EGL_NO_SURFACE) eglDestroySurface(display, surface);
                if (context != EGL_NO_CONTEXT) eglDestroyContext(display, context);
                eglTerminate(display);
            }
        } else {
            eglTerminate(display);
        }
    }

    auto makeDelegate = [this]() -> TfLiteDelegate* {
        if (!eglContext_) return nullptr;  // GL backend needs our EGL context
        TfLiteGpuDelegateOptionsV2 options = TfLiteGpuDelegateOptionsV2Default();
        options.is_precision_loss_allowed = settings_.useFp16Gpu ? 1 : 0;
        options.inference_preference = TFLITE_GPU_INFERENCE_PREFERENCE_FAST_SINGLE_ANSWER;
        options.inference_priority1 = TFLITE_GPU_INFERENCE_PRIORITY_MIN_LATENCY;
        options.inference_priority2 = TFLITE_GPU_INFERENCE_PRIORITY_MAX_PRECISION;
        options.inference_priority3 = TFLITE_GPU_INFERENCE_PRIORITY_AUTO;
        TfLiteDelegate* delegate = TfLiteGpuDelegateV2Create(&options);
        return delegate;
    };

    struct InterpResult { TfLiteInterpreter* interp = nullptr; TfLiteDelegate* delegate = nullptr; };
    auto createInterp = [&](TfLiteModel* model, bool tryGpu) -> InterpResult {
        TfLiteInterpreterOptions* options = TfLiteInterpreterOptionsCreate();
        TfLiteDelegate* delegate = nullptr;
        if (tryGpu) {
            delegate = makeDelegate();
            if (delegate) {
                TfLiteInterpreterOptionsAddDelegate(options, delegate);
            }
        }
        if (!delegate) {
            TfLiteInterpreterOptionsSetNumThreads(options, settings_.numThreads);
        }
        TfLiteInterpreter* interp = TfLiteInterpreterCreate(model, options);
        TfLiteInterpreterOptionsDelete(options);
        if (!interp && delegate) {
            TfLiteGpuDelegateV2Delete(delegate);
            delegate = nullptr;
            TfLiteInterpreterOptions* cpuOptions = TfLiteInterpreterOptionsCreate();
            TfLiteInterpreterOptionsSetNumThreads(cpuOptions, settings_.numThreads);
            interp = TfLiteInterpreterCreate(model, cpuOptions);
            TfLiteInterpreterOptionsDelete(cpuOptions);
        }
        return {interp, delegate};
    };

    {
        auto r = createInterp(static_cast<TfLiteModel*>(palmModel_), true);
        palmInterp_ = r.interp;
        palmDelegate_ = r.delegate;
    }
    {
        auto r = createInterp(static_cast<TfLiteModel*>(handModel_), true);
        handInterp_ = r.interp;
        handDelegate_ = r.delegate;
    }
    gpuActive_ = palmDelegate_ != nullptr || handDelegate_ != nullptr;
    if (!palmInterp_ || !handInterp_) {
        LOGE("TfLiteInterpreterCreate failed (palm=%p hand=%p)", palmInterp_, handInterp_);
        return false;
    }
    if (TfLiteInterpreterAllocateTensors(static_cast<TfLiteInterpreter*>(palmInterp_)) != kTfLiteOk ||
        TfLiteInterpreterAllocateTensors(static_cast<TfLiteInterpreter*>(handInterp_)) != kTfLiteOk) {
        LOGE("TfLiteInterpreterAllocateTensors failed");
        return false;
    }
    LOGI("interpreters ready, gpuDelegate=%d", gpuActive_ ? 1 : 0);

    // Identify palm output tensors by shape: boxes are [1,2016,18],
    // scores are [1,2016,1] (order in the file is not assumed).
    {
        auto* interp = static_cast<TfLiteInterpreter*>(palmInterp_);
        const int count = TfLiteInterpreterGetOutputTensorCount(interp);
        const int* indices = TfLiteInterpreterOutputTensorIndices(interp);
        for (int i = 0; i < count; ++i) {
            const TfLiteTensor* t = TfLiteInterpreterGetOutputTensor(interp, indices[i]);
            if (lastDim(t) == kNumCoords) palmBoxesTensor_ = indices[i];
            else if (tensorElementCount(t) == kNumBoxes) palmScoresTensor_ = indices[i];
        }
    }
    // Identify hand output tensors by element count: 63 landmarks,
    // 1 presence flag, 2 handedness, 63 world landmarks.
    {
        auto* interp = static_cast<TfLiteInterpreter*>(handInterp_);
        const int count = TfLiteInterpreterGetOutputTensorCount(interp);
        const int* indices = TfLiteInterpreterOutputTensorIndices(interp);
        int seen63 = 0;
        for (int i = 0; i < count; ++i) {
            const TfLiteTensor* t = TfLiteInterpreterGetOutputTensor(interp, indices[i]);
            const int n = tensorElementCount(t);
            if (n == 63) {
                if (seen63 == 0) handLandmarksTensor_ = indices[i];
                else handWorldTensor_ = indices[i];
                ++seen63;
            } else if (n == 1) {
                handFlagTensor_ = indices[i];
            } else if (n == 2) {
                handHandednessTensor_ = indices[i];
            }
        }
    }

    // SSD anchors: exact port of SsdAnchorsCalculator::GenerateAnchors for
    // palm_detection_cpu.pbtxt (4 layers; merged strides 8 / 16,16,16;
    // min_scale 0.1484375, max_scale 0.75; fixed_anchor_size=true;
    // interpolated_scale_aspect_ratio defaults to 1.0 in the proto, which is
    // what makes the total come out at exactly 2016 anchors).
    anchors_.clear();
    anchors_.reserve(kNumBoxes);
    {
        const int strides[4] = {8, 16, 16, 16};
        const float minScale = 0.1484375f;
        const float maxScale = 0.75f;
        auto calculateScale = [&](int index) {
            return minScale + (maxScale - minScale) * index / 3.0f;
        };
        int layerId = 0;
        while (layerId < 4) {
            int lastSameStride = layerId;
            std::vector<float> scales;
            while (lastSameStride < 4 && strides[lastSameStride] == strides[layerId]) {
                const float scale = calculateScale(lastSameStride);
                scales.push_back(scale);  // aspect_ratio == 1.0
                const float nextScale = (lastSameStride == 3)
                    ? 1.0f
                    : calculateScale(lastSameStride + 1);
                scales.push_back(std::sqrt(scale * nextScale));  // interpolated (default 1.0)
                ++lastSameStride;
            }
            const int stride = strides[layerId];
            const int fmapW = (kPalmInputSize + stride - 1) / stride;
            const int fmapH = fmapW;
            for (int y = 0; y < fmapH; ++y) {
                for (int x = 0; x < fmapW; ++x) {
                    for (size_t a = 0; a < scales.size(); ++a) {
                        anchors_.push_back({(x + 0.5f) / fmapW, (y + 0.5f) / fmapH});
                    }
                }
            }
            layerId = lastSameStride;
        }
    }
    LOGI("anchors generated: %zu (expected %d)", anchors_.size(), kNumBoxes);
    if (static_cast<int>(anchors_.size()) != kNumBoxes) {
        LOGE("anchor count mismatch: %zu != %d", anchors_.size(), kNumBoxes);
        return false;
    }
    return true;
}

void TFLiteHandEngine::shutdownInterpretersOnThread() {
    if (palmInterp_) { TfLiteInterpreterDelete(static_cast<TfLiteInterpreter*>(palmInterp_)); palmInterp_ = nullptr; }
    if (handInterp_) { TfLiteInterpreterDelete(static_cast<TfLiteInterpreter*>(handInterp_)); handInterp_ = nullptr; }
    if (palmDelegate_) { TfLiteGpuDelegateV2Delete(static_cast<TfLiteDelegate*>(palmDelegate_)); palmDelegate_ = nullptr; }
    if (handDelegate_) { TfLiteGpuDelegateV2Delete(static_cast<TfLiteDelegate*>(handDelegate_)); handDelegate_ = nullptr; }
    if (eglSurface_) {
        eglMakeCurrent(static_cast<EGLDisplay>(eglDisplay_), EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        eglDestroySurface(static_cast<EGLDisplay>(eglDisplay_), static_cast<EGLSurface>(eglSurface_));
        eglSurface_ = nullptr;
    }
    if (eglContext_) { eglDestroyContext(static_cast<EGLDisplay>(eglDisplay_), static_cast<EGLContext>(eglContext_)); eglContext_ = nullptr; }
    if (eglDisplay_) { eglTerminate(static_cast<EGLDisplay>(eglDisplay_)); eglDisplay_ = nullptr; }
}

void TFLiteHandEngine::processJob(const Job& job) {
    if (job.type == 0) {
        auto* interp = static_cast<TfLiteInterpreter*>(palmInterp_);
        TfLiteTensor* input = TfLiteInterpreterGetInputTensor(interp, 0);
        if (TfLiteTensorCopyFromBuffer(input, job.input.data(),
                                       job.input.size() * sizeof(float)) != kTfLiteOk) {
            LOGE("palm CopyFromBuffer failed");
            return;
        }
        if (TfLiteInterpreterInvoke(interp) != kTfLiteOk) {
            LOGE("palm Invoke failed");
            return;
        }
        const TfLiteTensor* boxesT = TfLiteInterpreterGetOutputTensor(interp, palmBoxesTensor_);
        const TfLiteTensor* scoresT = TfLiteInterpreterGetOutputTensor(interp, palmScoresTensor_);
        if (!boxesT || !scoresT) return;
        const float* boxes = static_cast<const float*>(TfLiteTensorData(boxesT));
        const float* scores = static_cast<const float*>(TfLiteTensorData(scoresT));
        processPalm(boxes, scores, job.frameW, job.frameH);
    } else {
        processHand(job.slot, job);
    }
}

void TFLiteHandEngine::processPalm(const float* boxes, const float* scores,
                                   int frameW, int frameH) {
    // TensorsToDetectionsCalculator::DecodeBoxes with reverse_output_order:
    // raw = (x, y, w, h, kp...)
    //   center = raw/192 * anchorSize(1) + anchorCenter, size = raw/192 * 1
    std::vector<PalmDetection> dets;
    dets.reserve(64);
    for (int i = 0; i < kNumBoxes; ++i) {
        const float score = sigmoid(scores[i]);
        if (score < kMinScore) continue;
        const float* raw = &boxes[i * kNumCoords];
        PalmDetection det;
        const float cx = raw[0] / 192.0f + anchors_[i].x;
        const float cy = raw[1] / 192.0f + anchors_[i].y;
        const float w = raw[2] / 192.0f;
        const float h = raw[3] / 192.0f;
        if (w <= 0.0f || h <= 0.0f) continue;
        det.xmin = cx - w * 0.5f;
        det.ymin = cy - h * 0.5f;
        det.w = w;
        det.h = h;
        det.score = score;
        for (int k = 0; k < kNumKeypoints; ++k) {
            det.kp[k][0] = raw[4 + k * 2 + 0] / 192.0f + anchors_[i].x;
            det.kp[k][1] = raw[4 + k * 2 + 1] / 192.0f + anchors_[i].y;
        }
        dets.push_back(det);
    }
    std::vector<PalmDetection> kept = weightedNms(std::move(dets), 2);

    // Letterbox removal: detections are in the 192x192 letterboxed tensor
    // space. Our palm preprocessor renders the letterbox-equivalent crop
    // (square of side max(frameW, frameH) centered on the frame) into the
    // tensor, so tensor-normalized coords map as:
    //   px = center + (coord - 0.5) * side, then normalize by frame size.
    const float side = static_cast<float>(std::max(frameW, frameH));
    const float cxPx = frameW * 0.5f;
    const float cyPx = frameH * 0.5f;
    auto toImageNorm = [&](float tx, float ty, float& nx, float& ny) {
        nx = (cxPx + (tx - 0.5f) * side) / frameW;
        ny = (cyPx + (ty - 0.5f) * side) / frameH;
    };

    for (int s = 0; s < 2; ++s) {
        slots_[s].active = false;
        slots_[s].last = HandPoints{};
    }
    for (size_t i = 0; i < kept.size() && i < 2; ++i) {
        PalmDetection& det = kept[i];
        PalmDetection imageDet = det;
        float nx, ny;
        toImageNorm(det.xmin, det.ymin, imageDet.xmin, imageDet.ymin);
        // width/height in tensor space -> image space (same pixel delta)
        imageDet.w = det.w * side / frameW;
        imageDet.h = det.h * side / frameH;
        for (int k = 0; k < 7; ++k) {
            toImageNorm(det.kp[k][0], det.kp[k][1], nx, ny);
            imageDet.kp[k][0] = nx;
            imageDet.kp[k][1] = ny;
        }
        slots_[i].roi = palmToRoi(imageDet, frameW, frameH);
        slots_[i].active = true;
        slots_[i].lostFrames = 0;
        for (auto& f : slots_[i].filters) f.reset();
    }
}

void TFLiteHandEngine::processHand(int slot, const Job& job) {
    if (slot < 0 || slot > 1) return;
    auto* interp = static_cast<TfLiteInterpreter*>(handInterp_);
    TfLiteTensor* input = TfLiteInterpreterGetInputTensor(interp, 0);
    if (TfLiteTensorCopyFromBuffer(input, job.input.data(),
                                   job.input.size() * sizeof(float)) != kTfLiteOk) {
        LOGE("hand CopyFromBuffer failed");
        return;
    }
    if (TfLiteInterpreterInvoke(interp) != kTfLiteOk) {
        LOGE("hand Invoke failed");
        return;
    }
    const TfLiteTensor* flagT = TfLiteInterpreterGetOutputTensor(interp, handFlagTensor_);
    const TfLiteTensor* lmT = TfLiteInterpreterGetOutputTensor(interp, handLandmarksTensor_);
    if (!flagT || !lmT) return;
    const float* flag = static_cast<const float*>(TfLiteTensorData(flagT));
    const float presence = flag[0];  // model hand_flag output (already a probability)
    Slot& s = slots_[slot];
    if (presence < kHandPresenceThresh) {
        s.lostFrames++;
        s.last.present = false;
        if (s.lostFrames >= kMaxLostFrames) {
            s.active = false;
        }
        return;
    }
    s.lostFrames = 0;

    const float* raw = static_cast<const float*>(TfLiteTensorData(lmT));
    HandPoints hand;
    hand.present = true;
    hand.presence = presence;

    // Handedness (binary classification over the 2-value tensor).
    if (handHandednessTensor_ >= 0) {
        const TfLiteTensor* handedT = TfLiteInterpreterGetOutputTensor(interp, handHandednessTensor_);
        const float* hv = static_cast<const float*>(TfLiteTensorData(handedT));
        const char* label = (hv[1] > hv[0]) ? "Right" : "Left";
        std::strncpy(hand.label, label, sizeof(hand.label) - 1);
    }

    // TensorsToLandmarksCalculator: x = raw/224, y = raw/224,
    // z = raw/224/normalize_z; then project out of the ROI (square crop, no
    // letterbox padding because square_long makes the ROI square).
    const RoiRect& roi = job.roi;
    const float cosR = std::cos(roi.rotation);
    const float sinR = std::sin(roi.rotation);
    const double ts = job.captureNs > 0 ? job.captureNs / 1e9 : 0.0;
    for (int i = 0; i < 21; ++i) {
        const float tx = raw[i * 3 + 0] / static_cast<float>(kHandInputSize);
        const float ty = raw[i * 3 + 1] / static_cast<float>(kHandInputSize);
        float tz = raw[i * 3 + 2] / static_cast<float>(kHandInputSize) / kNormalizeZ;
        // tensor (down coords) -> ROI pixel offsets -> rotate -> image px
        const float ox = (tx - 0.5f) * roi.w;
        const float oy = (ty - 0.5f) * roi.h;
        const float px = roi.cx + ox * cosR - oy * sinR;
        const float py = roi.cy + ox * sinR + oy * cosR;
        float nx = px / job.frameW;
        float ny = py / job.frameH;
        if (settings_.useOneEuro) {
            nx = s.filters[i * 3 + 0].filter(nx, ts);
            ny = s.filters[i * 3 + 1].filter(ny, ts);
            tz = s.filters[i * 3 + 2].filter(tz, ts);
        }
        hand.lm[i][0] = nx;
        hand.lm[i][1] = ny;
        hand.lm[i][2] = tz;
    }
    s.last = hand;
    s.roi = landmarksToRoi(hand, job.frameW, job.frameH);
}
