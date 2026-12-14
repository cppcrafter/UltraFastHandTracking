#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <EGL/egl.h>
#include <GLES3/gl3.h>
#include <android/asset_manager.h>
#include <android/asset_manager_jni.h>
#include <android/log.h>
#include <android/native_window.h>
#include <android/native_window_jni.h>
#include <jni.h>
#include <time.h>

#include "camera2_ndk.h"
#include "gl_preprocessor.h"
#include "tflite_hand_engine.h"

#define LOG_TAG "UltraFastNative"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

struct Engine {
    GLPreprocessor gl;
    TFLiteHandEngine infer;
    Camera2NdkCapture camera;

    std::vector<uint8_t> palmModel;
    std::vector<uint8_t> handModel;

    std::atomic<bool> framePending{false};
    std::atomic<int64_t> frameTimestampNs{0};

    float texMatrix[16] = {};
    int frameW = 640;
    int frameH = 480;
    int rotationDegrees = 90;
    bool frontCamera = true;
    bool mode3d = false;
    int lastHandSlot = 1;  // round-robin starting point

    // Render FPS telemetry (render thread only).
    int64_t fpsWindowStartNs = 0;
    int fpsFrames = 0;
    float renderFps = 0.0f;

    int64_t nowNs() {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
    }

    std::vector<float> makeJobInput(int size) {
        return std::vector<float>(static_cast<size_t>(size) * size * 3);
    }
};

Engine& engine() {
    static Engine instance;
    return instance;
}

bool readAsset(AAssetManager* manager, const char* path, std::vector<uint8_t>& out) {
    AAsset* asset = AAssetManager_open(manager, path, AASSET_MODE_BUFFER);
    if (!asset) {
        LOGE("asset not found: %s", path);
        return false;
    }
    const off_t size = AAsset_getLength(asset);
    out.resize(static_cast<size_t>(size));
    int64_t read = 0;
    while (read < size) {
        const int chunk = AAsset_read(asset, out.data() + read, static_cast<size_t>(size - read));
        if (chunk <= 0) break;
        read += chunk;
    }
    AAsset_close(asset);
    return read == size;
}

}  // namespace

extern "C" {

JNIEXPORT jobject JNICALL
Java_com_ultrafast_handtracking_NativeBridge_nativePickCameraSize(
    JNIEnv* env, jclass clazz, jboolean front, jint wantW, jint wantH) {
    (void)clazz;
    int w = 0, h = 0, sensorOrientation = 90;
    const bool ok = Camera2NdkCapture::pickCameraSize(front == JNI_TRUE, wantW, wantH,
                                                      w, h, sensorOrientation);
    if (!ok) return nullptr;
    jintArray result = env->NewIntArray(3);
    const jint values[3] = {w, h, sensorOrientation};
    env->SetIntArrayRegion(result, 0, 3, values);
    return result;
}

JNIEXPORT jboolean JNICALL
Java_com_ultrafast_handtracking_NativeBridge_nativeGlInit(
    JNIEnv* env, jclass clazz) {
    (void)env; (void)clazz;
    return engine().gl.init() ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_com_ultrafast_handtracking_NativeBridge_nativeInit(
    JNIEnv* env, jclass clazz, jobject assetManager,
    jboolean useFp16Gpu, jboolean useOneEuro) {
    (void)clazz;
    Engine& e = engine();
    AAssetManager* manager = AAssetManager_fromJava(env, assetManager);
    if (!manager) {
        LOGE("AAssetManager_fromJava failed");
        return JNI_FALSE;
    }
    if (!readAsset(manager, "palm_detection_lite.tflite", e.palmModel) ||
        !readAsset(manager, "hand_landmark_lite.tflite", e.handModel)) {
        return JNI_FALSE;
    }
    TFLiteHandEngine::Settings settings;
    settings.useFp16Gpu = useFp16Gpu == JNI_TRUE;
    settings.useOneEuro = useOneEuro == JNI_TRUE;
    const bool ok = e.infer.start(e.palmModel.data(), e.palmModel.size(),
                                  e.handModel.data(), e.handModel.size(), settings);
    LOGI("engine start: %d (palm %zu bytes, hand %zu bytes)", ok ? 1 : 0,
         e.palmModel.size(), e.handModel.size());
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jint JNICALL
Java_com_ultrafast_handtracking_NativeBridge_nativeCreateOesTexture(
    JNIEnv* env, jclass clazz) {
    (void)env; (void)clazz;
    return static_cast<jint>(engine().gl.createOesTexture());
}

JNIEXPORT jboolean JNICALL
Java_com_ultrafast_handtracking_NativeBridge_nativeStartCamera(
    JNIEnv* env, jclass clazz, jobject surface,
    jboolean front, jint wantW, jint wantH, jint rotationDegrees) {
    (void)clazz;
    Engine& e = engine();
    e.frontCamera = front == JNI_TRUE;
    e.rotationDegrees = rotationDegrees;
    ANativeWindow* window = ANativeWindow_fromSurface(env, surface);
    if (!window) {
        LOGE("ANativeWindow_fromSurface failed");
        return JNI_FALSE;
    }
    int w = 0, h = 0;
    const bool ok = e.camera.start(window, e.frontCamera, wantW, wantH, w, h);
    if (ok && w > 0 && h > 0) {
        e.frameW = w;
        e.frameH = h;
    }
    LOGI("camera start ok=%d size=%dx%d rotation=%d front=%d",
         ok ? 1 : 0, w, h, rotationDegrees, e.frontCamera ? 1 : 0);
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_ultrafast_handtracking_NativeBridge_nativeOnFrameAvailable(
    JNIEnv* env, jclass clazz) {
    (void)env; (void)clazz;
    Engine& e = engine();
    e.frameTimestampNs.store(e.nowNs(), std::memory_order_release);
    e.framePending.store(true, std::memory_order_release);
}

JNIEXPORT void JNICALL
Java_com_ultrafast_handtracking_NativeBridge_nativeDrawFrame(
    JNIEnv* env, jclass clazz, jfloatArray texMatrixArray,
    jint viewW, jint viewH, jboolean mode3d) {
    (void)clazz;
    Engine& e = engine();
    if (viewW <= 0 || viewH <= 0) return;
    if (texMatrixArray) {
        env->GetFloatArrayRegion(texMatrixArray, 0, 16, e.texMatrix);
    }
    e.mode3d = mode3d == JNI_TRUE;

    // Upright dimensions after applying the SurfaceTexture rotation.
    const bool rotated = (e.rotationDegrees == 90 || e.rotationDegrees == 270);
    const int uprightW = rotated ? e.frameH : e.frameW;
    const int uprightH = rotated ? e.frameW : e.frameH;

    e.gl.drawCamera(e.texMatrix, viewW, viewH, uprightW, uprightH, e.frontCamera);

    // Submit at most one preprocessing job per new camera frame, and only
    // when that stream has nothing in flight (see TFLiteHandEngine).
    if (e.framePending.exchange(false, std::memory_order_acq_rel) && e.infer.ready()) {
        const int64_t captureNs = e.frameTimestampNs.load(std::memory_order_acquire);
        const TrackingSnapshot snap = e.infer.snapshot();
        if (!snap.tracking) {
            RoiRect full;
            full.cx = e.frameW * 0.5f;
            full.cy = e.frameH * 0.5f;
            const float side = static_cast<float>(std::max(e.frameW, e.frameH));
            full.w = side;
            full.h = side;
            full.rotation = 0.0f;
            std::vector<float> input = e.makeJobInput(192);
            e.gl.preprocess(e.texMatrix, full, e.frameW, e.frameH, 192, input.data());
            e.infer.submitPalm(std::move(input), full, e.frameW, e.frameH, captureNs);
        } else {
            // Round-robin between active slots so 2-hand tracking stays fair.
            for (int attempt = 0; attempt < 2; ++attempt) {
                const int slot = (e.lastHandSlot + 1 + attempt) % 2;
                if (!snap.slotActive[slot]) continue;
                std::vector<float> input = e.makeJobInput(224);
                e.gl.preprocess(e.texMatrix, snap.handRoi[slot], e.frameW, e.frameH, 224, input.data());
                if (e.infer.submitHand(slot, std::move(input), snap.handRoi[slot],
                                       e.frameW, e.frameH, captureNs)) {
                    e.lastHandSlot = slot;
                }
                break;
            }
        }
    }

    e.gl.drawOverlay(e.infer.snapshot(), viewW, viewH, uprightW, uprightH,
                     e.frontCamera, e.mode3d);

    // Render FPS telemetry (500 ms window).
    const int64_t now = e.nowNs();
    if (e.fpsWindowStartNs == 0) e.fpsWindowStartNs = now;
    e.fpsFrames++;
    const int64_t elapsed = now - e.fpsWindowStartNs;
    if (elapsed >= 500000000LL) {
        e.renderFps = static_cast<float>(e.fpsFrames) * 1e9f / static_cast<float>(elapsed);
        e.fpsFrames = 0;
        e.fpsWindowStartNs = now;
    }
}

JNIEXPORT jfloatArray JNICALL
Java_com_ultrafast_handtracking_NativeBridge_nativeGetTelemetry(
    JNIEnv* env, jclass clazz) {
    (void)clazz;
    Engine& e = engine();
    const TrackingSnapshot snap = e.infer.snapshot();
    int hands = 0;
    for (int i = 0; i < 2; ++i) if (snap.hands[i].present) hands++;
    const float values[6] = {
        e.renderFps,                    // render FPS
        snap.lastInferenceMs,           // last inference, ms
        snap.inputLagMs,                // capture->result lag, ms
        snap.tracking ? 0.0f : 1.0f,    // 1 = searching (palm), 0 = ROI tracking
        static_cast<float>(hands),      // visible hands
        snap.lastPalmMs,                // last palm-detector inference, ms
    };
    jfloatArray result = env->NewFloatArray(6);
    env->SetFloatArrayRegion(result, 0, 6, values);
    return result;
}

JNIEXPORT void JNICALL
Java_com_ultrafast_handtracking_NativeBridge_nativeShutdown(
    JNIEnv* env, jclass clazz) {
    (void)env; (void)clazz;
    Engine& e = engine();
    e.camera.stop();
    e.infer.stop();
    // GL objects can only be deleted with a current context (GL thread);
    // at activity teardown there may be none — skip deletion then.
    if (eglGetCurrentContext() != EGL_NO_CONTEXT) {
        e.gl.destroy();
    } else {
        LOGI("nativeShutdown: no current GL context, skipping GL teardown");
    }
    e.palmModel.clear();
    e.palmModel.shrink_to_fit();
    e.handModel.clear();
    e.handModel.shrink_to_fit();
}

}  // extern "C"
