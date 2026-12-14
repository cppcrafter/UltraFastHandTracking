#include "camera2_ndk.h"

#include <algorithm>
#include <cstdlib>
#include <vector>

#include <android/looper.h>
#include <android/log.h>
#include <android/native_window.h>
#include <camera/NdkCameraCaptureSession.h>
#include <camera/NdkCameraDevice.h>
#include <camera/NdkCameraManager.h>
#include <camera/NdkCameraMetadata.h>
#include <camera/NdkCameraMetadataTags.h>
#include <camera/NdkCaptureRequest.h>

#define LOG_TAG "UltraFastCamera2"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

// ACAMERA_LENS_FACING values (NdkCameraMetadataTags.h).
constexpr uint8_t kLensFacingFront = 0;  // ACAMERA_LENS_FACING_FRONT
constexpr uint8_t kLensFacingBack = 1;   // ACAMERA_LENS_FACING_BACK

struct PickResult {
    std::string cameraId;
    int width = 0;
    int height = 0;
    int sensorOrientation = 90;
};

bool pickCamera(ACameraManager* manager, bool front, int wantW, int wantH,
                PickResult& out) {
    ACameraIdList* idList = nullptr;
    if (ACameraManager_getCameraIdList(manager, &idList) != ACAMERA_OK || !idList) {
        return false;
    }
    const uint8_t wantedFacing = front ? kLensFacingFront : kLensFacingBack;
    bool found = false;
    for (uint32_t i = 0; i < idList->numCameras && !found; ++i) {
        const char* id = idList->cameraIds[i];
        ACameraMetadata* chars = nullptr;
        if (ACameraManager_getCameraCharacteristics(manager, id, &chars) != ACAMERA_OK || !chars) {
            continue;
        }
        ACameraMetadata_const_entry facingEntry;
        bool facingOk = ACameraMetadata_getConstEntry(
                            chars, ACAMERA_LENS_FACING, &facingEntry) == ACAMERA_OK &&
                        facingEntry.count > 0 && facingEntry.data.u8[facingEntry.count - 1] == wantedFacing;

        ACameraMetadata_const_entry orientEntry;
        int sensorOrientation = 90;
        if (ACameraMetadata_getConstEntry(
                chars, ACAMERA_SENSOR_ORIENTATION, &orientEntry) == ACAMERA_OK &&
            orientEntry.count > 0) {
            sensorOrientation = orientEntry.data.i32[orientEntry.count - 1];
        }

        if (facingOk) {
            ACameraMetadata_const_entry mapEntry;
            int bestW = wantW, bestH = wantH, bestScore = -1;
            if (ACameraMetadata_getConstEntry(
                    chars, ACAMERA_SCALER_AVAILABLE_STREAM_CONFIGURATIONS, &mapEntry) == ACAMERA_OK) {
                // Entries are (width, height, format, stall) quads.
                for (uint32_t j = 0; j + 2 < mapEntry.count; j += 4) {
                    const int32_t w = mapEntry.data.i32[j];
                    const int32_t h = mapEntry.data.i32[j + 1];
                    if (w <= 0 || h <= 0) continue;
                    if (w > 1920 || h > 1920) continue;
                    // Preference: exact target first, then the largest size
                    // that does not exceed ~640x480, then the closest size.
                    int score;
                    if (w == wantW && h == wantH) {
                        score = 1000000;
                    } else if (w <= 640 && h <= 480) {
                        score = 500000 - (std::abs(w - wantW) + std::abs(h - wantH));
                    } else {
                        score = 100000 - (std::abs(w - wantW) + std::abs(h - wantH));
                    }
                    if (score > bestScore) {
                        bestScore = score;
                        bestW = w;
                        bestH = h;
                    }
                }
            }
            out.cameraId = id;
            out.width = bestW;
            out.height = bestH;
            out.sensorOrientation = sensorOrientation;
            found = true;
        }
        ACameraMetadata_free(chars);
    }
    ACameraManager_deleteCameraIdList(idList);
    return found;
}

}  // namespace

bool Camera2NdkCapture::pickCameraSize(bool front, int wantW, int wantH,
                                       int& outW, int& outH, int& outSensorOrientation) {
    ACameraManager* manager = ACameraManager_create();
    if (!manager) return false;
    PickResult result;
    const bool ok = pickCamera(manager, front, wantW, wantH, result);
    ACameraManager_delete(manager);
    if (ok) {
        outW = result.width;
        outH = result.height;
        outSensorOrientation = result.sensorOrientation;
    }
    return ok;
}

Camera2NdkCapture::~Camera2NdkCapture() { stop(); }

bool Camera2NdkCapture::start(ANativeWindow* window, bool front, int wantW, int wantH,
                              int& outW, int& outH) {
    stop();
    window_ = window;
    front_ = front;
    wantW_ = wantW;
    wantH_ = wantH;
    stopRequested_.store(false, std::memory_order_release);
    thread_ = std::thread(&Camera2NdkCapture::threadMain, this);
    // The looper thread negotiates the size synchronously during open;
    // wait briefly for it so the caller knows the real stream size.
    for (int i = 0; i < 200 && chosenW_ == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    outW = chosenW_;
    outH = chosenH_;
    return chosenW_ > 0;
}

void Camera2NdkCapture::stop() {
    if (!thread_.joinable()) {
        if (window_) { ANativeWindow_release(window_); window_ = nullptr; }
        return;
    }
    stopRequested_.store(true, std::memory_order_release);
    if (looper_) ALooper_wake(looper_);
    thread_.join();
    window_ = nullptr;  // released on the camera thread in cleanupOnThread
}

void Camera2NdkCapture::threadMain() {
    looper_ = ALooper_prepare(ALOOPER_PREPARE_ALLOW_NON_CALLBACKS);
    if (!looper_) {
        LOGE("ALooper_prepare failed");
        return;
    }
    manager_ = ACameraManager_create();
    if (!manager_) {
        LOGE("ACameraManager_create failed");
        return;
    }
    openChosenCamera();
    while (!stopRequested_.load(std::memory_order_acquire)) {
        int ident = 0;
        int events = 0;
        void* data = nullptr;
        ALooper_pollOnce(-1, &ident, &events, &data);
    }
    cleanupOnThread();
}

bool Camera2NdkCapture::openChosenCamera() {
    PickResult pick;
    if (!pickCamera(manager_, front_, wantW_, wantH_, pick)) {
        LOGE("no camera with facing=%d", front_ ? 0 : 1);
        return false;
    }
    cameraId_ = pick.cameraId;
    chosenW_ = pick.width;
    chosenH_ = pick.height;

    ACameraDevice_StateCallbacks callbacks{
        .context = this,
        .onDisconnected = &Camera2NdkCapture::onDeviceDisconnected,
        .onError = &Camera2NdkCapture::onDeviceError,
    };
    // ACameraManager_openCamera fills the device synchronously; the state
    // callbacks only report disconnect/error afterwards.
    camera_status_t status = ACameraManager_openCamera(
        manager_, cameraId_.c_str(), &callbacks, &device_);
    if (status != ACAMERA_OK || !device_) {
        LOGE("ACameraManager_openCamera failed: %d", status);
        return false;
    }
    createSession();
    return true;
}

void Camera2NdkCapture::createSession() {
    if (!device_ || !window_) return;
    ACaptureSessionOutput* output = nullptr;
    if (ACaptureSessionOutput_create(window_, &output) != ACAMERA_OK || !output) {
        LOGE("ACaptureSessionOutput_create failed");
        return;
    }
    if (ACaptureSessionOutputContainer_create(&outputContainer_) != ACAMERA_OK || !outputContainer_) {
        LOGE("ACaptureSessionOutputContainer_create failed");
        ACaptureSessionOutput_free(output);
        return;
    }
    if (ACaptureSessionOutputContainer_add(outputContainer_, output) != ACAMERA_OK) {
        LOGE("ACaptureSessionOutputContainer_add failed");
        ACaptureSessionOutput_free(output);
        return;
    }
    ACaptureSessionOutput_free(output);

    ACameraCaptureSession_stateCallbacks sessionCallbacks{
        .context = this,
        .onClosed = &Camera2NdkCapture::onSessionClosed,
        .onReady = &Camera2NdkCapture::onSessionReady,
        .onActive = &Camera2NdkCapture::onSessionActive,
    };
    camera_status_t status = ACameraDevice_createCaptureSession(
        device_, outputContainer_, &sessionCallbacks, &session_);
    if (status != ACAMERA_OK) {
        LOGE("ACameraDevice_createCaptureSession failed: %d", status);
    }
}

void Camera2NdkCapture::startRepeatingRequest() {
    if (!device_ || !session_ || !window_) return;
    ACaptureRequest* request = nullptr;
    if (ACameraDevice_createCaptureRequest(device_, TEMPLATE_PREVIEW, &request) != ACAMERA_OK || !request) {
        LOGE("ACameraDevice_newCaptureRequest failed");
        return;
    }
    ACameraOutputTarget* outputTarget = nullptr;
    if (ACameraOutputTarget_create(window_, &outputTarget) != ACAMERA_OK || !outputTarget) {
        LOGE("ACameraOutputTarget_create failed");
        ACaptureRequest_free(request);
        return;
    }
    ACaptureRequest_addTarget(request, outputTarget);
    ACameraOutputTarget_free(outputTarget);
    camera_status_t status = ACameraCaptureSession_setRepeatingRequest(
        session_, nullptr, 1, &request, nullptr);
    if (status != ACAMERA_OK) {
        LOGE("setRepeatingRequest failed: %d", status);
    } else {
        LOGI("capture running: %dx%d facing=%s", chosenW_, chosenH_, front_ ? "front" : "back");
    }
    ACaptureRequest_free(request);
}

void Camera2NdkCapture::cleanupOnThread() {
    if (session_) { ACameraCaptureSession_close(session_); session_ = nullptr; }
    if (outputContainer_) { ACaptureSessionOutputContainer_free(outputContainer_); outputContainer_ = nullptr; }
    if (device_) { ACameraDevice_close(device_); device_ = nullptr; }
    if (manager_) { ACameraManager_delete(manager_); manager_ = nullptr; }
    if (window_) { ANativeWindow_release(window_); window_ = nullptr; }
    chosenW_ = 0;
    chosenH_ = 0;
}

// --- static callbacks (delivered on the looper thread) ---
void Camera2NdkCapture::onDeviceDisconnected(void* ctx, ACameraDevice* device) {
    (void)ctx; (void)device;
}

void Camera2NdkCapture::onDeviceError(void* ctx, ACameraDevice* device, int error) {
    (void)ctx; (void)device;
    LOGE("camera device error %d", error);
}

void Camera2NdkCapture::onSessionActive(void* ctx, ACameraCaptureSession* session) {
    (void)session;
    auto* self = static_cast<Camera2NdkCapture*>(ctx);
    self->startRepeatingRequest();
}

void Camera2NdkCapture::onSessionClosed(void* ctx, ACameraCaptureSession* session) {
    (void)ctx; (void)session;
}

void Camera2NdkCapture::onSessionReady(void* ctx, ACameraCaptureSession* session) {
    (void)ctx; (void)session;
}
