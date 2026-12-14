#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <thread>

struct ANativeWindow;
struct ACameraManager;
struct ACameraDevice;
struct ACameraCaptureSession;
struct ACaptureSessionOutputContainer;
struct ALooper;

/**
 * NDK Camera2 capture into an ANativeWindow backed by a SurfaceTexture
 * (GL_TEXTURE_EXTERNAL_OES). Runs its own ALooper thread; every Camera2
 * object is created and destroyed on that thread.
 *
 * No CameraX, no ImageReader, no CPU pixel buffers anywhere on this path:
 * camera frames land directly in the GL texture.
 */
class Camera2NdkCapture {
public:
    Camera2NdkCapture() = default;
    ~Camera2NdkCapture();

    Camera2NdkCapture(const Camera2NdkCapture&) = delete;
    Camera2NdkCapture& operator=(const Camera2NdkCapture&) = delete;

    /**
     * Pick a camera (front/back) and the closest supported stream size to
     * (wantW, wantH), preferring sizes up to 640x480. Returns false if no
     * camera of that facing exists. Fills sensorOrientation (degrees).
     * Called from the UI thread before SurfaceTexture.setDefaultBufferSize.
     */
    static bool pickCameraSize(bool front, int wantW, int wantH,
                               int& outW, int& outH, int& outSensorOrientation);

    /**
     * Start capture into `window` (owned reference from
     * ANativeWindow_fromSurface; released by stop() on the camera thread).
     * outW/outH receive the negotiated stream size.
     */
    bool start(ANativeWindow* window, bool front, int wantW, int wantH,
               int& outW, int& outH);
    void stop();

private:
    void threadMain();
    bool openChosenCamera();
    void createSession();
    void startRepeatingRequest();
    void cleanupOnThread();

    static void onDeviceDisconnected(void* ctx, ACameraDevice* device);
    static void onDeviceError(void* ctx, ACameraDevice* device, int error);
    static void onSessionActive(void* ctx, ACameraCaptureSession* session);
    static void onSessionClosed(void* ctx, ACameraCaptureSession* session);
    static void onSessionReady(void* ctx, ACameraCaptureSession* session);

    ANativeWindow* window_ = nullptr;
    bool front_ = true;
    int wantW_ = 640;
    int wantH_ = 480;
    int chosenW_ = 0;
    int chosenH_ = 0;
    std::string cameraId_;

    std::thread thread_;
    std::atomic<bool> stopRequested_{false};
    ALooper* looper_ = nullptr;
    ACameraManager* manager_ = nullptr;
    ACameraDevice* device_ = nullptr;
    ACameraCaptureSession* session_ = nullptr;
    ACaptureSessionOutputContainer* outputContainer_ = nullptr;
};
