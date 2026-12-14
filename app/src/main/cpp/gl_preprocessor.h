#pragma once

#include <cstdint>
#include <vector>

#include "tflite_hand_engine.h"

/**
 * OpenGL ES 3.0 front-end. Runs on the GLSurfaceView render thread.
 *
 *  - drawCamera(): fullscreen camera (GL_TEXTURE_EXTERNAL_OES from
 *    SurfaceTexture, fed by the NDK Camera2 capture session) with
 *    center-crop ("cover") mapping and optional selfie mirroring.
 *  - preprocess(): renders a rotated-square ROI crop of the OES texture
 *    into a small FBO (192x192 palm / 224x224 hand-landmark) with a single
 *    custom shader (crop + rotate + bilinear resize in one pass), then
 *    reads back the tiny tensor and expands it to float32 0..1 NHWC.
 *
 * The camera->GPU path has zero CPU pixel copies. The one remaining copy is
 * the 192/224 readback into the TFLite input tensor: the public prebuilt
 * GPU delegate does not export TfLiteGpuDelegateV2BindBufferToTensor
 * (verified by inspecting libtensorflowlite_gpu_jni.so exports), so binding
 * an FBO texture into the delegate is not possible without building
 * TensorFlow Lite from source.
 */
class GLPreprocessor {
public:
    bool init();
    void destroy();

    /** OES texture id to hand to android.graphics.SurfaceTexture. */
    uint32_t createOesTexture() { return oesTexture_; }

    void drawCamera(const float texMatrix[16], int viewW, int viewH,
                    int uprightW, int uprightH, bool mirror);

    /**
     * Preprocess the current OES frame into an NHWC float tensor
     * (outSize*outSize*3 floats, values 0..1, top row first).
     * roi is in image pixel coordinates, origin top-left, y down
     * (MediaPipe NormalizedRect convention).
     */
    void preprocess(const float texMatrix[16], const RoiRect& roiDownPx,
                    int frameW, int frameH, int outSize, float* outFloats);

    /** 2D skeleton or 3D low-poly mesh over the camera preview. */
    void drawOverlay(const TrackingSnapshot& snapshot, int viewW, int viewH,
                     int uprightW, int uprightH, bool mirror, bool mode3d);

private:
    struct Program {
        uint32_t id = 0;
        int uTex = -1;          // samplerExternalOES (preprocess/camera)
        int uTexMatrix = -1;
        int uFrameSize = -1;
        int uCropCenterPx = -1;
        int uCropSidePx = -1;
        int uRot = -1;          // cos/sin of shader rotation
        int uCoverOffset = -1;
        int uCoverScale = -1;
        int uMirror = -1;
        int aPos = -1;
    };

    struct Fbo {
        uint32_t fbo = 0;
        uint32_t tex = 0;
        int size = 0;
    };

    uint32_t compileShader(uint32_t type, const char* src);
    uint32_t linkProgram(const char* vs, const char* fs);
    void queryUniforms(Program& p, bool withCropUniforms);
    Fbo& fboForSize(int size);
    void drawQuad();

    uint32_t oesTexture_ = 0;
    uint32_t vao_ = 0;
    uint32_t vbo_ = 0;

    Program cameraProgram_;
    Program preprocessProgram_;
    Program colorProgram_;
    int aColorPos_ = -1;
    int aColorCol_ = -1;

    Fbo fbo192_;
    Fbo fbo224_;
    std::vector<uint8_t> readback_;
    std::vector<float> overlayVerts_;  // pos3 + rgba4 interleaved, reused
};
