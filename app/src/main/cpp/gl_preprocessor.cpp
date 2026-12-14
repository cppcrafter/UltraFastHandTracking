#include "gl_preprocessor.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include <EGL/egl.h>
#include <GLES3/gl3.h>
#include <GLES2/gl2ext.h>  // GL_TEXTURE_EXTERNAL_OES (needs GL types first)
#include <android/log.h>

#define LOG_TAG "UltraFastGL"
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

const char* kVertexShader = R"GLSL(
#version 300 es
layout(location = 0) in vec2 aPos;
out vec2 vUv;
void main() {
    vUv = aPos * 0.5 + 0.5;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
)GLSL";

// Fullscreen camera quad. Samples the OES texture in "upright image" space:
// vUv is remapped through the cover (center-crop) transform first, then
// through the SurfaceTexture transform matrix.
const char* kCameraFragment = R"GLSL(
#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision mediump float;
uniform samplerExternalOES uTex;
uniform mat4 uTexMatrix;
uniform vec2 uCoverOffset;
uniform vec2 uCoverScale;
uniform float uMirror;
in vec2 vUv;
out vec4 fragColor;
void main() {
    vec2 imgUv = uCoverOffset + vUv * uCoverScale;
    if (uMirror > 0.5) imgUv.x = 1.0 - imgUv.x;
    vec4 uv4 = uTexMatrix * vec4(imgUv, 0.0, 1.0);
    fragColor = texture(uTex, uv4.xy);
}
)GLSL";

// ROI preprocessor: rotated-square crop + bilinear resize in one pass.
// All crop math is done in GL pixel space (origin bottom-left, y up);
// RoiRect comes in MediaPipe pixel space (origin top-left, y down) and is
// converted by the caller: centerY_gl = frameH - centerY_down,
// rotationAlpha = -rect.rotation (see tflite_hand_engine.cpp).
const char* kPreprocessFragment = R"GLSL(
#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision mediump float;
uniform samplerExternalOES uTex;
uniform mat4 uTexMatrix;
uniform vec2 uFrameSize;
uniform vec2 uCropCenterPx;
uniform float uCropSidePx;
uniform vec2 uRot;  // cos(alpha), sin(alpha)
in vec2 vUv;
out vec4 fragColor;
void main() {
    vec2 tensorOffsetPx = (vUv - 0.5) * uCropSidePx;
    vec2 rotated = mat2(uRot.x, -uRot.y, uRot.y, uRot.x) * tensorOffsetPx;
    vec2 srcPx = uCropCenterPx + rotated;
    vec2 srcUv = srcPx / uFrameSize;
    if (any(lessThan(srcUv, vec2(0.0))) || any(greaterThan(srcUv, vec2(1.0)))) {
        fragColor = vec4(0.0);
        return;
    }
    vec4 uv4 = uTexMatrix * vec4(srcUv, 0.0, 1.0);
    fragColor = texture(uTex, uv4.xy);
}
)GLSL";

const char* kColorVertex = R"GLSL(
#version 300 es
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aCol;
out vec4 vCol;
void main() {
    vCol = aCol;
    gl_Position = vec4(aPos.xy, 0.0, 1.0);
}
)GLSL";

const char* kColorFragment = R"GLSL(
#version 300 es
precision mediump float;
in vec4 vCol;
out vec4 fragColor;
void main() { fragColor = vCol; }
)GLSL";

void checkGl(const char* where) {
    GLenum err;
    while ((err = glGetError()) != GL_NO_ERROR) {
        LOGE("GL error 0x%x at %s", err, where);
    }
}

}  // namespace

uint32_t GLPreprocessor::compileShader(uint32_t type, const char* src) {
    uint32_t shader = glCreateShader(type);
    glShaderSource(shader, 1, &src, nullptr);
    glCompileShader(shader);
    GLint ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char buf[1024] = {};
        glGetShaderInfoLog(shader, sizeof(buf), nullptr, buf);
        LOGE("shader compile failed: %s", buf);
        glDeleteShader(shader);
        return 0;
    }
    return shader;
}

uint32_t GLPreprocessor::linkProgram(const char* vs, const char* fs) {
    uint32_t v = compileShader(GL_VERTEX_SHADER, vs);
    uint32_t f = compileShader(GL_FRAGMENT_SHADER, fs);
    if (!v || !f) {
        if (v) glDeleteShader(v);
        if (f) glDeleteShader(f);
        return 0;
    }
    uint32_t prog = glCreateProgram();
    glAttachShader(prog, v);
    glAttachShader(prog, f);
    glLinkProgram(prog);
    glDeleteShader(v);
    glDeleteShader(f);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char buf[1024] = {};
        glGetProgramInfoLog(prog, sizeof(buf), nullptr, buf);
        LOGE("program link failed: %s", buf);
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

void GLPreprocessor::queryUniforms(Program& p, bool withCropUniforms) {
    p.uTex = glGetUniformLocation(p.id, "uTex");
    p.uTexMatrix = glGetUniformLocation(p.id, "uTexMatrix");
    p.uCoverOffset = glGetUniformLocation(p.id, "uCoverOffset");
    p.uCoverScale = glGetUniformLocation(p.id, "uCoverScale");
    p.uMirror = glGetUniformLocation(p.id, "uMirror");
    if (withCropUniforms) {
        p.uFrameSize = glGetUniformLocation(p.id, "uFrameSize");
        p.uCropCenterPx = glGetUniformLocation(p.id, "uCropCenterPx");
        p.uCropSidePx = glGetUniformLocation(p.id, "uCropSidePx");
        p.uRot = glGetUniformLocation(p.id, "uRot");
    }
    p.aPos = glGetAttribLocation(p.id, "aPos");
}

bool GLPreprocessor::init() {
    cameraProgram_.id = linkProgram(kVertexShader, kCameraFragment);
    preprocessProgram_.id = linkProgram(kVertexShader, kPreprocessFragment);
    colorProgram_.id = linkProgram(kColorVertex, kColorFragment);
    if (!cameraProgram_.id || !preprocessProgram_.id || !colorProgram_.id) return false;
    queryUniforms(cameraProgram_, false);
    queryUniforms(preprocessProgram_, true);
    aColorPos_ = glGetAttribLocation(colorProgram_.id, "aPos");
    aColorCol_ = glGetAttribLocation(colorProgram_.id, "aCol");

    glGenTextures(1, &oesTexture_);
    glBindTexture(GL_TEXTURE_EXTERNAL_OES, oesTexture_);
    glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_EXTERNAL_OES, 0);

    static const float kQuad[] = {-1.f, -1.f, 1.f, -1.f, -1.f, 1.f, 1.f, 1.f};
    glGenVertexArrays(1, &vao_);
    glGenBuffers(1, &vbo_);
    glBindVertexArray(vao_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    glBufferData(GL_ARRAY_BUFFER, sizeof(kQuad), kQuad, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), nullptr);
    glBindVertexArray(0);

    readback_.resize(224 * 224 * 4);
    checkGl("init");
    return true;
}

void GLPreprocessor::destroy() {
    if (oesTexture_) { glDeleteTextures(1, &oesTexture_); oesTexture_ = 0; }
    if (vao_) { glDeleteVertexArrays(1, &vao_); vao_ = 0; }
    if (vbo_) { glDeleteBuffers(1, &vbo_); vbo_ = 0; }
    for (Program* p : {&cameraProgram_, &preprocessProgram_, &colorProgram_}) {
        if (p->id) { glDeleteProgram(p->id); p->id = 0; }
    }
    for (Fbo* f : {&fbo192_, &fbo224_}) {
        if (f->fbo) { glDeleteFramebuffers(1, &f->fbo); f->fbo = 0; }
        if (f->tex) { glDeleteTextures(1, &f->tex); f->tex = 0; }
        f->size = 0;
    }
}

GLPreprocessor::Fbo& GLPreprocessor::fboForSize(int size) {
    Fbo& f = (size <= 192) ? fbo192_ : fbo224_;
    if (f.size == size && f.fbo) return f;
    if (f.fbo) glDeleteFramebuffers(1, &f.fbo);
    if (f.tex) glDeleteTextures(1, &f.tex);
    glGenFramebuffers(1, &f.fbo);
    glGenTextures(1, &f.tex);
    glBindTexture(GL_TEXTURE_2D, f.tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, size, size, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindFramebuffer(GL_FRAMEBUFFER, f.fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, f.tex, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    f.size = size;
    return f;
}

void GLPreprocessor::drawQuad() {
    glBindVertexArray(vao_);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glBindVertexArray(0);
}

namespace {
// Cover (center-crop) transform: upright image UV -> visible UV window.
void coverTransform(int viewW, int viewH, int uprightW, int uprightH,
                    float offset[2], float scale[2]) {
    const float viewAspect = static_cast<float>(viewW) / std::max(1, viewH);
    const float imageAspect = static_cast<float>(uprightW) / std::max(1, uprightH);
    if (imageAspect > viewAspect) {
        const float visible = viewAspect / imageAspect;
        offset[0] = (1.0f - visible) * 0.5f;
        offset[1] = 0.0f;
        scale[0] = visible;
        scale[1] = 1.0f;
    } else {
        const float visible = imageAspect / viewAspect;
        offset[0] = 0.0f;
        offset[1] = (1.0f - visible) * 0.5f;
        scale[0] = 1.0f;
        scale[1] = visible;
    }
}
}  // namespace

void GLPreprocessor::drawCamera(const float texMatrix[16], int viewW, int viewH,
                                int uprightW, int uprightH, bool mirror) {
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, viewW, viewH);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glUseProgram(cameraProgram_.id);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_EXTERNAL_OES, oesTexture_);
    if (cameraProgram_.uTex >= 0) glUniform1i(cameraProgram_.uTex, 0);
    if (cameraProgram_.uTexMatrix >= 0) glUniformMatrix4fv(cameraProgram_.uTexMatrix, 1, GL_FALSE, texMatrix);
    float offset[2], scale[2];
    coverTransform(viewW, viewH, uprightW, uprightH, offset, scale);
    if (cameraProgram_.uCoverOffset >= 0) glUniform2f(cameraProgram_.uCoverOffset, offset[0], offset[1]);
    if (cameraProgram_.uCoverScale >= 0) glUniform2f(cameraProgram_.uCoverScale, scale[0], scale[1]);
    if (cameraProgram_.uMirror >= 0) glUniform1f(cameraProgram_.uMirror, mirror ? 1.0f : 0.0f);
    drawQuad();
    glBindTexture(GL_TEXTURE_EXTERNAL_OES, 0);
}

void GLPreprocessor::preprocess(const float texMatrix[16], const RoiRect& roiDownPx,
                                int frameW, int frameH, int outSize, float* outFloats) {
    Fbo& target = fboForSize(outSize);
    glBindFramebuffer(GL_FRAMEBUFFER, target.fbo);
    glViewport(0, 0, outSize, outSize);
    glUseProgram(preprocessProgram_.id);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_EXTERNAL_OES, oesTexture_);
    if (preprocessProgram_.uTex >= 0) glUniform1i(preprocessProgram_.uTex, 0);
    if (preprocessProgram_.uTexMatrix >= 0)
        glUniformMatrix4fv(preprocessProgram_.uTexMatrix, 1, GL_FALSE, texMatrix);
    if (preprocessProgram_.uFrameSize >= 0)
        glUniform2f(preprocessProgram_.uFrameSize, static_cast<float>(frameW), static_cast<float>(frameH));
    // MediaPipe (y down) -> GL (y up): flip center Y, negate rotation.
    const float centerGlY = static_cast<float>(frameH) - roiDownPx.cy;
    if (preprocessProgram_.uCropCenterPx >= 0)
        glUniform2f(preprocessProgram_.uCropCenterPx, roiDownPx.cx, centerGlY);
    if (preprocessProgram_.uCropSidePx >= 0) glUniform1f(preprocessProgram_.uCropSidePx, roiDownPx.w);
    const float alpha = -roiDownPx.rotation;
    if (preprocessProgram_.uRot >= 0) glUniform2f(preprocessProgram_.uRot, std::cos(alpha), std::sin(alpha));
    drawQuad();
    glBindTexture(GL_TEXTURE_EXTERNAL_OES, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    const int bytes = outSize * outSize * 4;
    if (static_cast<int>(readback_.size()) < bytes) readback_.resize(bytes);
    glReadPixels(0, 0, outSize, outSize, GL_RGBA, GL_UNSIGNED_BYTE, readback_.data());

    // glReadPixels row 0 is the bottom of the FBO; the TFLite NHWC tensor
    // expects row 0 at the top of the image. Expand RGBA8 -> float 0..1.
    const float inv255 = 1.0f / 255.0f;
    for (int y = 0; y < outSize; ++y) {
        const uint8_t* srcRow = &readback_[(outSize - 1 - y) * outSize * 4];
        float* dstRow = &outFloats[y * outSize * 3];
        for (int x = 0; x < outSize; ++x) {
            const uint8_t* px = &srcRow[x * 4];
            float* dst = &dstRow[x * 3];
            dst[0] = px[0] * inv255;
            dst[1] = px[1] * inv255;
            dst[2] = px[2] * inv255;
        }
    }
    checkGl("preprocess");
}

void GLPreprocessor::drawOverlay(const TrackingSnapshot& snapshot, int viewW, int viewH,
                                 int uprightW, int uprightH, bool mirror, bool mode3d) {
    if (!snapshot.tracking || viewW <= 0 || viewH <= 0) return;
    float coverOffset[2], coverScale[2];
    coverTransform(viewW, viewH, uprightW, uprightH, coverOffset, coverScale);

    auto toNdc = [&](float nx, float nyDown, float out[2]) {
        float x = mirror ? 1.0f - nx : nx;
        // normalized image (y down) -> visible uv (y down) -> NDC
        const float uvx = coverOffset[0] + x * coverScale[0];
        const float uvy = coverOffset[1] + nyDown * coverScale[1];
        out[0] = uvx * 2.0f - 1.0f;
        out[1] = 1.0f - uvy * 2.0f;
    };

    std::vector<float>& v = overlayVerts_;
    v.clear();
    auto pushVert = [&](float nx, float ny, float z, float r, float g, float b, float a) {
        float p[2];
        toNdc(nx, ny, p);
        (void)z;
        v.push_back(p[0]);
        v.push_back(p[1]);
        v.push_back(0.0f);
        v.push_back(r); v.push_back(g); v.push_back(b); v.push_back(a);
    };
    auto pushTri = [&](const float a[2], const float b[2], const float c[2],
                       float r, float g, float bcol, float alpha) {
        // a/b/c are normalized image coords packed by caller via lambda below
        (void)a; (void)b; (void)c; (void)r; (void)g; (void)bcol; (void)alpha;
    };
    (void)pushTri;

    static const int kBones[][2] = {
        {0,1},{1,2},{2,3},{3,4},
        {0,5},{5,6},{6,7},{7,8},
        {5,9},{9,10},{10,11},{11,12},
        {9,13},{13,14},{14,15},{15,16},
        {13,17},{17,18},{18,19},{19,20},
        {0,17},
    };
    static const int kTips[] = {4, 8, 12, 16, 20};

    for (int h = 0; h < 2; ++h) {
        if (!snapshot.slotActive[h] || !snapshot.hands[h].present) continue;
        const HandPoints& hand = snapshot.hands[h];
        // Palm width in normalized units, for joint/mesh sizing.
        float palmW = 0.0f;
        {
            const float dx = hand.lm[5][0] - hand.lm[17][0];
            const float dy = hand.lm[5][1] - hand.lm[17][1];
            palmW = std::sqrt(dx * dx + dy * dy);
        }
        const float radius = std::max(0.004f, palmW * 0.045f);

        auto emitTri = [&](int i, int j, int k, float r, float g, float b, float a) {
            pushVert(hand.lm[i][0], hand.lm[i][1], hand.lm[i][2], r, g, b, a);
            pushVert(hand.lm[j][0], hand.lm[j][1], hand.lm[j][2], r, g, b, a);
            pushVert(hand.lm[k][0], hand.lm[k][1], hand.lm[k][2], r, g, b, a);
        };
        (void)emitTri;

        if (mode3d) {
            // Low-poly mesh: palm fan (wrist -> knuckles) shaded by depth,
            // finger segments as quads. Depth z is rough relative units;
            // clamp-map it to a teal->orange ramp.
            auto shade = [&](int i, float out[3]) {
                float t = std::clamp(0.5f + hand.lm[i][2] * 1.4f, 0.0f, 1.0f);
                out[0] = 0.13f + t * 0.86f;
                out[1] = 0.83f - t * 0.38f;
                out[2] = 0.93f - t * 0.81f;
            };
            float c[3];
            auto pushTriC = [&](int i, int j, int k) {
                float ci[3], cj[3], ck[3];
                shade(i, ci); shade(j, cj); shade(k, ck);
                pushVert(hand.lm[i][0], hand.lm[i][1], hand.lm[i][2], ci[0], ci[1], ci[2], 0.92f);
                pushVert(hand.lm[j][0], hand.lm[j][1], hand.lm[j][2], cj[0], cj[1], cj[2], 0.92f);
                pushVert(hand.lm[k][0], hand.lm[k][1], hand.lm[k][2], ck[0], ck[1], ck[2], 0.92f);
            };
            pushTriC(0, 5, 9);
            pushTriC(0, 9, 13);
            pushTriC(0, 13, 17);
            pushTriC(0, 1, 5);  // thenar (thumb mound) filler
            static const int kFingers[][4] = {
                {1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}, {13, 14, 15, 16}, {17, 18, 19, 20},
            };
            for (const auto& finger : kFingers) {
                for (int s = 0; s < 3; ++s) {
                    const int a = finger[s];
                    const int b = finger[s + 1];
                    float pa[2], pb[2];
                    toNdc(hand.lm[a][0], hand.lm[a][1], pa);
                    toNdc(hand.lm[b][0], hand.lm[b][1], pb);
                    float dx = pb[0] - pa[0], dy = pb[1] - pa[1];
                    const float len = std::sqrt(dx * dx + dy * dy);
                    if (len < 1e-6f) continue;
                    dx /= len; dy /= len;
                    const float half = radius * 1.5f * (2.0f / std::max(1, viewW));
                    const float nx = -dy * half, ny = dx * half;
                    float col[3];
                    shade(a, col);
                    auto pushNdc = [&](float px, float py) {
                        v.push_back(px); v.push_back(py); v.push_back(0.0f);
                        v.push_back(col[0]); v.push_back(col[1]); v.push_back(col[2]); v.push_back(0.92f);
                    };
                    pushNdc(pa[0] + nx, pa[1] + ny);
                    pushNdc(pa[0] - nx, pa[1] - ny);
                    pushNdc(pb[0] + nx, pb[1] + ny);
                    pushNdc(pa[0] - nx, pa[1] - ny);
                    pushNdc(pb[0] - nx, pb[1] - ny);
                    pushNdc(pb[0] + nx, pb[1] + ny);
                }
            }
        } else {
            // 2D skeleton: bones as thick quads (triangle pairs) + joint discs.
            const float half = radius * 0.9f * (2.0f / std::max(1, viewW));
            for (const auto& bone : kBones) {
                const int a = bone[0], b = bone[1];
                float pa[2], pb[2];
                toNdc(hand.lm[a][0], hand.lm[a][1], pa);
                toNdc(hand.lm[b][0], hand.lm[b][1], pb);
                float dx = pb[0] - pa[0], dy = pb[1] - pa[1];
                const float len = std::sqrt(dx * dx + dy * dy);
                if (len < 1e-6f) continue;
                dx /= len; dy /= len;
                const float nx = -dy * half, ny = dx * half;
                auto pushNdc = [&](float px, float py, float r, float g, float bcol) {
                    v.push_back(px); v.push_back(py); v.push_back(0.0f);
                    v.push_back(r); v.push_back(g); v.push_back(bcol); v.push_back(0.95f);
                };
                pushNdc(pa[0] + nx, pa[1] + ny, 0.13f, 0.83f, 0.93f);
                pushNdc(pa[0] - nx, pa[1] - ny, 0.13f, 0.83f, 0.93f);
                pushNdc(pb[0] + nx, pb[1] + ny, 0.13f, 0.83f, 0.93f);
                pushNdc(pa[0] - nx, pa[1] - ny, 0.13f, 0.83f, 0.93f);
                pushNdc(pb[0] - nx, pb[1] - ny, 0.13f, 0.83f, 0.93f);
                pushNdc(pb[0] + nx, pb[1] + ny, 0.13f, 0.83f, 0.93f);
            }
            for (int i = 0; i < 21; ++i) {
                bool tip = false;
                for (int t : kTips) tip = tip || (t == i);
                const float r = tip ? radius * 1.5f : radius;
                const float cr = tip ? 0.98f : 1.0f;
                const float cg = tip ? 0.45f : 1.0f;
                const float cb = tip ? 0.15f : 1.0f;
                float center[2];
                toNdc(hand.lm[i][0], hand.lm[i][1], center);
                constexpr int kSeg = 10;
                for (int s = 0; s < kSeg; ++s) {
                    const float a0 = 6.2831853f * s / kSeg;
                    const float a1 = 6.2831853f * (s + 1) / kSeg;
                    const float rn = r * (2.0f / std::max(1, viewW));
                    auto pushNdc = [&](float px, float py) {
                        v.push_back(px); v.push_back(py); v.push_back(0.0f);
                        v.push_back(cr); v.push_back(cg); v.push_back(cb); v.push_back(0.95f);
                    };
                    pushNdc(center[0], center[1]);
                    pushNdc(center[0] + std::cos(a0) * rn, center[1] + std::sin(a0) * rn);
                    pushNdc(center[0] + std::cos(a1) * rn, center[1] + std::sin(a1) * rn);
                }
            }
        }
    }
    if (v.empty()) return;

    glUseProgram(colorProgram_.id);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glDisable(GL_DEPTH_TEST);
    uint32_t buf = 0;
    glGenBuffers(1, &buf);
    glBindBuffer(GL_ARRAY_BUFFER, buf);
    glBufferData(GL_ARRAY_BUFFER, v.size() * sizeof(float), v.data(), GL_STREAM_DRAW);
    if (aColorPos_ >= 0) {
        glEnableVertexAttribArray(aColorPos_);
        glVertexAttribPointer(aColorPos_, 3, GL_FLOAT, GL_FALSE, 7 * sizeof(float), nullptr);
    }
    if (aColorCol_ >= 0) {
        glEnableVertexAttribArray(aColorCol_);
        glVertexAttribPointer(aColorCol_, 4, GL_FLOAT, GL_FALSE, 7 * sizeof(float),
                              reinterpret_cast<void*>(3 * sizeof(float)));
    }
    glDrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(v.size() / 7));
    if (aColorPos_ >= 0) glDisableVertexAttribArray(aColorPos_);
    if (aColorCol_ >= 0) glDisableVertexAttribArray(aColorCol_);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glDeleteBuffers(1, &buf);
    glDisable(GL_BLEND);
    checkGl("drawOverlay");
}
