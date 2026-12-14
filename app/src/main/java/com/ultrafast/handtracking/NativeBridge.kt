package com.ultrafast.handtracking

import android.content.res.AssetManager
import android.view.Surface

/**
 * JNI bridge to the C++ engine (libultrafast_handtracking.so).
 *
 * Threading contract:
 *  - [nativeGlInit], [nativeCreateOesTexture], [nativeDrawFrame] and
 *    [nativeShutdown] run on the GLSurfaceView render thread.
 *  - [nativeOnFrameAvailable] is called from SurfaceTexture's listener.
 *  - [nativePickCameraSize] may run on any thread before the camera starts.
 */
object NativeBridge {
    init {
        System.loadLibrary("ultrafast_handtracking")
    }

    /** [width, height, sensorOrientation] or null when no such camera exists. */
    external fun nativePickCameraSize(front: Boolean, wantW: Int, wantH: Int): IntArray?

    external fun nativeGlInit(): Boolean

    external fun nativeInit(
        assets: AssetManager,
        useFp16Gpu: Boolean,
        useOneEuro: Boolean,
    ): Boolean

    /** Must be called on the GL thread after [nativeGlInit]. */
    external fun nativeCreateOesTexture(): Int

    external fun nativeStartCamera(
        surface: Surface,
        front: Boolean,
        wantW: Int,
        wantH: Int,
        rotationDegrees: Int,
    ): Boolean

    external fun nativeOnFrameAvailable()

    external fun nativeDrawFrame(
        texMatrix: FloatArray,
        viewW: Int,
        viewH: Int,
        mode3d: Boolean,
    )

    /** [renderFps, inferenceMs, inputLagMs, searching(1/0), hands, palmMs] */
    external fun nativeGetTelemetry(): FloatArray

    external fun nativeShutdown()
}
