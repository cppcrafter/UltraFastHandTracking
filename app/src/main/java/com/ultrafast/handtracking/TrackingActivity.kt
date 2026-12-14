package com.ultrafast.handtracking

import android.graphics.SurfaceTexture
import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.Surface
import android.view.WindowManager
import androidx.appcompat.app.AppCompatActivity
import com.ultrafast.handtracking.databinding.ActivityTrackingBinding
import java.util.Locale
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

/**
 * Fullscreen tracking test: GLSurfaceView (OpenGL ES 3.0) renders the
 * Camera2 NDK stream (SurfaceTexture / GL_TEXTURE_EXTERNAL_OES) plus the
 * hand skeleton or 3D mesh produced by the native engine. HUD shows render
 * FPS, inference time, input lag and SEARCH vs ROI-TRACKING state.
 */
class TrackingActivity : AppCompatActivity() {

    private lateinit var binding: ActivityTrackingBinding
    private val hudHandler = Handler(Looper.getMainLooper())
    private var renderer: TrackingRenderer? = null

    private val frontCamera: Boolean by lazy { intent.getBooleanExtra(EXTRA_FRONT_CAMERA, true) }
    private val mode3d: Boolean by lazy { intent.getBooleanExtra(EXTRA_MODE_3D, false) }
    private val useOneEuro: Boolean by lazy { intent.getBooleanExtra(EXTRA_ONE_EURO, true) }
    private val useFp16: Boolean by lazy { intent.getBooleanExtra(EXTRA_FP16, true) }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityTrackingBinding.inflate(layoutInflater)
        setContentView(binding.root)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        binding.btnBack.setOnClickListener { finish() }

        val renderer = TrackingRenderer()
        this.renderer = renderer
        binding.glView.setEGLContextClientVersion(3)
        binding.glView.setRenderer(renderer)
        binding.glView.renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
    }

    override fun onResume() {
        super.onResume()
        binding.glView.onResume()
        hudHandler.post(hudRunnable)
    }

    override fun onPause() {
        hudHandler.removeCallbacks(hudRunnable)
        binding.glView.onPause()
        super.onPause()
    }

    override fun onDestroy() {
        // GLSurfaceView.Renderer has no onSurfaceDestroyed: shut the native
        // engine down here (camera + inference threads are joined natively;
        // GL object deletion is skipped when no GL context is current).
        try {
            NativeBridge.nativeShutdown()
        } catch (e: UnsatisfiedLinkError) {
            Log.w(TAG, "nativeShutdown unavailable", e)
        }
        renderer?.releaseSurfaces()
        renderer = null
        super.onDestroy()
    }

    private val hudRunnable = object : Runnable {
        override fun run() {
            try {
                val t = NativeBridge.nativeGetTelemetry()
                if (t.size >= 6) {
                    binding.tvHud.text = String.format(
                        Locale.US,
                        "%.0f FPS render\n%.1f ms infer (palm %.1f)\n%.1f ms input lag\nhands: %d",
                        t[0], t[1], t[5], t[2], t[4].toInt(),
                    )
                    val searching = t[3] > 0.5f
                    binding.tvState.text = if (searching) "SEARCH" else "ROI TRACKING"
                    binding.tvState.setTextColor(
                        if (searching) 0xFFFFB020.toInt() else 0xFF22D3EE.toInt()
                    )
                }
            } catch (e: UnsatisfiedLinkError) {
                binding.tvHud.text = "native lib not loaded"
            }
            hudHandler.postDelayed(this, 250)
        }
    }

    /**
     * Runs entirely on the GLSurfaceView GL thread. The camera itself is
     * owned by the native Camera2 looper thread; frames arrive through the
     * SurfaceTexture bound to the OES texture created in onSurfaceCreated.
     */
    private inner class TrackingRenderer : GLSurfaceView.Renderer {
        private var surfaceTexture: SurfaceTexture? = null
        private var surface: Surface? = null
        private val texMatrix = FloatArray(16)
        private var started = false

        override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
            if (!NativeBridge.nativeGlInit()) {
                Log.e(TAG, "nativeGlInit failed")
                return
            }
            if (!NativeBridge.nativeInit(assets, useFp16, useOneEuro)) {
                Log.e(TAG, "nativeInit failed")
                return
            }
            val texId = NativeBridge.nativeCreateOesTexture()
            if (texId == 0) {
                Log.e(TAG, "nativeCreateOesTexture failed")
                return
            }
            // Negotiate the real stream size BEFORE binding the buffer size,
            // so the Camera2 session configuration matches supported sizes.
            val picked = NativeBridge.nativePickCameraSize(frontCamera, 640, 480)
            val wantW = picked?.getOrElse(0) { 640 } ?: 640
            val wantH = picked?.getOrElse(1) { 480 } ?: 480
            val sensorOrientation = picked?.getOrElse(2) { if (frontCamera) 270 else 90 } ?: 90

            val st = SurfaceTexture(texId)
            st.setDefaultBufferSize(wantW, wantH)
            st.setOnFrameAvailableListener {
                NativeBridge.nativeOnFrameAvailable()
            }
            surfaceTexture = st
            val surf = Surface(st)
            surface = surf

            val rotation = computeRotationDegrees(sensorOrientation)
            val ok = NativeBridge.nativeStartCamera(surf, frontCamera, wantW, wantH, rotation)
            Log.i(TAG, "camera start ok=$ok ${wantW}x${wantH} rotation=$rotation front=$frontCamera")
            started = ok
        }

        override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
            GLES30.glViewport(0, 0, width, height)
        }

        override fun onDrawFrame(gl: GL10?) {
            val st = surfaceTexture ?: return
            st.updateTexImage()
            st.getTransformMatrix(texMatrix)
            val view = binding.glView
            NativeBridge.nativeDrawFrame(texMatrix, view.width, view.height, mode3d)
        }

        fun releaseSurfaces() {
            surface?.release()
            surface = null
            surfaceTexture?.release()
            surfaceTexture = null
            started = false
        }

        private fun computeRotationDegrees(sensorOrientation: Int): Int {
            val displayRotation = windowManager.defaultDisplay.rotation
            val deviceDegrees = when (displayRotation) {
                Surface.ROTATION_0 -> 0
                Surface.ROTATION_90 -> 90
                Surface.ROTATION_180 -> 180
                else -> 270
            }
            return (sensorOrientation - deviceDegrees + 360) % 360
        }
    }

    companion object {
        private const val TAG = "UltraFastTracking"
        const val EXTRA_FRONT_CAMERA = "front_camera"
        const val EXTRA_MODE_3D = "mode_3d"
        const val EXTRA_ONE_EURO = "one_euro"
        const val EXTRA_FP16 = "fp16"
    }
}
