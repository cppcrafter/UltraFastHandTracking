package com.ultrafast.handtracking

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.ultrafast.handtracking.databinding.ActivityMainBinding

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        val prefs = getSharedPreferences(PREFS, MODE_PRIVATE)
        binding.chipFront.isChecked = prefs.getBoolean(KEY_FRONT, true)
        binding.chipBack.isChecked = !binding.chipFront.isChecked
        binding.chip2d.isChecked = !prefs.getBoolean(KEY_3D, false)
        binding.chip3d.isChecked = prefs.getBoolean(KEY_3D, false)
        binding.switchOneEuro.isChecked = prefs.getBoolean(KEY_ONE_EURO, true)
        binding.switchFp16.isChecked = prefs.getBoolean(KEY_FP16, true)

        binding.chipCamera.setOnCheckedStateChangeListener { _, _ -> savePrefs() }
        binding.chipRenderMode.setOnCheckedStateChangeListener { _, _ -> savePrefs() }
        binding.switchOneEuro.setOnCheckedChangeListener { _, _ -> savePrefs() }
        binding.switchFp16.setOnCheckedChangeListener { _, _ -> savePrefs() }

        binding.btnStart.setOnClickListener {
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                == PackageManager.PERMISSION_GRANTED
            ) {
                launchTracking()
            } else {
                ActivityCompat.requestPermissions(
                    this, arrayOf(Manifest.permission.CAMERA), REQ_CAMERA
                )
            }
        }
    }

    private fun savePrefs() {
        getSharedPreferences(PREFS, MODE_PRIVATE).edit()
            .putBoolean(KEY_FRONT, binding.chipFront.isChecked)
            .putBoolean(KEY_3D, binding.chip3d.isChecked)
            .putBoolean(KEY_ONE_EURO, binding.switchOneEuro.isChecked)
            .putBoolean(KEY_FP16, binding.switchFp16.isChecked)
            .apply()
    }

    private fun launchTracking() {
        val intent = Intent(this, TrackingActivity::class.java).apply {
            putExtra(TrackingActivity.EXTRA_FRONT_CAMERA, binding.chipFront.isChecked)
            putExtra(TrackingActivity.EXTRA_MODE_3D, binding.chip3d.isChecked)
            putExtra(TrackingActivity.EXTRA_ONE_EURO, binding.switchOneEuro.isChecked)
            putExtra(TrackingActivity.EXTRA_FP16, binding.switchFp16.isChecked)
        }
        startActivity(intent)
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray,
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode != REQ_CAMERA) return
        if (grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
            launchTracking()
        } else {
            binding.tvStatus.text =
                "Доступ к камере запрещён — без него тест не работает. Разрешите камеру в настройках телефона."
        }
    }

    companion object {
        private const val REQ_CAMERA = 2101
        private const val PREFS = "ultrafast_settings"
        private const val KEY_FRONT = "front"
        private const val KEY_3D = "mode3d"
        private const val KEY_ONE_EURO = "one_euro"
        private const val KEY_FP16 = "fp16"
    }
}
