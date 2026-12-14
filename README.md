# UltraFastHandTracking

Автономный движок трекинга рук для слабых Android-смартфонов (Mali/Adreno): **NDK Camera2 → OpenGL ES 3.0 (`GL_TEXTURE_EXTERNAL_OES`) → GLSL-препроцессинг → TensorFlow Lite C API + GPU Delegate**. Без MediaPipe-рантайма, без CalculatorGraph/Bazel/protobuf в рантайме, без CameraX и Java Bitmap/ByteBuffer на пути камеры.

Пакет: `com.ultrafast.handtracking` (Kotlin UI + C++17 NDK).

## Модели и константы

- `app/src/main/assets/palm_detection_lite.tflite` — вход 192×192 (плоская модель `hand_detector.tflite` из официального бандла `hand_landmarker.task`; в git-дереве `google-ai-edge/mediapipe` сами `.tflite` отсутствуют, в `BUILD` они подключаются как файлы, поэтому веса взяты из официального модельного бандла MediaPipe Models).
- `app/src/main/assets/hand_landmark_lite.tflite` — вход 224×224, 21 3D-точка (`hand_landmarks_detector.tflite` оттуда же).
- Константы перенесены 1-в-1 из официальных графов (`palm_detection_cpu.pbtxt`, `hand_landmark_cpu.pbtxt`, `palm_detection_detection_to_roi.pbtxt`, `hand_landmark_landmarks_to_roi.pbtxt`) и из исходников калькуляторов: SSD-анкоры (strides 8/16/16/16, min/max scale 0.1484375/0.75, `fixed_anchor_size`, интерполированный якорь proto-default 1.0 → ровно 2016 якорей), декод TensorsToDetections (reverse order, scales 192, sigmoid+clip 100), weighted NMS IoU 0.3, ROI: palm→scale 2.6/shift −0.5 (wrist→middle MCP, target 90°), landmarks→scale 2.0/shift −0.1 (wrist→mean PIP), presence 0.5, `normalize_z` 0.4.

## Пайплайн

1. **Capture (поток Camera2 looper):** `ACameraManager` открывает камеру (фронт/тыл по выбору), поток 640×480 (или ближайший поддерживаемый ≤640×480) идёт напрямую в `SurfaceTexture` → текстуру `GL_TEXTURE_EXTERNAL_OES`. Пиксели через CPU не ходят.
2. **Render/preprocess (GL-поток GLSurfaceView):** кастомный GLSL ES 3.0 шейдер одним проходом кропит/поворачивает/ресайзит (билинейно) кадр в FBO 192×192 или 224×224; `glReadPixels` маленького тензора → float NHWC 0..1 (единственная копия CPU в цепочке: публичный prebuilt GPU-delegate **не экспортирует** `TfLiteGpuDelegateV2BindBufferToTensor` — проверено по экспортам `libtensorflowlite_gpu_jni.so`, — поэтому привязка FBO-текстуры в делегат без сборки TFLite из исходников недоступна).
3. **Inference (отдельный поток со своим EGL-контекстом):** GPU Delegate V2 (`is_precision_loss_allowed=1` при включённом FP16, `TFLITE_GPU_INFERENCE_PREFERENCE_FAST_SINGLE_ANSWER`, priority MIN_LATENCY), фолбэк на CPU при недоступности GPU. Palm-детектор запускается только в состоянии SEARCH; в TRACKING по предыдущим 21 точкам строится повёрнутый ROI (+ запас по формулам MediaPipe выше) для hand-landmark. До 2 рук. Очереди кадров нет: один инференс в полёте на поток, лишние кадры выбрасываются.
4. **Координаты:** One Euro Filter на C++ (настраивается тумблером; при резких движениях cutoff открывается по скорости — без задержки).

Рендер: 2D-скелет (кости+суставы) или 3D low-poly меш (ладонь + сегменты пальцев, шейдинг по z) поверх камеры, HUD: FPS рендера, мс инференса (отдельно palm), инпут-лаг, SEARCH/ROI TRACKING, число рук.

## Сборка

```bash
./gradlew assembleDebug assembleRelease
```

Зависимости: только официальные prebuilt AAR `org.tensorflow:tensorflow-lite(:-gpu):2.16.1` (Google не публикует для них Gradle Prefab-метаданные — проверено: нет `.module`/`prefab/`; поэтому `.so` из AAR извлекаются таском `prepareTfliteLibs` для линковки CMake, а заголовки завендорены в `cpp/third_party/tflite/include`). Библиотеки: `libtensorflowlite_jni.so` (алиас CMake `tensorflowlite_c`, экспортирует TfLite C API) и `libtensorflowlite_gpu_jni.so` (алиас `tensorflowlite_gpu_delegate`), плюс EGL/GLESv3/android/camera2ndk/log. ABI: `arm64-v8a`, `armeabi-v7a`. minSdk 26, target/compileSdk 35, NDK 27.2, CMake 3.22.1.

CI (`.github/workflows/build_apk.yml`): каждый push в `main` — сборка debug+release, артефакты и rolling-релиз `latest`; push тега `v*` — версионный GitHub Release с обоими APK (release подписан debug-ключом, устанавливается напрямую).
