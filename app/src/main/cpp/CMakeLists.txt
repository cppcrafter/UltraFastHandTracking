cmake_minimum_required(VERSION 3.22.1)
project(ultrafast_handtracking LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---------------------------------------------------------------------------
# TensorFlow Lite prebuilt libraries.
#
# The official Android artifacts ship libtensorflowlite_jni.so (exporting the
# TfLite C API) and libtensorflowlite_gpu_jni.so (exporting the GPU delegate
# C API) and do NOT publish Gradle Prefab metadata, so there is no
# find_package(tensorflowlite) prefab flow for them (verified: no .module,
# no prefab/ directory in the AARs). The Gradle task `prepareTfliteLibs`
# extracts the .so files from the AAR dependencies into cpp/prebuilt/<abi>/
# before CMake runs; the same AARs also package the libraries into the APK.
# CMake targets are named after the upstream libs they alias:
#   tensorflowlite_c            -> libtensorflowlite_jni.so       (TfLite C API)
#   tensorflowlite_gpu_delegate -> libtensorflowlite_gpu_jni.so   (GPU delegate C API)
# ---------------------------------------------------------------------------
set(TFLITE_PREBUILT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/prebuilt/${ANDROID_ABI}")
foreach(lib_name libtensorflowlite_jni.so libtensorflowlite_gpu_jni.so)
    if(NOT EXISTS "${TFLITE_PREBUILT_DIR}/${lib_name}")
        message(FATAL_ERROR
            "${lib_name} not found in ${TFLITE_PREBUILT_DIR}. "
            "Build through Gradle (./gradlew assembleDebug) so the "
            "prepareTfliteLibs task extracts the prebuilt TFLite libraries.")
    endif()
endforeach()

add_library(tensorflowlite_c SHARED IMPORTED)
set_target_properties(tensorflowlite_c PROPERTIES
    IMPORTED_LOCATION "${TFLITE_PREBUILT_DIR}/libtensorflowlite_jni.so")

add_library(tensorflowlite_gpu_delegate SHARED IMPORTED)
set_target_properties(tensorflowlite_gpu_delegate PROPERTIES
    IMPORTED_LOCATION "${TFLITE_PREBUILT_DIR}/libtensorflowlite_gpu_jni.so")

add_library(ultrafast_handtracking SHARED
    native-lib.cpp
    gl_preprocessor.cpp
    tflite_hand_engine.cpp
    camera2_ndk.cpp
    one_euro_filter.cpp
)

target_include_directories(ultrafast_handtracking PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/tflite/include"
)

# Optimization flags for weak Mali/Adreno SoCs: O3 + NEON-friendly codegen.
target_compile_options(ultrafast_handtracking PRIVATE
    -O3 -DNDEBUG -Wall -Wextra -Wno-unused-parameter
    -ffast-math -fno-exceptions -fno-rtti
)

target_link_libraries(ultrafast_handtracking PRIVATE
    tensorflowlite_c
    tensorflowlite_gpu_delegate
    EGL
    GLESv3
    android
    camera2ndk
    log
)
