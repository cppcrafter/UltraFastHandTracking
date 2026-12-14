import java.util.zip.ZipFile

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

/**
 * TensorFlow Lite prebuilt libraries.
 *
 * Google does not publish Gradle Prefab metadata (.module / prefab/ folder)
 * for the official TFLite/LiteRT Android artifacts (verified for
 * org.tensorflow 2.16.1 and com.google.ai.edge.litert 2.x), so the standard
 * `find_package(tensorflowlite)` prefab flow cannot be used with them.
 * Instead the same official prebuilt .so files are pulled in as regular AAR
 * dependencies (they are packaged into the APK as-is) and a small Gradle
 * task below extracts them again so CMake can link against them directly.
 */
val prepareTfliteLibs by tasks.registering {
    description = "Extract libtensorflowlite_jni.so / libtensorflowlite_gpu_jni.so from the TFLite AARs for CMake."
    doLast {
        val outRoot = file("src/main/cpp/prebuilt")
        val abis = listOf("arm64-v8a", "armeabi-v7a")
        abis.forEach { abi -> file("$outRoot/$abi").mkdirs() }
        val aarFiles = listOf("debugRuntimeClasspath", "releaseRuntimeClasspath")
            .flatMap { configurations.named(it).get().files }
            .filter { it.name.startsWith("tensorflow-lite") && it.name.endsWith(".aar") }
            .distinctBy { it.name }
        check(aarFiles.isNotEmpty()) { "TensorFlow Lite AAR dependencies not found on runtimeClasspath" }
        var extracted = 0
        aarFiles.forEach { aar ->
            ZipFile(aar).use { zip ->
                zip.entries().asSequence().filter { entry ->
                    abis.any { abi ->
                        entry.name == "jni/$abi/libtensorflowlite_jni.so" ||
                            entry.name == "jni/$abi/libtensorflowlite_gpu_jni.so"
                    }
                }.forEach { entry ->
                    val abi = entry.name.split("/")[1]
                    val dest = file("$outRoot/$abi/${entry.name.substringAfterLast('/')}")
                    zip.getInputStream(entry).use { input -> dest.outputStream().use { input.copyTo(it) } }
                    extracted++
                }
            }
        }
        check(extracted == abis.size * 2) { "Expected ${abis.size * 2} TFLite .so files, extracted $extracted" }
        logger.lifecycle("prepareTfliteLibs: extracted $extracted prebuilt TFLite libraries into $outRoot")
    }
}

tasks.named("preBuild") { dependsOn(prepareTfliteLibs) }
tasks.configureEach {
    if (name.startsWith("externalNativeBuild")) dependsOn(prepareTfliteLibs)
}

android {
    namespace = "com.ultrafast.handtracking"
    compileSdk = 35
    ndkVersion = "27.2.12479018"

    defaultConfig {
        applicationId = "com.ultrafast.handtracking"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "1.0.0"

        ndk {
            abiFilters += listOf("arm64-v8a", "armeabi-v7a")
        }

        externalNativeBuild {
            cmake {
                cppFlags += listOf("-std=c++17", "-O3", "-DNDEBUG", "-fno-exceptions", "-fno-rtti")
                arguments += listOf("-DANDROID_STL=c++_shared")
            }
        }
    }

    buildTypes {
        debug {
            isMinifyEnabled = false
        }
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
            // No keystore secrets in CI: the release APK is signed with the
            // debug key so the artifact from Releases installs directly.
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
    buildFeatures {
        viewBinding = true
        buildConfig = true
    }
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }
    packaging {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")

    // Official prebuilt TensorFlow Lite + GPU delegate (C API symbols exported
    // from libtensorflowlite_jni.so / libtensorflowlite_gpu_jni.so).
    implementation("org.tensorflow:tensorflow-lite:2.16.1")
    implementation("org.tensorflow:tensorflow-lite-gpu:2.16.1")
}
