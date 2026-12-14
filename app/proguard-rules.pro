# MediaPipe/TFLite runtime rules (engine is native; keep JNI entry points)
-keep class com.ultrafast.handtracking.NativeBridge { *; }
-dontwarn org.tensorflow.lite.**
