package com.example.tesaja

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Bundle
import android.os.SystemClock
import android.speech.tts.TextToSpeech
import android.util.Size
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.max
import kotlin.math.min

private const val HEAD_INTERVAL_FRAMES = 2
private const val POSE_INTERVAL_FRAMES = 3
private const val SHOULDER_VISIBILITY_THRESHOLD = 0.5f

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme {
                FatigueDetectorScreen()
            }
        }
    }
}

@Composable
fun FatigueDetectorScreen() {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    var hasCameraPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED
        )
    }

    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted -> hasCameraPermission = granted }

    LaunchedEffect(Unit) {
        if (!hasCameraPermission) permissionLauncher.launch(Manifest.permission.CAMERA)
    }

    if (!hasCameraPermission) {
        Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
            Button(onClick = { permissionLauncher.launch(Manifest.permission.CAMERA) }) {
                Text("Izinkan Kamera")
            }
        }
        return
    }

    var state by remember { mutableStateOf(FatigueState()) }
    var latencyMs by remember { mutableLongStateOf(0L) }
    var fps by remember { mutableIntStateOf(0) }
    var isSoundOn by remember { mutableStateOf(true) }
    var ttsReady by remember { mutableStateOf(false) }

    // 4 modul klasifikasi CNN MobileNetV2 (head & posture otomatis aktif saat .tflite tersedia di assets/)
    val eyeClassifier = remember { FatigueClassifier(context, "eye_mobilenetv2.tflite") }
    val mouthClassifier = remember { FatigueClassifier(context, "mouth_mobilenetv2.tflite") }
    val headClassifier = remember {
        FatigueClassifier.createIfAssetExists(context, "head_mobilenetv2.tflite")
    }
    val postureClassifier = remember {
        FatigueClassifier.createIfAssetExists(context, "posture_mobilenetv2.tflite")
    }

    val temporalEngine = remember { TemporalFatigueEngine() }
    val frameCounter = remember { AtomicInteger(0) }
    val lastPoseDetected = remember { AtomicBoolean(false) }

    // MediaPipe khusus ekstraksi ROI & validasi landmark (bukan klasifikasi geometris)
    val faceLandmarker = remember {
        val options = FaceLandmarker.FaceLandmarkerOptions.builder()
            .setBaseOptions(
                BaseOptions.builder().setModelAssetPath("face_landmarker.task").build()
            )
            .setRunningMode(RunningMode.IMAGE)
            .setNumFaces(1)
            .build()
        FaceLandmarker.createFromOptions(context, options)
    }

    val poseLandmarker = remember {
        runCatching {
            val options = PoseLandmarker.PoseLandmarkerOptions.builder()
                .setBaseOptions(
                    BaseOptions.builder().setModelAssetPath("pose_landmarker_lite.task").build()
                )
                .setRunningMode(RunningMode.IMAGE)
                .setNumPoses(1)
                .build()
            PoseLandmarker.createFromOptions(context, options)
        }.getOrNull()
    }

    val toneGenerator = remember {
        runCatching { ToneGenerator(AudioManager.STREAM_MUSIC, 100) }.getOrNull()
    }

    val tts = remember {
        var engine: TextToSpeech? = null
        engine = TextToSpeech(context) { status ->
            if (status == TextToSpeech.SUCCESS) {
                engine?.language = Locale.forLanguageTag("id-ID")
                ttsReady = true
            }
        }
        engine
    }

    val cameraExecutor = remember { Executors.newSingleThreadExecutor() }

    LaunchedEffect(state.level, isSoundOn) {
        if (state.level == AlertLevel.ALARM && isSoundOn) {
            var lastSpokenMs = 0L
            while (state.level == AlertLevel.ALARM && isSoundOn) {
                toneGenerator?.startTone(ToneGenerator.TONE_PROP_BEEP2, 300)
                val now = SystemClock.elapsedRealtime()
                if (ttsReady && now - lastSpokenMs >= 3500L) {
                    tts?.speak(
                        "Peringatan! Anda terdeteksi mengantuk, harap beristirahat.",
                        TextToSpeech.QUEUE_FLUSH,
                        null,
                        "fatigue_alarm"
                    )
                    lastSpokenMs = now
                }
                kotlinx.coroutines.delay(700L)
            }
        } else {
            tts?.stop()
        }
    }

    DisposableEffect(Unit) {
        onDispose {
            cameraExecutor.shutdown()
            runCatching { cameraExecutor.awaitTermination(500L, TimeUnit.MILLISECONDS) }
            eyeClassifier.close()
            mouthClassifier.close()
            headClassifier?.close()
            postureClassifier?.close()
            faceLandmarker.close()
            poseLandmarker?.close()
            toneGenerator?.release()
            tts?.stop()
            tts?.shutdown()
        }
    }

    Box(modifier = Modifier.fillMaxSize()) {
        AndroidView(
            modifier = Modifier.fillMaxSize(),
            factory = { ctx ->
                val previewView = PreviewView(ctx)
                val cameraProviderFuture = ProcessCameraProvider.getInstance(ctx)

                cameraProviderFuture.addListener({
                    val cameraProvider = cameraProviderFuture.get()

                    val preview = Preview.Builder().build().also {
                        it.surfaceProvider = previewView.surfaceProvider
                    }

                    val resolutionSelector = ResolutionSelector.Builder()
                        .setResolutionStrategy(
                            ResolutionStrategy(
                                Size(480, 360),
                                ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                            )
                        )
                        .build()

                    val imageAnalyzer = ImageAnalysis.Builder()
                        .setResolutionSelector(resolutionSelector)
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .build()
                        .also { analysis ->
                            analysis.setAnalyzer(cameraExecutor) { imageProxy ->
                                val t0 = SystemClock.elapsedRealtime()
                                val frameIdx = frameCounter.getAndIncrement()
                                val newState = processFrame(
                                    imageProxy = imageProxy,
                                    frameIndex = frameIdx,
                                    faceLandmarker = faceLandmarker,
                                    poseLandmarker = poseLandmarker,
                                    eyeClassifier = eyeClassifier,
                                    mouthClassifier = mouthClassifier,
                                    headClassifier = headClassifier,
                                    postureClassifier = postureClassifier,
                                    engine = temporalEngine,
                                    lastPoseDetected = lastPoseDetected
                                )
                                val elapsed = (SystemClock.elapsedRealtime() - t0).coerceAtLeast(1L)
                                state = newState
                                latencyMs = elapsed
                                fps = (1000L / elapsed).toInt()
                                imageProxy.close()
                            }
                        }

                    cameraProvider.unbindAll()
                    cameraProvider.bindToLifecycle(
                        lifecycleOwner,
                        CameraSelector.DEFAULT_FRONT_CAMERA,
                        preview,
                        imageAnalyzer
                    )
                }, ContextCompat.getMainExecutor(ctx))

                previewView
            }
        )

        val cardColor = when (state.level) {
            AlertLevel.ALARM -> Color(0xD9C62828)
            AlertLevel.WARNING -> Color(0xD9EF6C00)
            AlertLevel.NORMAL -> Color(0xCC1B1B1B)
        }

        Column(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .statusBarsPadding()
                .padding(12.dp)
                .fillMaxWidth()
                .background(cardColor, RoundedCornerShape(14.dp))
                .padding(14.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = state.title,
                    color = Color.White,
                    fontSize = 17.sp,
                    fontWeight = FontWeight.Bold,
                    modifier = Modifier.weight(1f)
                )
                Row {
                    TextButton(
                        onClick = {
                            toneGenerator?.startTone(ToneGenerator.TONE_PROP_BEEP2, 300)
                            if (ttsReady) {
                                tts?.speak(
                                    "Tes alarm suara aktif.",
                                    TextToSpeech.QUEUE_FLUSH,
                                    null,
                                    "test_alarm"
                                )
                            }
                        },
                        colors = ButtonDefaults.textButtonColors(contentColor = Color(0xFFFFEB3B))
                    ) {
                        Text("TES", fontWeight = FontWeight.Bold)
                    }
                    TextButton(
                        onClick = { isSoundOn = !isSoundOn },
                        colors = ButtonDefaults.textButtonColors(
                            contentColor = if (isSoundOn) Color(0xFFA5D6A7) else Color(0xFFBDBDBD)
                        )
                    ) {
                        Text(
                            if (isSoundOn) "SUARA: ON" else "SUARA: OFF",
                            fontWeight = FontWeight.Bold
                        )
                    }
                }
            }

            if (state.faceDetected) {
                Text(
                    text = "Mata (CNN): ${if (state.isEyeClosedNow) "TERTUTUP" else "Terbuka"} " +
                        "(pOpen=${"%.2f".format(state.avgEyeOpen)} | ${"%.1f".format(state.eyeClosedSec)}s)",
                    color = Color.White,
                    fontSize = 12.sp
                )
                Text(
                    text = "Mulut (CNN): ${if (state.isYawningNow) "MENGUAP" else "Normal"} " +
                        "(pYawn=${"%.2f".format(state.avgMouthYawn)} | ${"%.1f".format(state.yawnSec)}s)",
                    color = Color.White,
                    fontSize = 12.sp
                )
                Text(
                    text = if (state.headModelLoaded) {
                        "Kepala (CNN): ${if (state.isHeadAbnormalNow) "MENUNDUK/MIRING" else "Normal"} " +
                            "(pHead=${"%.2f".format(state.avgHeadAbnormal)} | ${"%.1f".format(state.headAbnormalSec)}s)"
                    } else {
                        "Kepala (CNN): Menunggu head_mobilenetv2.tflite"
                    },
                    color = Color.White,
                    fontSize = 12.sp
                )
                Text(
                    text = when {
                        !state.poseDetected -> "Postur (CNN): Bahu/torso tidak terlihat"
                        !state.postureModelLoaded -> "Postur (CNN): Pose OK — menunggu posture_mobilenetv2.tflite"
                        else -> "Postur (CNN): ${if (state.isPostureSlouchNow) "CONDONG/MENUNDUK" else "Tegak"} " +
                            "(pPost=${"%.2f".format(state.avgPostureSlouch)} | ${"%.1f".format(state.postureSlouchSec)}s)"
                    },
                    color = Color.White,
                    fontSize = 12.sp
                )
                if (state.level == AlertLevel.ALARM) {
                    Spacer(Modifier.height(4.dp))
                    Text(
                        text = "Pemicu: ${state.triggerReason}",
                        color = Color(0xFFFFEB3B),
                        fontSize = 13.sp,
                        fontWeight = FontWeight.SemiBold
                    )
                }
            }

            Spacer(Modifier.height(6.dp))
            val activeModels = 2 +
                (if (state.headModelLoaded) 1 else 0) +
                (if (state.postureModelLoaded) 1 else 0)
            Text(
                text = "Latensi: $latencyMs ms | ~$fps FPS | Model CNN aktif: $activeModels/4",
                color = Color(0xFFE0E0E0),
                fontSize = 12.sp
            )
        }
    }
}

private fun processFrame(
    imageProxy: ImageProxy,
    frameIndex: Int,
    faceLandmarker: FaceLandmarker,
    poseLandmarker: PoseLandmarker?,
    eyeClassifier: FatigueClassifier,
    mouthClassifier: FatigueClassifier,
    headClassifier: FatigueClassifier?,
    postureClassifier: FatigueClassifier?,
    engine: TemporalFatigueEngine,
    lastPoseDetected: AtomicBoolean
): FatigueState {
    val rawBitmap = imageProxy.toBitmap()
    val rotation = imageProxy.imageInfo.rotationDegrees

    val bitmap = if (rotation != 0) {
        val matrix = Matrix().apply { postRotate(rotation.toFloat()) }
        Bitmap.createBitmap(rawBitmap, 0, 0, rawBitmap.width, rawBitmap.height, matrix, true)
            .also { rawBitmap.recycle() }
    } else {
        rawBitmap
    }

    val headModelLoaded = headClassifier != null
    val postureModelLoaded = postureClassifier != null

    return try {
        val mpImage = BitmapImageBuilder(bitmap).build()

        // 1. Ekstraksi landmark wajah untuk ROI Mata, Mulut, dan Kepala
        val faceResult = faceLandmarker.detect(mpImage)
        val faceLandmarks = faceResult.faceLandmarks().firstOrNull()
            ?: return engine.onNoFace(
                poseDetected = lastPoseDetected.get(),
                headModelLoaded = headModelLoaded,
                postureModelLoaded = postureModelLoaded
            )

        // 2. ROI Mata (bergantian kiri/kanan tiap bingkai) & ROI Mulut -> CNN setiap bingkai aktif
        val useLeftEye = frameIndex % 2 == 0
        val eyeIdx = if (useLeftEye) intArrayOf(33, 133, 159, 145) else intArrayOf(362, 263, 386, 374)
        val mouthIdx = intArrayOf(61, 291, 13, 14, 0, 17)

        val eyeBmp = cropRoi(bitmap, faceLandmarks, eyeIdx, padRatio = 0.35f)
        val mouthBmp = cropRoi(bitmap, faceLandmarks, mouthIdx, padRatio = 0.45f)

        val pEyeOpen = eyeBmp?.let { eyeClassifier.predict(it).also { _ -> it.recycle() } }
        val pMouthYawn = mouthBmp?.let { mouthClassifier.predict(it).also { _ -> it.recycle() } }

        // 3. ROI Kepala (wajah penuh + sedikit leher) -> penjadwalan interval bingkai
        var pHeadAbnormal: Float? = null
        if (headClassifier != null && frameIndex % HEAD_INTERVAL_FRAMES == 0) {
            val headBmp = cropFullFaceHeadRoi(bitmap, faceLandmarks, padRatio = 0.30f)
            pHeadAbnormal = headBmp?.let { headClassifier.predict(it).also { _ -> it.recycle() } }
        }

        // 4. Ekstraksi Pose Landmarker & ROI Bahu-Torso Atas -> penjadwalan interval lebih jarang
        var pPostureSlouch: Float? = null
        var poseDetected = lastPoseDetected.get()
        if (poseLandmarker != null && frameIndex % POSE_INTERVAL_FRAMES == 0) {
            val poseResult = poseLandmarker.detect(mpImage)
            val poseLandmarks = poseResult.landmarks().firstOrNull()
            if (poseLandmarks != null && hasValidShoulders(poseLandmarks)) {
                poseDetected = true
                lastPoseDetected.set(true)
                if (postureClassifier != null) {
                    val postureBmp = cropUpperBodyRoi(bitmap, poseLandmarks)
                    pPostureSlouch = postureBmp?.let {
                        postureClassifier.predict(it).also { _ -> it.recycle() }
                    }
                }
            } else {
                poseDetected = false
                lastPoseDetected.set(false)
            }
        }

        engine.update(
            pEyeOpen = pEyeOpen,
            pMouthYawn = pMouthYawn,
            pHeadAbnormal = pHeadAbnormal,
            pPostureSlouch = pPostureSlouch,
            faceDetected = true,
            poseDetected = poseDetected,
            headModelLoaded = headModelLoaded,
            postureModelLoaded = postureModelLoaded,
            nowMs = SystemClock.elapsedRealtime()
        )
    } finally {
        bitmap.recycle()
    }
}

private fun hasValidShoulders(poseLandmarks: List<NormalizedLandmark>): Boolean {
    if (poseLandmarks.size <= 12) return false
    val leftShoulderVis = poseLandmarks[11].visibility().orElse(0f)
    val rightShoulderVis = poseLandmarks[12].visibility().orElse(0f)
    return leftShoulderVis >= SHOULDER_VISIBILITY_THRESHOLD &&
        rightShoulderVis >= SHOULDER_VISIBILITY_THRESHOLD
}

private fun cropRoi(
    source: Bitmap,
    landmarks: List<NormalizedLandmark>,
    indices: IntArray,
    padRatio: Float
): Bitmap? {
    var minX = Float.MAX_VALUE
    var minY = Float.MAX_VALUE
    var maxX = Float.MIN_VALUE
    var maxY = Float.MIN_VALUE

    for (idx in indices) {
        if (idx >= landmarks.size) return null
        val lm = landmarks[idx]
        minX = min(minX, lm.x() * source.width)
        minY = min(minY, lm.y() * source.height)
        maxX = max(maxX, lm.x() * source.width)
        maxY = max(maxY, lm.y() * source.height)
    }

    return cropSquare(source, minX, minY, maxX, maxY, padRatio)
}

private fun cropFullFaceHeadRoi(
    source: Bitmap,
    faceLandmarks: List<NormalizedLandmark>,
    padRatio: Float
): Bitmap? {
    if (faceLandmarks.isEmpty()) return null
    var minX = Float.MAX_VALUE
    var minY = Float.MAX_VALUE
    var maxX = Float.MIN_VALUE
    var maxY = Float.MIN_VALUE

    for (lm in faceLandmarks) {
        minX = min(minX, lm.x() * source.width)
        minY = min(minY, lm.y() * source.height)
        maxX = max(maxX, lm.x() * source.width)
        maxY = max(maxY, lm.y() * source.height)
    }

    // Tambah sedikit ruang ke bawah untuk menangkap konteks leher
    val faceHeight = maxY - minY
    maxY += faceHeight * 0.15f
    return cropSquare(source, minX, minY, maxX, maxY, padRatio)
}

private fun cropUpperBodyRoi(
    source: Bitmap,
    poseLandmarks: List<NormalizedLandmark>
): Bitmap? {
    val nose = poseLandmarks[0]
    val leftShoulder = poseLandmarks[11]
    val rightShoulder = poseLandmarks[12]

    var minX = min(nose.x(), min(leftShoulder.x(), rightShoulder.x())) * source.width
    var maxX = max(nose.x(), max(leftShoulder.x(), rightShoulder.x())) * source.width
    var minY = min(nose.y(), min(leftShoulder.y(), rightShoulder.y())) * source.height
    var maxY = max(leftShoulder.y(), rightShoulder.y()) * source.height

    val shoulderSpan = max(maxX - minX, 32f)
    // Perluas ke atas (kepala) dan ke bawah (torso atas) secara proporsional dari lebar bahu
    minY -= shoulderSpan * 0.45f
    maxY += shoulderSpan * 0.65f
    minX -= shoulderSpan * 0.25f
    maxX += shoulderSpan * 0.25f

    return cropSquare(source, minX, minY, maxX, maxY, padRatio = 0.05f)
}

private fun cropSquare(
    source: Bitmap,
    minX: Float,
    minY: Float,
    maxX: Float,
    maxY: Float,
    padRatio: Float
): Bitmap? {
    val w = maxX - minX
    val h = maxY - minY
    val side = max(w, h) * (1f + padRatio * 2f)
    val cx = (minX + maxX) / 2f
    val cy = (minY + maxY) / 2f

    val left = (cx - side / 2f).toInt().coerceIn(0, source.width - 1)
    val top = (cy - side / 2f).toInt().coerceIn(0, source.height - 1)
    val size = side.toInt().coerceAtLeast(16)
    val cropW = min(size, source.width - left)
    val cropH = min(size, source.height - top)

    if (cropW < 8 || cropH < 8) return null
    return Bitmap.createBitmap(source, left, top, cropW, cropH)
}
