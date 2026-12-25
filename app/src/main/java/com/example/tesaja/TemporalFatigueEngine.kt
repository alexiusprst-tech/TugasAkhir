package com.example.tesaja

enum class AlertLevel { NORMAL, WARNING, ALARM }

data class FatigueState(
    val level: AlertLevel = AlertLevel.NORMAL,
    val title: String = "NORMAL (SADAR)",
    val triggerReason: String = "-",
    // Probabilitas rata-rata bergerak dari 4 model CNN biner
    val avgEyeOpen: Float = 1f,
    val avgMouthYawn: Float = 0f,
    val avgHeadAbnormal: Float = 0f,
    val avgPostureSlouch: Float = 0f,
    // Status aktif masing-masing indikator (Schmitt Trigger)
    val isEyeClosedNow: Boolean = false,
    val isYawningNow: Boolean = false,
    val isHeadAbnormalNow: Boolean = false,
    val isPostureSlouchNow: Boolean = false,
    // Akumulasi durasi (detik)
    val eyeClosedSec: Float = 0f,
    val yawnSec: Float = 0f,
    val headAbnormalSec: Float = 0f,
    val postureSlouchSec: Float = 0f,
    // Validitas ekstraksi ROI MediaPipe & ketersediaan model
    val faceDetected: Boolean = false,
    val poseDetected: Boolean = false,
    val headModelLoaded: Boolean = false,
    val postureModelLoaded: Boolean = false,
    // Metadata pemicu & cooldown untuk pencatatan kejadian dan pengukuran Dalarm
    val isNewAlarmEvent: Boolean = false,
    val triggerTimestampMs: Long = 0L,
    val cooldownRemainingSec: Float = 0f
)

/**
 * Mesin analisis temporal murni berbasis probabilitas 4 model CNN MobileNetV2:
 * 1) Mata (terbuka/tertutup)          — indikator utama
 * 2) Mulut (tidak menguap/menguap)    — indikator utama
 * 3) Kepala (normal/menunduk-miring)  — indikator utama
 * 4) Postur tubuh atas (tegak/condong) — indikator penguat kombinasi (tidak memicu alarm mandiri)
 *
 * Selaras dengan Tabel III-1 proposal (tanpa aturan geometris EAR/MAR/roll/pitch).
 */
class TemporalFatigueEngine(
    // Ambang probabilitas CNN (Schmitt Trigger: masuk vs keluar agar tidak berkedip di batas ambang)
    private val eyeOpenEnterThreshold: Float = 0.4291f,
    private val eyeOpenExitThreshold: Float = 0.48f,
    private val yawnEnterThreshold: Float = 0.50f,
    private val yawnExitThreshold: Float = 0.42f,
    private val headAbnormalEnterThreshold: Float = 0.50f,
    private val headAbnormalExitThreshold: Float = 0.42f,
    private val postureSlouchEnterThreshold: Float = 0.50f,
    private val postureSlouchExitThreshold: Float = 0.42f,
    // Parameter durasi temporal & jendela kombinasi (ms)
    private val eyeAlarmMs: Long = 1500L,
    private val yawnAlarmMs: Long = 1200L,
    private val headAlarmMs: Long = 1500L,
    private val postureMinConfirmMs: Long = 1500L,
    private val combinationPrimaryMs: Long = 900L,
    private val warningMs: Long = 400L,
    // Masa jeda ulang (cooldown) antar pencatatan/pemicuan kejadian alarm baru
    private val alarmCooldownMs: Long = 4000L,
    private val maWindow: Int = 3
) {
    private val eyeOpenHistory = ArrayDeque<Float>()
    private val mouthYawnHistory = ArrayDeque<Float>()
    private val headAbnormalHistory = ArrayDeque<Float>()
    private val postureSlouchHistory = ArrayDeque<Float>()

    private var lastFrameMs: Long = 0L
    private var eyeClosedMs: Long = 0L
    private var yawnMs: Long = 0L
    private var headAbnormalMs: Long = 0L
    private var postureSlouchMs: Long = 0L

    private var eyeClosedActive = false
    private var yawnActive = false
    private var headAbnormalActive = false
    private var postureSlouchActive = false

    private var lastAlarmEventMs: Long = -1L

    fun update(
        pEyeOpen: Float?,
        pMouthYawn: Float?,
        pHeadAbnormal: Float?,
        pPostureSlouch: Float?,
        faceDetected: Boolean,
        poseDetected: Boolean,
        headModelLoaded: Boolean,
        postureModelLoaded: Boolean,
        nowMs: Long
    ): FatigueState {
        if (!faceDetected) {
            return onNoFace(
                poseDetected = poseDetected,
                headModelLoaded = headModelLoaded,
                postureModelLoaded = postureModelLoaded
            )
        }

        val dt = if (lastFrameMs == 0L) 0L else (nowMs - lastFrameMs).coerceIn(0L, 400L)
        lastFrameMs = nowMs

        // 1. Mata (CNN biner: 0 = tertutup, 1 = terbuka -> pEyeOpen rendah berarti mata tertutup)
        val avgEyeOpen = if (pEyeOpen != null) {
            pushHistory(eyeOpenHistory, pEyeOpen)
        } else {
            currentAverage(eyeOpenHistory, default = 1f)
        }
        if (pEyeOpen != null) {
            eyeClosedActive = if (!eyeClosedActive) {
                avgEyeOpen < eyeOpenEnterThreshold
            } else {
                avgEyeOpen < eyeOpenExitThreshold
            }
        }

        // 2. Mulut (CNN biner: 0 = tidak menguap, 1 = menguap)
        val avgMouthYawn = if (pMouthYawn != null) {
            pushHistory(mouthYawnHistory, pMouthYawn)
        } else {
            currentAverage(mouthYawnHistory, default = 0f)
        }
        if (pMouthYawn != null) {
            yawnActive = if (!yawnActive) {
                avgMouthYawn >= yawnEnterThreshold
            } else {
                avgMouthYawn >= yawnExitThreshold
            }
        }

        // 3. Kepala (CNN biner: 0 = normal, 1 = menunduk/miring)
        val avgHeadAbnormal = if (headModelLoaded && pHeadAbnormal != null) {
            pushHistory(headAbnormalHistory, pHeadAbnormal)
        } else if (headModelLoaded) {
            currentAverage(headAbnormalHistory, default = 0f)
        } else {
            0f
        }
        if (!headModelLoaded) {
            headAbnormalActive = false
            headAbnormalMs = 0L
        } else if (pHeadAbnormal != null) {
            headAbnormalActive = if (!headAbnormalActive) {
                avgHeadAbnormal >= headAbnormalEnterThreshold
            } else {
                avgHeadAbnormal >= headAbnormalExitThreshold
            }
        }

        // 4. Postur Tubuh Atas (CNN biner: 0 = tegak, 1 = condong/menunduk)
        // Jika landmark bahu hilang saat evaluasi pose, postur diabaikan (tidak memicu alarm).
        val avgPostureSlouch = if (!postureModelLoaded || !poseDetected) {
            if (!poseDetected) {
                postureSlouchHistory.clear()
                postureSlouchActive = false
                postureSlouchMs = (postureSlouchMs - dt * 3).coerceAtLeast(0L)
            }
            0f
        } else if (pPostureSlouch != null) {
            pushHistory(postureSlouchHistory, pPostureSlouch)
        } else {
            currentAverage(postureSlouchHistory, default = 0f)
        }
        if (postureModelLoaded && poseDetected && pPostureSlouch != null) {
            postureSlouchActive = if (!postureSlouchActive) {
                avgPostureSlouch >= postureSlouchEnterThreshold
            } else {
                avgPostureSlouch >= postureSlouchExitThreshold
            }
        }

        // 5. Akumulasi durasi + peluruhan cepat (3x) saat indikator kembali normal (reset)
        eyeClosedMs = accumulate(eyeClosedMs, eyeClosedActive, dt)
        yawnMs = accumulate(yawnMs, yawnActive, dt)
        headAbnormalMs = accumulate(headAbnormalMs, headAbnormalActive, dt)
        postureSlouchMs = if (postureModelLoaded && poseDetected) {
            accumulate(postureSlouchMs, postureSlouchActive, dt)
        } else {
            (postureSlouchMs - dt * 3).coerceAtLeast(0L)
        }

        // 6. Evaluasi aturan fusi 4 indikator (Tabel III-1)
        val reasons = mutableListOf<String>()

        // 6a. Pemicu mandiri indikator utama
        if (eyeClosedActive && eyeClosedMs >= eyeAlarmMs) {
            reasons.add("Mata tertutup >= ${formatSec(eyeAlarmMs)} dtk")
        }
        if (yawnActive && yawnMs >= yawnAlarmMs) {
            reasons.add("Menguap >= ${formatSec(yawnAlarmMs)} dtk")
        }
        if (headAbnormalActive && headAbnormalMs >= headAlarmMs) {
            reasons.add("Kepala menunduk/miring >= ${formatSec(headAlarmMs)} dtk")
        }

        // 6b. Pemicu kombinasi: Postur sebagai penguat indikator utama (TIDAK pernah memicu sendiri)
        val postureConfirmed = postureModelLoaded && poseDetected &&
                postureSlouchActive && postureSlouchMs >= postureMinConfirmMs
        if (reasons.isEmpty() && postureConfirmed) {
            val primaryCombo = mutableListOf<String>()
            if (eyeClosedActive && eyeClosedMs >= combinationPrimaryMs) primaryCombo.add("Mata tertutup")
            if (yawnActive && yawnMs >= combinationPrimaryMs) primaryCombo.add("Menguap")
            if (headAbnormalActive && headAbnormalMs >= combinationPrimaryMs) primaryCombo.add("Kepala menunduk/miring")
            if (primaryCombo.isNotEmpty()) {
                reasons.add("Kombinasi ${primaryCombo.joinToString(" + ")} + Postur menunduk")
            }
        }

        // 6c. Pemicu kombinasi dua atau lebih indikator utama secara bersamaan
        if (reasons.isEmpty()) {
            val activePrimaries = mutableListOf<String>()
            if (eyeClosedActive && eyeClosedMs >= combinationPrimaryMs) activePrimaries.add("Mata tertutup")
            if (yawnActive && yawnMs >= combinationPrimaryMs) activePrimaries.add("Menguap")
            if (headAbnormalActive && headAbnormalMs >= combinationPrimaryMs) activePrimaries.add("Kepala menunduk/miring")
            if (activePrimaries.size >= 2) {
                reasons.add("Kombinasi ${activePrimaries.joinToString(" + ")}")
            }
        }

        val isAlarmNow = reasons.isNotEmpty()
        val isWarningNow = !isAlarmNow && (
            (eyeClosedActive && eyeClosedMs >= warningMs) ||
                (yawnActive && yawnMs >= warningMs) ||
                (headAbnormalActive && headAbnormalMs >= warningMs)
        )

        val (level, title) = when {
            isAlarmNow -> AlertLevel.ALARM to "ALARM KELELAHAN!"
            isWarningNow -> AlertLevel.WARNING to "WASPADA (INDIKASI AWAL)"
            else -> AlertLevel.NORMAL to "NORMAL (SADAR)"
        }

        // 7. Cooldown kejadian alarm baru (siap untuk pencatatan SQLite & ukur Dalarm)
        var isNewAlarmEvent = false
        var triggerTimestampMs = 0L
        if (isAlarmNow) {
            val elapsedSinceLast = if (lastAlarmEventMs < 0L) Long.MAX_VALUE else (nowMs - lastAlarmEventMs)
            if (elapsedSinceLast >= alarmCooldownMs) {
                isNewAlarmEvent = true
                lastAlarmEventMs = nowMs
                triggerTimestampMs = nowMs
            }
        }
        val cooldownRemainingMs = if (lastAlarmEventMs < 0L) {
            0L
        } else {
            (alarmCooldownMs - (nowMs - lastAlarmEventMs)).coerceAtLeast(0L)
        }

        return FatigueState(
            level = level,
            title = title,
            triggerReason = if (reasons.isEmpty()) "-" else reasons.joinToString(" + "),
            avgEyeOpen = avgEyeOpen,
            avgMouthYawn = avgMouthYawn,
            avgHeadAbnormal = avgHeadAbnormal,
            avgPostureSlouch = avgPostureSlouch,
            isEyeClosedNow = eyeClosedActive,
            isYawningNow = yawnActive,
            isHeadAbnormalNow = headAbnormalActive,
            isPostureSlouchNow = postureSlouchActive && poseDetected && postureModelLoaded,
            eyeClosedSec = eyeClosedMs / 1000f,
            yawnSec = yawnMs / 1000f,
            headAbnormalSec = headAbnormalMs / 1000f,
            postureSlouchSec = postureSlouchMs / 1000f,
            faceDetected = true,
            poseDetected = poseDetected,
            headModelLoaded = headModelLoaded,
            postureModelLoaded = postureModelLoaded,
            isNewAlarmEvent = isNewAlarmEvent,
            triggerTimestampMs = triggerTimestampMs,
            cooldownRemainingSec = cooldownRemainingMs / 1000f
        )
    }

    fun onNoFace(
        poseDetected: Boolean = false,
        headModelLoaded: Boolean = false,
        postureModelLoaded: Boolean = false
    ): FatigueState {
        eyeOpenHistory.clear()
        mouthYawnHistory.clear()
        headAbnormalHistory.clear()
        postureSlouchHistory.clear()
        eyeClosedMs = 0L
        yawnMs = 0L
        headAbnormalMs = 0L
        postureSlouchMs = 0L
        lastFrameMs = 0L
        eyeClosedActive = false
        yawnActive = false
        headAbnormalActive = false
        postureSlouchActive = false
        return FatigueState(
            level = AlertLevel.NORMAL,
            title = "WAJAH TIDAK TERDETEKSI",
            faceDetected = false,
            poseDetected = poseDetected,
            headModelLoaded = headModelLoaded,
            postureModelLoaded = postureModelLoaded
        )
    }

    private fun pushHistory(queue: ArrayDeque<Float>, value: Float): Float {
        if (queue.size >= maWindow) queue.removeFirst()
        queue.addLast(value)
        return queue.average().toFloat()
    }

    private fun currentAverage(queue: ArrayDeque<Float>, default: Float): Float {
        return if (queue.isEmpty()) default else queue.average().toFloat()
    }

    private fun accumulate(currentMs: Long, active: Boolean, dt: Long): Long {
        return if (active) currentMs + dt else (currentMs - dt * 3).coerceAtLeast(0L)
    }

    private fun formatSec(ms: Long): String {
        val sec = ms / 1000f
        return "%.1f".format(sec).replace('.', ',')
    }
}
