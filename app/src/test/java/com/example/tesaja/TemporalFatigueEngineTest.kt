package com.example.tesaja

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class TemporalFatigueEngineTest {

    private fun runSteps(
        engine: TemporalFatigueEngine,
        steps: Int,
        stepMs: Long = 100L,
        startMs: Long = 1000L,
        pEyeOpen: Float? = 0.95f,
        pMouthYawn: Float? = 0.05f,
        pHeadAbnormal: Float? = 0.05f,
        pPostureSlouch: Float? = 0.05f,
        faceDetected: Boolean = true,
        poseDetected: Boolean = true,
        headModelLoaded: Boolean = true,
        postureModelLoaded: Boolean = true
    ): FatigueState {
        var last = FatigueState()
        for (i in 0..steps) {
            last = engine.update(
                pEyeOpen = pEyeOpen,
                pMouthYawn = pMouthYawn,
                pHeadAbnormal = pHeadAbnormal,
                pPostureSlouch = pPostureSlouch,
                faceDetected = faceDetected,
                poseDetected = poseDetected,
                headModelLoaded = headModelLoaded,
                postureModelLoaded = postureModelLoaded,
                nowMs = startMs + i * stepMs
            )
        }
        return last
    }

    @Test
    fun eyeClosedAlone_triggersAlarmAt1500ms() {
        val engine = TemporalFatigueEngine()
        val warningState = runSteps(engine, steps = 5, pEyeOpen = 0.10f)
        assertEquals(AlertLevel.WARNING, warningState.level)

        val alarmState = runSteps(engine, steps = 11, startMs = 1600L, pEyeOpen = 0.10f)
        assertEquals(AlertLevel.ALARM, alarmState.level)
        assertTrue(alarmState.triggerReason.contains("Mata tertutup"))
    }

    @Test
    fun mouthYawnAlone_triggersAlarmAt1200ms() {
        val engine = TemporalFatigueEngine()
        val alarmState = runSteps(engine, steps = 12, pMouthYawn = 0.90f)
        assertEquals(AlertLevel.ALARM, alarmState.level)
        assertTrue(alarmState.triggerReason.contains("Menguap"))
    }

    @Test
    fun headAbnormalAlone_triggersAlarmAt1500ms() {
        val engine = TemporalFatigueEngine()
        val alarmState = runSteps(engine, steps = 15, pHeadAbnormal = 0.85f)
        assertEquals(AlertLevel.ALARM, alarmState.level)
        assertTrue(alarmState.triggerReason.contains("Kepala menunduk/miring"))
    }

    @Test
    fun postureSlouchAlone_neverTriggersAlarm() {
        val engine = TemporalFatigueEngine()
        val state = runSteps(engine, steps = 40, pPostureSlouch = 0.95f)
        assertEquals(AlertLevel.NORMAL, state.level)
        assertTrue(state.isPostureSlouchNow)
        assertTrue(state.postureSlouchSec >= 3.5f)
        assertFalse(state.isNewAlarmEvent)
    }

    @Test
    fun postureSlouchCombinedWithPrimaryIndicator_acceleratesAlarm() {
        val engine = TemporalFatigueEngine()
        // 1.6 detik postur condong dulu (tetap NORMAL karena sendiri)
        val slouchOnly = runSteps(engine, steps = 16, startMs = 1000L, pPostureSlouch = 0.90f)
        assertEquals(AlertLevel.NORMAL, slouchOnly.level)

        // Tambahkan mata tertutup selama 1.0 detik (< 1.5 detik ambang mandiri) -> harus memicu ALARM kombinasi
        val combined = runSteps(
            engine,
            steps = 10,
            startMs = 2700L,
            pEyeOpen = 0.10f,
            pPostureSlouch = 0.90f
        )
        assertEquals(AlertLevel.ALARM, combined.level)
        assertTrue(combined.triggerReason.contains("Kombinasi"))
        assertTrue(combined.triggerReason.contains("Postur menunduk"))
    }

    @Test
    fun alarmCooldown_preventsDuplicateNewAlarmEventsWithinWindow() {
        val engine = TemporalFatigueEngine(alarmCooldownMs = 4000L)
        var firstEventTriggered = false
        var duplicateDuringCooldown = false

        for (i in 0..35) {
            val s = engine.update(
                pEyeOpen = 0.10f,
                pMouthYawn = 0.05f,
                pHeadAbnormal = 0.05f,
                pPostureSlouch = 0.05f,
                faceDetected = true,
                poseDetected = true,
                headModelLoaded = true,
                postureModelLoaded = true,
                nowMs = 1000L + i * 100L
            )
            if (s.isNewAlarmEvent) {
                if (!firstEventTriggered) {
                    firstEventTriggered = true
                } else {
                    duplicateDuringCooldown = true
                }
            }
        }
        assertTrue(firstEventTriggered)
        assertFalse(duplicateDuringCooldown)

        // Setelah cooldown 4000 ms lewat, kejadian baru boleh tercatat lagi
        val afterCooldown = engine.update(
            pEyeOpen = 0.10f,
            pMouthYawn = 0.05f,
            pHeadAbnormal = 0.05f,
            pPostureSlouch = 0.05f,
            faceDetected = true,
            poseDetected = true,
            headModelLoaded = true,
            postureModelLoaded = true,
            nowMs = 7000L
        )
        assertTrue(afterCooldown.isNewAlarmEvent)
    }

    @Test
    fun missingPoseLandmarks_ignoresPostureWithoutTriggeringAlarm() {
        val engine = TemporalFatigueEngine()
        val state = runSteps(
            engine,
            steps = 20,
            pPostureSlouch = null,
            poseDetected = false
        )
        assertEquals(AlertLevel.NORMAL, state.level)
        assertFalse(state.isPostureSlouchNow)
        assertEquals(0f, state.postureSlouchSec, 0.01f)
    }
}
