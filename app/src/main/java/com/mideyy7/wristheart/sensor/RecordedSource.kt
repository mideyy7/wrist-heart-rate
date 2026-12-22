package com.mideyy7.wristheart.sensor

import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow

/**
 * Plays a recording back.
 *
 * @param speed 1 is the speed it was recorded at, 0 is as fast as possible.
 */
class RecordedSource(
    private val recording: Recording,
    private val speed: Double = 1.0,
    private val clock: () -> Long = System::nanoTime,
) : SensorSource {
    override val batches: Flow<SensorBatch> = flow {
        val start = clock()
        val count = (recording.seconds / BATCH_S).toInt()
        for (i in 0 until count) {
            if (speed > 0) {
                val due = start + ((i + 1) * BATCH_S / speed * 1e9).toLong()
                val waitMs = (due - clock()) / 1_000_000
                if (waitMs > 0) delay(waitMs)
            }
            emit(batch(i))
        }
    }

    private fun batch(i: Int): SensorBatch {
        val light = i * LIGHT_PER_BATCH
        val motion = i * MOTION_PER_BATCH
        return SensorBatch(
            DoubleArray(LIGHT_PER_BATCH) { (light + it) / Recording.LIGHT_HZ },
            recording.light.copyOfRange(light, light + LIGHT_PER_BATCH),
            DoubleArray(MOTION_PER_BATCH) { (motion + it) / Recording.MOTION_HZ },
            recording.motion.copyOfRange(3 * motion, 3 * (motion + MOTION_PER_BATCH)),
        )
    }

    companion object {
        const val BATCH_S = 0.25
        const val LIGHT_PER_BATCH = 16
        const val MOTION_PER_BATCH = 8
    }
}
