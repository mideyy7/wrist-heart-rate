package com.mideyy7.wristheart.pipeline

import com.mideyy7.wristheart.sensor.SensorBatch

/** One estimate, made every 2 s. */
data class Estimate(
    val timeS: Double,
    val bpm: Double,
    val confidence: Double,
    val movementG: Double,
    val measured: Boolean,
    val lightOn: Boolean,
    val lightShare: Double,
    /** Work done for this estimate: 2 s of samples, the model and tracking. */
    val workMicros: Long,
)

/** Joins the C++ pipeline and the model. Use from one background thread. */
class HeartRateEngine(private val pipeline: NativePipeline, private val model: HeartRateModel) : AutoCloseable {
    private var workNanos = 0L

    fun push(batch: SensorBatch): Estimate? {
        val start = System.nanoTime()
        val window = pipeline.push(batch)
        when (window) {
            NativePipeline.Window.NONE -> Unit
            NativePipeline.Window.USABLE -> pipeline.answer(model.run(pipeline.window))
            NativePipeline.Window.MISSING -> pipeline.coast()
        }
        workNanos += System.nanoTime() - start
        if (window == NativePipeline.Window.NONE) return null
        return Estimate(
            timeS = pipeline.time,
            bpm = pipeline.bpm,
            confidence = pipeline.confidence,
            movementG = pipeline.movement,
            measured = window == NativePipeline.Window.USABLE,
            lightOn = pipeline.lightOn,
            lightShare = pipeline.lightShare,
            workMicros = workNanos / 1000,
        ).also { workNanos = 0 }
    }

    override fun close() {
        model.close()
        pipeline.close()
    }
}
