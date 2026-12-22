package com.mideyy7.wristheart.pipeline

import com.mideyy7.wristheart.sensor.SensorBatch
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** The C++ pipeline. Use from one background thread, and close when done. */
class NativePipeline(settings: DoubleArray) : AutoCloseable {
    enum class Window { NONE, USABLE, MISSING }

    /** Latest 8 s for the model: 5 channels of 128 samples. */
    val window: ByteBuffer =
        ByteBuffer.allocateDirect(CHANNELS * SAMPLES * Float.SIZE_BYTES).order(ByteOrder.nativeOrder())

    private var handle = create(settings)
    private val event = DoubleArray(2)
    private val reading = DoubleArray(2)

    val time get() = event[0]
    val movement get() = event[1]
    val bpm get() = reading[0]
    val confidence get() = reading[1]
    val lightOn get() = lightOn(handle)
    val lightShare get() = lightShare(handle)

    fun push(batch: SensorBatch): Window = Window.entries[
        push(handle, batch.lightTimes, batch.light, batch.motionTimes, batch.motion, window, event),
    ]

    fun answer(probabilities: FloatArray) = answer(handle, probabilities, reading)

    fun coast() = coast(handle, reading)

    override fun close() {
        if (handle != 0L) destroy(handle)
        handle = 0
    }

    private external fun create(settings: DoubleArray): Long
    private external fun destroy(handle: Long)
    private external fun push(
        handle: Long,
        lightTimes: DoubleArray,
        light: FloatArray,
        motionTimes: DoubleArray,
        motion: FloatArray,
        window: ByteBuffer,
        event: DoubleArray,
    ): Int
    private external fun answer(handle: Long, probabilities: FloatArray, out: DoubleArray)
    private external fun coast(handle: Long, out: DoubleArray)
    private external fun lightOn(handle: Long): Boolean
    private external fun lightShare(handle: Long): Double

    companion object {
        const val CHANNELS = 5
        const val SAMPLES = 128

        init {
            System.loadLibrary("wristheart")
        }
    }
}
