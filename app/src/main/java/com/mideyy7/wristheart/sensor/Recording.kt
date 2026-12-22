package com.mideyy7.wristheart.sensor

import android.content.Context
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Recorded wrist data, with the ECG heart rate every 2 s as the correct answer. */
class Recording(val light: FloatArray, val motion: FloatArray, val trueHeartRate: FloatArray) {
    val seconds: Double get() = minOf(light.size / LIGHT_HZ, motion.size / 3 / MOTION_HZ)

    companion object {
        const val LIGHT_HZ = 64.0
        const val MOTION_HZ = 32.0

        fun parse(bytes: ByteBuffer): Recording {
            val data = bytes.order(ByteOrder.LITTLE_ENDIAN)
            val (light, motion, truth) = List(3) { data.getInt() }
            fun floats(count: Int) = FloatArray(count) { data.getFloat() }
            return Recording(floats(light), floats(3 * motion), floats(truth))
        }

        fun load(context: Context): Recording =
            parse(ByteBuffer.wrap(context.assets.open("recording.bin").use { it.readBytes() }))
    }
}
