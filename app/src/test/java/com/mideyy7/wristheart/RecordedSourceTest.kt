package com.mideyy7.wristheart

import com.mideyy7.wristheart.sensor.RecordedSource
import com.mideyy7.wristheart.sensor.Recording
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class RecordedSourceTest {
    private val recording = Recording(
        light = FloatArray(64 * 2) { it.toFloat() },
        motion = FloatArray(32 * 3 * 2) { it.toFloat() },
        trueHeartRate = floatArrayOf(70f),
    )

    @Test
    fun `every sample is played once and in order`() = runBlocking {
        val batches = RecordedSource(recording, speed = 0.0).batches.toList()
        assertArrayEquals(recording.light, batches.flatMap { it.light.toList() }.toFloatArray(), 0f)
        assertArrayEquals(recording.motion, batches.flatMap { it.motion.toList() }.toFloatArray(), 0f)
        val times = batches.flatMap { it.lightTimes.toList() }
        assertEquals(List(128) { it / 64.0 }, times)
    }

    @Test
    fun `original speed takes as long as the recording`() = runBlocking {
        val start = System.nanoTime()
        RecordedSource(recording, speed = 1.0).batches.toList()
        val seconds = (System.nanoTime() - start) / 1e9
        assertTrue("took $seconds s", seconds in 1.95..2.3)
    }

    @Test
    fun `reads the file the laptop writes`() {
        val bytes = ByteBuffer.allocate(12 + 4 * 6).order(ByteOrder.LITTLE_ENDIAN)
        bytes.putInt(2).putInt(1).putInt(1)
        listOf(1f, 2f, 3f, 4f, 5f, 72f).forEach(bytes::putFloat)
        bytes.rewind()
        val r = Recording.parse(bytes)
        assertArrayEquals(floatArrayOf(1f, 2f), r.light, 0f)
        assertArrayEquals(floatArrayOf(3f, 4f, 5f), r.motion, 0f)
        assertArrayEquals(floatArrayOf(72f), r.trueHeartRate, 0f)
    }
}
