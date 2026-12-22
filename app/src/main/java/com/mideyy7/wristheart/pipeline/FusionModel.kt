package com.mideyy7.wristheart.pipeline

import android.content.Context
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.channels.FileChannel
import org.tensorflow.lite.Interpreter

/** One window in, a probability for each heart rate from 30 to 240 bpm out. */
interface HeartRateModel : AutoCloseable {
    fun run(window: ByteBuffer): FloatArray
}

/**
 * Maps a model file. Do this once: Android only lets go of a mapping when the
 * garbage collector runs, so mapping it for every load fills the memory.
 */
fun mapModel(context: Context, asset: String): ByteBuffer = context.assets.openFd(asset).use { fd ->
    FileInputStream(fd.fileDescriptor).use {
        it.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
    }
}

/** The LiteRT model, kept in memory until closed. */
class LoadedModel(file: ByteBuffer) : HeartRateModel {
    private val interpreter =
        Interpreter(file, Interpreter.Options().setNumThreads(1)).apply { allocateTensors() }
    private val output = arrayOf(FloatArray(BINS))

    override fun run(window: ByteBuffer): FloatArray {
        window.rewind()
        interpreter.run(window, output)
        return output[0]
    }

    override fun close() = interpreter.close()

    companion object {
        const val FULL = "fusion.tflite"
        const val SMALL = "fusion_8bit.tflite"
        private const val BINS = 211
    }
}

/** Loads the model for each window and lets it go again. */
class OnDemandModel(private val load: () -> HeartRateModel) : HeartRateModel {
    override fun run(window: ByteBuffer): FloatArray = load().use { it.run(window) }

    override fun close() = Unit
}
