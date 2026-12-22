package com.mideyy7.wristheart.pipeline

import android.content.Context
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.channels.FileChannel
import org.tensorflow.lite.Interpreter

/** Runs the LiteRT model: one window in, a probability for 30 to 240 bpm out. */
class FusionModel(context: Context, asset: String = "fusion.tflite") : AutoCloseable {
    private val interpreter = context.assets.openFd(asset).use { fd ->
        FileInputStream(fd.fileDescriptor).use { stream ->
            val bytes = stream.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
            Interpreter(bytes, Interpreter.Options().setNumThreads(1))
        }
    }
    private val output = arrayOf(FloatArray(BINS))

    fun run(window: ByteBuffer): FloatArray {
        window.rewind()
        interpreter.run(window, output)
        return output[0]
    }

    override fun close() = interpreter.close()

    private companion object {
        const val BINS = 211
    }
}
