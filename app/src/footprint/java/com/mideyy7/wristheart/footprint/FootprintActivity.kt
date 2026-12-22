package com.mideyy7.wristheart.footprint

import android.app.Activity
import android.os.Bundle
import android.os.Debug
import android.util.Log
import android.view.WindowManager
import com.mideyy7.wristheart.pipeline.Estimate
import com.mideyy7.wristheart.pipeline.HeartRateEngine
import com.mideyy7.wristheart.pipeline.LoadedModel
import com.mideyy7.wristheart.pipeline.NativePipeline
import com.mideyy7.wristheart.pipeline.OnDemandModel
import com.mideyy7.wristheart.pipeline.Settings
import com.mideyy7.wristheart.pipeline.mapModel
import com.mideyy7.wristheart.sensor.RecordedSource
import com.mideyy7.wristheart.sensor.Recording
import java.io.File
import kotlin.math.abs
import kotlinx.coroutines.runBlocking
import org.json.JSONObject

/**
 * Measures one version of the model over a whole recording, then exits. Start it
 * in a fresh process each time: notebooks/07_footprint.py does.
 */
class FootprintActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val asset = if (intent.getIntExtra("bits", 32) == 8) LoadedModel.SMALL else LoadedModel.FULL
        val keep = intent.getBooleanExtra("keep", true)
        Thread { Log.i("Footprint", measure(asset, keep).toString()) }.start()
    }

    private fun measure(asset: String, keep: Boolean): JSONObject {
        val recording = Recording.load(this)
        val settings = Settings.load(this)
        val before = memoryKb("VmRSS")
        val loads = ArrayList<Long>()
        val file by lazy { mapModel(this, asset) }
        val load = {
            val start = System.nanoTime()
            LoadedModel(file).also { loads += System.nanoTime() - start }
        }
        val model = if (keep) load() else OnDemandModel(load)
        val estimates = ArrayList<Estimate>()
        val betweenUpdates = ArrayList<Long>()
        val cpuStart = Debug.threadCpuTimeNanos()
        HeartRateEngine(NativePipeline(settings.native), model).use { engine ->
            runBlocking {
                RecordedSource(recording, speed = 0.0).batches.collect { batch ->
                    engine.push(batch)?.let {
                        estimates += it
                        if (estimates.size % 100 == 0) betweenUpdates += Debug.getNativeHeapAllocatedSize()
                    }
                }
            }
        }
        val cpuSeconds = (Debug.threadCpuTimeNanos() - cpuStart) / 1e9
        val scored = estimates.zip(recording.trueHeartRate.toList())
        val measured = estimates.filter { it.measured }.map { it.workMicros }.sorted()
        return JSONObject()
            .put("load_ms_first", loads.first() / 1e6)
            .put("load_ms", loads.sorted()[loads.size / 2] / 1e6)
            .put("loads", loads.size)
            .put("update_ms", measured[measured.size / 2] / 1e3)
            .put("update_ms_95", measured[measured.size * 95 / 100] / 1e3)
            .put("cpu_s_per_hour", cpuSeconds / (recording.seconds / 3600))
            .put("peak_mb", memoryKb("VmHWM") / 1024.0)
            .put("start_mb", before / 1024.0)
            .put("native_heap_between_mb", betweenUpdates.sorted()[betweenUpdates.size / 2] / 1048576.0)
            .put("error", scored.map { (e, truth) -> abs(e.bpm - truth) }.average())
    }

    private fun memoryKb(field: String): Long =
        File("/proc/self/status").readLines().first { it.startsWith(field) }.filter(Char::isDigit).toLong()
}
