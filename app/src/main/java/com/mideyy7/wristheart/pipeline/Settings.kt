package com.mideyy7.wristheart.pipeline

import android.content.Context
import org.json.JSONObject

/** Chosen on the laptop without the replayed person. See model/whr/export.py. */
class Settings(
    /** In the order NativePipeline expects. */
    val native: DoubleArray,
    /** Readings with less confidence than this are hidden. */
    val hideBelow: Double,
) {
    companion object {
        fun load(context: Context): Settings {
            val root = JSONObject(context.assets.open("settings.json").bufferedReader().use { it.readText() })
            fun group(name: String, vararg keys: String) =
                root.getJSONObject(name).let { g -> keys.map(g::getDouble) }
            return Settings(
                native = (
                    group("nlms", "taps", "step", "floor") +
                        group("tracker", "drift", "trust", "doubt", "jump") +
                        group("gate", "still_g", "period_s", "burst_s")
                    ).toDoubleArray(),
                hideBelow = root.getDouble("hide_below"),
            )
        }
    }
}
