package com.mideyy7.wristheart.sensor

import kotlinx.coroutines.flow.Flow

/** A short stretch of samples. Times are in seconds on one shared clock. */
class SensorBatch(
    val lightTimes: DoubleArray,
    val light: FloatArray,
    val motionTimes: DoubleArray,
    /** x, y, z in g for each entry in [motionTimes]. */
    val motion: FloatArray,
)

/** Where light and motion come from. A real watch could replace the recording. */
interface SensorSource {
    val batches: Flow<SensorBatch>
}
