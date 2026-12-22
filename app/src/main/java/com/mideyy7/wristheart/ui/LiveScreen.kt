package com.mideyy7.wristheart.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.mideyy7.wristheart.data.Reading
import com.mideyy7.wristheart.data.ReadingDao
import com.mideyy7.wristheart.service.ReplayService
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.roundToInt

private const val CHART_READINGS = 150 // 5 minutes

@Composable
fun LiveScreen(dao: ReadingDao, onStart: () -> Unit, onStop: () -> Unit) {
    val recent by remember(dao) { dao.latest(CHART_READINGS) }.collectAsStateWithLifecycle(emptyList())
    val running by ReplayService.isRunning.collectAsStateWithLifecycle()
    val now = recent.firstOrNull()

    Column(Modifier.fillMaxSize().padding(24.dp), verticalArrangement = Arrangement.spacedBy(20.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
                "Recorded wrist data, replayed. Not a medical device.",
                Modifier.weight(1f),
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            if (running) OutlinedButton(onStop) { Text("Stop") } else Button(onStart) { Text("Start replay") }
        }
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(40.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
            itemVerticalAlignment = Alignment.Bottom,
        ) {
            Figure("Heart rate", now?.takeIf { it.shown }?.let { "${it.bpm.roundToInt()}" } ?: "--", "bpm", large = true)
            Figure("Chest ECG", now?.let { "${it.trueBpm.roundToInt()}" } ?: "--", "bpm")
            Figure("Confidence", now?.let { "${(100 * it.confidence).roundToInt()}" } ?: "--", "%")
        }
        Text(
            when {
                now == null -> "The first reading needs 8 seconds of data."
                !now.shown -> "Not sure enough to show a reading."
                !now.lightOn -> "Light sensor resting while the wearer is still."
                else -> "Light sensor on."
            },
        )
        HeartRateChart(recent.asReversed(), Modifier.fillMaxWidth().weight(1f))
        FlowRow(horizontalArrangement = Arrangement.spacedBy(24.dp)) {
            Key(MaterialTheme.colorScheme.primary, "Estimate, with gaps where it is hidden")
            Key(MaterialTheme.colorScheme.outline, "Chest ECG")
        }
    }
}

@Composable
fun Figure(label: String, value: String, unit: String, large: Boolean = false) {
    Column {
        Text(label, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Row(verticalAlignment = Alignment.Bottom, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            Text(value, fontSize = if (large) 88.sp else 40.sp, lineHeight = if (large) 92.sp else 44.sp)
            Text(unit, Modifier.padding(bottom = if (large) 16.dp else 6.dp))
        }
    }
}

@Composable
private fun Key(color: Color, label: String) {
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Canvas(Modifier.size(18.dp, 3.dp)) { drawRect(color) }
        Text(label, style = MaterialTheme.typography.bodyMedium)
    }
}

@Composable
private fun HeartRateChart(readings: List<Reading>, modifier: Modifier) {
    val estimate = MaterialTheme.colorScheme.primary
    val truth = MaterialTheme.colorScheme.outline
    val grid = MaterialTheme.colorScheme.outlineVariant
    val text = MaterialTheme.typography.labelMedium.copy(color = MaterialTheme.colorScheme.onSurfaceVariant)
    val measurer = rememberTextMeasurer()
    Canvas(modifier) {
        if (readings.size < 2) return@Canvas
        val values = readings.map { it.trueBpm } + readings.filter { it.shown }.map { it.bpm }
        val low = floor(values.min() / 20) * 20
        val high = maxOf(ceil(values.max() / 20) * 20, low + 20)
        val left = 40.dp.toPx()
        val end = readings.last().timeS
        val span = 2.0 * CHART_READINGS
        fun x(t: Double) = left + ((t - (end - span)) / span * (size.width - left)).toFloat()
        fun y(bpm: Double) = ((high - bpm) / (high - low) * size.height).toFloat()

        var line = low
        while (line <= high) {
            drawLine(grid, Offset(left, y(line)), Offset(size.width, y(line)), 1.dp.toPx())
            val label = measurer.measure("${line.toInt()}", text)
            val top = (y(line) - label.size.height / 2f).coerceIn(0f, size.height - label.size.height)
            drawText(label, topLeft = Offset(0f, top))
            line += 20
        }
        fun draw(color: Color, bpm: (Reading) -> Double?) {
            val path = Path()
            var pen = false
            for (r in readings) {
                val v = bpm(r)
                if (v == null) {
                    pen = false
                } else {
                    if (pen) path.lineTo(x(r.timeS), y(v)) else path.moveTo(x(r.timeS), y(v))
                    pen = true
                }
            }
            drawPath(path, color, style = Stroke(2.5.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round))
        }
        draw(truth) { it.trueBpm }
        draw(estimate) { if (it.shown) it.bpm else null }
    }
}
