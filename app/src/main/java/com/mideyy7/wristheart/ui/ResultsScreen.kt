package com.mideyy7.wristheart.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.mideyy7.wristheart.data.ReadingDao
import java.util.Locale

@Composable
fun ResultsScreen(dao: ReadingDao) {
    val summary by remember(dao) { dao.summary() }.collectAsStateWithLifecycle(null)
    val s = summary ?: return
    Column(
        Modifier.padding(24.dp).verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        if (s.count == 0) {
            Text("No readings yet. Start a replay on the Live tab.")
            return@Column
        }
        Text(
            "Measured on this device during the latest replay, against chest ECG.",
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Line("Recording replayed", s.seconds.show("%.0f min", 1 / 60.0))
        Line("Average error of the readings shown", s.shownError.show("%.1f bpm"))
        Line("Average error of every reading", s.error.show("%.1f bpm"))
        Line("Readings hidden", (1.0 - s.shownCount.toDouble() / s.count).show("%.0f%%", 100.0))
        Line("Time the light sensor was on", s.lightShare.show("%.0f%%", 100.0))
        Line("Work per update", s.workMicros.show("%.1f ms", 1e-3))
    }
}

@Composable
private fun Line(label: String, value: String) {
    Row(Modifier.fillMaxWidth()) {
        Text(label, Modifier.weight(1f), style = MaterialTheme.typography.titleMedium)
        Text(value, style = MaterialTheme.typography.titleMedium)
    }
    HorizontalDivider()
}

private fun Double?.show(format: String, scale: Double = 1.0) =
    if (this == null) "--" else String.format(Locale.getDefault(), format, this * scale)
