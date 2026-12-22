package com.mideyy7.wristheart.service

import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.PowerManager
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleService
import androidx.lifecycle.lifecycleScope
import com.mideyy7.wristheart.R
import com.mideyy7.wristheart.data.Reading
import com.mideyy7.wristheart.data.ReadingDao
import com.mideyy7.wristheart.data.ReadingDatabase
import com.mideyy7.wristheart.pipeline.HeartRateEngine
import com.mideyy7.wristheart.pipeline.LoadedModel
import com.mideyy7.wristheart.pipeline.NativePipeline
import com.mideyy7.wristheart.pipeline.Settings
import com.mideyy7.wristheart.pipeline.mapModel
import com.mideyy7.wristheart.sensor.RecordedSource
import com.mideyy7.wristheart.sensor.Recording
import com.mideyy7.wristheart.ui.MainActivity
import java.util.concurrent.Executors
import kotlinx.coroutines.Job
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

/** Runs the pipeline on recorded data, including with the screen off. */
class ReplayService : LifecycleService() {
    // The C++ pipeline and the model must stay on one thread, off the main one.
    private val worker = Executors.newSingleThreadExecutor { Thread(it, "pipeline") }.asCoroutineDispatcher()
    private var job: Job? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        super.onStartCommand(intent, flags, startId)
        showNotification()
        if (job == null) {
            val speed = intent?.getDoubleExtra(EXTRA_SPEED, 1.0) ?: 1.0
            job = lifecycleScope.launch(worker) {
                running.value = true
                try {
                    replay(speed)
                } finally {
                    running.value = false
                    stopSelf()
                }
            }
        }
        return START_NOT_STICKY
    }

    private suspend fun replay(speed: Double) {
        val power = getSystemService(PowerManager::class.java)
        val lock = power.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "wristheart:replay")
        lock.acquire(MAX_RUN_MS)
        try {
            val recording = Recording.load(this)
            val settings = Settings.load(this)
            val dao = ReadingDatabase.get(this).readings()
            dao.clear()
            HeartRateEngine(NativePipeline(settings.native), LoadedModel(mapModel(this, LoadedModel.SMALL))).use { engine ->
                val pending = ArrayList<Reading>()
                val batchSize = if (speed == 1.0) 1 else FAST_BATCH
                var index = 0
                RecordedSource(recording, speed).batches.collect { batch ->
                    val e = engine.push(batch) ?: return@collect
                    val truth = recording.trueHeartRate.getOrNull(index++) ?: return@collect
                    pending += Reading(
                        timeS = e.timeS,
                        bpm = e.bpm,
                        confidence = e.confidence,
                        shown = e.confidence >= settings.hideBelow,
                        trueBpm = truth.toDouble(),
                        movementG = e.movementG,
                        lightOn = e.lightOn,
                        lightShare = e.lightShare,
                        workMicros = e.workMicros,
                    )
                    if (pending.size >= batchSize) dao.flush(pending)
                }
                dao.flush(pending)
                Log.i(TAG, "finished after $index windows")
            }
        } finally {
            lock.release()
        }
    }

    private suspend fun ReadingDao.flush(pending: MutableList<Reading>) {
        add(pending.toList())
        pending.clear()
    }

    private fun showNotification() {
        val manager = getSystemService(NotificationManager::class.java)
        manager.createNotificationChannel(
            NotificationChannel(CHANNEL, getString(R.string.channel), NotificationManager.IMPORTANCE_LOW),
        )
        val open = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE,
        )
        val notification = NotificationCompat.Builder(this, CHANNEL)
            .setSmallIcon(R.drawable.ic_heart)
            .setContentTitle(getString(R.string.notification_title))
            .setContentText(getString(R.string.notification_text))
            .setContentIntent(open)
            .setOngoing(true)
            .build()
        val type = if (Build.VERSION.SDK_INT >= 34) ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE else 0
        ServiceCompat.startForeground(this, NOTIFICATION, notification, type)
    }

    override fun onDestroy() {
        super.onDestroy()
        worker.close()
    }

    companion object {
        private const val TAG = "ReplayService"
        private const val CHANNEL = "replay"
        private const val NOTIFICATION = 1
        private const val EXTRA_SPEED = "speed"
        private const val FAST_BATCH = 100
        private const val MAX_RUN_MS = 4 * 60 * 60 * 1000L

        private val running = MutableStateFlow(false)
        val isRunning: StateFlow<Boolean> = running.asStateFlow()

        fun start(context: Context, speed: Double = 1.0) = ContextCompat.startForegroundService(
            context,
            Intent(context, ReplayService::class.java).putExtra(EXTRA_SPEED, speed),
        )

        fun stop(context: Context) {
            context.stopService(Intent(context, ReplayService::class.java))
        }
    }
}
