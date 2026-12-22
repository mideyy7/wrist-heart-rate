package com.mideyy7.wristheart.ui

import android.Manifest
import android.content.Intent
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.PrimaryTabRow
import androidx.compose.material3.Surface
import androidx.compose.material3.Tab
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import com.mideyy7.wristheart.BuildConfig
import com.mideyy7.wristheart.data.ReadingDao
import com.mideyy7.wristheart.data.ReadingDatabase
import com.mideyy7.wristheart.service.ReplayService

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        val dao = ReadingDatabase.get(this).readings()
        setContent { AppTheme { App(dao) } }
        if (savedInstanceState == null) startIfAsked(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        startIfAsked(intent)
    }

    /** Debug builds can be started at another speed over adb, to check a whole recording. */
    private fun startIfAsked(intent: Intent) {
        if (BuildConfig.DEBUG && intent.hasExtra("speed")) {
            ReplayService.start(this, intent.getFloatExtra("speed", 1f).toDouble())
        }
    }
}

@Composable
private fun App(dao: ReadingDao) {
    val context = LocalContext.current
    val askToNotify = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {
        ReplayService.start(context)
    }
    val start = {
        if (Build.VERSION.SDK_INT >= 33) {
            askToNotify.launch(Manifest.permission.POST_NOTIFICATIONS)
        } else {
            ReplayService.start(context)
        }
    }
    var tab by rememberSaveable { mutableIntStateOf(0) }
    Surface(Modifier.fillMaxSize()) {
        Column(Modifier.safeDrawingPadding()) {
            PrimaryTabRow(tab) {
                listOf("Live", "Results").forEachIndexed { i, name ->
                    Tab(selected = tab == i, onClick = { tab = i }, text = { Text(name) })
                }
            }
            when (tab) {
                0 -> LiveScreen(dao, onStart = start, onStop = { ReplayService.stop(context) })
                else -> ResultsScreen(dao)
            }
        }
    }
}

@Composable
private fun AppTheme(content: @Composable () -> Unit) {
    val colors = if (isSystemInDarkTheme()) {
        darkColorScheme(primary = Color(0xFF338CED), background = Color(0xFF191919), surface = Color(0xFF191919))
    } else {
        lightColorScheme(primary = Color(0xFF257DE0), background = Color.White, surface = Color.White)
    }
    MaterialTheme(colors, content = content)
}
