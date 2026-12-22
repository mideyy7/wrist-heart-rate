package com.mideyy7.wristheart.data

import android.content.Context
import androidx.room.Dao
import androidx.room.Database
import androidx.room.Entity
import androidx.room.Insert
import androidx.room.PrimaryKey
import androidx.room.Query
import androidx.room.Room
import androidx.room.RoomDatabase
import kotlinx.coroutines.flow.Flow

@Entity(tableName = "readings")
data class Reading(
    @PrimaryKey(autoGenerate = true) val id: Long = 0,
    val timeS: Double,
    val bpm: Double,
    val confidence: Double,
    /** False when the reading was not trusted enough to show. */
    val shown: Boolean,
    /** Chest ECG, the correct answer. */
    val trueBpm: Double,
    val movementG: Double,
    val lightOn: Boolean,
    val lightShare: Double,
    val workMicros: Long,
)

data class Summary(
    val count: Int,
    val shownCount: Int,
    val error: Double?,
    val shownError: Double?,
    val workMicros: Double?,
    val lightShare: Double?,
    val seconds: Double?,
)

@Dao
interface ReadingDao {
    @Insert
    suspend fun add(readings: List<Reading>)

    @Query("DELETE FROM readings")
    suspend fun clear()

    @Query("SELECT * FROM readings ORDER BY id DESC LIMIT :count")
    fun latest(count: Int): Flow<List<Reading>>

    @Query(
        """
        SELECT COUNT(*) AS count,
               COALESCE(SUM(shown), 0) AS shownCount,
               AVG(ABS(bpm - trueBpm)) AS error,
               AVG(CASE WHEN shown THEN ABS(bpm - trueBpm) END) AS shownError,
               AVG(workMicros) AS workMicros,
               (SELECT lightShare FROM readings ORDER BY id DESC LIMIT 1) AS lightShare,
               MAX(timeS) AS seconds
        FROM readings
        """,
    )
    fun summary(): Flow<Summary>
}

@Database(entities = [Reading::class], version = 1, exportSchema = false)
abstract class ReadingDatabase : RoomDatabase() {
    abstract fun readings(): ReadingDao

    companion object {
        @Volatile private var instance: ReadingDatabase? = null

        fun get(context: Context): ReadingDatabase = instance ?: synchronized(this) {
            instance ?: Room.databaseBuilder(
                context.applicationContext,
                ReadingDatabase::class.java,
                "readings.db",
            ).build().also { instance = it }
        }
    }
}
