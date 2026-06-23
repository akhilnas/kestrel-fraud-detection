package kestrel

import org.apache.spark.sql.Dataset
import org.apache.spark.storage.StorageLevel

import kestrel.schemas.FeatureRow

/** `foreachBatch` fan-out: the same micro-batch is written to both Redis
  * (online, latest-per-user) and Parquet (offline, append) (plan §7).
  *
  * The batch is cached because two actions run against it (the Redis
  * `foreachPartition` and the Parquet `write`); without caching, the upstream
  * stateful computation would be recomputed once per sink.
  */
object FeatureSinks {

  def writeBatch(
      batch: Dataset[FeatureRow],
      batchId: Long,
      config: AppConfig
  ): Unit = {
    batch.persist(StorageLevel.MEMORY_AND_DISK)
    try {
      // Online: overwrite-by-user_id for inference lookups.
      RedisSink.write(batch, config.redisFeatureTtlSeconds)

      // Offline: append per-transaction labeled rows for v0 bootstrap training
      // and dashboards (NOT the steady-state training set — see plan §10.7).
      batch.write.mode("append").parquet(config.parquetPath)
    } finally {
      batch.unpersist()
    }
  }
}
