package kestrel

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.streaming.Trigger
import org.slf4j.LoggerFactory

/** Kestrel Phase 2 entry point.
  *
  * transactions (Kafka) -> parse + watermark -> per-user stateful features ->
  * foreachBatch fan-out to Redis (online) + Parquet (offline).
  */
object Main {

  private val log = LoggerFactory.getLogger(getClass)

  def main(args: Array[String]): Unit = {
    val config = AppConfig.fromEnv()
    log.info(
      "starting Kestrel streaming: brokers={} topic={} parquet={} redis={}:{}",
      config.bootstrapServers,
      config.transactionsTopic,
      config.parquetPath,
      config.redisHost,
      config.redisPort.toString
    )

    implicit val spark: SparkSession = SparkSession.builder
      .appName("Kestrel-FeatureEngineering")
      .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    try {
      val transactions = KafkaSource.read(spark, config)
      val features = FeatureEngineering.computeFeatures(transactions, config.maxStateBuffer)

      val query = features.writeStream
        .foreachBatch { (batch: org.apache.spark.sql.Dataset[schemas.FeatureRow], batchId: Long) =>
          FeatureSinks.writeBatch(batch, batchId, config)
        }
        .outputMode("append")
        .option("checkpointLocation", config.checkpointLocation)
        .trigger(Trigger.ProcessingTime(config.triggerInterval))
        .start()

      query.awaitTermination()
    } finally {
      spark.stop()
    }
  }
}
