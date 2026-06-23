package kestrel

import org.apache.spark.sql.{Dataset, SparkSession}
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._

import kestrel.schemas.Transaction

/** Reads the `transactions` topic and parses it into a typed, watermarked
  * `Dataset[Transaction]`.
  *
  * Design notes (plan §7):
  *   - A fixed schema is used for `from_json` — never `inferSchema` on a stream.
  *   - The producer's `timestamp` is ISO-8601 with a `Z` zone and *optional*
  *     6-digit microseconds (Python `datetime.isoformat()` omits the fraction
  *     when it is zero), so it is parsed as a string and converted with an
  *     explicit, optional-fraction pattern.
  *   - Rows that fail to parse (malformed JSON or unparseable timestamp) surface
  *     as nulls and are filtered out rather than crashing the query. A
  *     dead-letter topic is the documented production path (plan §12.4).
  */
object KafkaSource {

  /** Matches the producer payload (plan §6). `currency` / `device_id` are
    * parsed-then-dropped: present so a partial JSON still maps cleanly.
    */
  private val transactionJsonSchema: StructType = new StructType()
    .add("transaction_id", StringType)
    .add("user_id", StringType)
    .add("merchant_id", StringType)
    .add("merchant_category", StringType)
    .add("amount", DoubleType)
    .add("currency", StringType)
    .add("timestamp", StringType)
    .add("lat", DoubleType)
    .add("lng", DoubleType)
    .add("device_id", StringType)
    .add("is_fraud", BooleanType)

  // Optional microseconds + 'Z' (or +HH:MM) zone. `[...]` marks the optional
  // fractional section so both "…:00Z" and "…:00.123456Z" parse.
  private val timestampFormat = "yyyy-MM-dd'T'HH:mm:ss[.SSSSSS]XXX"

  def read(spark: SparkSession, config: AppConfig): Dataset[Transaction] = {
    import spark.implicits._

    spark.readStream
      .format("kafka")
      .option("kafka.bootstrap.servers", config.bootstrapServers)
      .option("subscribe", config.transactionsTopic)
      .option("startingOffsets", config.startingOffsets)
      .option("failOnDataLoss", "false")
      .load()
      .selectExpr("CAST(value AS STRING) AS json")
      .select(from_json(col("json"), transactionJsonSchema).as("t"))
      .select("t.*")
      // Drop unparseable rows up front; everything downstream assumes valid keys.
      .filter(col("user_id").isNotNull && col("transaction_id").isNotNull)
      .withColumn("timestamp", to_timestamp(col("timestamp"), timestampFormat))
      .filter(col("timestamp").isNotNull)
      .select(
        col("transaction_id"),
        col("user_id"),
        col("merchant_id"),
        col("merchant_category"),
        col("amount"),
        col("lat"),
        col("lng"),
        col("timestamp"),
        col("is_fraud")
      )
      .as[Transaction]
      .withWatermark("timestamp", config.watermark)
  }
}
