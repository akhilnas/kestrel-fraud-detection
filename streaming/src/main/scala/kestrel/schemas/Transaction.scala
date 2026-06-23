package kestrel.schemas

import java.sql.Timestamp

/** One transaction as parsed off the `transactions` Kafka topic.
  *
  * Mirrors the producer's JSON payload (plan §6), minus the fields the feature
  * pipeline does not consume (`currency`, `device_id`). `timestamp` is the
  * producer's event-time, used as the Spark watermark column.
  */
final case class Transaction(
    transaction_id: String,
    user_id: String,
    merchant_id: String,
    merchant_category: String,
    amount: Double,
    lat: Double,
    lng: Double,
    timestamp: Timestamp,
    is_fraud: Boolean
)
