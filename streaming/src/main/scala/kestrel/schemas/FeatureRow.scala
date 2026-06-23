package kestrel.schemas

import java.sql.Timestamp

/** One feature vector per transaction, keyed by `user_id` (plan §7).
  *
  * This is the canonical row written to both sinks: overwritten-by-user_id in
  * Redis (online lookup) and appended to Parquet (v0 bootstrap training set).
  * It carries every horizon so a point lookup by `user_id` is unambiguous.
  *
  * Note: `distinct_*_1h` are computed exactly from the bounded 1h state buffer.
  * The plan flags `approx_count_distinct` (HyperLogLog) as the production
  * approach; because state here is explicitly capped, exact counts over the
  * buffer are cheap and avoid the streaming `countDistinct` restriction.
  *
  * `last_lat` / `last_lng` are the *previous* event's coordinates, deliberately
  * left for the inference handler to turn into `distance_from_last_txn_km`
  * against the request's lat/lng (plan feature-provenance table).
  */
final case class FeatureRow(
    transaction_id: String,
    user_id: String,
    event_ts: Timestamp,
    hour_of_day: Int,
    amount: Double,
    txn_count_1m: Long,
    txn_count_5m: Long,
    txn_count_1h: Long,
    amount_sum_1h: Double,
    amount_avg_1h: Double,
    amount_max_1h: Double,
    distinct_merchants_1h: Long,
    distinct_merchant_categories_1h: Long,
    distinct_locations_1h: Long,
    seconds_since_last_txn: Option[Long],
    last_lat: Option[Double],
    last_lng: Option[Double],
    is_fraud: Boolean
)
