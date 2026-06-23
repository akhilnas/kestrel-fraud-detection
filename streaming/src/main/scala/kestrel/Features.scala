package kestrel

import java.sql.Timestamp
import java.time.{Instant, ZoneOffset}

import kestrel.schemas.{FeatureRow, StoredTxn, Transaction, UserState}

/** Pure per-event feature computation.
  *
  * Kept free of any Spark types so the feature math can be unit-tested in
  * isolation (plan §13). [[FeatureEngineering]] is the thin Spark adapter that
  * threads this through `flatMapGroupsWithState`.
  *
  * All functions return new values — state is never mutated in place
  * (coding-style: immutability).
  */
object Features {

  val OneHourMs: Long = 3600L * 1000L
  val OneMinuteMs: Long = 60L * 1000L
  val FiveMinutesMs: Long = 5L * 60L * 1000L

  // Round coordinates to ~1km before counting distinct locations, so float
  // noise on otherwise-identical points does not inflate the count.
  private def locationKey(lat: Double, lng: Double): (Double, Double) =
    (math.rint(lat * 100) / 100, math.rint(lng * 100) / 100)

  private def hourOfDayUtc(epochMs: Long): Int =
    Instant.ofEpochMilli(epochMs).atZone(ZoneOffset.UTC).getHour

  /** Fold one event into the prior state, returning the emitted feature row and
    * the next state. `prior.last*` describe the *previous* event, so they are
    * read into the row before being overwritten.
    *
    * @param maxBuffer hard cap on retained events, bounding state size.
    */
  def foldEvent(
      prior: UserState,
      txn: Transaction,
      maxBuffer: Int
  ): (FeatureRow, UserState) = {
    val nowMs = txn.timestamp.getTime

    // Drop anything older than the 1h horizon, then prepend the current event.
    val pruned = prior.recent.filter(t => nowMs - t.ts <= OneHourMs)
    val current = StoredTxn(nowMs, txn.amount, txn.merchant_id, txn.merchant_category, txn.lat, txn.lng)
    val window = current :: pruned // newest first

    val count1m = window.count(t => nowMs - t.ts <= OneMinuteMs)
    val count5m = window.count(t => nowMs - t.ts <= FiveMinutesMs)
    val count1h = window.size.toLong

    val amounts = window.map(_.amount)
    val amountSum = amounts.sum
    val amountMax = amounts.max // window is non-empty (current event is in it)

    val secondsSinceLast = prior.lastTs.map(prev => (nowMs - prev) / 1000)

    val row = FeatureRow(
      transaction_id = txn.transaction_id,
      user_id = txn.user_id,
      event_ts = new Timestamp(nowMs),
      hour_of_day = hourOfDayUtc(nowMs),
      amount = txn.amount,
      txn_count_1m = count1m.toLong,
      txn_count_5m = count5m.toLong,
      txn_count_1h = count1h,
      amount_sum_1h = amountSum,
      amount_avg_1h = amountSum / window.size,
      amount_max_1h = amountMax,
      distinct_merchants_1h = window.map(_.merchant_id).distinct.size.toLong,
      distinct_merchant_categories_1h = window.map(_.merchant_category).distinct.size.toLong,
      distinct_locations_1h = window.map(t => locationKey(t.lat, t.lng)).distinct.size.toLong,
      seconds_since_last_txn = secondsSinceLast,
      last_lat = prior.lastLat,
      last_lng = prior.lastLng,
      is_fraud = txn.is_fraud
    )

    val nextState = UserState(
      recent = window.take(maxBuffer),
      lastTs = Some(nowMs),
      lastLat = Some(txn.lat),
      lastLng = Some(txn.lng)
    )

    (row, nextState)
  }

  /** Fold a (time-ordered) batch of one user's events, returning the rows to
    * emit and the resulting state. Events are sorted by event-time first so the
    * `seconds_since_last_txn` / `last_*` chaining is correct within the batch.
    */
  def foldBatch(
      prior: UserState,
      events: Seq[Transaction],
      maxBuffer: Int
  ): (Vector[FeatureRow], UserState) = {
    val ordered = events.sortBy(_.timestamp.getTime)
    ordered.foldLeft((Vector.empty[FeatureRow], prior)) {
      case ((acc, state), txn) =>
        val (row, next) = foldEvent(state, txn, maxBuffer)
        (acc :+ row, next)
    }
  }
}
