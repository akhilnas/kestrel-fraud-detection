package kestrel

import java.sql.Timestamp

import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

import kestrel.schemas.{Transaction, UserState}

/** Unit tests for the pure feature computation (plan §13). No Spark required:
  * [[Features]] is deliberately free of Spark types so the math is testable in
  * isolation.
  */
class FeaturesSpec extends AnyFlatSpec with Matchers {

  private val MaxBuffer = 2000
  // A fixed base instant: 2026-06-01T12:00:00Z (hour 12 UTC).
  private val base = 1780660800000L

  private def txn(
      offsetMs: Long,
      amount: Double = 10.0,
      merchant: String = "m_1",
      category: String = "grocery",
      lat: Double = 40.0,
      lng: Double = -74.0,
      fraud: Boolean = false,
      id: String = "t",
      user: String = "u_1"
  ): Transaction =
    Transaction(
      transaction_id = id,
      user_id = user,
      merchant_id = merchant,
      merchant_category = category,
      amount = amount,
      lat = lat,
      lng = lng,
      timestamp = new Timestamp(base + offsetMs),
      is_fraud = fraud
    )

  "foldEvent" should "produce a singleton window on the first event" in {
    val (row, state) = Features.foldEvent(UserState.empty, txn(0, amount = 25.0), MaxBuffer)

    row.txn_count_1m shouldBe 1L
    row.txn_count_5m shouldBe 1L
    row.txn_count_1h shouldBe 1L
    row.amount_sum_1h shouldBe 25.0
    row.amount_avg_1h shouldBe 25.0
    row.amount_max_1h shouldBe 25.0
    row.distinct_merchants_1h shouldBe 1L
    row.seconds_since_last_txn shouldBe None
    row.last_lat shouldBe None
    row.last_lng shouldBe None
    state.recent should have size 1
    state.lastTs shouldBe Some(base)
  }

  it should "expose the previous event via last_* and seconds_since_last_txn" in {
    val (_, s1) = Features.foldEvent(UserState.empty, txn(0, lat = 40.0, lng = -74.0), MaxBuffer)
    val (row, _) = Features.foldEvent(s1, txn(30000, lat = 41.0, lng = -75.0), MaxBuffer)

    row.seconds_since_last_txn shouldBe Some(30L)
    row.last_lat shouldBe Some(40.0) // previous event, not the current one
    row.last_lng shouldBe Some(-74.0)
  }

  it should "bucket counts by horizon" in {
    // Events at t-50min, t-3min, t-30s, then "now". All within 1h.
    val s0 = UserState.empty
    val (_, s1) = Features.foldEvent(s0, txn(0), MaxBuffer)
    val (_, s2) = Features.foldEvent(s1, txn(50L * 60 * 1000 - 30000), MaxBuffer) // ~49.5m later
    val (_, s3) = Features.foldEvent(s2, txn(50L * 60 * 1000 + 27000), MaxBuffer) // +3m-ish
    val (row, _) = Features.foldEvent(s3, txn(50L * 60 * 1000 + 57000), MaxBuffer) // +30s after that

    row.txn_count_1m shouldBe 2L // last two are within 60s of each other
    row.txn_count_5m shouldBe 3L // last three within 5m
    row.txn_count_1h shouldBe 4L // all four within the hour
  }

  it should "prune events older than one hour" in {
    val (_, s1) = Features.foldEvent(UserState.empty, txn(0), MaxBuffer)
    // Next event is 2 hours later — the first must drop out of the window.
    val (row, state) = Features.foldEvent(s1, txn(2L * Features.OneHourMs), MaxBuffer)

    row.txn_count_1h shouldBe 1L
    state.recent should have size 1
  }

  it should "count distinct merchants, categories, and locations over the window" in {
    val s0 = UserState.empty
    val (_, s1) = Features.foldEvent(s0, txn(0, merchant = "m_1", category = "grocery", lat = 40.00, lng = -74.00), MaxBuffer)
    val (_, s2) = Features.foldEvent(s1, txn(1000, merchant = "m_2", category = "gas", lat = 41.00, lng = -75.00), MaxBuffer)
    // Same merchant as m_2, same location within rounding -> not new distinct.
    val (row, _) = Features.foldEvent(s2, txn(2000, merchant = "m_2", category = "gas", lat = 41.001, lng = -75.001), MaxBuffer)

    row.distinct_merchants_1h shouldBe 2L
    row.distinct_merchant_categories_1h shouldBe 2L
    row.distinct_locations_1h shouldBe 2L
  }

  it should "compute amount aggregates over the window" in {
    val (_, s1) = Features.foldEvent(UserState.empty, txn(0, amount = 10.0), MaxBuffer)
    val (_, s2) = Features.foldEvent(s1, txn(1000, amount = 30.0), MaxBuffer)
    val (row, _) = Features.foldEvent(s2, txn(2000, amount = 20.0), MaxBuffer)

    row.amount_sum_1h shouldBe 60.0
    row.amount_avg_1h shouldBe 20.0
    row.amount_max_1h shouldBe 30.0
  }

  it should "derive hour_of_day in UTC" in {
    val (row, _) = Features.foldEvent(UserState.empty, txn(0), MaxBuffer)
    row.hour_of_day shouldBe 12 // base instant is 12:00:00Z
  }

  it should "respect the state buffer cap" in {
    val capped = Features.foldBatch(
      UserState.empty,
      (0 until 10).map(i => txn(i.toLong * 1000, id = s"t_$i")),
      maxBuffer = 3
    )
    capped._2.recent.size shouldBe 3
  }

  "foldBatch" should "order events by event-time before folding" in {
    // Supplied out of order; chaining must still reflect chronological order.
    val events = Seq(
      txn(2000, id = "c"),
      txn(0, id = "a"),
      txn(1000, id = "b")
    )
    val (rows, _) = Features.foldBatch(UserState.empty, events, MaxBuffer)

    rows.map(_.transaction_id) shouldBe Vector("a", "b", "c")
    rows.head.seconds_since_last_txn shouldBe None
    rows(1).seconds_since_last_txn shouldBe Some(1L)
    rows(2).seconds_since_last_txn shouldBe Some(1L)
    rows.map(_.txn_count_1h) shouldBe Vector(1L, 2L, 3L)
  }
}
