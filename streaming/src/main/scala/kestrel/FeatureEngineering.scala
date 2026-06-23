package kestrel

import org.apache.spark.sql.{Dataset, SparkSession}
import org.apache.spark.sql.streaming.{GroupState, GroupStateTimeout, OutputMode}

import kestrel.schemas.{FeatureRow, Transaction, UserState}

/** Spark adapter: keys the stream by `user_id` and threads [[Features]] through
  * `flatMapGroupsWithState` (plan §7).
  *
  * Why `flatMapGroupsWithState` and not `groupBy(window).agg()`: window
  * aggregations emit `(user_id, window)` rows — the wrong shape for a
  * point-lookup Redis store and ambiguous across overlapping sliding windows.
  * State-per-key emits exactly one canonical row per transaction carrying all
  * horizons, which is both the right shape for Redis (overwrite by `user_id`)
  * and the right shape for bootstrap training (one labeled row per event).
  */
object FeatureEngineering {

  def computeFeatures(
      transactions: Dataset[Transaction],
      maxStateBuffer: Int
  )(implicit spark: SparkSession): Dataset[FeatureRow] = {
    import spark.implicits._

    transactions
      .groupByKey(_.user_id)
      .flatMapGroupsWithState[UserState, FeatureRow](
        OutputMode.Append,
        GroupStateTimeout.EventTimeTimeout()
      )(updateState(maxStateBuffer))
  }

  /** State update function. Curried on `maxStateBuffer` so the signature still
    * matches what `flatMapGroupsWithState` expects.
    *
    * On timeout (an idle user past the eviction horizon), state is dropped and
    * nothing is emitted. Otherwise the batch is folded in and a per-user
    * event-time timeout is (re)armed one hour past the latest event, bounding
    * how long stale state lingers.
    */
  private def updateState(maxStateBuffer: Int)(
      userId: String,
      events: Iterator[Transaction],
      state: GroupState[UserState]
  ): Iterator[FeatureRow] = {
    if (state.hasTimedOut) {
      state.remove()
      Iterator.empty
    } else {
      val prior = state.getOption.getOrElse(UserState.empty)
      val (rows, nextState) = Features.foldBatch(prior, events.toSeq, maxStateBuffer)
      state.update(nextState)

      // Arm eviction one hour after the latest event, but never behind the
      // current watermark (Spark rejects timeouts in the past).
      nextState.lastTs.foreach { latest =>
        val timeoutAt = math.max(latest + Features.OneHourMs, state.getCurrentWatermarkMs() + 1)
        state.setTimeoutTimestamp(timeoutAt)
      }

      rows.iterator
    }
  }
}
