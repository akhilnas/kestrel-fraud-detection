package kestrel.schemas

/** A single recent transaction retained in per-user state.
  *
  * Slimmed down from [[Transaction]] to keep the serialized Spark state small:
  * only the fields needed to recompute the 1h-horizon aggregates are kept.
  * `ts` is epoch milliseconds (event-time).
  */
final case class StoredTxn(
    ts: Long,
    amount: Double,
    merchant_id: String,
    merchant_category: String,
    lat: Double,
    lng: Double
)

/** Bounded per-user state held by `flatMapGroupsWithState` (plan §7).
  *
  * `recent` is a ring buffer of the last hour of events (newest first), capped
  * in size so a hot user cannot blow up state. `last*` carry the previous
  * event's fields so the emitted [[FeatureRow]] can expose them for the
  * inference-time `distance_from_last_txn_km` / `seconds_since_last_txn`
  * derivations without the current event being its own "last".
  */
final case class UserState(
    recent: List[StoredTxn],
    lastTs: Option[Long],
    lastLat: Option[Double],
    lastLng: Option[Double]
)

object UserState {
  val empty: UserState = UserState(Nil, None, None, None)
}
