package kestrel

import org.apache.spark.sql.Dataset

import redis.clients.jedis.{Jedis, JedisPool, JedisPoolConfig}

import kestrel.schemas.FeatureRow

/** Per-executor Jedis connection pool.
  *
  * A `lazy val` inside an `object` initialises once per JVM (i.e. once per
  * Spark executor), which is exactly the lifetime we want: tasks on the same
  * executor share the pool, and there is no driver-side connection.
  */
object RedisPool {

  @transient private lazy val pool: JedisPool = {
    val host = sys.env.getOrElse("REDIS_HOST", "redis")
    val port = sys.env.get("REDIS_PORT").filter(_.nonEmpty).map(_.toInt).getOrElse(6379)
    val cfg = new JedisPoolConfig()
    cfg.setMaxTotal(16)
    cfg.setMaxIdle(8)
    cfg.setTestOnBorrow(true)
    new JedisPool(cfg, host, port)
  }

  def borrow(): Jedis = pool.getResource
}

/** Writes the latest feature row per user to Redis under
  * `user:{user_id}:features` (plan §7).
  *
  * `HSET` is idempotent for the same key/field, so the at-least-once stream
  * stays correct under replay. A TTL bounds memory growth for users that go
  * quiet. Writes happen per-partition with a pooled client — never via
  * `collect()`, which would funnel the whole batch through the driver.
  */
object RedisSink {

  def write(batch: Dataset[FeatureRow], ttlSeconds: Int): Unit = {
    batch.foreachPartition { rows: Iterator[FeatureRow] =>
      // Collapse to the newest row per user within this partition so we issue
      // one write per user instead of one per event.
      val latestPerUser = rows
        .toSeq
        .groupBy(_.user_id)
        .map { case (_, userRows) => userRows.maxBy(_.event_ts.getTime) }

      if (latestPerUser.nonEmpty) {
        val jedis = RedisPool.borrow()
        try {
          val pipeline = jedis.pipelined()
          latestPerUser.foreach { r =>
            val key = s"user:${r.user_id}:features"
            pipeline.hset(key, toHash(r))
            pipeline.expire(key, ttlSeconds.toLong)
          }
          pipeline.sync()
        } finally {
          jedis.close()
        }
      }
    }
  }

  /** Online feature fields consumed by the inference handler (plan §9). Options
    * are written as empty strings when absent so the reader can branch cleanly.
    */
  private def toHash(r: FeatureRow): java.util.Map[String, String] = {
    val m = new java.util.HashMap[String, String]()
    m.put("txn_count_1m", r.txn_count_1m.toString)
    m.put("txn_count_5m", r.txn_count_5m.toString)
    m.put("txn_count_1h", r.txn_count_1h.toString)
    m.put("amount_sum_1h", r.amount_sum_1h.toString)
    m.put("amount_avg_1h", r.amount_avg_1h.toString)
    m.put("amount_max_1h", r.amount_max_1h.toString)
    m.put("distinct_merchants_1h", r.distinct_merchants_1h.toString)
    m.put("distinct_merchant_categories_1h", r.distinct_merchant_categories_1h.toString)
    m.put("distinct_locations_1h", r.distinct_locations_1h.toString)
    m.put("last_lat", r.last_lat.map(_.toString).getOrElse(""))
    m.put("last_lng", r.last_lng.map(_.toString).getOrElse(""))
    m.put("last_ts_epoch", r.event_ts.getTime.toString)
    m
  }
}
