package kestrel

/** Runtime configuration, resolved from environment variables with defaults
  * that match `.env.example`. Everything the job needs is read once at startup
  * and passed explicitly (no scattered `sys.env` reads), so the config surface
  * is auditable in one place (plan §11, §12.1).
  */
final case class AppConfig(
    bootstrapServers: String,
    transactionsTopic: String,
    startingOffsets: String,
    watermark: String,
    triggerInterval: String,
    checkpointLocation: String,
    parquetPath: String,
    redisHost: String,
    redisPort: Int,
    redisFeatureTtlSeconds: Int,
    maxStateBuffer: Int
)

object AppConfig {

  private def env(key: String, default: String): String =
    sys.env.get(key).filter(_.nonEmpty).getOrElse(default)

  private def envInt(key: String, default: Int): Int =
    sys.env.get(key).filter(_.nonEmpty).map(_.toInt).getOrElse(default)

  def fromEnv(): AppConfig =
    AppConfig(
      bootstrapServers = env("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092"),
      transactionsTopic = env("KAFKA_TRANSACTIONS_TOPIC", "transactions"),
      // `latest` for fresh starts; the checkpoint takes over on restart.
      startingOffsets = env("STREAMING_STARTING_OFFSETS", "latest"),
      watermark = env("STREAMING_WATERMARK", "10 minutes"),
      triggerInterval = env("STREAMING_TRIGGER_INTERVAL", "5 seconds"),
      checkpointLocation = env("STREAMING_CHECKPOINT_LOCATION", "/data/checkpoints/features"),
      parquetPath = env("STREAMING_PARQUET_PATH", "/data/features"),
      redisHost = env("REDIS_HOST", "redis"),
      redisPort = envInt("REDIS_PORT", 6379),
      redisFeatureTtlSeconds = envInt("REDIS_FEATURE_TTL_SECONDS", 86400),
      maxStateBuffer = envInt("STREAMING_MAX_STATE_BUFFER", 2000)
    )
}
