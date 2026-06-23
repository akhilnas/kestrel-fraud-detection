// Kestrel Phase 2 — Spark Structured Streaming feature pipeline.
//
// Scala 2.12 + Spark 3.5.x is the safe combination (see plan §4). Spark itself
// is marked `provided` because it is supplied by the runtime image at
// spark-submit time; the Kafka connector and Jedis are NOT part of base Spark,
// so they are bundled into the assembly jar.

ThisBuild / scalaVersion := "2.12.18"
ThisBuild / organization := "kestrel"
ThisBuild / version      := "0.1.0"

val sparkVersion = "3.5.1"

lazy val streaming = (project in file("."))
  .settings(
    name := "kestrel-streaming",
    libraryDependencies ++= Seq(
      "org.apache.spark" %% "spark-core"        % sparkVersion % Provided,
      "org.apache.spark" %% "spark-sql"         % sparkVersion % Provided,
      // Kafka source is not in the base Spark distribution — bundle it.
      "org.apache.spark" %% "spark-sql-kafka-0-10" % sparkVersion,
      // Online feature store client.
      "redis.clients"     % "jedis"             % "5.1.0",
      // Tests run Spark in local mode, so Spark is needed at test time too.
      "org.apache.spark" %% "spark-sql"         % sparkVersion % Test,
      "org.scalatest"    %% "scalatest"         % "3.2.18"      % Test
    ),
    // Spark 3.5 ships with these; avoid version clashes in the assembly.
    dependencyOverrides ++= Seq(
      "com.fasterxml.jackson.core" % "jackson-databind" % "2.15.2"
    ),
    Test / fork := true,
    Test / javaOptions ++= Seq(
      "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED",
      "--add-opens=java.base/java.lang=ALL-UNNAMED",
      "--add-opens=java.base/java.util=ALL-UNNAMED",
      "--add-opens=java.base/java.nio=ALL-UNNAMED"
    ),
    // Single canonical jar name so the Dockerfile COPY is deterministic.
    assembly / assemblyJarName := "kestrel-streaming.jar",
    assembly / assemblyMergeStrategy := {
      case PathList("META-INF", "services", _ @ _*) => MergeStrategy.concat
      case PathList("META-INF", _ @ _*)             => MergeStrategy.discard
      case "module-info.class"                      => MergeStrategy.discard
      case x                                        => MergeStrategy.first
    }
  )
