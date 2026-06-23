# syntax=docker/dockerfile:1
#
# Stage 1: build the fat jar with sbt-assembly.
# Stage 2: drop it into the official Spark image and run via spark-submit.

FROM eclipse-temurin:11-jdk-jammy AS build

ARG SBT_VERSION=1.9.9
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL "https://github.com/sbt/sbt/releases/download/v${SBT_VERSION}/sbt-${SBT_VERSION}.tgz" \
       | tar -xz -C /opt
ENV PATH="/opt/sbt/bin:${PATH}"

WORKDIR /build

# Warm the dependency cache before copying sources, so source-only edits don't
# re-resolve the whole Spark dependency tree.
COPY build.sbt ./
COPY project ./project
RUN sbt update

COPY src ./src
RUN sbt assembly


FROM apache/spark:3.5.1

WORKDIR /opt/kestrel
COPY --from=build /build/target/scala-2.12/kestrel-streaming.jar /opt/kestrel/streaming.jar

# local[*] is the portfolio default; point --master at a cluster to scale out.
ENTRYPOINT ["/opt/spark/bin/spark-submit", \
  "--master", "local[*]", \
  "--class", "kestrel.Main", \
  "--conf", "spark.sql.shuffle.partitions=8", \
  "/opt/kestrel/streaming.jar"]
