"""Synthetic transaction stream generator -> Kafka.

Reads env-overridable config, builds stable user/merchant pools, and produces
JSON transactions at the requested rate. Fraud patterns are injected as
multi-event campaigns scheduled on a min-heap so the wall-clock spacing in the
output stream matches the pattern's definition (e.g. velocity attack spans 30s,
geo-impossibility spans up to 5min).
"""
from __future__ import annotations

import argparse
import heapq
import json
import logging
import os
import random
import signal
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterator

from confluent_kafka import Producer
from prometheus_client import Counter, Gauge, start_http_server

from .fraud_patterns import PATTERNS, FraudEvent, plan_pattern
from .pools import Merchant, User, build_merchants, build_users

log = logging.getLogger("kestrel.producer")

EVENTS_TOTAL = Counter(
    "kestrel_producer_events_total",
    "Transactions handed to the Kafka producer.",
    ["kind"],
)
EVENTS_DROPPED = Counter(
    "kestrel_producer_events_dropped_total",
    "Transactions dropped because the local producer queue stayed full.",
    ["reason"],
)
DELIVERY_FAILURES = Counter(
    "kestrel_producer_delivery_failures_total",
    "Kafka delivery callbacks that reported a failure.",
)
SCHEDULED_QUEUE_SIZE = Gauge(
    "kestrel_producer_scheduled_queue_size",
    "Fraud-pattern events waiting to be emitted at a future event-time.",
)


def make_transaction(
    user: User,
    merchant: Merchant,
    amount: float,
    event_time: datetime,
    is_fraud: bool,
    *,
    lat_override: float | None = None,
    lng_override: float | None = None,
) -> dict:
    return {
        "transaction_id": uuid.uuid4().hex,
        "user_id": user.user_id,
        "merchant_id": merchant.merchant_id,
        "merchant_category": merchant.category,
        "amount": round(amount, 2),
        "currency": "USD",
        "timestamp": event_time.isoformat().replace("+00:00", "Z"),
        "lat": lat_override if lat_override is not None else merchant.lat,
        "lng": lng_override if lng_override is not None else merchant.lng,
        "device_id": user.device_id,
        "is_fraud": is_fraud,
    }


class BackpressureProducer:
    """confluent_kafka.Producer wrapper that drops on sustained queue-full.

    The plan's error-handling philosophy for the producer is: do not crash on
    backpressure. We poll briefly when rdkafka's internal queue fills, and if
    it stays full past `drop_after_seconds` we drop the message and bump a
    Prometheus counter.
    """

    def __init__(self, config: dict, topic: str, drop_after_seconds: float = 0.5) -> None:
        self._producer = Producer(config)
        self._topic = topic
        self._drop_after = drop_after_seconds

    def _on_delivery(self, err, _msg) -> None:
        if err is not None:
            DELIVERY_FAILURES.inc()
            log.debug("delivery failure: %s", err)

    def produce(self, key: str, payload: bytes, *, kind: str) -> bool:
        deadline = time.monotonic() + self._drop_after
        while True:
            try:
                self._producer.produce(
                    self._topic,
                    value=payload,
                    key=key,
                    on_delivery=self._on_delivery,
                )
                EVENTS_TOTAL.labels(kind=kind).inc()
                self._producer.poll(0)
                return True
            except BufferError:
                self._producer.poll(0.05)
                if time.monotonic() >= deadline:
                    EVENTS_DROPPED.labels(reason="local_queue_full").inc()
                    return False

    def flush(self, timeout: float = 30.0) -> int:
        return self._producer.flush(timeout)


@dataclass(order=True)
class _ScheduledEvent:
    emit_at_unix: float
    seq: int
    event: FraudEvent = field(compare=False)


class FraudScheduler:
    """Min-heap of FraudEvents keyed by emit time."""

    def __init__(self) -> None:
        self._heap: list[_ScheduledEvent] = []
        self._seq = 0

    def schedule(self, events: list[FraudEvent]) -> None:
        for ev in events:
            self._seq += 1
            heapq.heappush(
                self._heap,
                _ScheduledEvent(ev.emit_at.timestamp(), self._seq, ev),
            )
        SCHEDULED_QUEUE_SIZE.set(len(self._heap))

    def pop_due(self, now: datetime) -> Iterator[FraudEvent]:
        now_unix = now.timestamp()
        while self._heap and self._heap[0].emit_at_unix <= now_unix:
            yield heapq.heappop(self._heap).event
        SCHEDULED_QUEUE_SIZE.set(len(self._heap))

    def __len__(self) -> int:
        return len(self._heap)


def _serialize(payload: dict) -> bytes:
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def run_generator(
    *,
    bootstrap_servers: str,
    topic: str,
    rate_per_second: int,
    fraud_rate: float,
    duration_seconds: float | None,
    seed: int | None,
    metrics_port: int,
    num_users: int,
    num_merchants: int,
) -> None:
    rng = random.Random(seed)
    users = build_users(rng, n=num_users)
    merchants = build_merchants(rng, n=num_merchants)
    log.info(
        "built %d users / %d merchants (seed=%s)", len(users), len(merchants), seed
    )

    producer = BackpressureProducer(
        config={
            "bootstrap.servers": bootstrap_servers,
            "client.id": "kestrel-producer",
            "linger.ms": 5,
            "compression.type": "lz4",
            "acks": "1",
            "queue.buffering.max.messages": 100_000,
        },
        topic=topic,
    )

    scheduler = FraudScheduler()
    start_http_server(metrics_port)
    log.info("prometheus metrics on :%d", metrics_port)

    stop = {"now": False}

    def _handle_signal(signum, _frame) -> None:
        log.info("signal %s received; finishing in-flight events", signum)
        stop["now"] = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    interval = 1.0 / rate_per_second
    next_tick = time.monotonic()
    end_at = time.monotonic() + duration_seconds if duration_seconds else None
    produced = 0

    try:
        while not stop["now"]:
            if end_at is not None and time.monotonic() >= end_at:
                break

            now_wall = datetime.now(timezone.utc)

            for ev in scheduler.pop_due(now_wall):
                txn = make_transaction(
                    user=ev.user,
                    merchant=ev.merchant,
                    amount=ev.amount,
                    event_time=ev.emit_at,
                    is_fraud=True,
                    lat_override=ev.lat_override,
                    lng_override=ev.lng_override,
                )
                producer.produce(key=ev.user.user_id, payload=_serialize(txn), kind="fraud")
                produced += 1

            if rng.random() < fraud_rate:
                pattern = rng.choice(PATTERNS)
                user = rng.choice(users)
                scheduler.schedule(plan_pattern(pattern, rng, now_wall, user, merchants))

            user = rng.choice(users)
            merchant = rng.choice(merchants)
            amount = max(0.5, rng.gauss(user.mean_amount, user.std_amount))
            txn = make_transaction(user, merchant, amount, now_wall, is_fraud=False)
            producer.produce(key=user.user_id, payload=_serialize(txn), kind="normal")
            produced += 1

            next_tick += interval
            sleep_for = next_tick - time.monotonic()
            if sleep_for > 0:
                time.sleep(sleep_for)
            elif sleep_for < -1.0:
                # Lost more than a second of headroom; reset rather than try
                # to burst-catch-up and starve the Kafka producer.
                next_tick = time.monotonic()
    finally:
        log.info("flushing producer (%d events emitted this run)", produced)
        remaining = producer.flush(timeout=30.0)
        if remaining > 0:
            log.warning("%d events still queued after flush timeout", remaining)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Kestrel synthetic transaction generator"
    )
    p.add_argument(
        "--bootstrap-servers",
        default=os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
    )
    p.add_argument(
        "--topic",
        default=os.environ.get("KAFKA_TRANSACTIONS_TOPIC", "transactions"),
    )
    p.add_argument(
        "--rate",
        type=int,
        default=int(os.environ.get("PRODUCER_RATE_PER_SECOND", "1000")),
    )
    p.add_argument(
        "--fraud-rate",
        type=float,
        default=float(os.environ.get("FRAUD_RATE", "0.01")),
    )
    p.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Stop after N seconds (default: run forever)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Deterministic seed (default: time-based)",
    )
    p.add_argument(
        "--metrics-port",
        type=int,
        default=int(os.environ.get("METRICS_PORT", "9100")),
    )
    p.add_argument("--num-users", type=int, default=10_000)
    p.add_argument("--num-merchants", type=int, default=1_000)
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
    )
    run_generator(
        bootstrap_servers=args.bootstrap_servers,
        topic=args.topic,
        rate_per_second=args.rate,
        fraud_rate=args.fraud_rate,
        duration_seconds=args.duration,
        seed=args.seed,
        metrics_port=args.metrics_port,
        num_users=args.num_users,
        num_merchants=args.num_merchants,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
