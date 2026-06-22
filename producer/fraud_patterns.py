"""Fraud pattern planners.

Each planner returns a list of `FraudEvent` records to be scheduled. Multi-event
campaigns (velocity, geo-impossibility, card testing) deliberately spread their
emit times across seconds-to-minutes so the downstream Spark feature job sees a
temporal pattern instead of one isolated point.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable

from .pools import LAT_MAX, LAT_MIN, LNG_MAX, LNG_MIN, Merchant, User

PATTERNS = (
    "velocity",
    "geo_impossibility",
    "amount_anomaly",
    "card_testing",
    "off_hours",
)


@dataclass
class FraudEvent:
    emit_at: datetime
    user: User
    merchant: Merchant
    amount: float
    pattern: str
    # Geographic-impossibility needs to override where the user "appears" for
    # the second leg of the trip; for everything else we use the merchant's
    # location.
    lat_override: float | None = None
    lng_override: float | None = None


def _pick_far_point(
    rng: random.Random, origin_lat: float, origin_lng: float, min_km: float
) -> tuple[float, float]:
    for _ in range(20):
        lat = rng.uniform(LAT_MIN, LAT_MAX)
        lng = rng.uniform(LNG_MIN, LNG_MAX)
        if abs(lat - origin_lat) * 111 + abs(lng - origin_lng) * 85 > min_km:
            return lat, lng
    return LAT_MIN + LAT_MAX - origin_lat, LNG_MIN + LNG_MAX - origin_lng


def plan_velocity_attack(
    rng: random.Random, now: datetime, user: User, merchants: list[Merchant]
) -> list[FraudEvent]:
    """10-15 transactions across mixed merchants within 30 seconds."""
    count = rng.randint(10, 15)
    return [
        FraudEvent(
            emit_at=now + timedelta(seconds=rng.uniform(0, 30)),
            user=user,
            merchant=rng.choice(merchants),
            amount=round(rng.uniform(20, 200), 2),
            pattern="velocity",
        )
        for _ in range(count)
    ]


def plan_geo_impossibility(
    rng: random.Random, now: datetime, user: User, merchants: list[Merchant]
) -> list[FraudEvent]:
    """Two transactions for the same user >1000km apart within 5 minutes."""
    m1, m2 = rng.sample(merchants, 2)
    far_lat, far_lng = _pick_far_point(rng, m1.lat, m1.lng, min_km=1200)
    return [
        FraudEvent(
            emit_at=now,
            user=user,
            merchant=m1,
            amount=round(rng.uniform(30, 500), 2),
            pattern="geo_impossibility",
        ),
        FraudEvent(
            emit_at=now + timedelta(seconds=rng.uniform(30, 5 * 60)),
            user=user,
            merchant=m2,
            amount=round(rng.uniform(30, 500), 2),
            pattern="geo_impossibility",
            lat_override=far_lat,
            lng_override=far_lng,
        ),
    ]


def plan_amount_anomaly(
    rng: random.Random, now: datetime, user: User, merchants: list[Merchant]
) -> list[FraudEvent]:
    """One transaction 10-20x the user's historical mean amount."""
    return [
        FraudEvent(
            emit_at=now,
            user=user,
            merchant=rng.choice(merchants),
            amount=round(user.mean_amount * rng.uniform(10, 20), 2),
            pattern="amount_anomaly",
        )
    ]


def plan_card_testing(
    rng: random.Random, now: datetime, user: User, merchants: list[Merchant]
) -> list[FraudEvent]:
    """8-20 small transactions ($0.50-$5) in quick succession."""
    count = rng.randint(8, 20)
    return [
        FraudEvent(
            emit_at=now + timedelta(seconds=rng.uniform(0, 60)),
            user=user,
            merchant=rng.choice(merchants),
            amount=round(rng.uniform(0.5, 5.0), 2),
            pattern="card_testing",
        )
        for _ in range(count)
    ]


def plan_off_hours(
    rng: random.Random, now: datetime, user: User, merchants: list[Merchant]
) -> list[FraudEvent]:
    """One transaction scheduled at 2-5am UTC (off-hours signal)."""
    target = now.replace(
        hour=rng.randint(2, 4),
        minute=rng.randint(0, 59),
        second=rng.randint(0, 59),
        microsecond=0,
    )
    if target < now:
        target += timedelta(days=1)
    return [
        FraudEvent(
            emit_at=target,
            user=user,
            merchant=rng.choice(merchants),
            amount=round(rng.uniform(50, 800), 2),
            pattern="off_hours",
        )
    ]


PATTERN_PLANNERS: dict[
    str, Callable[[random.Random, datetime, User, list[Merchant]], list[FraudEvent]]
] = {
    "velocity": plan_velocity_attack,
    "geo_impossibility": plan_geo_impossibility,
    "amount_anomaly": plan_amount_anomaly,
    "card_testing": plan_card_testing,
    "off_hours": plan_off_hours,
}


def plan_pattern(
    name: str,
    rng: random.Random,
    now: datetime,
    user: User,
    merchants: list[Merchant],
) -> list[FraudEvent]:
    return PATTERN_PLANNERS[name](rng, now, user, merchants)
