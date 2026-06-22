"""Stable user and merchant pools.

The plan calls for ~10k users and ~1k merchants so feature aggregations are
meaningful: most users recur every few minutes at the target throughput.
Locations are sampled inside a continental-US bounding box so the haversine
distance feature is well-behaved (no antimeridian crossings).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

DEFAULT_NUM_USERS = 10_000
DEFAULT_NUM_MERCHANTS = 1_000

MERCHANT_CATEGORIES = (
    "grocery",
    "gas",
    "restaurant",
    "online_retail",
    "travel",
    "entertainment",
    "retail",
    "atm",
    "healthcare",
    "utility",
)

LAT_MIN, LAT_MAX = 25.0, 49.0
LNG_MIN, LNG_MAX = -125.0, -67.0


@dataclass(frozen=True)
class User:
    user_id: str
    home_lat: float
    home_lng: float
    mean_amount: float
    std_amount: float
    device_id: str


@dataclass(frozen=True)
class Merchant:
    merchant_id: str
    category: str
    lat: float
    lng: float


def build_users(rng: random.Random, n: int = DEFAULT_NUM_USERS) -> list[User]:
    users: list[User] = []
    for i in range(n):
        mean = rng.lognormvariate(mu=3.5, sigma=0.6)
        users.append(
            User(
                user_id=f"u_{i:06d}",
                home_lat=rng.uniform(LAT_MIN, LAT_MAX),
                home_lng=rng.uniform(LNG_MIN, LNG_MAX),
                mean_amount=mean,
                std_amount=mean * 0.4,
                device_id=f"d_{i:06d}",
            )
        )
    return users


def build_merchants(rng: random.Random, n: int = DEFAULT_NUM_MERCHANTS) -> list[Merchant]:
    return [
        Merchant(
            merchant_id=f"m_{i:05d}",
            category=rng.choice(MERCHANT_CATEGORIES),
            lat=rng.uniform(LAT_MIN, LAT_MAX),
            lng=rng.uniform(LNG_MIN, LNG_MAX),
        )
        for i in range(n)
    ]


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))
