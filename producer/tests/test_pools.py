import random

from producer.pools import (
    DEFAULT_NUM_MERCHANTS,
    DEFAULT_NUM_USERS,
    MERCHANT_CATEGORIES,
    build_merchants,
    build_users,
    haversine_km,
)


def test_pools_are_deterministic_under_seed():
    a = build_users(random.Random(42), n=100)
    b = build_users(random.Random(42), n=100)
    assert a == b


def test_user_pool_size_and_id_uniqueness():
    users = build_users(random.Random(0), n=DEFAULT_NUM_USERS)
    assert len(users) == DEFAULT_NUM_USERS
    assert len({u.user_id for u in users}) == DEFAULT_NUM_USERS


def test_merchant_pool_size_and_categories():
    merchants = build_merchants(random.Random(0), n=DEFAULT_NUM_MERCHANTS)
    assert len(merchants) == DEFAULT_NUM_MERCHANTS
    assert {m.category for m in merchants}.issubset(set(MERCHANT_CATEGORIES))


def test_haversine_nyc_to_la_is_approximately_correct():
    d = haversine_km(40.7128, -74.0060, 34.0522, -118.2437)
    assert 3800 < d < 4100


def test_haversine_zero_for_identical_points():
    assert haversine_km(10.0, 20.0, 10.0, 20.0) == 0.0
