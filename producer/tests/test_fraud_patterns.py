import random
from datetime import datetime, timezone

from producer.fraud_patterns import PATTERNS, plan_pattern
from producer.pools import build_merchants, build_users, haversine_km

NOW = datetime(2026, 5, 20, 12, 0, 0, tzinfo=timezone.utc)


def _fixtures(seed: int = 0):
    rng = random.Random(seed)
    users = build_users(rng, n=50)
    merchants = build_merchants(rng, n=50)
    return rng, users, merchants


def test_every_pattern_emits_at_least_one_event_for_target_user():
    rng, users, merchants = _fixtures()
    for name in PATTERNS:
        events = plan_pattern(name, rng, NOW, users[0], merchants)
        assert events, f"{name} produced no events"
        assert all(e.user.user_id == users[0].user_id for e in events)
        assert all(e.pattern == name for e in events)


def test_velocity_attack_fires_within_30_seconds():
    rng, users, merchants = _fixtures()
    events = plan_pattern("velocity", rng, NOW, users[0], merchants)
    assert len(events) >= 10
    span = max(e.emit_at for e in events) - min(e.emit_at for e in events)
    assert span.total_seconds() <= 30


def test_geo_impossibility_places_legs_over_1000km_apart():
    rng, users, merchants = _fixtures()
    events = plan_pattern("geo_impossibility", rng, NOW, users[0], merchants)
    assert len(events) == 2
    first, second = events
    f_lat = first.lat_override if first.lat_override is not None else first.merchant.lat
    f_lng = first.lng_override if first.lng_override is not None else first.merchant.lng
    s_lat = second.lat_override if second.lat_override is not None else second.merchant.lat
    s_lng = second.lng_override if second.lng_override is not None else second.merchant.lng
    assert haversine_km(f_lat, f_lng, s_lat, s_lng) > 1000
    assert (second.emit_at - first.emit_at).total_seconds() <= 5 * 60


def test_amount_anomaly_is_at_least_10x_user_mean():
    rng, users, merchants = _fixtures()
    user = users[0]
    events = plan_pattern("amount_anomaly", rng, NOW, user, merchants)
    assert len(events) == 1
    assert events[0].amount >= 10 * user.mean_amount


def test_card_testing_amounts_stay_small():
    rng, users, merchants = _fixtures()
    events = plan_pattern("card_testing", rng, NOW, users[0], merchants)
    assert len(events) >= 8
    assert all(0.5 <= e.amount <= 5.0 for e in events)


def test_off_hours_lands_between_2am_and_5am_utc():
    rng, users, merchants = _fixtures()
    events = plan_pattern("off_hours", rng, NOW, users[0], merchants)
    assert len(events) == 1
    assert events[0].emit_at.hour in {2, 3, 4}
