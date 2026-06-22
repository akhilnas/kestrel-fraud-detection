import json
import random
from datetime import datetime, timezone

from producer.fraud_patterns import FraudEvent
from producer.generator import FraudScheduler, _serialize, make_transaction
from producer.pools import build_merchants, build_users

NOW = datetime(2026, 5, 20, 12, 0, 0, tzinfo=timezone.utc)

REQUIRED_FIELDS = {
    "transaction_id",
    "user_id",
    "merchant_id",
    "merchant_category",
    "amount",
    "currency",
    "timestamp",
    "lat",
    "lng",
    "device_id",
    "is_fraud",
}


def _fixtures():
    rng = random.Random(0)
    return build_users(rng, n=1)[0], build_merchants(rng, n=1)[0]


def test_transaction_has_all_required_fields():
    user, merchant = _fixtures()
    txn = make_transaction(user, merchant, 42.5, NOW, is_fraud=True)
    assert REQUIRED_FIELDS <= txn.keys()
    assert txn["is_fraud"] is True
    assert txn["amount"] == 42.5
    assert txn["currency"] == "USD"
    assert txn["timestamp"].endswith("Z")


def test_serialize_round_trips_to_json():
    user, merchant = _fixtures()
    txn = make_transaction(user, merchant, 10.0, NOW, is_fraud=False)
    decoded = json.loads(_serialize(txn).decode("utf-8"))
    assert decoded == txn


def test_lat_lng_override_takes_precedence_over_merchant_location():
    user, merchant = _fixtures()
    txn = make_transaction(
        user, merchant, 10.0, NOW, is_fraud=True,
        lat_override=51.5, lng_override=-0.12,
    )
    assert txn["lat"] == 51.5
    assert txn["lng"] == -0.12


def test_scheduler_pops_only_due_events_in_order():
    user, merchant = _fixtures()
    scheduler = FraudScheduler()
    events = [
        FraudEvent(emit_at=NOW.replace(second=s), user=user, merchant=merchant,
                   amount=1.0, pattern="velocity")
        for s in (10, 5, 30)
    ]
    scheduler.schedule(events)
    assert len(scheduler) == 3

    due = list(scheduler.pop_due(NOW.replace(second=15)))
    assert [d.emit_at.second for d in due] == [5, 10]
    assert len(scheduler) == 1

    remaining = list(scheduler.pop_due(NOW.replace(second=59)))
    assert [d.emit_at.second for d in remaining] == [30]
    assert len(scheduler) == 0
