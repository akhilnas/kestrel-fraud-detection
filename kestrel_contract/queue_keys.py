"""Redis key names for the human-labeling queue (shared loop contract).

The active-learning sampler (producer) and the label-review UI (consumer) both
need these exact names; declaring them here keeps the two services from
importing each other.
"""
from __future__ import annotations

# FIFO list the sampler LPUSHes into and the UI claims from (RPOPLPUSH -> inflight).
LABEL_QUEUE_KEY = "kestrel:label_queue"
# Items claimed-but-not-yet-completed (crash-safe; a reaper can requeue these).
LABEL_INFLIGHT_KEY = "kestrel:label_inflight"
# Per-transaction dedup marker so the same txn is not enqueued twice.
LABEL_SEEN_KEY = "kestrel:label_seen"
