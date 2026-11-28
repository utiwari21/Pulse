"""Fixtures for the canonical event contract (PRD section 03, S-04 unit tests).

Each case states the rule it pins down. Run with pytest, or directly:
    python3 tests/test_event_contract.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from schemas.event_contract import (  # noqa: E402
    EVENT_TYPES,
    SCHEMA_VERSION,
    export_json_schema,
    validate_event,
)

CONSOLIDATED = {"provides_aggressor_side": False, "order_level": False}
ORDER_LEVEL = {"provides_aggressor_side": True, "order_level": True}


def valid_trade(**overrides) -> dict:
    event = {
        "source_id": "alpaca",
        "venue": "XNAS",
        "feed": "sip_trades",
        "channel": None,
        "event_id": "t-000001",
        "sequence": 1,
        "schema_version": SCHEMA_VERSION,
        "event_ts": "2026-11-23T14:30:00+00:00",
        "receive_ts": "2026-11-23T14:30:00.120000+00:00",
        "available_ts": "2026-11-23T14:30:00.120000+00:00",
        "ingest_ts": "2026-11-23T14:30:00.300000+00:00",
        "session_date": "2026-11-23",
        "exchange_tz": "America/New_York",
        "security_id": "SEC-AAPL",
        "symbol_as_of": "AAPL",
        "corporate_action_id": None,
        "price": 231.44,
        "quantity": 100,
        "trade_condition": "@",
        "correction_indicator": False,
        "cancel_indicator": False,
        "aggressor_side": "unknown",
        "source_file_sha256": None,
        "coverage_tier": "B",
        "delayed_flag": False,
        "stale_flag": False,
        "inference_flag": False,
        "quality_reason": None,
    }
    event.update(overrides)
    return event


def valid_options_snapshot(**overrides) -> dict:
    event = {
        "source_id": "alpaca",
        "venue": "OPRA",
        "feed": "options_snapshot",
        "channel": "indicative",
        "event_id": "o-000001",
        "sequence": None,
        "schema_version": SCHEMA_VERSION,
        "event_ts": "2026-11-23T14:30:00+00:00",
        "receive_ts": "2026-11-23T14:45:00+00:00",
        # Free options data is published 15 minutes late: 900s.
        "available_ts": "2026-11-23T14:45:00+00:00",
        "ingest_ts": "2026-11-23T14:45:01+00:00",
        "session_date": "2026-11-23",
        "exchange_tz": "America/New_York",
        "security_id": "SEC-AAPL",
        "symbol_as_of": "AAPL",
        "corporate_action_id": None,
        "option_contract_id": "AAPL261218C00240000",
        "expiry": "2026-12-18",
        "strike": 240.0,
        "right": "call",
        "multiplier": 100,
        "call_volume": 1842,
        "put_volume": None,
        "open_interest": 10433,
        "publication_ts": "2026-11-23T14:45:00+00:00",
        "measure_kind": "cumulative_snapshot",
        "source_file_sha256": None,
        "coverage_tier": "C",
        "delayed_flag": True,
        "stale_flag": False,
        "inference_flag": False,
        "quality_reason": "indicative_feed",
    }
    event.update(overrides)
    return event


def test_valid_fixtures_pass():
    assert validate_event(valid_trade(), "trade", CONSOLIDATED) == []
    assert validate_event(valid_options_snapshot(), "options_snapshot", CONSOLIDATED) == []


def test_required_key_absent_is_a_violation():
    # A required key must be present even when its value would be null.
    event = valid_trade()
    del event["available_ts"]
    assert "available_ts: required key absent" in validate_event(event, "trade", CONSOLIDATED)


def test_null_is_rejected_where_the_field_is_not_nullable():
    # quantity is required and non-nullable: a missing count stays missing, it
    # does not become 0 and it does not become null either.
    v = validate_event(valid_trade(quantity=None), "trade", CONSOLIDATED)
    assert "quantity: null not permitted" in v


def test_nullable_count_may_be_null_but_not_negative():
    assert validate_event(valid_options_snapshot(put_volume=None), "options_snapshot",
                          CONSOLIDATED) == []
    v = validate_event(valid_options_snapshot(put_volume=-1), "options_snapshot", CONSOLIDATED)
    assert "put_volume: below minimum 0" in v


def test_bool_in_an_int_field_is_a_violation():
    # True == 1 in Python; a flag landing in a count field must not slip past.
    assert "quantity: expected int" in validate_event(
        valid_trade(quantity=True), "trade", CONSOLIDATED
    )


def test_naive_timestamp_is_rejected():
    v = validate_event(valid_trade(event_ts="2026-11-23T14:30:00"), "trade", CONSOLIDATED)
    assert "event_ts: expected ISO-8601 UTC timestamp" in v


def test_non_utc_offset_is_rejected():
    v = validate_event(valid_trade(event_ts="2026-11-23T09:30:00-05:00"), "trade", CONSOLIDATED)
    assert "event_ts: expected ISO-8601 UTC timestamp" in v


def test_available_ts_before_event_ts_is_rejected():
    # Data cannot be usable before it exists; this is the as-of join invariant.
    v = validate_event(
        valid_trade(available_ts="2026-11-23T14:29:59+00:00"), "trade", CONSOLIDATED
    )
    assert "available_ts: earlier than event_ts" in v


def test_receive_before_event_and_ingest_before_receive_are_rejected():
    v = validate_event(
        valid_trade(receive_ts="2026-11-23T14:29:00+00:00"), "trade", CONSOLIDATED
    )
    assert "receive_ts: earlier than event_ts" in v
    v = validate_event(
        valid_trade(ingest_ts="2026-11-23T14:30:00.100000+00:00"), "trade", CONSOLIDATED
    )
    assert "ingest_ts: earlier than receive_ts" in v


def test_classified_aggressor_requires_inference_flag_on_a_feed_that_omits_it():
    # D-02: side inferred from the prevailing quote is an inference, labelled.
    v = validate_event(valid_trade(aggressor_side="buyer_initiated"), "trade", CONSOLIDATED)
    assert any("aggressor_side" in m for m in v)
    assert validate_event(
        valid_trade(aggressor_side="buyer_initiated", inference_flag=True),
        "trade", CONSOLIDATED,
    ) == []
    # A feed that genuinely provides the side needs no inference flag.
    assert validate_event(
        valid_trade(aggressor_side="buyer_initiated"), "trade", ORDER_LEVEL
    ) == []


def test_order_id_requires_an_order_level_feed():
    quote = {
        "source_id": "iex", "venue": "IEXG", "feed": "deep", "channel": None,
        "event_id": "q-1", "sequence": 7, "schema_version": SCHEMA_VERSION,
        "event_ts": "2026-11-23T14:30:00+00:00",
        "receive_ts": "2026-11-23T14:30:00.050000+00:00",
        "available_ts": "2026-11-23T14:30:00.050000+00:00",
        "ingest_ts": "2026-11-23T14:30:00.090000+00:00",
        "session_date": "2026-11-23", "exchange_tz": "America/New_York",
        "security_id": "SEC-AAPL", "symbol_as_of": "AAPL", "corporate_action_id": None,
        "bid_price": 231.40, "bid_size": 500, "ask_price": 231.45, "ask_size": 300,
        "level": 1, "update_type": "snapshot", "order_id": "ORD-9",
        "gap_flag": False, "reset_flag": False,
        "source_file_sha256": None, "coverage_tier": "B", "delayed_flag": False,
        "stale_flag": False, "inference_flag": False, "quality_reason": None,
    }
    # DEEP is price-aggregated, so an order identity cannot be asserted from it.
    v = validate_event(quote, "quote", CONSOLIDATED)
    assert any("order_id" in m for m in v)
    assert validate_event(quote, "quote", ORDER_LEVEL) == []
    assert validate_event({**quote, "order_id": None}, "quote", CONSOLIDATED) == []


def test_real_publication_delay_must_be_flagged():
    # 900s between event_ts and available_ts with delayed_flag False.
    v = validate_event(
        valid_options_snapshot(delayed_flag=False), "options_snapshot", CONSOLIDATED
    )
    assert any(m.startswith("delayed_flag:") and "900s" in m for m in v)


def test_available_ts_cannot_precede_publication_ts():
    # D-03: open interest becomes usable when published, not at the prior close.
    v = validate_event(
        valid_options_snapshot(available_ts="2026-11-23T14:31:00+00:00"),
        "options_snapshot", CONSOLIDATED,
    )
    assert "available_ts: earlier than publication_ts" in v


def test_unknown_field_is_rejected():
    v = validate_event(valid_trade(sentiment_score=0.8), "trade", CONSOLIDATED)
    assert "sentiment_score: not in the trade contract" in v


def test_dedup_key_component_missing_is_a_violation():
    v = validate_event(valid_trade(event_id=""), "trade", CONSOLIDATED)
    assert "event_id: dedup key component missing" in v


def test_json_schema_export_matches_the_python_spec():
    for event_type, spec in EVENT_TYPES.items():
        schema = export_json_schema(event_type)
        assert set(schema["properties"]) == {f.name for f in spec}
        assert schema["required"] == [f.name for f in spec if f.required]
        assert schema["additionalProperties"] is False
        assert schema["x-dedup-key"] == ["source_id", "feed", "event_id"]
    # Nullable fields carry a union type; non-nullable ones do not.
    trade = export_json_schema("trade")
    assert trade["properties"]["trade_condition"]["type"] == ["string", "null"]
    assert trade["properties"]["quantity"]["type"] == "integer"
    assert trade["properties"]["event_ts"]["format"] == "date-time"


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS  {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL  {name}: {exc}")
    print("\nall fixtures reproduced" if not failures else f"\n{failures} failing")
    sys.exit(1 if failures else 0)
