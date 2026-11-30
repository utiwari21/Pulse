"""
Pulse / M1 / canonical event contract (PRD section 03).

Single source of truth for every raw event field. Python declares it; JSON
Schema is exported from it so Go adapters, dbt tests and the TypeScript client
cannot drift from a separately maintained copy.

Brute-force validator: one event at a time, every rule checked in order, all
violations collected rather than failing on the first. Slow and obvious on
purpose so tests/test_event_contract.py can check it by hand.

PLAN
  Phase 1  Declare. Field groups as data: name, kind, required, nullable, enum,
           minimum. Event types are compositions of groups.
  Phase 2  Presence and nulls. A required field must be a present key. Only a
           field declared nullable may hold null. A missing value is null and
           is never read as zero (D-02).
  Phase 3  Types, enums, ranges. Timestamps must be explicit UTC.
  Phase 4  Cross-field time invariants. event_ts <= receive_ts <= ingest_ts,
           available_ts >= event_ts, publication_ts <= available_ts.
  Phase 5  Contract rules. Inferred aggressor side requires inference_flag.
           order_id requires an order-level feed. Options snapshots must
           declare cumulative versus interval. Real publication delay must set
           delayed_flag.
  Phase 6  Dedup key present and non-null.

Usage:
    python3 schemas/event_contract.py --export schemas/json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

SCHEMA_VERSION = "1.0.0"

# available_ts - event_ts at or above this is a real publication delay, so the
# event must be flagged. Catches a 15-minute options feed being treated as live.
DELAY_THRESHOLD_S = 60.0


@dataclass(frozen=True)
class Field:
    name: str
    kind: str  # string | int | float | bool | timestamp
    required: bool = True
    nullable: bool = False
    enum: tuple[str, ...] | None = None
    minimum: float | None = None
    exclusive_minimum: float | None = None
    note: str = ""


# --------------------------------------------------------------------------
# Phase 1: field groups
# --------------------------------------------------------------------------

IDENTITY = (
    Field("source_id", "string", note="provider identifier"),
    Field("venue", "string", note="reporting venue; not consolidated unless stated"),
    Field("feed", "string"),
    Field("channel", "string", nullable=True),
    Field("event_id", "string", note="provider event identity"),
    Field("sequence", "int", nullable=True, minimum=0, note="null where feed has no sequence"),
    Field("schema_version", "string", enum=(SCHEMA_VERSION,)),
)

TIME = (
    Field("event_ts", "timestamp", note="exchange/source event time, UTC"),
    Field("receive_ts", "timestamp", note="first byte received by Pulse, UTC"),
    Field("available_ts", "timestamp", note="earliest time usable for a decision"),
    Field("ingest_ts", "timestamp"),
    Field("session_date", "string", note="exchange session date, YYYY-MM-DD"),
    Field("exchange_tz", "string", note="retained so session boundaries stay reconstructable"),
)

INSTRUMENT = (
    Field("security_id", "string", note="permanent identifier, survives symbol changes"),
    Field("symbol_as_of", "string", note="symbol as it stood at event_ts"),
    Field("corporate_action_id", "string", required=False, nullable=True),
)

OPTION_INSTRUMENT = (
    Field("option_contract_id", "string"),
    Field("expiry", "string"),
    Field("strike", "float", exclusive_minimum=0.0),
    Field("right", "string", enum=("call", "put")),
    Field("multiplier", "int", minimum=1),
)

TRADE = (
    Field("price", "float", exclusive_minimum=0.0),
    Field("quantity", "int", minimum=0),
    Field("trade_condition", "string", nullable=True),
    Field("correction_indicator", "bool"),
    Field("cancel_indicator", "bool"),
    Field(
        "aggressor_side",
        "string",
        enum=("buyer_initiated", "seller_initiated", "unknown"),
        note="unknown where the trade cannot be classified against a valid quote",
    ),
)

QUOTE = (
    Field("bid_price", "float", nullable=True, exclusive_minimum=0.0),
    Field("bid_size", "int", nullable=True, minimum=0),
    Field("ask_price", "float", nullable=True, exclusive_minimum=0.0),
    Field("ask_size", "int", nullable=True, minimum=0),
    Field("level", "int", minimum=1, note="1 = top of book"),
    Field("update_type", "string", enum=("snapshot", "increment")),
    Field("order_id", "string", required=False, nullable=True, note="order-level feeds only"),
    Field("gap_flag", "bool"),
    Field("reset_flag", "bool"),
)

OPTIONS_SNAPSHOT = (
    Field("call_volume", "int", nullable=True, minimum=0),
    Field("put_volume", "int", nullable=True, minimum=0),
    Field("open_interest", "int", nullable=True, minimum=0, note="outstanding, not directional"),
    Field("publication_ts", "timestamp"),
    Field(
        "measure_kind",
        "string",
        enum=("cumulative_snapshot", "interval_volume"),
        note="a cumulative snapshot differenced as interval volume is a bug",
    ),
)

QUALITY = (
    Field("source_file_sha256", "string", nullable=True),
    Field("coverage_tier", "string", enum=("A", "B", "C")),
    Field("delayed_flag", "bool"),
    Field("stale_flag", "bool"),
    Field("inference_flag", "bool", note="true if any field was inferred, not observed"),
    Field("quality_reason", "string", nullable=True),
)

EVENT_TYPES: dict[str, tuple[Field, ...]] = {
    "trade": IDENTITY + TIME + INSTRUMENT + TRADE + QUALITY,
    "quote": IDENTITY + TIME + INSTRUMENT + QUOTE + QUALITY,
    "option_trade": IDENTITY + TIME + INSTRUMENT + OPTION_INSTRUMENT + TRADE + QUALITY,
    "options_snapshot": IDENTITY + TIME + INSTRUMENT + OPTION_INSTRUMENT
    + OPTIONS_SNAPSHOT + QUALITY,
}

DEDUP_KEY = ("source_id", "feed", "event_id")


def fields_for(event_type: str) -> tuple[Field, ...]:
    if event_type not in EVENT_TYPES:
        raise KeyError(f"unknown event_type {event_type!r}; known: {sorted(EVENT_TYPES)}")
    return EVENT_TYPES[event_type]


# --------------------------------------------------------------------------
# Phases 2-6: validation
# --------------------------------------------------------------------------

def _parse_utc(value: str) -> datetime | None:
    """Accept ISO-8601 with an explicit UTC offset. Naive input is rejected."""
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset().total_seconds() != 0:
        return None
    return parsed


def _check_kind(field: Field, value) -> str | None:
    if field.kind == "bool":
        return None if isinstance(value, bool) else f"{field.name}: expected bool"
    if field.kind == "int":
        # bool is a subclass of int in Python; a flag in a count field is a bug.
        if isinstance(value, bool) or not isinstance(value, int):
            return f"{field.name}: expected int"
        return None
    if field.kind == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"{field.name}: expected number"
        return None
    if field.kind == "string":
        return None if isinstance(value, str) else f"{field.name}: expected string"
    if field.kind == "timestamp":
        if _parse_utc(value) is None:
            return f"{field.name}: expected ISO-8601 UTC timestamp"
        return None
    return f"{field.name}: unknown kind {field.kind}"


def validate_event(
    event: dict,
    event_type: str,
    feed_capabilities: dict | None = None,
) -> list[str]:
    """Return every contract violation. An empty list means the event is valid."""
    caps = feed_capabilities or {}
    spec = fields_for(event_type)
    by_name = {f.name: f for f in spec}
    violations: list[str] = []

    # Phase 2: presence and nulls.
    for field in spec:
        if field.name not in event:
            if field.required:
                violations.append(f"{field.name}: required key absent")
            continue
        if event[field.name] is None and not field.nullable:
            violations.append(f"{field.name}: null not permitted")
    for key in event:
        if key not in by_name:
            violations.append(f"{key}: not in the {event_type} contract")

    # Phase 3: types, enums, ranges.
    for field in spec:
        value = event.get(field.name)
        if value is None:
            continue
        kind_error = _check_kind(field, value)
        if kind_error:
            violations.append(kind_error)
            continue
        if field.enum is not None and value not in field.enum:
            violations.append(f"{field.name}: {value!r} not in {list(field.enum)}")
        if field.minimum is not None and value < field.minimum:
            violations.append(f"{field.name}: below minimum {field.minimum}")
        if field.exclusive_minimum is not None and value <= field.exclusive_minimum:
            violations.append(f"{field.name}: must exceed {field.exclusive_minimum}")

    # Phase 4: cross-field time invariants.
    stamps = {
        name: _parse_utc(event.get(name))
        for name in ("event_ts", "receive_ts", "available_ts", "ingest_ts", "publication_ts")
        if isinstance(event.get(name), str)
    }
    event_ts = stamps.get("event_ts")
    if event_ts is not None:
        for later, label in (("receive_ts", "receive_ts"), ("ingest_ts", "ingest_ts")):
            if stamps.get(later) is not None and stamps[later] < event_ts:
                violations.append(f"{label}: earlier than event_ts")
        if stamps.get("available_ts") is not None and stamps["available_ts"] < event_ts:
            violations.append("available_ts: earlier than event_ts")
    if stamps.get("receive_ts") and stamps.get("ingest_ts"):
        if stamps["ingest_ts"] < stamps["receive_ts"]:
            violations.append("ingest_ts: earlier than receive_ts")
    if stamps.get("publication_ts") and stamps.get("available_ts"):
        if stamps["available_ts"] < stamps["publication_ts"]:
            violations.append("available_ts: earlier than publication_ts")

    # Phase 5: contract rules.
    if event.get("aggressor_side") in ("buyer_initiated", "seller_initiated"):
        if not caps.get("provides_aggressor_side", False) and not event.get("inference_flag"):
            violations.append(
                "aggressor_side: classified on a feed that does not provide it, "
                "but inference_flag is not set"
            )
    if event.get("order_id") is not None and not caps.get("order_level", False):
        violations.append("order_id: feed is not order-level; order identity cannot be asserted")
    if event_type == "options_snapshot" and event.get("measure_kind") is None:
        violations.append("measure_kind: cumulative versus interval must be declared")
    if event_ts is not None and stamps.get("available_ts") is not None:
        delay_s = (stamps["available_ts"] - event_ts).total_seconds()
        if delay_s >= DELAY_THRESHOLD_S and not event.get("delayed_flag"):
            violations.append(
                f"delayed_flag: publication delay is {delay_s:.0f}s but the event is not flagged"
            )

    # Phase 6: dedup key.
    for key in DEDUP_KEY:
        if event.get(key) in (None, ""):
            violations.append(f"{key}: dedup key component missing")

    return violations


# --------------------------------------------------------------------------
# JSON Schema export
# --------------------------------------------------------------------------

_JSON_KINDS = {
    "string": "string",
    "int": "integer",
    "float": "number",
    "bool": "boolean",
    "timestamp": "string",
}


def export_json_schema(event_type: str) -> dict:
    spec = fields_for(event_type)
    properties: dict[str, dict] = {}
    for field in spec:
        json_type = _JSON_KINDS[field.kind]
        schema: dict = {"type": [json_type, "null"] if field.nullable else json_type}
        if field.kind == "timestamp":
            schema["format"] = "date-time"
        if field.enum is not None:
            schema["enum"] = list(field.enum)
        if field.minimum is not None:
            schema["minimum"] = field.minimum
        if field.exclusive_minimum is not None:
            schema["exclusiveMinimum"] = field.exclusive_minimum
        if field.note:
            schema["description"] = field.note
        properties[field.name] = schema
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": f"https://pulse.local/schemas/{event_type}/{SCHEMA_VERSION}.json",
        "title": f"pulse.{event_type}",
        "description": (
            "Generated from schemas/event_contract.py. Do not edit by hand. "
            "Cross-field time and inference rules live in validate_event and are "
            "not expressible here."
        ),
        "type": "object",
        "additionalProperties": False,
        "required": [f.name for f in spec if f.required],
        "properties": properties,
        "x-dedup-key": list(DEDUP_KEY),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Pulse canonical event contract")
    ap.add_argument("--export", metavar="DIR", help="write JSON Schema files to DIR")
    args = ap.parse_args()
    if not args.export:
        for name, spec in EVENT_TYPES.items():
            print(f"{name:18s} {len(spec):3d} fields")
        return
    out = Path(args.export)
    out.mkdir(parents=True, exist_ok=True)
    for event_type in EVENT_TYPES:
        path = out / f"{event_type}.schema.json"
        path.write_text(json.dumps(export_json_schema(event_type), indent=2) + "\n")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
