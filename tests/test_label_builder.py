"""Fixtures for the R-05 label builder.

Session used throughout: 2026-11-23, 14:30Z open, 21:00Z close (390 minutes).
Spec: 15-minute horizon, delta = 10 bps, quote TTL 60s, trade TTL 300s.
Every expected number is worked out in the comment above the assertion.

Run with pytest, or directly:  python3 tests/test_label_builder.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.features.label_builder import (  # noqa: E402
    MIDPOINT,
    TRADE,
    LabelSpec,
    build_label,
    decision_minutes,
    expected_price,
    reference_price,
)

OPEN_TS = pd.Timestamp("2026-11-23T14:30:00Z")
CLOSE_TS = pd.Timestamp("2026-11-23T21:00:00Z")
SPEC = LabelSpec(horizon_minutes=15, delta_bps=10.0, quote_ttl_s=60.0, trade_ttl_s=300.0)
SEC = "SEC-AAPL"


def quotes(rows: list[tuple]) -> pd.DataFrame:
    """rows: (event_ts, bid, ask) or (event_ts, bid, ask, available_ts)."""
    out = []
    for row in rows:
        event_ts = pd.Timestamp(row[0])
        available_ts = pd.Timestamp(row[3]) if len(row) > 3 else event_ts
        out.append(
            {
                "security_id": SEC,
                "event_ts": event_ts,
                "available_ts": available_ts,
                "bid_price": row[1],
                "ask_price": row[2],
            }
        )
    return pd.DataFrame(out)


def trades(rows: list[tuple]) -> pd.DataFrame:
    out = [
        {
            "security_id": SEC,
            "event_ts": pd.Timestamp(r[0]),
            "available_ts": pd.Timestamp(r[2]) if len(r) > 2 else pd.Timestamp(r[0]),
            "price": r[1],
        }
        for r in rows
    ]
    return pd.DataFrame(out)


EMPTY_HALTS = pd.DataFrame(columns=["security_id", "start_ts", "end_ts"])


def label(q, t, decision="2026-11-23T14:30:00Z", halts=EMPTY_HALTS, spec=SPEC) -> dict:
    return build_label(
        q, t, halts, SEC, pd.Timestamp(decision), OPEN_TS, CLOSE_TS, spec
    )


# --------------------------------------------------------------------------
# Decision grid
# --------------------------------------------------------------------------

def test_decision_grid_excludes_minutes_whose_exit_leaves_the_session():
    # 390-minute session, 15-minute horizon: 375 decision minutes, the last at
    # 20:44 with its exit at 20:59, strictly inside the 21:00 close.
    grid = decision_minutes(OPEN_TS, CLOSE_TS, 15)
    assert len(grid) == 375
    assert grid[0] == OPEN_TS
    assert grid[-1] == pd.Timestamp("2026-11-23T20:44:00Z")


# --------------------------------------------------------------------------
# Phase 1-2: reference price
# --------------------------------------------------------------------------

def test_midpoint_is_preferred_over_a_trade_print():
    # bid 99.98 / ask 100.02 -> midpoint 100.00, even with a trade available.
    q = quotes([("2026-11-23T14:30:00Z", 99.98, 100.02)])
    t = trades([("2026-11-23T14:29:59Z", 123.45)])
    price, ref_type, reason = reference_price(q, t, SEC, OPEN_TS, SPEC)
    assert (price, ref_type, reason) == (100.00, MIDPOINT, "ok")


def test_crossed_quote_falls_back_to_the_last_trade_and_is_labelled_as_such():
    # bid 100.10 > ask 100.00 is a feed artifact, not a price.
    q = quotes([("2026-11-23T14:30:00Z", 100.10, 100.00)])
    t = trades([("2026-11-23T14:29:58Z", 100.00)])
    price, ref_type, reason = reference_price(q, t, SEC, OPEN_TS, SPEC)
    assert price == 100.00
    assert ref_type == TRADE
    assert reason == "quote_unavailable_fell_back_to_trade"


def test_locked_quote_is_valid():
    # bid == ask is a locked market, not a crossed one: midpoint 100.00.
    q = quotes([("2026-11-23T14:30:00Z", 100.00, 100.00)])
    price, ref_type, _ = reference_price(q, pd.DataFrame(), SEC, OPEN_TS, SPEC)
    assert (price, ref_type) == (100.00, MIDPOINT)


def test_one_sided_quote_is_not_a_midpoint():
    q = quotes([("2026-11-23T14:30:00Z", 99.98, None)])
    t = trades([("2026-11-23T14:29:00Z", 99.99)])
    _, ref_type, _ = reference_price(q, t, SEC, OPEN_TS, SPEC)
    assert ref_type == TRADE


def test_stale_quote_and_stale_trade_yield_no_price():
    # Quote is 120s old against a 60s TTL; trade is 600s old against 300s.
    # Neither is forward-filled, so there is no label rather than a stale one.
    q = quotes([("2026-11-23T14:28:00Z", 99.98, 100.02)])
    t = trades([("2026-11-23T14:20:00Z", 99.99)])
    price, ref_type, reason = reference_price(q, t, SEC, OPEN_TS, SPEC)
    assert price is None and ref_type is None
    assert reason == "no_reference_price"


def test_late_published_quote_cannot_leak_backwards():
    # The 14:29:50 quote was not available until 14:30:30, so at 14:30 the
    # only visible quote is the 14:29:40 one: midpoint 100.00, not 200.00.
    q = quotes(
        [
            ("2026-11-23T14:29:40Z", 99.98, 100.02),
            ("2026-11-23T14:29:50Z", 199.98, 200.02, "2026-11-23T14:30:30Z"),
        ]
    )
    price, ref_type, _ = reference_price(q, pd.DataFrame(), SEC, OPEN_TS, SPEC)
    assert (price, ref_type) == (100.00, MIDPOINT)


# --------------------------------------------------------------------------
# Phase 5: the label itself
# --------------------------------------------------------------------------

def test_up_down_and_flat_against_the_pre_registered_band():
    # 100.00 -> 100.20 is +20 bps, above the 10 bps band: UP.
    up = label(
        quotes([("2026-11-23T14:30:00Z", 99.98, 100.02),
                ("2026-11-23T14:45:00Z", 100.18, 100.22)]),
        pd.DataFrame(),
    )
    assert up["eligible"] is True
    assert up["p_t"] == 100.00 and up["p_target"] == 100.20
    assert round(up["r"], 10) == 0.002
    assert up["direction"] == "UP" and up["raw_sign"] == 1

    # 100.00 -> 100.05 is +5 bps, inside the band: FLAT but sign still +1.
    flat = label(
        quotes([("2026-11-23T14:30:00Z", 99.98, 100.02),
                ("2026-11-23T14:45:00Z", 100.03, 100.07)]),
        pd.DataFrame(),
    )
    assert flat["direction"] == "FLAT" and flat["raw_sign"] == 1

    # 100.00 -> 99.75 is -25 bps: DOWN.
    down = label(
        quotes([("2026-11-23T14:30:00Z", 99.98, 100.02),
                ("2026-11-23T14:45:00Z", 99.73, 99.77)]),
        pd.DataFrame(),
    )
    assert down["direction"] == "DOWN" and down["raw_sign"] == -1


def test_exactly_zero_return_is_flat_with_sign_zero():
    # Identical midpoints: r == 0 exactly. Sign is 0, not +1, so exact-zero
    # handling can be reported separately from the banded class.
    row = label(
        quotes([("2026-11-23T14:30:00Z", 99.98, 100.02),
                ("2026-11-23T14:45:00Z", 99.98, 100.02)]),
        pd.DataFrame(),
    )
    assert row["r"] == 0.0
    assert row["direction"] == "FLAT" and row["raw_sign"] == 0


def test_band_edge_is_flat_not_up():
    # Exactly +10 bps: 100.00 -> 100.10. UP requires r > delta, so this is FLAT.
    row = label(
        quotes([("2026-11-23T14:30:00Z", 99.98, 100.02),
                ("2026-11-23T14:45:00Z", 100.08, 100.12)]),
        pd.DataFrame(),
    )
    assert round(row["r"], 10) == 0.001
    assert row["direction"] == "FLAT"


# --------------------------------------------------------------------------
# Phases 3-4: exclusions
# --------------------------------------------------------------------------

def test_mixed_reference_definitions_are_excluded_not_blended():
    # Midpoint at t, trade print at t+15: R-05 requires one definition across
    # the window, so no label is emitted even though both prices exist.
    q = quotes([("2026-11-23T14:30:00Z", 99.98, 100.02)])
    t = trades([("2026-11-23T14:44:59Z", 100.20)])
    row = label(q, t)
    assert row["p_t_reference_type"] == MIDPOINT
    assert row["p_target_reference_type"] == TRADE
    assert row["eligible"] is False
    assert row["exclusion_reason"] == "reference_type_mismatch"


def test_missing_target_price_excludes_the_row_rather_than_filling_it():
    row = label(quotes([("2026-11-23T14:30:00Z", 99.98, 100.02)]), pd.DataFrame())
    assert row["p_t"] == 100.00
    assert row["p_target"] is None
    assert row["exclusion_reason"] == "target_no_reference_price"


def test_halt_at_either_endpoint_excludes_the_row():
    halts = pd.DataFrame(
        [{"security_id": SEC,
          "start_ts": pd.Timestamp("2026-11-23T14:44:00Z"),
          "end_ts": pd.Timestamp("2026-11-23T14:46:00Z")}]
    )
    q = quotes([("2026-11-23T14:30:00Z", 99.98, 100.02),
                ("2026-11-23T14:45:00Z", 100.18, 100.22)])
    assert label(q, pd.DataFrame(), halts=halts)["exclusion_reason"] == "halted_at_target"

    halts_at_t = pd.DataFrame(
        [{"security_id": SEC,
          "start_ts": pd.Timestamp("2026-11-23T14:29:00Z"),
          "end_ts": pd.Timestamp("2026-11-23T14:31:00Z")}]
    )
    row = label(q, pd.DataFrame(), halts=halts_at_t)
    assert row["exclusion_reason"] == "halted_at_decision"


def test_exit_crossing_session_close_is_excluded():
    # Decision at 20:50 would exit at 21:05, past the 21:00 close.
    row = label(pd.DataFrame(), pd.DataFrame(), decision="2026-11-23T20:50:00Z")
    assert row["exclusion_reason"] == "exit_crosses_session_close"


def test_decision_outside_the_session_is_excluded():
    row = label(pd.DataFrame(), pd.DataFrame(), decision="2026-11-23T13:00:00Z")
    assert row["exclusion_reason"] == "decision_outside_session"


def test_expected_price_round_trips_a_forecast_return():
    # 100.00 with a forecast of +20 bps -> 100.02.
    assert round(expected_price(100.00, 0.0002), 6) == 100.02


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
