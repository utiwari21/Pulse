"""Hand-calculated fixtures for the D-01 coverage audit (S-04 test category).

Every expected number below is worked out by hand in the comment above it.
Run with pytest, or directly:  python3 tests/test_coverage_audit.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.features.coverage_audit import (  # noqa: E402
    build_manifest,
    classify_minutes,
    expected_minutes,
    load_calendar,
    summarize,
)

# 2026-11-23 is a full session, 2026-11-27 a half day in this fixture calendar.
CALENDAR_CSV = """session_date,open_ts,close_ts,is_half_day
2026-11-23,2026-11-23T14:30:00Z,2026-11-23T21:00:00Z,false
2026-11-24,2026-11-24T14:30:00Z,2026-11-24T21:00:00Z,false
2026-11-27,2026-11-27T14:30:00Z,2026-11-27T18:00:00Z,true
"""


def write_fixture_tree(root: Path) -> None:
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "configs" / "exchange_calendar.csv").write_text(CALENDAR_CSV)

    trades = root / "data" / "raw" / "alpaca" / "trade" / "AAPL"
    trades.mkdir(parents=True, exist_ok=True)

    # Full session 14:30-21:00Z = 390 expected minutes.
    # One trade in each of the first 380 minutes, then nothing for 10 minutes
    # to the close. Observed = 380. The 10-minute tail sits after the last
    # observed minute, so it is MISSING, not zero-activity: 380/390 = 0.974359,
    # which is above the 0.95 gate.
    rows = []
    start = pd.Timestamp("2026-11-23T14:30:00Z")
    for i in range(380):
        ts = start + pd.Timedelta(minutes=i)
        rows.append(
            {
                "event_ts": ts.isoformat(),
                "available_ts": (ts + pd.Timedelta(seconds=2)).isoformat(),
                "source_id": "alpaca",
                "sequence": i,
                "price": 100.0 + i * 0.01,
                "quantity": 100,
            }
        )
    pd.DataFrame(rows).to_csv(trades / "2026-11-23.csv", index=False)

    # Half day 14:30-18:00Z = 210 expected minutes.
    # Events at minute 0 and minute 209 only. Observed = 2, the 208 minutes
    # between them are bracketed by observed minutes so they count as
    # zero_activity: usable = (2 + 208) / 210 = 1.0, passes the gate.
    # One row is an exact duplicate on (source_id, sequence): 1/3 = 0.333333.
    half = [
        {"event_ts": "2026-11-27T14:30:00Z", "available_ts": "2026-11-27T14:30:01Z",
         "source_id": "alpaca", "sequence": 1, "price": 101.0, "quantity": 50},
        {"event_ts": "2026-11-27T14:30:00Z", "available_ts": "2026-11-27T14:30:01Z",
         "source_id": "alpaca", "sequence": 1, "price": 101.0, "quantity": 50},
        {"event_ts": "2026-11-27T17:59:00Z", "available_ts": "2026-11-27T18:14:00Z",
         "source_id": "alpaca", "sequence": 2, "price": 101.5, "quantity": None},
    ]
    pd.DataFrame(half).to_csv(trades / "2026-11-27.csv", index=False)

    # A session that is not in the calendar at all (Thanksgiving holiday here).
    pd.DataFrame(
        [{"event_ts": "2026-11-26T14:30:00Z", "source_id": "alpaca",
          "sequence": 1, "price": 1.0, "quantity": 1}]
    ).to_csv(trades / "2026-11-26.csv", index=False)


def test_expected_minutes_full_and_half_session():
    # 14:30Z -> 21:00Z is 6h30m = 390 minutes. 14:30Z -> 18:00Z is 210.
    cal = load_calendar_from_string()
    full = cal.loc[pd.Timestamp("2026-11-23").date()]
    half = cal.loc[pd.Timestamp("2026-11-27").date()]
    assert expected_minutes(full["open_ts"], full["close_ts"]) == 390
    assert expected_minutes(half["open_ts"], half["close_ts"]) == 210


def test_classify_minutes_distinguishes_zero_activity_from_missing():
    open_ts = pd.Timestamp("2026-11-23T14:30:00Z")
    close_ts = pd.Timestamp("2026-11-23T14:40:00Z")  # 10 expected minutes
    # Events at minutes 0, 4 and 9. Observed = 3. Minutes 1-3 and 5-8 are
    # bracketed, so zero_activity = 7. Nothing falls outside: missing = 0.
    minutes = [open_ts, open_ts + pd.Timedelta(minutes=4), open_ts + pd.Timedelta(minutes=9)]
    assert classify_minutes(minutes, open_ts, close_ts) == (3, 7, 0)

    # Events only at minutes 0 and 1: observed = 2, zero_activity = 0 (nothing
    # is bracketed), missing = 8.
    minutes = [open_ts, open_ts + pd.Timedelta(minutes=1)]
    assert classify_minutes(minutes, open_ts, close_ts) == (2, 0, 8)

    # Empty session: all 10 minutes are missing, none are zero-activity.
    assert classify_minutes([], open_ts, close_ts) == (0, 0, 10)


def test_manifest_matches_hand_calculation():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_fixture_tree(root)
        manifest = build_manifest(
            root / "data" / "raw",
            root / "configs" / "exchange_calendar.csv",
            dedup_key=["source_id", "sequence"],
            fields=["price", "quantity", "bid_size"],
        )
        assert len(manifest) == 3

        full = manifest[manifest["session_date"] == "2026-11-23"].iloc[0]
        assert full["expected_minutes"] == 390
        assert full["observed_minutes"] == 380
        assert full["zero_activity_minutes"] == 0
        assert full["missing_minutes"] == 10
        assert full["usable_fraction"] == round(380 / 390, 6)
        assert bool(full["passes_gate"]) is True
        assert full["duplicate_rate"] == 0.0
        assert full["max_availability_lag_s"] == 2.0

        half = manifest[manifest["session_date"] == "2026-11-27"].iloc[0]
        assert half["expected_minutes"] == 210
        assert half["observed_minutes"] == 2
        assert half["zero_activity_minutes"] == 208
        assert half["missing_minutes"] == 0
        assert half["usable_fraction"] == 1.0
        assert round(half["duplicate_rate"], 6) == round(1 / 3, 6)
        # The 15-minute publication delay on the last row must surface here.
        assert half["max_availability_lag_s"] == 900.0
        # quantity is null in 1 of 3 rows; bid_size has no column at all.
        assert '"quantity": 0.333333' in half["field_missingness"]
        assert '"bid_size": "column_absent"' in half["field_missingness"]

        holiday = manifest[manifest["session_date"] == "2026-11-26"].iloc[0]
        assert holiday["exclusion_reason"] == "date_not_an_eligible_session"
        assert bool(holiday["passes_gate"]) is False

        summary = summarize(manifest, root / "configs" / "exchange_calendar.csv")
        assert len(summary) == 1
        s = summary.iloc[0]
        # Calendar sessions between 2026-11-23 and 2026-11-27 inclusive: the
        # 23rd, 24th and 27th = 3 expected, 3 files observed, 2 pass the gate.
        assert s["expected_sessions_in_span"] == 3
        assert s["observed_sessions"] == 3
        assert s["sessions_passing_gate"] == 2


def load_calendar_from_string() -> pd.DataFrame:
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "cal.csv"
        p.write_text(CALENDAR_CSV)
        return load_calendar(p)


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
