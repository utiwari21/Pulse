"""
Pulse / M1 / label builder (PRD R-05).

Produces the supervised target: a 15-minute forward return, its direction class
about a pre-registered band, and the reference prices both ends were taken from.
A row with no valid reference price gets no target and an explicit exclusion
reason -- never a zero, never a carried-forward price.

Brute-force pass: for every decision minute, scan backwards through quotes and
trades one row at a time. O(minutes x rows) and obviously correct; a
merge_asof version replaces it only once these fixtures pin the semantics.

PLAN
  Phase 1  Reference price at a timestamp. Prefer the midpoint of a valid,
           fresh two-sided quote; else the last eligible trade, flagged as a
           different reference type. As-of integrity: a row is visible only
           when both its event_ts and available_ts are <= the as-of time, so a
           late-published quote cannot leak backwards (D-03).
  Phase 2  Freshness. A quote older than quote_ttl_s, or a trade older than
           trade_ttl_s, is not forward-filled into the present. It falls
           through to the next source, then to no label at all.
  Phase 3  Eligibility of the window. Decision minute inside the session, exit
           strictly inside the session close, and no halt covering either
           endpoint.
  Phase 4  Same definition at both ends. R-05 requires one price definition
           across the window, so a midpoint at t paired with a trade print at
           t+15 is excluded rather than silently mixed.
  Phase 5  Label. r = (P_target - P_t) / P_t; UP when r > delta, DOWN when
           r < -delta, FLAT otherwise. raw_sign is recorded separately so sign
           accuracy and exact-zero handling can be reported without reusing the
           banded class.

Usage:
    python3 research/features/label_builder.py \
        --quotes data/raw/quotes.csv --trades data/raw/trades.csv \
        --halts data/raw/halts.csv \
        --calendar configs/exchange_calendar.csv \
        --spec configs/label_spec.yaml \
        --securities SEC-AAPL,SEC-MSFT \
        --out data/manifests/labels.csv
"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

# Reference type names. A label is only valid when both ends agree.
MIDPOINT = "midpoint"
TRADE = "trade"


# Every exclusion reason build_label can emit. configs/label_spec.yaml lists
# the same set; tests/test_label_spec.py asserts they stay in step.
EXCLUSION_REASONS = (
    "decision_outside_session",
    "exit_crosses_session_close",
    "halted_at_decision",
    "halted_at_target",
    "decision_no_reference_price",
    "target_no_reference_price",
    "reference_type_mismatch",
)

SPEC_KEYS = ("horizon_minutes", "delta_bps", "quote_ttl_s", "trade_ttl_s")


@dataclass(frozen=True)
class LabelSpec:
    """Pre-registered label parameters, loaded from configs/label_spec.yaml.

    No defaults: a spec must state every value, so a missing key fails loudly
    instead of silently falling back to something the pre-registration never
    claimed. Changing any value after the final test lock invalidates the test
    (R-03), which is why source_sha256 is stamped onto every label row.
    """

    horizon_minutes: int
    delta_bps: float
    quote_ttl_s: float
    trade_ttl_s: float
    source_sha256: str | None = None

    @property
    def delta(self) -> float:
        return self.delta_bps / 10_000.0

    @classmethod
    def from_yaml(cls, path: str | Path) -> LabelSpec:
        raw = Path(path).read_bytes()
        loaded = yaml.safe_load(raw) or {}
        missing = [k for k in SPEC_KEYS if k not in loaded]
        if missing:
            raise ValueError(f"{path} is missing pre-registered keys: {missing}")
        return cls(
            horizon_minutes=int(loaded["horizon_minutes"]),
            delta_bps=float(loaded["delta_bps"]),
            quote_ttl_s=float(loaded["quote_ttl_s"]),
            trade_ttl_s=float(loaded["trade_ttl_s"]),
            source_sha256=hashlib.sha256(raw).hexdigest(),
        )


# --------------------------------------------------------------------------
# Phases 1-2: reference price
# --------------------------------------------------------------------------

def _visible_rows(df: pd.DataFrame, security_id: str, as_of: pd.Timestamp) -> pd.DataFrame:
    """Rows this security had actually published by as_of, latest last."""
    if df is None or len(df) == 0:
        return df if df is not None else pd.DataFrame()
    mask = (
        (df["security_id"] == security_id)
        & (df["event_ts"] <= as_of)
        & (df["available_ts"] <= as_of)
    )
    return df[mask].sort_values("event_ts")


def _quote_is_valid(row) -> bool:
    """Two-sided, positive, and not crossed. A locked market (bid == ask) is
    valid; a crossed one (bid > ask) is a feed artifact, not a price."""
    bid, ask = row["bid_price"], row["ask_price"]
    if pd.isna(bid) or pd.isna(ask):
        return False
    if bid <= 0 or ask <= 0:
        return False
    return bid <= ask


def reference_price(
    quotes: pd.DataFrame,
    trades: pd.DataFrame,
    security_id: str,
    as_of: pd.Timestamp,
    spec: LabelSpec,
) -> tuple[float | None, str | None, str]:
    """Return (price, reference_type, reason). Price is None when no eligible
    observation exists, and reason always explains the outcome."""
    visible_quotes = _visible_rows(quotes, security_id, as_of)
    for _, row in visible_quotes.iloc[::-1].iterrows():
        age_s = (as_of - row["event_ts"]).total_seconds()
        if age_s > spec.quote_ttl_s:
            break  # Older rows are older still; stop scanning.
        if _quote_is_valid(row):
            return (row["bid_price"] + row["ask_price"]) / 2.0, MIDPOINT, "ok"
        # Invalid but fresh: keep scanning back within the TTL.

    visible_trades = _visible_rows(trades, security_id, as_of)
    for _, row in visible_trades.iloc[::-1].iterrows():
        age_s = (as_of - row["event_ts"]).total_seconds()
        if age_s > spec.trade_ttl_s:
            break
        price = row["price"]
        if not pd.isna(price) and price > 0:
            return float(price), TRADE, "quote_unavailable_fell_back_to_trade"

    return None, None, "no_reference_price"


# --------------------------------------------------------------------------
# Phase 3: window eligibility
# --------------------------------------------------------------------------

def _is_halted(halts: pd.DataFrame, security_id: str, ts: pd.Timestamp) -> bool:
    """A halt covers [start_ts, end_ts). Reference prices inside one are not
    tradeable observations and are excluded rather than used."""
    if halts is None or len(halts) == 0:
        return False
    mask = (
        (halts["security_id"] == security_id)
        & (halts["start_ts"] <= ts)
        & (halts["end_ts"] > ts)
    )
    return bool(mask.any())


def decision_minutes(
    open_ts: pd.Timestamp, close_ts: pd.Timestamp, horizon_minutes: int
) -> list[pd.Timestamp]:
    """Every minute whose exit lands strictly inside the session.

    Minute bins are half-open [open, close), matching coverage_audit, so a
    390-minute session with a 15-minute horizon yields 375 decision minutes.
    """
    out = []
    minute = open_ts
    horizon = pd.Timedelta(minutes=horizon_minutes)
    while minute + horizon < close_ts:
        out.append(minute)
        minute = minute + pd.Timedelta(minutes=1)
    return out


# --------------------------------------------------------------------------
# Phases 4-5: one label
# --------------------------------------------------------------------------

def build_label(
    quotes: pd.DataFrame,
    trades: pd.DataFrame,
    halts: pd.DataFrame,
    security_id: str,
    decision_ts: pd.Timestamp,
    open_ts: pd.Timestamp,
    close_ts: pd.Timestamp,
    spec: LabelSpec,
) -> dict:
    target_ts = decision_ts + pd.Timedelta(minutes=spec.horizon_minutes)
    row = {
        "security_id": security_id,
        "decision_ts": decision_ts,
        "target_ts": target_ts,
        "p_t": None,
        "p_t_reference_type": None,
        "p_target": None,
        "p_target_reference_type": None,
        "r": None,
        "direction": None,
        "raw_sign": None,
        "horizon_minutes": spec.horizon_minutes,
        "delta_bps": spec.delta_bps,
        "spec_sha256": spec.source_sha256,
        "eligible": False,
        "exclusion_reason": "",
    }

    # Phase 3.
    if decision_ts < open_ts or decision_ts >= close_ts:
        row["exclusion_reason"] = "decision_outside_session"
        return row
    if target_ts >= close_ts:
        row["exclusion_reason"] = "exit_crosses_session_close"
        return row
    if _is_halted(halts, security_id, decision_ts):
        row["exclusion_reason"] = "halted_at_decision"
        return row
    if _is_halted(halts, security_id, target_ts):
        row["exclusion_reason"] = "halted_at_target"
        return row

    # Phases 1-2, both ends.
    p_t, type_t, reason_t = reference_price(quotes, trades, security_id, decision_ts, spec)
    p_target, type_target, reason_target = reference_price(
        quotes, trades, security_id, target_ts, spec
    )
    row["p_t"], row["p_t_reference_type"] = p_t, type_t
    row["p_target"], row["p_target_reference_type"] = p_target, type_target

    if p_t is None:
        row["exclusion_reason"] = f"decision_{reason_t}"
        return row
    if p_target is None:
        row["exclusion_reason"] = f"target_{reason_target}"
        return row

    # Phase 4.
    if type_t != type_target:
        row["exclusion_reason"] = "reference_type_mismatch"
        return row

    # Phase 5.
    r = (p_target - p_t) / p_t
    row["r"] = r
    row["raw_sign"] = 0 if r == 0 else (1 if r > 0 else -1)
    if r > spec.delta:
        row["direction"] = "UP"
    elif r < -spec.delta:
        row["direction"] = "DOWN"
    else:
        row["direction"] = "FLAT"
    row["eligible"] = True
    return row


def build_labels(
    quotes: pd.DataFrame,
    trades: pd.DataFrame,
    halts: pd.DataFrame,
    calendar: pd.DataFrame,
    securities: list[str],
    spec: LabelSpec,
) -> pd.DataFrame:
    """Every decision minute for every security across every calendar session."""
    rows = []
    for session_date, session in calendar.iterrows():
        open_ts, close_ts = session["open_ts"], session["close_ts"]
        for minute in decision_minutes(open_ts, close_ts, spec.horizon_minutes):
            for security_id in securities:
                row = build_label(
                    quotes, trades, halts, security_id, minute, open_ts, close_ts, spec
                )
                row["session_date"] = str(session_date)
                rows.append(row)
    return pd.DataFrame(rows)


def expected_price(p_t: float, expected_return: float) -> float:
    """R-05: forecast exit price. Not a guaranteed executable fill."""
    return p_t * (1.0 + expected_return)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _read(path: str | None, ts_columns: tuple[str, ...]) -> pd.DataFrame:
    if not path:
        return pd.DataFrame()
    df = pd.read_csv(path) if path.endswith(".csv") else pd.read_parquet(path)
    for col in ts_columns:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], utc=True)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="Pulse R-05 label builder")
    ap.add_argument("--quotes", required=True)
    ap.add_argument("--trades", required=True)
    ap.add_argument("--halts")
    ap.add_argument("--calendar", required=True)
    ap.add_argument("--securities", required=True, help="comma-separated security_id list")
    ap.add_argument("--spec", required=True, help="path to configs/label_spec.yaml")
    ap.add_argument("--out", default="data/manifests/labels.csv")
    args = ap.parse_args()

    from research.features.coverage_audit import load_calendar

    spec = LabelSpec.from_yaml(args.spec)
    labels = build_labels(
        _read(args.quotes, ("event_ts", "available_ts")),
        _read(args.trades, ("event_ts", "available_ts")),
        _read(args.halts, ("start_ts", "end_ts")),
        load_calendar(args.calendar),
        [s for s in args.securities.split(",") if s],
        spec,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    labels.to_csv(args.out, index=False)

    eligible = labels[labels["eligible"]]
    print(f"decision minutes : {len(labels)}")
    print(f"labelled         : {len(eligible)}")
    if len(eligible):
        print(eligible["direction"].value_counts().to_string())
    excluded = labels[~labels["eligible"]]
    if len(excluded):
        print("\nexclusions:")
        print(excluded["exclusion_reason"].value_counts().to_string())
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
