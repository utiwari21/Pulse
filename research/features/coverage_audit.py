"""
Pulse / M0 / D-01 coverage audit.

Brute-force first pass: deliberately slow and obvious, one file at a time, so
every number in the manifest can be checked by hand against
tests/test_coverage_audit.py before anything faster replaces it.

PLAN
  Phase 1  Calendar. Load the exchange session calendar (session_date, open_ts,
           close_ts). Expected minutes per session come from the calendar only.
           Holidays and half days are NEVER guessed in code -- a wrong holiday
           silently corrupts every expected-vs-observed count downstream.
  Phase 2  Walk. Find raw files under a convention path
           <root>/<source>/<event_type>/<symbol>/<session_date>.{csv,parquet}
           and read each one with no cleaning, no imputation, no sorting fix.
  Phase 3  Per-file audit. Timestamp range, duplicate rate on the dedup key,
           per-field missingness, worst available_ts - event_ts lag.
  Phase 4  Minute classification. Every expected session minute becomes
           observed / zero_activity / missing. Zero trades is NOT missing data
           (D-02). Without a feed status column the rule is positional: a gap
           bracketed by observed minutes means the feed was demonstrably up, so
           it is zero_activity; a gap outside the observed span is missing.
  Phase 5  Aggregate and gate. One manifest row per (source, event_type, symbol,
           session_date), a per-symbol summary, and the >= 95% usable eligible
           symbol-minute gate with every exclusion logged by reason.

Usage:
    python3 research/features/coverage_audit.py \
        --raw-root data/raw \
        --calendar configs/exchange_calendar.csv \
        --out-dir data/manifests \
        --dedup-key source_id,sequence \
        --fields price,quantity,bid_size,ask_size
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

# D-01 gate. Revise only before the final test lock (R-03), never after.
USABLE_MINUTE_GATE = 0.95

RAW_SUFFIXES = (".csv", ".parquet")


# --------------------------------------------------------------------------
# Phase 1: calendar
# --------------------------------------------------------------------------

def load_calendar(path: str | Path) -> pd.DataFrame:
    """Sessions and their boundaries. Indexed by date, UTC timestamps.

    Required columns: session_date, open_ts, close_ts.
    Optional: is_half_day (informational only -- the length comes from the
    open/close timestamps, so a mislabelled half day cannot change a count).
    """
    cal = pd.read_csv(path)
    missing = {"session_date", "open_ts", "close_ts"} - set(cal.columns)
    if missing:
        raise ValueError(f"calendar {path} missing columns: {sorted(missing)}")

    cal["session_date"] = pd.to_datetime(cal["session_date"]).dt.date
    cal["open_ts"] = pd.to_datetime(cal["open_ts"], utc=True)
    cal["close_ts"] = pd.to_datetime(cal["close_ts"], utc=True)
    if (cal["close_ts"] <= cal["open_ts"]).any():
        raise ValueError("calendar has sessions that close at or before open")
    if cal["session_date"].duplicated().any():
        raise ValueError("calendar has duplicate session_date rows")
    return cal.set_index("session_date").sort_index()


def expected_minutes(open_ts: pd.Timestamp, close_ts: pd.Timestamp) -> int:
    """Whole minute bins in [open, close). 09:30-16:00 ET -> 390."""
    return int((close_ts - open_ts).total_seconds() // 60)


# --------------------------------------------------------------------------
# Phase 2: walk and read
# --------------------------------------------------------------------------

def iter_raw_files(raw_root: str | Path):
    """Yield (path, source, event_type, symbol, session_date) by convention."""
    raw_root = Path(raw_root)
    for path in sorted(raw_root.rglob("*")):
        if path.suffix not in RAW_SUFFIXES or not path.is_file():
            continue
        rel = path.relative_to(raw_root).parts
        if len(rel) != 4:
            # Not the expected layout. Report it rather than guessing.
            yield path, None, None, None, None
            continue
        source, event_type, symbol = rel[0], rel[1], rel[2]
        session_date = pd.to_datetime(path.stem).date()
        yield path, source, event_type, symbol, session_date


def read_raw(path: Path) -> pd.DataFrame:
    if path.suffix == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def file_hash(path: Path) -> str:
    """Source file hash for the lineage fields in the event contract (D-01)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Phase 4: minute classification
# --------------------------------------------------------------------------

def classify_minutes(
    event_minutes: list[pd.Timestamp],
    open_ts: pd.Timestamp,
    close_ts: pd.Timestamp,
) -> tuple[int, int, int]:
    """Return (observed, zero_activity, missing) counts over expected minutes.

    Brute force on purpose: build the full minute list, then look each one up.
    """
    observed_set = set(event_minutes)
    in_session = sorted(m for m in observed_set if open_ts <= m < close_ts)
    first_seen = in_session[0] if in_session else None
    last_seen = in_session[-1] if in_session else None

    observed = zero_activity = missing = 0
    minute = open_ts
    while minute < close_ts:
        if minute in observed_set:
            observed += 1
        elif first_seen is not None and first_seen < minute < last_seen:
            # Feed produced events on both sides of this gap, so it was up.
            zero_activity += 1
        else:
            missing += 1
        minute = minute + pd.Timedelta(minutes=1)
    return observed, zero_activity, missing


# --------------------------------------------------------------------------
# Phase 3 + 5: per-file audit and manifest
# --------------------------------------------------------------------------

def audit_file(
    path: Path,
    source: str,
    event_type: str,
    symbol: str,
    session_date,
    calendar: pd.DataFrame,
    dedup_key: list[str],
    fields: list[str],
) -> dict:
    row = {
        "source": source,
        "event_type": event_type,
        "symbol": symbol,
        "session_date": str(session_date),
        "path": str(path),
        "file_sha256": file_hash(path),
        "rows": 0,
        "first_event_ts": None,
        "last_event_ts": None,
        "expected_minutes": 0,
        "observed_minutes": 0,
        "zero_activity_minutes": 0,
        "missing_minutes": 0,
        "usable_fraction": 0.0,
        "duplicate_rate": 0.0,
        "max_availability_lag_s": None,
        "field_missingness": "{}",
        "passes_gate": False,
        "exclusion_reason": "",
    }

    if source is None:
        row["exclusion_reason"] = "unrecognized_path_layout"
        return row

    if session_date not in calendar.index:
        # Could be a holiday, a weekend, or a calendar that is too short.
        row["exclusion_reason"] = "date_not_an_eligible_session"
        return row

    open_ts = calendar.loc[session_date, "open_ts"]
    close_ts = calendar.loc[session_date, "close_ts"]
    row["expected_minutes"] = expected_minutes(open_ts, close_ts)

    df = read_raw(path)
    row["rows"] = len(df)
    if "event_ts" not in df.columns:
        row["exclusion_reason"] = "missing_event_ts_column"
        return row
    if len(df) == 0:
        row["missing_minutes"] = row["expected_minutes"]
        row["exclusion_reason"] = "empty_file"
        return row

    event_ts = pd.to_datetime(df["event_ts"], utc=True)
    row["first_event_ts"] = str(event_ts.min())
    row["last_event_ts"] = str(event_ts.max())

    # Duplicates on the stable dedup key (event contract, section 03).
    usable_key = [c for c in dedup_key if c in df.columns]
    if usable_key:
        row["duplicate_rate"] = float(df.duplicated(subset=usable_key).mean())
    else:
        row["duplicate_rate"] = float("nan")

    # Availability lag: how late the data was actually publishable.
    if "available_ts" in df.columns:
        available_ts = pd.to_datetime(df["available_ts"], utc=True)
        lag_s = (available_ts - event_ts).dt.total_seconds()
        row["max_availability_lag_s"] = float(lag_s.max())

    # Per-field missingness. Null is null; it is never read as zero (D-02).
    missingness = {}
    for field in fields:
        if field in df.columns:
            missingness[field] = round(float(df[field].isna().mean()), 6)
        else:
            missingness[field] = "column_absent"
    row["field_missingness"] = json.dumps(missingness, sort_keys=True)

    minutes = event_ts.dt.floor("min").tolist()
    observed, zero_activity, missing = classify_minutes(minutes, open_ts, close_ts)
    row["observed_minutes"] = observed
    row["zero_activity_minutes"] = zero_activity
    row["missing_minutes"] = missing
    row["usable_fraction"] = round(
        (observed + zero_activity) / row["expected_minutes"], 6
    )

    row["passes_gate"] = row["usable_fraction"] >= USABLE_MINUTE_GATE
    if not row["passes_gate"]:
        row["exclusion_reason"] = "below_usable_minute_gate"
    return row


def build_manifest(
    raw_root: str | Path,
    calendar_path: str | Path,
    dedup_key: list[str],
    fields: list[str],
) -> pd.DataFrame:
    calendar = load_calendar(calendar_path)
    rows = [
        audit_file(p, src, et, sym, d, calendar, dedup_key, fields)
        for p, src, et, sym, d in iter_raw_files(raw_root)
    ]
    if not rows:
        return pd.DataFrame(columns=["source", "event_type", "symbol", "session_date"])
    return pd.DataFrame(rows).sort_values(
        ["source", "event_type", "symbol", "session_date"]
    ).reset_index(drop=True)


def summarize(manifest: pd.DataFrame, calendar_path: str | Path) -> pd.DataFrame:
    """Expected vs observed sessions per (source, event_type, symbol).

    Expected sessions are counted over the calendar span the symbol actually
    covers, so an absent tail is reported as missing sessions rather than
    quietly shortening the history.
    """
    calendar = load_calendar(calendar_path)
    sessions = pd.Series(sorted(calendar.index))
    out = []
    for (source, event_type, symbol), grp in manifest.groupby(
        ["source", "event_type", "symbol"], dropna=False
    ):
        dates = pd.to_datetime(grp["session_date"], errors="coerce").dt.date.dropna()
        if len(dates) == 0:
            continue
        span = sessions[(sessions >= dates.min()) & (sessions <= dates.max())]
        out.append(
            {
                "source": source,
                "event_type": event_type,
                "symbol": symbol,
                "first_session": str(dates.min()),
                "last_session": str(dates.max()),
                "expected_sessions_in_span": int(len(span)),
                "observed_sessions": int(grp["session_date"].nunique()),
                "sessions_passing_gate": int(grp["passes_gate"].sum()),
                "mean_usable_fraction": round(float(grp["usable_fraction"].mean()), 6),
            }
        )
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pulse D-01 coverage audit")
    ap.add_argument("--raw-root", required=True)
    ap.add_argument("--calendar", required=True)
    ap.add_argument("--out-dir", default="data/manifests")
    ap.add_argument("--dedup-key", default="source_id,sequence")
    ap.add_argument("--fields", default="")
    args = ap.parse_args()

    dedup_key = [c for c in args.dedup_key.split(",") if c]
    fields = [c for c in args.fields.split(",") if c]

    manifest = build_manifest(args.raw_root, args.calendar, dedup_key, fields)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out_dir / "coverage_manifest.csv", index=False)

    summary = summarize(manifest, args.calendar)
    summary.to_csv(out_dir / "coverage_summary.csv", index=False)

    excluded = manifest[manifest["exclusion_reason"] != ""]
    excluded.to_csv(out_dir / "coverage_exclusions.csv", index=False)

    print(f"files audited        : {len(manifest)}")
    print(f"passing D-01 gate    : {int(manifest['passes_gate'].sum())}")
    print(f"excluded             : {len(excluded)}")
    if len(excluded):
        print(excluded["exclusion_reason"].value_counts().to_string())
    print(f"\nwrote {out_dir}/coverage_manifest.csv, coverage_summary.csv, "
          f"coverage_exclusions.csv")


if __name__ == "__main__":
    main()
