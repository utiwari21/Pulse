"""Write configs/exchange_calendar.csv from an authoritative exchange calendar.

Holiday and half-day dates are never hardcoded from memory here. Run on a
machine with network access:

    pip install pandas_market_calendars
    python3 scripts/build_calendar.py --start 2021-11-27 --end 2026-11-26
"""
import argparse
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--start", required=True)
ap.add_argument("--end", required=True)
ap.add_argument("--exchange", default="XNYS")
ap.add_argument("--out", default="configs/exchange_calendar.csv")
args = ap.parse_args()

import pandas_market_calendars as mcal  # fails loudly if absent, by design

sched = mcal.get_calendar(args.exchange).schedule(start_date=args.start, end_date=args.end)
out = pd.DataFrame({
    "session_date": sched.index.date,
    "open_ts": sched["market_open"].dt.tz_convert("UTC"),
    "close_ts": sched["market_close"].dt.tz_convert("UTC"),
})
full = (out["close_ts"] - out["open_ts"]).dt.total_seconds().max()
out["is_half_day"] = (out["close_ts"] - out["open_ts"]).dt.total_seconds() < full
out.to_csv(args.out, index=False)
print(f"{len(out)} sessions -> {args.out}; {int(out['is_half_day'].sum())} half days")
