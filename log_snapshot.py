"""Appends comparison_snapshot.csv to data/history_snapshots.csv with a UTC timestamp."""
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SNAPSHOT = Path("comparison_snapshot.csv")
HISTORY = Path("data/history_snapshots.csv")

if not SNAPSHOT.exists():
    raise SystemExit("comparison_snapshot.csv was not produced this run")

df = pd.read_csv(SNAPSHOT)
df.insert(0, "run_time_utc", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))
HISTORY.parent.mkdir(exist_ok=True)
df.to_csv(HISTORY, mode="a", header=not HISTORY.exists(), index=False)
print(f"Saved {len(df)} rows to {HISTORY}")
