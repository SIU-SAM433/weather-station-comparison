"""
Compare data from the bcentre page (Site 1) with two ThingSpeak channels:
  - 3612534  Wind_Building_A    (wind speed/avg/gust, direction, rain, rain rate)
  - 3608020  Weather_Building_A (temp, humidity, pressure, dew point, wind chill,
                                 heat index, solar radiation, UV)

Install:  pip install requests pandas matplotlib lxml
Run:      python compare_weather.py
"""
import re
from io import StringIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

# ----------------------------- CONFIG ---------------------------------------
SITE1_URL = "http://117.196.243.135/bcentre/index.htm"
WIND_CH, WEATHER_CH = 3612534, 3608020
TS_RESULTS = 8000            # ThingSpeak max per request
SITE1_TZ = "Asia/Kolkata"    # timezone of timestamps shown on Site 1 (ThingSpeak = UTC)
MATCH_TOLERANCE = "10min"    # max time gap when pairing Site 1 rows with ThingSpeak rows

# Manual override if auto-matching of Site 1 column names is wrong.
# {"exact column name on site 1": "canonical name"}
SITE1_COLUMN_MAP = {}
# canonical names: temp, humidity, pressure, dew_point, wind_chill, heat_index,
# solar, uv, wind_speed, wind_avg, wind_gust, wind_dir, wind_dir_avg, rain, rain_rate
# -----------------------------------------------------------------------------

TS_FIELDS = {
    WIND_CH: {1: "wind_speed", 2: "wind_avg", 3: "wind_gust", 4: "wind_dir",
              5: "wind_dir_avg", 6: "rain", 7: "rain_rate"},
    WEATHER_CH: {1: "temp", 2: "humidity", 3: "pressure", 4: "dew_point",
                 5: "wind_chill", 6: "heat_index", 7: "solar", 8: "uv"},
}
CIRCULAR = {"wind_dir", "wind_dir_avg"}  # degrees -> difference wraps at 360

# (keywords that must all appear, canonical name) - checked in order
RULES = [
    (["dew"], "dew_point"), (["chill"], "wind_chill"), (["heat"], "heat_index"),
    (["solar"], "solar"), (["radiation"], "solar"), (["uv"], "uv"),
    (["press"], "pressure"), (["humid"], "humidity"), (["temp"], "temp"),
    (["gust"], "wind_gust"), (["rain", "rate"], "rain_rate"), (["rain"], "rain"),
    (["dir", "avg"], "wind_dir_avg"), (["dir", "average"], "wind_dir_avg"),
    (["dir"], "wind_dir"), (["wind", "avg"], "wind_avg"),
    (["wind", "average"], "wind_avg"), (["wind"], "wind_speed"),
]


def canonical(name: str):
    n = str(name).lower()
    for words, canon in RULES:
        if all(w in n for w in words):
            return canon
    return None


def to_number(x):
    m = re.search(r"-?\d+(?:\.\d+)?", str(x).replace(",", ""))
    return float(m.group()) if m else np.nan


# ------------------------------ ThingSpeak ----------------------------------
def load_channel(channel_id: int) -> pd.DataFrame:
    url = f"https://thingspeak.mathworks.com/channels/{channel_id}/feed.csv"
    r = requests.get(url, params={"results": TS_RESULTS}, timeout=60)
    r.raise_for_status()
    df = pd.read_csv(StringIO(r.text))
    df["time"] = pd.to_datetime(df["created_at"], utc=True)
    out = pd.DataFrame({"time": df["time"]})
    for i, canon in TS_FIELDS[channel_id].items():
        if f"field{i}" in df:
            out[canon] = pd.to_numeric(df[f"field{i}"], errors="coerce")
    return out.sort_values("time")


def load_thingspeak() -> pd.DataFrame:
    wind, weather = load_channel(WIND_CH), load_channel(WEATHER_CH)
    # the two channels are uploaded at slightly different times -> pair nearest rows
    return pd.merge_asof(weather, wind, on="time", direction="nearest",
                         tolerance=pd.Timedelta(MATCH_TOLERANCE))


# -------------------------------- Site 1 ------------------------------------
def load_site1() -> pd.DataFrame:
    """Returns DataFrame with 'time' (UTC) + numeric columns named by raw label."""
    r = requests.get(SITE1_URL, timeout=60)
    r.raise_for_status()
    html = r.text
    now = pd.Timestamp.now(tz="UTC")

    try:
        tables = pd.read_html(StringIO(html))
    except ValueError:
        tables = []

    # 1) table with many rows and a date/time column -> time series
    for t in tables:
        t = t.copy()
        t.columns = [" ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in t.columns]
        tcol = next((c for c in t.columns if re.search(r"time|date", c, re.I)), None)
        if tcol is not None and len(t) > 3:
            t["time"] = pd.to_datetime(t[tcol], errors="coerce", dayfirst=True)
            t = t.dropna(subset=["time"])
            t["time"] = t["time"].dt.tz_localize(SITE1_TZ, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
            num = {c: t[c].map(to_number) for c in t.columns if c not in (tcol, "time")}
            return pd.DataFrame({"time": t["time"], **num}).dropna(subset=["time"]).sort_values("time")

    # 2) snapshot: label/value pairs from tables
    vals = {}
    for t in tables:
        if t.shape[1] >= 2:                       # label | value | ...
            for _, row in t.iterrows():
                label, value = str(row.iloc[0]), to_number(row.iloc[1])
                if canonical(label) and not np.isnan(value):
                    vals.setdefault(label, value)
        if len(t) >= 1:                           # header=label, first row=value
            for c in t.columns:
                v = to_number(t[c].iloc[0])
                if canonical(c) and not np.isnan(v):
                    vals.setdefault(str(c), v)

    # 3) fallback: "Label: 12.3 unit" in the raw text
    if not vals:
        text = re.sub(r"<[^>]+>", "\n", html)
        for m in re.finditer(r"([A-Za-z][A-Za-z .()/%]{2,40})\s*[:=]\s*(-?\d+(?:\.\d+)?)", text):
            if canonical(m.group(1)):
                vals.setdefault(m.group(1).strip(), float(m.group(2)))

    if not vals:
        raise RuntimeError("Could not find any weather values on Site 1 - "
                           "open the page, check its structure and adjust load_site1().")
    return pd.DataFrame([{"time": now, **vals}])


def to_canonical(df: pd.DataFrame) -> pd.DataFrame:
    ren = {}
    for c in df.columns:
        if c == "time":
            continue
        ren[c] = SITE1_COLUMN_MAP.get(c) or canonical(c)
    ren = {k: v for k, v in ren.items() if v}
    print("Site 1 column mapping:", ren)
    out = df[["time"] + list(ren)].rename(columns=ren)
    return out.loc[:, ~out.columns.duplicated()]


# ------------------------------ Comparison ----------------------------------
def diff(a, b, var):
    d = a - b
    return (d + 180) % 360 - 180 if var in CIRCULAR else d


def compare(s1: pd.DataFrame, ts: pd.DataFrame):
    common = [c for c in s1.columns if c != "time" and c in ts.columns]
    if not common:
        raise RuntimeError("No overlapping variables between Site 1 and ThingSpeak. "
                           "Fix SITE1_COLUMN_MAP.")

    if len(s1) == 1:  # snapshot -> compare with latest valid ThingSpeak value per variable
        rows = []
        for v in common:
            last = ts.dropna(subset=[v]).iloc[-1]
            a, b = s1[v].iloc[0], last[v]
            rows.append({"variable": v, "site1": a, "thingspeak": b,
                         "diff (site1-TS)": diff(a, b, v),
                         "ts_time_utc": last["time"]})
        res = pd.DataFrame(rows)
        print("\nSnapshot comparison (latest values):\n", res.to_string(index=False))
        res.to_csv("comparison_snapshot.csv", index=False)
        return

    # time series -> pair rows by nearest timestamp
    m = pd.merge_asof(s1.sort_values("time"), ts.sort_values("time"), on="time",
                      direction="nearest", tolerance=pd.Timedelta(MATCH_TOLERANCE),
                      suffixes=("_s1", "_ts"))
    stats = []
    for v in common:
        a, b = m[f"{v}_s1"], m[f"{v}_ts"]
        d = diff(a, b, v).dropna()
        if d.empty:
            continue
        stats.append({"variable": v, "n": len(d), "bias(mean diff)": d.mean(),
                      "MAE": d.abs().mean(), "RMSE": np.sqrt((d ** 2).mean()),
                      "corr": a.corr(b)})
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        ax[0].plot(m["time"], a, label="Site 1")
        ax[0].plot(m["time"], b, label="ThingSpeak")
        ax[0].set_title(v); ax[0].legend(); ax[0].tick_params(axis="x", rotation=30)
        ax[1].scatter(b, a, s=6); lim = [np.nanmin([a, b]), np.nanmax([a, b])]
        ax[1].plot(lim, lim, "r--"); ax[1].set_xlabel("ThingSpeak"); ax[1].set_ylabel("Site 1")
        ax[1].set_title("1:1 plot")
        fig.tight_layout(); fig.savefig(f"compare_{v}.png", dpi=120); plt.close(fig)
    res = pd.DataFrame(stats)
    print("\nTime-series comparison:\n", res.round(3).to_string(index=False))
    res.to_csv("comparison_stats.csv", index=False)
    m.to_csv("merged_data.csv", index=False)


if __name__ == "__main__":
    ts = load_thingspeak()
    print(f"ThingSpeak rows: {len(ts)}  ({ts['time'].min()} -> {ts['time'].max()})")
    s1 = to_canonical(load_site1())
    compare(s1, ts)
