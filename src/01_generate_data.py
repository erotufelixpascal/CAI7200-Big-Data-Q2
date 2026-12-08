"""
01_generate_data.py
-------------------
Generates SYNTHETIC environmental datasets for the CAI 7200 Question 2 project
(Environmental Monitoring and Disaster Prediction).

The data imitates what a national environmental monitoring agency would collect.
The scenario is set in Uganda's river basins. All values are simulated (seeded
for reproducibility); none of it is real observation data.

Outputs (data/raw/):
  stations.csv              - station metadata (structured, geographical reference data)
  rainfall_daily.csv        - daily rainfall per station (structured, time-series)
  river_levels_hourly.csv   - hourly river gauge readings (structured, time-series, IoT)
  iot_sensors_hourly.csv    - hourly weather/soil IoT readings (structured, time-series)
  satellite_ndvi.jsonl      - 16-day satellite-derived indices (semi-structured JSON)
  sensor_messages.jsonl     - a sample of raw nested IoT messages (semi-structured JSON)

Deliberate data-quality problems are injected (spikes, -999 missing codes,
stuck sensors) so that the anomaly-detection steps in Task 5 have something
real to find.

Run:  .venv\\Scripts\\python.exe src\\01_generate_data.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 7200
rng = np.random.default_rng(SEED)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

START, END = "2023-01-01", "2025-12-31"

# ---------------------------------------------------------------------------
# 1. Stations (geographical database)
# ---------------------------------------------------------------------------
# (station_id, name, district, basin, lat, lon, elevation_m, has_river_gauge)
STATIONS = [
    ("ST01", "Kasese Town", "Kasese", "Lake Edward", 0.18, 30.08, 960, True),
    ("ST02", "Nyamwamba Bridge", "Kasese", "Lake Edward", 0.21, 30.03, 1100, True),
    ("ST03", "Bundibugyo", "Bundibugyo", "Lake Albert", 0.71, 30.06, 850, False),
    ("ST04", "Fort Portal", "Kabarole", "Lake Albert", 0.67, 30.27, 1540, False),
    ("ST05", "Mbale Namatala", "Mbale", "Lake Kyoga", 1.08, 34.18, 1150, True),
    ("ST06", "Bududa", "Bududa", "Lake Kyoga", 1.01, 34.33, 1600, False),
    ("ST07", "Butaleja Manafwa", "Butaleja", "Lake Kyoga", 0.93, 33.95, 1080, True),
    ("ST08", "Soroti", "Soroti", "Lake Kyoga", 1.71, 33.61, 1130, False),
    ("ST09", "Lira", "Lira", "Lake Kyoga", 2.25, 32.90, 1080, False),
    ("ST10", "Gulu", "Gulu", "Aswa", 2.77, 32.30, 1100, False),
    ("ST11", "Aswa Bridge", "Pader", "Aswa", 3.05, 32.85, 900, True),
    ("ST12", "Pakwach", "Nebbi", "Albert Nile", 2.46, 31.49, 620, True),
    ("ST13", "Arua", "Arua", "Albert Nile", 3.02, 30.91, 1210, False),
    ("ST14", "Moroto", "Moroto", "Kidepo", 2.53, 34.66, 1400, False),
    ("ST15", "Kotido", "Kotido", "Kidepo", 3.01, 34.11, 1250, False),
    ("ST16", "Kampala Nakivubo", "Kampala", "Lake Victoria", 0.31, 32.58, 1190, True),
    ("ST17", "Entebbe", "Wakiso", "Lake Victoria", 0.05, 32.46, 1155, False),
    ("ST18", "Jinja Owen Falls", "Jinja", "Victoria Nile", 0.44, 33.19, 1130, True),
    ("ST19", "Masindi Port", "Masindi", "Victoria Nile", 1.69, 32.08, 1040, True),
    ("ST20", "Masaka", "Masaka", "Lake Victoria", -0.34, 31.73, 1300, False),
    ("ST21", "Mbarara Rwizi", "Mbarara", "Lake Victoria", -0.61, 30.65, 1430, True),
    ("ST22", "Kabale", "Kabale", "Lake Edward", -1.25, 29.99, 1870, False),
    ("ST23", "Hoima", "Hoima", "Lake Albert", 1.43, 31.35, 1150, False),
    ("ST24", "Ntoroko Semliki", "Ntoroko", "Lake Albert", 1.05, 30.48, 620, True),
    ("ST25", "Tororo", "Tororo", "Lake Kyoga", 0.69, 34.18, 1200, False),
]
stations = pd.DataFrame(
    STATIONS,
    columns=["station_id", "station_name", "district", "basin", "latitude",
             "longitude", "elevation_m", "has_river_gauge"],
)
# Semi-arid north-east (Karamoja) is drier; west/east highlands are wetter.
climate = {"Kidepo": 0.55, "Aswa": 0.85, "Albert Nile": 0.9}
stations["rain_factor"] = stations["basin"].map(climate).fillna(1.0)
stations.loc[stations["elevation_m"] > 1400, "rain_factor"] *= 1.15
# River gauges: base level and an official flood-warning threshold (metres)
g = stations["has_river_gauge"]
stations.loc[g, "base_level_m"] = rng.uniform(1.0, 2.5, g.sum()).round(2)
stations.loc[g, "flood_threshold_m"] = (stations.loc[g, "base_level_m"]
                                       + rng.uniform(2.2, 3.0, g.sum())).round(2)

# ---------------------------------------------------------------------------
# 2. Daily rainfall (rain gauges) - bimodal seasons: MAM and SON
# ---------------------------------------------------------------------------
days = pd.date_range(START, END, freq="D")
month = days.month.values
# probability of a wet day and mean wet-day amount, by month (Uganda-like)
p_wet = np.array([0, .25, .30, .55, .65, .55, .35, .30, .40, .50, .60, .50, .30])[month]
mean_mm = np.array([0, 6, 8, 14, 16, 12, 7, 7, 9, 12, 15, 12, 7])[month] * 0.62   # calibrated: ~1,100-1,500 mm/yr

rain_rows = []
for _, s in stations.iterrows():
    wet = rng.random(len(days)) < p_wet * s.rain_factor
    amt = rng.gamma(shape=0.9, scale=mean_mm * s.rain_factor / 0.9)
    rain = np.where(wet, amt, 0.0)
    # extreme storms: a few per year per station (flood triggers)
    storms = rng.random(len(days)) < 0.006 * (p_wet / p_wet.max())
    rain = rain + storms * rng.uniform(60, 140, len(days))
    rain_rows.append(pd.DataFrame({"station_id": s.station_id, "date": days,
                                   "rainfall_mm": rain.round(1)}))
rainfall = pd.concat(rain_rows, ignore_index=True)

# Regional drought: Karamoja, Jun-2025 to Oct-2025 rainfall cut by 85 %
drought = (rainfall.station_id.isin(["ST14", "ST15"])
           & rainfall.date.between("2025-06-01", "2025-10-31"))
rainfall.loc[drought, "rainfall_mm"] = (rainfall.loc[drought, "rainfall_mm"] * 0.15).round(1)

# Data-quality issues: missing-value codes and impossible spikes
idx = rng.choice(rainfall.index, 120, replace=False)
rainfall.loc[idx[:80], "rainfall_mm"] = -999.0          # logger "no data" code
rainfall.loc[idx[80:], "rainfall_mm"] = rng.uniform(450, 900, 40).round(1)  # glitches
FAULTS = [  # ground-truth answer key for evaluating anomaly detection (Task 5)
    rainfall.loc[idx[:80], ["station_id", "date"]].assign(dataset="rainfall", fault="missing_code"),
    rainfall.loc[idx[80:], ["station_id", "date"]].assign(dataset="rainfall", fault="spike"),
]

# ---------------------------------------------------------------------------
# 3. Hourly river levels (IoT river gauges)
# ---------------------------------------------------------------------------
hours = pd.date_range(START, f"{END} 23:00", freq="h")
river_rows = []
for _, s in stations[g].iterrows():
    r = rainfall[rainfall.station_id == s.station_id].set_index("date")["rainfall_mm"]
    r = r.clip(lower=0).where(r < 400, 0)              # physical rainfall only
    # catchment response: exponentially-weighted rainfall memory
    ew = r.ewm(halflife=2.5).mean()
    daily_level = s.base_level_m + 0.18 * ew + 0.019 * r.rolling(30, min_periods=1).sum() / 10
    hourly = daily_level.reindex(hours, method="ffill").interpolate()
    smooth = hourly.rolling(18, min_periods=1, center=True).mean().values
    diurnal = 0.03 * np.sin(2 * np.pi * hours.hour / 24)
    level = smooth + diurnal + rng.normal(0, 0.02, len(hours))
    flow = 12 * np.power(np.clip(level - 0.5, 0.05, None), 1.6)  # rating curve Q = a(h-h0)^b
    river_rows.append(pd.DataFrame({
        "station_id": s.station_id, "timestamp": hours,
        "water_level_m": level.round(3), "flow_m3s": flow.round(2),
        "battery_v": (12.6 - 0.3 * rng.random(len(hours))).round(2),
    }))
river = pd.concat(river_rows, ignore_index=True)

# Injected faults: spikes, missing codes, and a stuck sensor (flat-line)
idx = rng.choice(river.index, 300, replace=False)
river.loc[idx[:150], "water_level_m"] += rng.uniform(4, 9, 150).round(3)   # spikes
river.loc[idx[150:], "water_level_m"] = -999.0                            # missing
stuck = (river.station_id == "ST19") & river.timestamp.between("2024-08-03", "2024-08-10")
river.loc[stuck, "water_level_m"] = river.loc[stuck, "water_level_m"].iloc[0]
FAULTS += [
    river.loc[idx[:150]].loc[lambda d: ~stuck[d.index], ["station_id", "timestamp"]]
         .assign(dataset="river", fault="spike"),
    river.loc[idx[150:]].loc[lambda d: ~stuck[d.index], ["station_id", "timestamp"]]
         .assign(dataset="river", fault="missing_code"),
    river.loc[stuck, ["station_id", "timestamp"]].assign(dataset="river", fault="stuck_sensor"),
]

# ---------------------------------------------------------------------------
# 4. Hourly IoT weather / soil sensors (every station)
# ---------------------------------------------------------------------------
daily_rain_lookup = rainfall.assign(rainfall_mm=rainfall.rainfall_mm.clip(0, 400)) \
    .pivot(index="date", columns="station_id", values="rainfall_mm")
iot_rows = []
for _, s in stations.iterrows():
    base_t = 30 - 0.0065 * s.elevation_m * 0.9        # lapse rate
    temp = (base_t + 5 * np.sin(2 * np.pi * (hours.hour - 9) / 24)
            + rng.normal(0, 0.8, len(hours)))
    rain_d = daily_rain_lookup[s.station_id].reindex(hours.normalize()).values
    soil = pd.Series(rain_d).ewm(halflife=24 * 5).mean().values  # moisture memory
    soil = np.clip(15 + 2.2 * soil + rng.normal(0, 1, len(hours)), 3, 60)
    hum = np.clip(55 + 1.2 * rain_d - 1.5 * (temp - base_t) + rng.normal(0, 4, len(hours)), 15, 100)
    if s.basin == "Kidepo":   # drought: hotter, drier in 2025 dry spell
        dmask = (hours >= "2025-06-01") & (hours <= "2025-10-31")
        temp = temp + dmask * 3.5
        hum = np.where(dmask, hum * 0.6, hum)
    iot_rows.append(pd.DataFrame({
        "station_id": s.station_id, "timestamp": hours,
        "temperature_c": temp.round(2), "humidity_pct": hum.round(1),
        "soil_moisture_pct": soil.round(1),
        "wind_speed_kmh": np.abs(rng.normal(9, 4, len(hours))).round(1),
    }))
iot = pd.concat(iot_rows, ignore_index=True)
bad = rng.choice(iot.index, 200, replace=False)
iot.loc[bad, "temperature_c"] = rng.choice([-40.0, 85.0], 200)   # sensor range limits
FAULTS.append(iot.loc[bad, ["station_id", "timestamp"]].assign(dataset="iot", fault="out_of_range"))

# ---------------------------------------------------------------------------
# 5. Satellite-derived indices (semi-structured JSON, 16-day composites)
# ---------------------------------------------------------------------------
composites = pd.date_range(START, END, freq="16D")
with open(RAW / "satellite_ndvi.jsonl", "w") as f:
    for district, grp in stations.groupby("district"):
        s = grp.iloc[0]
        for d in composites:
            r30 = daily_rain_lookup[s.station_id].loc[d - pd.Timedelta(days=30):d].sum()
            ndvi = float(np.clip(0.25 + r30 / 600 + rng.normal(0, 0.03), 0.05, 0.9))
            lst = float(32 - r30 / 40 + rng.normal(0, 1.2)
                        + (4 if s.basin == "Kidepo" and d.year == 2025 and 6 <= d.month <= 10 else 0))
            rec = {
                "scene_id": f"S2_{district[:3].upper()}_{d:%Y%m%d}",
                "sensor": "Sentinel-2 MSI (simulated)",
                "acquired": d.strftime("%Y-%m-%d"),
                "region": {"district": district, "basin": s.basin,
                           "centroid": [s.longitude, s.latitude]},
                "indices": {"ndvi": round(ndvi, 3), "land_surface_temp_c": round(lst, 2)},
                "cloud_cover_pct": int(rng.integers(0, 80)),
                "image_uri": f"s3://env-lake/raw/satellite/{district.lower()}/{d:%Y/%m/%d}/scene.tif",
            }
            f.write(json.dumps(rec) + "\n")

# ---------------------------------------------------------------------------
# 6. Raw nested IoT messages (what actually arrives over MQTT/Kafka)
# ---------------------------------------------------------------------------
sample = river.sample(2000, random_state=SEED).sort_values("timestamp")
with open(RAW / "sensor_messages.jsonl", "w") as f:
    for r in sample.itertuples():
        f.write(json.dumps({
            "device": {"id": f"RG-{r.station_id}", "type": "river_gauge", "fw": "2.4.1"},
            "ts": r.timestamp.isoformat() + "Z",
            "payload": {"level_m": r.water_level_m, "flow_m3s": r.flow_m3s},
            "health": {"battery_v": r.battery_v, "rssi_dbm": int(rng.integers(-110, -60))},
        }) + "\n")

# ---------------------------------------------------------------------------
# Write CSVs
# ---------------------------------------------------------------------------
stations.drop(columns="rain_factor").to_csv(RAW / "stations.csv", index=False)
# Answer key, kept OUTSIDE data/raw: a real agency would not have it. Used only to score Task 5.
gt = pd.concat([f.rename(columns={"date": "timestamp"}) for f in FAULTS], ignore_index=True)
gt["timestamp"] = pd.to_datetime(gt["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
(ROOT / "data" / "ground_truth").mkdir(exist_ok=True)
gt.to_csv(ROOT / "data" / "ground_truth" / "injected_faults.csv", index=False)
rainfall.to_csv(RAW / "rainfall_daily.csv", index=False, date_format="%Y-%m-%d")
river.to_csv(RAW / "river_levels_hourly.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
iot.to_csv(RAW / "iot_sensors_hourly.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")

print("Generated synthetic datasets in", RAW)
for p in sorted(RAW.iterdir()):
    n = sum(1 for _ in open(p)) - (1 if p.suffix == ".csv" else 0)
    print(f"  {p.name:28s} {n:>10,d} records  {p.stat().st_size / 1e6:8.1f} MB")
