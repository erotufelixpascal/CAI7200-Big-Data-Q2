"""
03_build_data_lake.py
---------------------
Task 3 demonstration: organises the agency's datasets into a three-zone data
lake (RAW -> CLEANED -> CURATED), as it would be laid out on HDFS, and
measures the benefit of columnar, partitioned storage.

  data/lake/raw/<source>/ingest_date=YYYY-MM-DD/<original file>   (unchanged copy)
  data/lake/cleaned/<dataset>/basin=<b>/year=<y>/month=<m>/*.parquet
  data/lake/curated/station_daily/...                             (analysis-ready)

On a production cluster the same layout lives under hdfs://namenode:8020/env-lake/.
Here it is written to the local disk with PyArrow (Spark is used to read it back in
Tasks 4-5), so the demo runs on a laptop without a Hadoop installation.

Run:  .venv\\Scripts\\python.exe src\\03_build_data_lake.py
"""
from __future__ import annotations

import json
import shutil
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw"
LAKE = ROOT / "data" / "lake"
INGEST = date(2026, 1, 1).isoformat()   # fixed ingest date so the layout is reproducible
MISSING_CODE = -999.0

if LAKE.exists():
    shutil.rmtree(LAKE)

# ---------------------------------------------------------------- RAW zone
# Land files exactly as received, organised by source and ingest date.
raw_map = {
    "stations.csv": "gis_reference",
    "rainfall_daily.csv": "rain_gauges",
    "river_levels_hourly.csv": "river_gauges",
    "iot_sensors_hourly.csv": "iot_sensors",
    "satellite_ndvi.jsonl": "satellite",
    "sensor_messages.jsonl": "mqtt_messages",
}
for fname, source in raw_map.items():
    dest = LAKE / "raw" / source / f"ingest_date={INGEST}"
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SRC / fname, dest / fname)

# ---------------------------------------------------------------- CLEANED zone
stations = pd.read_csv(SRC / "stations.csv")
basin_of = stations.set_index("station_id")["basin"]


def standardise(df: pd.DataFrame, ts_col: str, value_cols: list[str]) -> pd.DataFrame:
    """Typing + light standardisation only (full anomaly detection is Task 5):
    - parse timestamps, add partition columns
    - convert the logger missing-value code -999 to proper nulls
    - drop exact duplicate records"""
    df = df.copy()
    df[ts_col] = pd.to_datetime(df[ts_col])
    for c in value_cols:
        df[c] = df[c].replace(MISSING_CODE, np.nan)
    df = df.drop_duplicates()
    df["basin"] = df["station_id"].map(basin_of).str.replace(" ", "_")
    df["year"] = df[ts_col].dt.year
    df["month"] = df[ts_col].dt.month
    return df


def write_partitioned(df: pd.DataFrame, name: str) -> Path:
    out = LAKE / "cleaned" / name
    pq.write_to_dataset(pa.Table.from_pandas(df, preserve_index=False), root_path=out,
                        partition_cols=["basin", "year", "month"],
                        compression="snappy", existing_data_behavior="overwrite_or_ignore")
    return out


rain = standardise(pd.read_csv(SRC / "rainfall_daily.csv"), "date", ["rainfall_mm"])
river = standardise(pd.read_csv(SRC / "river_levels_hourly.csv"), "timestamp", ["water_level_m"])
iot = standardise(pd.read_csv(SRC / "iot_sensors_hourly.csv"), "timestamp",
                  ["temperature_c", "humidity_pct", "soil_moisture_pct"])
write_partitioned(rain, "rainfall_daily")
write_partitioned(river, "river_levels_hourly")
write_partitioned(iot, "iot_sensors_hourly")

# Semi-structured satellite JSON -> flattened columns (schema-on-read made explicit)
sat = pd.json_normalize([json.loads(l) for l in open(SRC / "satellite_ndvi.jsonl")])
sat.columns = [c.replace("region.", "").replace("indices.", "") for c in sat.columns]
sat["acquired"] = pd.to_datetime(sat["acquired"])
sat["lon"] = sat["centroid"].str[0]; sat["lat"] = sat["centroid"].str[1]
sat = sat.drop(columns="centroid")
sat["basin"] = sat["basin"].str.replace(" ", "_")
sat["year"] = sat["acquired"].dt.year; sat["month"] = sat["acquired"].dt.month
write_partitioned(sat, "satellite_indices")

# Reference data: small, unpartitioned
(LAKE / "cleaned" / "stations").mkdir(parents=True, exist_ok=True)
pq.write_table(pa.Table.from_pandas(stations), LAKE / "cleaned" / "stations" / "stations.parquet")

# ---------------------------------------------------------------- CURATED zone
# One analysis-ready row per station per day: rainfall + river + IoT summary.
river_d = (river.assign(date=river.timestamp.dt.normalize())
           .groupby(["station_id", "date"])
           .agg(max_level_m=("water_level_m", "max"), mean_flow_m3s=("flow_m3s", "mean"))
           .reset_index())
iot_d = (iot.assign(date=iot.timestamp.dt.normalize())
         .groupby(["station_id", "date"])
         .agg(mean_temp_c=("temperature_c", "mean"), mean_humidity_pct=("humidity_pct", "mean"),
              mean_soil_moisture_pct=("soil_moisture_pct", "mean"))
         .reset_index())
curated = (rain.rename(columns={"date": "date"})[["station_id", "date", "rainfall_mm", "basin", "year", "month"]]
           .merge(iot_d, on=["station_id", "date"], how="left")
           .merge(river_d, on=["station_id", "date"], how="left")
           .merge(stations[["station_id", "district", "flood_threshold_m"]], on="station_id"))
pq.write_to_dataset(pa.Table.from_pandas(curated, preserve_index=False),
                    root_path=LAKE / "curated" / "station_daily",
                    partition_cols=["basin", "year"], compression="snappy")

# ---------------------------------------------------------------- Evidence for the report
def size_mb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6


def nfiles(p: Path) -> int:
    return sum(1 for f in p.rglob("*.parquet"))


print("\n=== Lake layout (top levels) ===")
for zone in ("raw", "cleaned", "curated"):
    print(f"{zone}/")
    for d in sorted((LAKE / zone).iterdir()):
        print(f"   {d.name}/  {size_mb(d):7.2f} MB  {nfiles(d):4d} parquet files")

print("\n=== CSV vs Parquet (same records) ===")
rows = []
for csv, name in [("rainfall_daily.csv", "rainfall_daily"),
                  ("river_levels_hourly.csv", "river_levels_hourly"),
                  ("iot_sensors_hourly.csv", "iot_sensors_hourly")]:
    c, p = (SRC / csv).stat().st_size / 1e6, size_mb(LAKE / "cleaned" / name)
    rows.append((csv, c, p, c / p))
    print(f"{csv:26s} CSV {c:6.1f} MB  ->  Parquet {p:5.1f} MB  ({c / p:.1f}x smaller)")

print("\n=== Partition pruning: 'Lake Kyoga, April 2025' query on river levels ===")
t0 = time.perf_counter()
full = pd.read_csv(SRC / "river_levels_hourly.csv")
full = full[full.station_id.map(basin_of).eq("Lake Kyoga")
            & full.timestamp.str.startswith("2025-04")]
t_csv = time.perf_counter() - t0

dset = ds.dataset(LAKE / "cleaned" / "river_levels_hourly", format="parquet", partitioning="hive")
t0 = time.perf_counter()
flt = (ds.field("basin") == "Lake_Kyoga") & (ds.field("year") == 2025) & (ds.field("month") == 4)
part = dset.to_table(filter=flt, columns=["station_id", "timestamp", "water_level_m"])
t_pq = time.perf_counter() - t0
frags_all = len(list(dset.get_fragments()))
frags_hit = len(list(dset.get_fragments(filter=flt)))
print(f"CSV full scan   : {t_csv * 1000:7.1f} ms, read all {len(pd.read_csv(SRC / 'river_levels_hourly.csv', usecols=[0])):,} rows")
print(f"Parquet + prune : {t_pq * 1000:7.1f} ms, opened {frags_hit} of {frags_all} files, "
      f"returned {part.num_rows:,} rows (3 columns only)")
assert part.num_rows == len(full)

summary = {"csv_vs_parquet": rows, "csv_ms": t_csv * 1000, "parquet_ms": t_pq * 1000,
           "files_total": frags_all, "files_read": frags_hit, "rows": part.num_rows}
(ROOT / "data" / "lake_stats.json").write_text(json.dumps(summary, indent=2))
