"""
04_distributed_processing.py
----------------------------
Task 4: Distributed processing of environmental datasets with MapReduce and Spark.

Example A: Monthly rainfall statistics per river basin, computed three ways:
   A1. Hadoop MapReduce (Streaming mapper/reducer, executed locally through the
       same input-split -> map -> partition/shuffle/sort -> reduce stages Hadoop uses)
   A2. Spark RDD API written in the MapReduce style (map / filter / reduceByKey)
   A3. Spark DataFrame API (declarative; Catalyst optimiser plans the shuffle)
   ...and checks that all three give identical answers.

Example B: River-level flood-exceedance analysis with Spark: hours, days and
   peak level above each gauge's flood threshold, per station per year, using a
   broadcast join and window functions (sustained exceedance >= 3 consecutive hours).

Outputs: outputs/task4/*.csv, diagrams/task4_*.png

Run:  .venv\\Scripts\\python.exe src\\04_distributed_processing.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import zlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from spark_session import LAKE, RAW, ROOT, get_spark  # noqa: E402

from pyspark.sql import Window  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

OUT = ROOT / "outputs" / "task4"
OUT.mkdir(parents=True, exist_ok=True)
FIG = ROOT / "diagrams"
MR = Path(__file__).parent / "mapreduce"
PY = sys.executable
MAX_VALID_MM, HEAVY_MM = 400.0, 50.0
COLS = ["basin", "month", "station_days", "total_mm", "mean_mm", "rain_days", "heavy_days", "max_mm"]


def banner(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


# =============================================================================
# A1. Hadoop MapReduce (Streaming) - executed locally, stage by stage
# =============================================================================
banner("A1. Hadoop MapReduce (Streaming): rainfall per basin per month")
N_MAPPERS, N_REDUCERS = 4, 2
lines = (RAW / "rainfall_daily.csv").read_text().splitlines(keepends=True)
splits = np.array_split(np.array(lines, dtype=object), N_MAPPERS)   # = HDFS blocks / input splits
env = {"STATIONS_CSV": str(RAW / "stations.csv"), "PYTHONIOENCODING": "utf-8",
       **os.environ}

t0 = time.perf_counter()
map_out = []
for i, split in enumerate(splits):                                    # MAP phase (parallel on a cluster)
    r = subprocess.run([PY, str(MR / "rain_mapper.py")], input="".join(split),
                       capture_output=True, text=True, env=env, check=True)
    pairs = r.stdout.splitlines()
    map_out.extend(pairs)
    print(f"  mapper {i}: input split of {len(split):>6,} lines -> {len(pairs):>6,} (key, value) pairs")

# SHUFFLE: partition by hash(key) so every value of a key goes to the same reducer, then SORT
partitions = [[] for _ in range(N_REDUCERS)]
for kv in map_out:
    key = kv.split("\t")[0]
    partitions[zlib.crc32(key.encode()) % N_REDUCERS].append(kv)
reduce_out = []
for j, part in enumerate(partitions):                                 # REDUCE phase
    part.sort(key=lambda s: s.split("\t")[0])
    r = subprocess.run([PY, str(MR / "rain_reducer.py")], input="\n".join(part) + "\n",
                       capture_output=True, text=True, env=env, check=True)
    rows = r.stdout.splitlines()
    reduce_out.extend(rows)
    nkeys = len({p.split("\t")[0] for p in part})
    print(f"  reducer {j}: received {len(part):>6,} values for {nkeys:>3} keys -> {len(rows):>3} output rows")
t_mr = time.perf_counter() - t0

mr = pd.DataFrame([r.split("\t") for r in reduce_out], columns=COLS)
mr[COLS[2:]] = mr[COLS[2:]].apply(pd.to_numeric)
mr = mr.sort_values(["basin", "month"]).reset_index(drop=True)
dropped = len(lines) - 1 - len(map_out)
print(f"  records filtered out in map (missing codes / spikes): {dropped}")
print(f"  output: {len(mr)} basin-month rows, time {t_mr:.2f} s")
mr.to_csv(OUT / "rain_monthly_mapreduce.csv", index=False)

# =============================================================================
# A2. Spark RDD - the same MapReduce logic, executed by Spark in memory
# =============================================================================
banner("A2. Spark RDD (MapReduce style): map -> filter -> reduceByKey")
spark = get_spark("Task4-DistributedProcessing")
sc = spark.sparkContext
basin_lookup = sc.broadcast(                                          # like Hadoop's distributed cache
    pd.read_csv(RAW / "stations.csv").set_index("station_id")["basin"].str.replace(" ", "_").to_dict())

t0 = time.perf_counter()
raw = sc.textFile(str(RAW / "rainfall_daily.csv"), minPartitions=N_MAPPERS)
header = raw.first()


def parse(line):
    sid, date, val = line.split(",")
    return sid, date, float(val)


def to_kv(rec):
    sid, date, mm = rec
    # value = (sum, count, wet days, heavy days, max) - all combinable, so Spark
    # can pre-aggregate on each partition before the shuffle (a "combiner")
    return (f"{basin_lookup.value[sid]}|{date[:7]}",
            (mm, 1, int(mm >= 1.0), int(mm >= HEAVY_MM), mm))


def combine(a, b):
    return a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3], max(a[4], b[4])


rdd_result = (raw.filter(lambda l: l != header)
                 .map(parse)                                                   # map: parse
                 .filter(lambda r: 0 <= r[2] <= MAX_VALID_MM)                  # drop -999 / spikes
                 .map(to_kv)                                                   # map: emit (key, value)
                 .reduceByKey(combine, numPartitions=N_REDUCERS)               # shuffle + reduce
                 .map(lambda kv: (*kv[0].split("|"), kv[1][1], round(kv[1][0], 1),
                                  round(kv[1][0] / kv[1][1], 2), kv[1][2], kv[1][3], kv[1][4]))
                 .collect())                                                    # action -> runs the job
t_rdd = time.perf_counter() - t0
print(f"  input partitions: {raw.getNumPartitions()}, output rows: {len(rdd_result)}, time {t_rdd:.2f} s")
rdd = pd.DataFrame(rdd_result, columns=COLS).sort_values(["basin", "month"]).reset_index(drop=True)

# =============================================================================
# A3. Spark DataFrame - declarative version of the same job
# =============================================================================
banner("A3. Spark DataFrame API: same job, declarative")
t0 = time.perf_counter()
stations = spark.read.csv(str(RAW / "stations.csv"), header=True, inferSchema=True) \
    .select("station_id", F.regexp_replace("basin", " ", "_").alias("basin"))
rain = spark.read.csv(str(RAW / "rainfall_daily.csv"), header=True, inferSchema=True)
monthly = (rain.where(F.col("rainfall_mm").between(0, MAX_VALID_MM))
               .join(F.broadcast(stations), "station_id")
               .groupBy("basin", F.date_format("date", "yyyy-MM").alias("month"))
               .agg(F.count("*").alias("station_days"),
                    F.round(F.sum("rainfall_mm"), 1).alias("total_mm"),
                    F.round(F.avg("rainfall_mm"), 2).alias("mean_mm"),
                    F.sum((F.col("rainfall_mm") >= 1).cast("int")).alias("rain_days"),
                    F.sum((F.col("rainfall_mm") >= HEAVY_MM).cast("int")).alias("heavy_days"),
                    F.max("rainfall_mm").alias("max_mm"))
               .orderBy("basin", "month"))
df = monthly.toPandas()
t_df = time.perf_counter() - t0
print(f"  output rows: {len(df)}, time {t_df:.2f} s")
print("\n  Physical plan (note the partial and final HashAggregate either side of the Exchange = shuffle):")
plan = monthly._jdf.queryExecution().executedPlan().toString()
(OUT / "rain_monthly_dataframe_plan.txt").write_text(plan)
for line in plan.splitlines():
    print("   ", line[:120])

# ---- verify all three engines agree
banner("Verification: do all three implementations agree?")
for name, other in (("Spark RDD", rdd), ("Spark DataFrame", df)):
    a = mr.set_index(["basin", "month"]).sort_index()
    b = other.set_index(["basin", "month"]).sort_index().astype(a.dtypes.to_dict())
    same = a.shape == b.shape and np.allclose(a.values, b.values, atol=0.051)
    print(f"  MapReduce vs {name:16s}: {'IDENTICAL' if same else 'DIFFERENT'} ({len(b)} rows)")
timings = pd.DataFrame({"implementation": ["Hadoop MapReduce (Streaming, local)", "Spark RDD", "Spark DataFrame"],
                        "seconds": [round(t_mr, 2), round(t_rdd, 2), round(t_df, 2)]})
timings.to_csv(OUT / "timings.csv", index=False)
print(timings.to_string(index=False))

# ---- headline results for the report
banner("Results: rainfall by basin")
df["year"] = df["month"].str[:4]
df["days_in_month"] = pd.to_datetime(df["month"]).dt.days_in_month
df["station_month_mm"] = df["mean_mm"] * df["days_in_month"]      # avg rainfall at one station that month
annual = (df.groupby(["basin", "year"])
            .agg(annual_mm=("station_month_mm", "sum"), heavy_days=("heavy_days", "sum"),
                 wettest_day_mm=("max_mm", "max"))
            .round(0).reset_index())
annual_wide = annual.pivot(index="basin", columns="year", values="annual_mm").astype(int)
annual_wide["heavy_rain_days_2023_25"] = annual.groupby("basin").heavy_days.sum().astype(int)
annual_wide = annual_wide.sort_values("2024", ascending=False)
annual_wide.to_csv(OUT / "rain_annual_by_basin.csv")
print(annual_wide.to_string())
df.to_csv(OUT / "rain_monthly_dataframe.csv", index=False)

# =============================================================================
# B. River-level flood exceedance (Spark DataFrames + window functions)
# =============================================================================
banner("B. River levels: sustained flood-threshold exceedance per station per year")
river = spark.read.parquet(str(LAKE / "cleaned" / "river_levels_hourly"))
thresholds = (spark.read.parquet(str(LAKE / "cleaned" / "stations"))
              .where("has_river_gauge").select("station_id", "station_name", "flood_threshold_m"))

MIN_RUN_HOURS = 3
w = Window.partitionBy("station_id").orderBy("timestamp")
lvl, prev, nxt = (F.col("water_level_m"), F.lag("water_level_m").over(w),
                  F.lead("water_level_m").over(w))

flags = (river.where(lvl.isNotNull())
              .join(F.broadcast(thresholds), "station_id")
              # Step 1 - 3-hour rolling MEDIAN (median of 3 = sum - max - min).
              # An isolated one-hour sensor spike can never be the median, so it is removed.
              .withColumn("level_smooth",
                          F.when(prev.isNull() | nxt.isNull(), lvl)
                           .otherwise(lvl + prev + nxt - F.greatest(lvl, prev, nxt) - F.least(lvl, prev, nxt)))
              .withColumn("above", (F.col("level_smooth") > F.col("flood_threshold_m")).cast("int"))
              # Step 2 - "gaps and islands": number each run of consecutive identical flags
              .withColumn("changed", (F.col("above") != F.lag("above", 1, -1).over(w)).cast("int"))
              .withColumn("run_id", F.sum("changed").over(w))
              .withColumn("run_hours", F.count("*").over(Window.partitionBy("station_id", "run_id"))))

# Step 3 - a flood hour = above threshold AND part of a run lasting >= 3 hours
floods = flags.where((F.col("above") == 1) & (F.col("run_hours") >= MIN_RUN_HOURS))
exceed = (floods.groupBy("station_id", "station_name", F.year("timestamp").alias("year"))
                .agg(F.count("*").alias("flood_hours"),
                     F.countDistinct("run_id").alias("flood_events"),
                     F.countDistinct(F.to_date("timestamp")).alias("flood_days"),
                     F.round(F.max(F.col("level_smooth") - F.col("flood_threshold_m")), 2)
                      .alias("peak_above_threshold_m"),
                     F.min(F.to_date("timestamp")).alias("first_flood_day"))
                .orderBy("station_id", "year"))
ex = exceed.toPandas()
stats = flags.agg(F.sum((lvl > F.col("flood_threshold_m")).cast("int")).alias("raw"),
                  F.sum("above").alias("smoothed")).first()
n_flood = floods.count()
print(f"  hours above threshold, raw readings           : {stats['raw']:,}")
print(f"  hours above threshold, after 3-h median filter: {stats['smoothed']:,}")
print(f"  hours in sustained (>= {MIN_RUN_HOURS} h) flood events     : {n_flood:,}")
print(ex.to_string(index=False))
ex.to_csv(OUT / "river_flood_exceedance.csv", index=False)
spark.stop()

# =============================================================================
# Figures
# =============================================================================
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})

# Figure 4.2 - heatmap: avg monthly rainfall per station, by basin x month (sequential blue)
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
blues = LinearSegmentedColormap.from_list("seq_blue", ["#f4f9ff", "#cce3fd", "#9dc8f7", "#6aabf1",
                                                       "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
heat = df.pivot(index="basin", columns="month", values="station_month_mm")
heat = heat.loc[heat.mean(axis=1).sort_values(ascending=False).index]
fig, ax = plt.subplots(figsize=(13, 4.6), dpi=200)
im = ax.imshow(heat.values, aspect="auto", cmap=blues, vmin=0)
ax.set_yticks(range(len(heat.index)), [b.replace("_", " ") for b in heat.index], fontsize=9, color=INK)
xt = list(range(0, heat.shape[1], 3))
ax.set_xticks(xt, [pd.Timestamp(heat.columns[i]).strftime("%b\n%Y") for i in xt], fontsize=8)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xticks(np.arange(-.5, heat.shape[1]), minor=True)
ax.set_yticks(np.arange(-.5, heat.shape[0]), minor=True)
ax.grid(which="minor", color="white", linewidth=1.5)
ax.tick_params(which="minor", length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
cb.set_label("mm per station per month", color=INK2, fontsize=9)
cb.outline.set_visible(False)
k = list(heat.index).index("Kidepo")
d0, d1 = list(heat.columns).index("2025-06"), list(heat.columns).index("2025-10")
ax.add_patch(plt.Rectangle((d0 - .5, k - .5), d1 - d0 + 1, 1, fill=False, ec="#ec4647", lw=2.5))
ax.set_title("Average monthly rainfall per station, by river basin (2023–2025, synthetic data)",
             loc="left", fontsize=12, color=INK, pad=24)
ax.text(0, 1.02, "Two rainy seasons (Mar–May, Sep–Nov) in every basin. Red outline: 2025 Karamoja drought "
        "(Kidepo basin, Jun–Oct).", transform=ax.transAxes, fontsize=9, color=INK2)
fig.tight_layout()
fig.savefig(FIG / "task4_rainfall_heatmap.png", facecolor="white")
plt.close(fig)

# Figure 4.3 - bars: total sustained flood days per gauge, 2023-2025 (single series)
fd = (ex.groupby(["station_id", "station_name"]).flood_days.sum().reset_index()
        .sort_values("flood_days"))
fig, ax = plt.subplots(figsize=(9, 4.6), dpi=200)
labels = [f"{n} ({s})" for s, n in zip(fd.station_id, fd.station_name)]
ax.barh(labels, fd.flood_days, color="#257de0", height=0.62, edgecolor="white", linewidth=2)
for y, v in enumerate(fd.flood_days):
    ax.text(v + 0.6, y, str(v), va="center", fontsize=9, color=INK)
ax.set_xlabel("days with ≥ 3 consecutive hours above flood threshold")
ax.xaxis.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0, labelcolor=INK)
ax.set_title("Flood days per river gauge, 2023–2025 (synthetic data)", loc="left", fontsize=12, color=INK)
fig.tight_layout()
fig.savefig(FIG / "task4_flood_days.png", facecolor="white")
plt.close(fig)
print("\nSaved figures to", FIG)
