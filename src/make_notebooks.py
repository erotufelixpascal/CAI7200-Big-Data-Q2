"""
make_notebooks.py
-----------------
Generates the Jupyter notebooks in notebooks/ from the cell definitions below,
then executes them so they are saved WITH outputs.

Run:  .venv\\Scripts\\python.exe src\\make_notebooks.py [task3 task4 ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(exist_ok=True)

SETUP = """import sys, os
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent / "src"))       # project helpers
from spark_session import get_spark, ROOT, RAW, LAKE      # sets HADOOP_HOME on Windows
import pandas as pd, numpy as np
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 20)"""


def md(t):
    return nbf.v4.new_markdown_cell(t.strip())


def code(t):
    return nbf.v4.new_code_cell(t.strip())


# =============================================================================
NOTEBOOKS = {}

NOTEBOOKS["task3"] = ("Task3_Storage_Data_Lake.ipynb", [
    md("""
# Task 3: Storage Technologies (Data Lake on HDFS-style layout)
**CAI 7200, Question 2: Environmental Monitoring & Disaster Prediction**

This notebook demonstrates how the agency's datasets are organised in a **three-zone data lake**
(RAW → CLEANED → CURATED), and measures the effect of **columnar storage (Parquet)** and
**partitioning** on size and query speed. On the production cluster the same layout lives on HDFS
(`hdfs://namenode:8020/env-lake/`); here it is on the local disk.
"""),
    code(SETUP),
    md("## 1. Build the lake\nRuns `src/03_build_data_lake.py`, which copies the raw files into the RAW zone, writes typed and partitioned Parquet to CLEANED, and builds an analysis-ready station-day table in CURATED."),
    code("""import subprocess
r = subprocess.run([sys.executable, str(ROOT / "src" / "03_build_data_lake.py")], capture_output=True, text=True)
print(r.stdout[-2500:])"""),
    md("## 2. What the lake looks like\nPartition folders use the Hive convention `column=value`, which Spark and Hive understand automatically."),
    code("""for p in sorted((LAKE / "cleaned" / "river_levels_hourly").glob("basin=Lake_Kyoga/year=2025/*"))[:6]:
    print(p.relative_to(LAKE))
print("...")
print("RAW zone:", *[str(p.relative_to(LAKE)) for p in sorted((LAKE / "raw").rglob("*.*"))], sep="\\n  ")"""),
    md("## 3. Spark reads the lake: partition pruning\nThe filter on `basin`, `year` and `month` is turned into a **PartitionFilter**, so Spark lists and reads only the matching folder."),
    code("""from pyspark.sql import functions as F
spark = get_spark("Task3-Lake")
river = spark.read.parquet(str(LAKE / "cleaned" / "river_levels_hourly"))
river.printSchema()
q = (river.where((F.col("basin") == "Lake_Kyoga") & (F.col("year") == 2025) & (F.col("month") == 4))
          .select("station_id", "timestamp", "water_level_m"))
q.explain()
print("rows returned:", q.count())"""),
    md("## 4. The curated zone: one analysis-ready row per station per day"),
    code("""daily = spark.read.parquet(str(LAKE / "curated" / "station_daily"))
daily.where("station_id = 'ST01' AND date >= '2024-04-01'").orderBy("date").limit(8).toPandas()"""),
    md("## 5. The small-files problem\nOver-partitioning a small table creates many tiny files. Each file has fixed overhead (and on HDFS costs NameNode memory)."),
    code("""import pyarrow.dataset as ds, pyarrow.parquet as pq, tempfile
part_dir = LAKE / "cleaned" / "rainfall_daily"
n_files = len(list(part_dir.rglob("*.parquet")))
part_mb = sum(f.stat().st_size for f in part_dir.rglob("*.parquet")) / 1e6
tmp = Path(tempfile.gettempdir()) / "rain_single.parquet"
pq.write_table(ds.dataset(part_dir, partitioning="hive").to_table(), tmp)
print(f"rainfall_daily: {n_files} partition files = {part_mb:.2f} MB   vs   1 file = {tmp.stat().st_size/1e6:.2f} MB")
spark.stop()"""),
])

NOTEBOOKS["task4"] = ("Task4_Distributed_Processing.ipynb", [
    md("""
# Task 4: Distributed Processing with MapReduce and Spark
**CAI 7200, Question 2: Environmental Monitoring & Disaster Prediction**

* **Example A**: monthly rainfall statistics per river basin, computed with
  **(A1) Hadoop MapReduce (Streaming)**, **(A2) Spark RDDs** and **(A3) Spark DataFrames**.
* **Example B**: river-level **flood-threshold exceedance** per gauge with Spark window functions.
"""),
    code(SETUP + """
import subprocess, zlib, time
from pyspark.sql import functions as F, Window
MR = ROOT / "src" / "mapreduce"
env = {**os.environ, "STATIONS_CSV": str(RAW / "stations.csv")}"""),
    md("## A1. Hadoop MapReduce: the mapper and reducer\nThese are standard **Hadoop Streaming** programs (read stdin, write stdout), deployable unchanged with `hadoop jar hadoop-streaming.jar -mapper ... -reducer ...`."),
    code("""print((MR / "rain_mapper.py").read_text().split('\"\"\"', 2)[2])"""),
    code("""print((MR / "rain_reducer.py").read_text().split('\"\"\"', 2)[2])"""),
    md("### Running the job through the MapReduce stages\nInput is cut into 4 **splits** (as HDFS blocks), each processed by a **map task**; outputs are **hash-partitioned** into 2 reducers, **sorted**, and **reduced**."),
    code("""lines = (RAW / "rainfall_daily.csv").read_text().splitlines(keepends=True)
splits = np.array_split(np.array(lines, dtype=object), 4)
map_out = []
for i, sp in enumerate(splits):
    out = subprocess.run([sys.executable, str(MR / "rain_mapper.py")], input="".join(sp),
                         capture_output=True, text=True, env=env, check=True).stdout.splitlines()
    print(f"map task {i}: {len(sp):,} lines -> {len(out):,} (key,value) pairs   e.g. {out[0]!r}")
    map_out += out

partitions = [[], []]
for kv in map_out:                                         # SHUFFLE: hash(key) mod R
    partitions[zlib.crc32(kv.split("\\t")[0].encode()) % 2].append(kv)
rows = []
for j, part in enumerate(partitions):
    part.sort(key=lambda s: s.split("\\t")[0])             # SORT
    out = subprocess.run([sys.executable, str(MR / "rain_reducer.py")], input="\\n".join(part) + "\\n",
                         capture_output=True, text=True, check=True).stdout.splitlines()
    print(f"reduce task {j}: {len(part):,} values -> {len(out)} keys")
    rows += out
cols = ["basin","month","station_days","total_mm","mean_mm","rain_days","heavy_days","max_mm"]
mr = pd.DataFrame([r.split("\\t") for r in rows], columns=cols)
mr[cols[2:]] = mr[cols[2:]].apply(pd.to_numeric)
mr = mr.sort_values(["basin","month"]).reset_index(drop=True)
print("invalid records dropped in map:", len(lines) - 1 - len(map_out))
mr.head()"""),
    md("## A2. The same job with Spark RDDs (MapReduce style)\n`map` emits (key, value); `reduceByKey` combines on each partition, shuffles, then reduces. The station→basin table is **broadcast** (like Hadoop's distributed cache)."),
    code("""spark = get_spark("Task4"); sc = spark.sparkContext
lookup = sc.broadcast(pd.read_csv(RAW / "stations.csv").set_index("station_id")["basin"].str.replace(" ", "_").to_dict())
raw = sc.textFile(str(RAW / "rainfall_daily.csv"), 4); header = raw.first()

def parse(l):
    s, d, v = l.split(","); return s, d, float(v)

rdd = (raw.filter(lambda l: l != header).map(parse)
          .filter(lambda r: 0 <= r[2] <= 400)
          .map(lambda r: (f"{lookup.value[r[0]]}|{r[1][:7]}", (r[2], 1, int(r[2] >= 1), int(r[2] >= 50), r[2])))
          .reduceByKey(lambda a, b: (a[0]+b[0], a[1]+b[1], a[2]+b[2], a[3]+b[3], max(a[4], b[4]))))
print("partitions:", rdd.getNumPartitions())
print("lineage (DAG):\\n", rdd.toDebugString().decode())
rdd.take(3)"""),
    md("## A3. Spark DataFrame: declarative, optimised by Catalyst"),
    code("""stations = (spark.read.csv(str(RAW / "stations.csv"), header=True, inferSchema=True)
                .select("station_id", F.regexp_replace("basin", " ", "_").alias("basin")))
rain = spark.read.csv(str(RAW / "rainfall_daily.csv"), header=True, inferSchema=True)
monthly = (rain.where(F.col("rainfall_mm").between(0, 400))
               .join(F.broadcast(stations), "station_id")
               .groupBy("basin", F.date_format("date", "yyyy-MM").alias("month"))
               .agg(F.count("*").alias("station_days"), F.round(F.sum("rainfall_mm"), 1).alias("total_mm"),
                    F.round(F.avg("rainfall_mm"), 2).alias("mean_mm"),
                    F.sum((F.col("rainfall_mm") >= 1).cast("int")).alias("rain_days"),
                    F.sum((F.col("rainfall_mm") >= 50).cast("int")).alias("heavy_days"),
                    F.max("rainfall_mm").alias("max_mm"))
               .orderBy("basin", "month"))
monthly.explain()          # partial HashAggregate -> Exchange (shuffle) -> final HashAggregate
df = monthly.toPandas()
df.head()"""),
    md("### Do all three implementations agree?"),
    code("""a = mr.set_index(["basin","month"]).sort_index()
b = df.set_index(["basin","month"]).sort_index().astype(a.dtypes.to_dict())
print("MapReduce == Spark DataFrame:", np.allclose(a.values, b.values, atol=0.051), f"({len(b)} rows)")"""),
    md("### Results: annual rainfall per station by basin"),
    code("""df["year"] = df.month.str[:4]
df["station_month_mm"] = df.mean_mm * pd.to_datetime(df.month).dt.days_in_month
annual = df.pivot_table(index="basin", columns="year", values="station_month_mm", aggfunc="sum").round(0)
annual["heavy_days_2023_25"] = df.groupby("basin").heavy_days.sum()
annual.sort_values("2024", ascending=False)"""),
    md("## B. River levels: sustained flood-threshold exceedance\n1. **Broadcast join** of thresholds\n2. **3-hour rolling median** (removes 1-hour sensor spikes)\n3. **Gaps-and-islands**: a flood = ≥ 3 consecutive hours above threshold"),
    code("""river = spark.read.parquet(str(LAKE / "cleaned" / "river_levels_hourly"))
thr = (spark.read.parquet(str(LAKE / "cleaned" / "stations")).where("has_river_gauge")
            .select("station_id", "station_name", "flood_threshold_m"))
w = Window.partitionBy("station_id").orderBy("timestamp")
lvl, prev, nxt = F.col("water_level_m"), F.lag("water_level_m").over(w), F.lead("water_level_m").over(w)
flags = (river.where(lvl.isNotNull()).join(F.broadcast(thr), "station_id")
    .withColumn("level_smooth", F.when(prev.isNull() | nxt.isNull(), lvl)
                .otherwise(lvl + prev + nxt - F.greatest(lvl, prev, nxt) - F.least(lvl, prev, nxt)))
    .withColumn("above", (F.col("level_smooth") > F.col("flood_threshold_m")).cast("int"))
    .withColumn("changed", (F.col("above") != F.lag("above", 1, -1).over(w)).cast("int"))
    .withColumn("run_id", F.sum("changed").over(w))
    .withColumn("run_hours", F.count("*").over(Window.partitionBy("station_id", "run_id"))))
floods = flags.where("above = 1 AND run_hours >= 3")
s = flags.agg(F.sum((lvl > F.col("flood_threshold_m")).cast("int")).alias("raw"), F.sum("above").alias("smooth")).first()
print(f"hours above threshold: raw {s['raw']:,} | after median filter {s['smooth']:,} | sustained {floods.count():,}")
(floods.groupBy("station_id", "station_name")
       .agg(F.countDistinct("run_id").alias("flood_events"), F.countDistinct(F.to_date("timestamp")).alias("flood_days"),
            F.count("*").alias("flood_hours"), F.round(F.max(F.col("level_smooth") - F.col("flood_threshold_m")), 2).alias("peak_above_m"))
       .orderBy(F.desc("flood_days")).toPandas())"""),
    md("## Figures (produced by `src/04_distributed_processing.py`)"),
    code("""from IPython.display import Image, display
for f in ["task4_mapreduce_flow.png", "task4_rainfall_heatmap.png", "task4_flood_days.png"]:
    display(Image(filename=str(ROOT / "diagrams" / f), width=900))
spark.stop()"""),
])


NOTEBOOKS["task5"] = ("Task5_Spark_Analytics.ipynb", [
    md("""
# Task 5: Spark DataFrames and Spark SQL
**CAI 7200, Question 2: Environmental Monitoring & Disaster Prediction**

Filtering, grouping, aggregation and **identification of unusual observations** on the
environmental data lake, using both the **DataFrame API** and **Spark SQL**.
"""),
    code(SETUP + """
import re
from pyspark.sql import functions as F, Window
spark = get_spark("Task5")"""),
    md("## 1. Load the lake and register SQL views\nThe satellite file is **nested JSON**: Spark infers its schema on read."),
    code("""rain = spark.read.parquet(str(LAKE / "cleaned" / "rainfall_daily"))
river = spark.read.parquet(str(LAKE / "cleaned" / "river_levels_hourly"))
iot = spark.read.parquet(str(LAKE / "cleaned" / "iot_sensors_hourly"))
stations = spark.read.parquet(str(LAKE / "cleaned" / "stations"))
satellite = spark.read.json(str(RAW / "satellite_ndvi.jsonl"))
for name, df in [("rainfall", rain), ("river", river), ("iot", iot), ("stations", stations), ("satellite", satellite)]:
    df.createOrReplaceTempView(name)
    print(f"{name:10s} {df.count():>9,} rows")
satellite.printSchema()"""),
    md("## 2. Filtering\n### 2a. Heavy-rain days in the Lake Kyoga basin, Mar–May 2024: DataFrame vs SQL"),
    code("""f_df = (rain.where((F.col("basin") == "Lake_Kyoga") & (F.col("year") == 2024) & F.col("month").between(3, 5)
                   & (F.col("rainfall_mm") >= 50) & (F.col("rainfall_mm") <= 400))
            .join(stations.select("station_id", "station_name", "district"), "station_id")
            .select("date", "station_id", "station_name", "district", "rainfall_mm").orderBy(F.desc("rainfall_mm")))
f_sql = spark.sql(\"\"\"
    SELECT r.date, r.station_id, s.station_name, s.district, r.rainfall_mm
    FROM rainfall r JOIN stations s ON r.station_id = s.station_id
    WHERE r.basin = 'Lake_Kyoga' AND r.year = 2024 AND r.month BETWEEN 3 AND 5 AND r.rainfall_mm BETWEEN 50 AND 400
    ORDER BY r.rainfall_mm DESC\"\"\")
norm = lambda d: re.sub(r"#\\d+L?|[()]", "", d._jdf.queryExecution().optimizedPlan().toString())
print("identical optimised plans:", norm(f_df) == norm(f_sql))
f_sql.toPandas()"""),
    md("### 2b. Nested JSON: satellite scenes showing vegetation stress and heat"),
    code("""spark.sql(\"\"\"
    SELECT acquired, region.district AS district, indices.ndvi AS ndvi,
           indices.land_surface_temp_c AS lst_c, cloud_cover_pct
    FROM satellite
    WHERE indices.ndvi < 0.30 AND indices.land_surface_temp_c > 35 AND cloud_cover_pct < 30
    ORDER BY acquired\"\"\").toPandas()"""),
    md("## 3. Grouping and aggregation\n### 3a. SQL: seasonal rainfall anomaly (drought indicator)"),
    code("""drought = spark.sql(\"\"\"
    WITH season AS (SELECT station_id, basin, year, SUM(rainfall_mm) AS season_mm FROM rainfall
                    WHERE month BETWEEN 6 AND 10 AND rainfall_mm BETWEEN 0 AND 400 GROUP BY station_id, basin, year),
         baseline AS (SELECT station_id, AVG(season_mm) AS base_mm FROM season WHERE year IN (2023, 2024) GROUP BY station_id)
    SELECT s.basin, ROUND(AVG(b.base_mm)) AS baseline_mm, ROUND(AVG(s.season_mm)) AS jun_oct_2025_mm,
           ROUND(100 * (SUM(s.season_mm) / SUM(b.base_mm) - 1), 1) AS anomaly_pct,
           CASE WHEN SUM(s.season_mm) / SUM(b.base_mm) < 0.5 THEN 'SEVERE DROUGHT'
                WHEN SUM(s.season_mm) / SUM(b.base_mm) < 0.8 THEN 'DRY'
                WHEN SUM(s.season_mm) / SUM(b.base_mm) > 1.2 THEN 'WET' ELSE 'NORMAL' END AS status
    FROM season s JOIN baseline b ON s.station_id = b.station_id
    WHERE s.year = 2025 GROUP BY s.basin ORDER BY anomaly_pct\"\"\")
drought.toPandas()"""),
    md("### 3b. DataFrame: fire-danger days (Tmax ≥ 30 °C and min humidity ≤ 35 %) with pivot"),
    code("""daily = (iot.where(F.col("temperature_c").between(-20, 50))
            .groupBy("station_id", "basin", "year", F.to_date("timestamp").alias("date"))
            .agg(F.max("temperature_c").alias("tmax"), F.min("humidity_pct").alias("hmin")))
(daily.withColumn("fire_danger", ((F.col("tmax") >= 30) & (F.col("hmin") <= 35)).cast("int"))
      .groupBy("basin").pivot("year", [2023, 2024, 2025]).agg(F.sum("fire_danger"))
      .orderBy(F.desc("2025")).toPandas())"""),
    md("### 3c. SQL window functions: worst 3-day storm per station, top 3 per basin"),
    code("""spark.sql(\"\"\"
    WITH rolling AS (SELECT station_id, basin, date,
                            SUM(rainfall_mm) OVER (PARTITION BY station_id ORDER BY date
                                                   ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS rain_3day_mm
                     FROM rainfall WHERE rainfall_mm BETWEEN 0 AND 400),
         station_max AS (SELECT * FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY station_id ORDER BY rain_3day_mm DESC) AS r1
                                        FROM rolling) WHERE r1 = 1)
    SELECT basin, rnk, station_id, CAST(date AS DATE) AS end_date, ROUND(rain_3day_mm, 1) AS rain_3day_mm
    FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY basin ORDER BY rain_3day_mm DESC) AS rnk FROM station_max)
    WHERE rnk <= 3 ORDER BY basin, rnk\"\"\").toPandas()"""),
    md("### 3d. Join + correlation: how quickly do rivers respond to rain?"),
    code("""river_daily = (river.where(F.col("water_level_m").between(0, 20))
                    .groupBy("station_id", F.to_date("timestamp").alias("date"))
                    .agg(F.expr("percentile_approx(water_level_m, 0.5)").alias("level_m")))
rd = (rain.select("station_id", F.to_date("date").alias("date"), "rainfall_mm")
          .where(F.col("rainfall_mm").between(0, 400)).join(river_daily, ["station_id", "date"]))
wd = Window.partitionBy("station_id").orderBy("date")
for k in range(5):
    rd = rd.withColumn(f"rain_lag{k}", F.lag("rainfall_mm", k).over(wd))
lag = rd.groupBy("station_id").agg(*[F.corr(f"rain_lag{k}", "level_m").alias(f"lag_{k}d") for k in range(5)]).toPandas()
lag.drop(columns="station_id").mean().round(3)"""),
    md("## 4. Identifying unusual observations\n### 4a. River levels: missing, out-of-range, spikes (rate of change), flat-lines (stuck sensor)"),
    code("""w = Window.partitionBy("station_id").orderBy("timestamp")
lvl = F.col("water_level_m")
prev = F.coalesce(F.lag(lvl, 1).over(w), F.lag(lvl, 2).over(w))
nxt = F.coalesce(F.lead(lvl, 1).over(w), F.lead(lvl, 2).over(w))
r = (river.join(F.broadcast(stations.select("station_id", "flood_threshold_m")), "station_id")
     .withColumn("rise_m", lvl - prev).withColumn("fall_m", lvl - nxt)
     .withColumn("chg", F.when(lvl == F.lag(lvl).over(w), 0).otherwise(1))
     .withColumn("run_id", F.sum("chg").over(w))
     .withColumn("run_len", F.count("*").over(Window.partitionBy("station_id", "run_id")))
     .withColumn("qc_flag", F.when(lvl.isNull() | F.isnan(lvl), "MISSING")
                            .when((lvl < 0) | (lvl > 20), "OUT_OF_RANGE")
                            .when((F.col("rise_m") > 1.5) & (F.col("fall_m") > 1.5), "SPIKE")
                            .when(F.col("run_len") >= 6, "FLATLINE").otherwise("OK"))).cache()
r.groupBy("qc_flag").count().orderBy(F.desc("count")).toPandas()"""),
    md("### 4b. Unusual but real: sustained floods on valid data"),
    code("""ev = (r.where("qc_flag = 'OK'")
        .withColumn("above", (lvl > F.col("flood_threshold_m")).cast("int"))
        .withColumn("c2", F.when(F.col("above") == F.lag("above").over(w), 0).otherwise(1))
        .withColumn("ev_id", F.sum("c2").over(w)).where("above = 1")
        .groupBy("station_id", "ev_id").agg(F.min("timestamp").alias("start"), F.max("timestamp").alias("end"),
                                            F.count("*").alias("hours"),
                                            F.round(F.max(lvl - F.col("flood_threshold_m")), 2).alias("peak_above_m"))
        .where("hours >= 3"))
print("genuine flood events:", ev.count())
ev.orderBy(F.desc("peak_above_m")).drop("ev_id").limit(5).toPandas()"""),
    md("### 4c. IoT temperature: classic z-score vs robust z-score (median/MAD)"),
    code("""grp = ["station_id", "year", "month"]
st = iot.groupBy(*grp).agg(F.avg("temperature_c").alias("mu"), F.stddev("temperature_c").alias("sd"),
                           F.expr("percentile_approx(temperature_c, 0.5)").alias("med"))
t = iot.join(st, grp).withColumn("absdev", F.abs(F.col("temperature_c") - F.col("med")))
t = (t.join(t.groupBy(*grp).agg(F.expr("percentile_approx(absdev, 0.5)").alias("mad")), grp)
      .withColumn("z", (F.col("temperature_c") - F.col("mu")) / F.col("sd"))
      .withColumn("z_robust", 0.6745 * (F.col("temperature_c") - F.col("med")) / F.col("mad"))).cache()
t.agg(F.sum((F.abs("z") > 3).cast("int")).alias("classic_z>3"),
      F.sum((F.abs("z_robust") > 3.5).cast("int")).alias("robust_z>3.5"),
      F.sum((~F.col("temperature_c").between(-20, 50)).cast("int")).alias("outside -20..50C")).toPandas()"""),
    md("### 4d. Rainfall: IQR outliers vs physical limits (unusual ≠ wrong)"),
    code("""q = rain.where("rainfall_mm >= 1").groupBy("station_id").agg(F.expr("percentile_approx(rainfall_mm, array(0.25, 0.75))").alias("q"))
rq = (rain.join(q, "station_id").withColumn("fence", F.col("q")[1] + 3 * (F.col("q")[1] - F.col("q")[0]))
          .withColumn("rain_class", F.when(F.col("rainfall_mm").isNull() | F.isnan("rainfall_mm"), "MISSING")
                                     .when((F.col("rainfall_mm") < 0) | (F.col("rainfall_mm") > 400), "INVALID")
                                     .when(F.col("rainfall_mm") > F.col("fence"), "EXTREME EVENT (real)")
                                     .otherwise("NORMAL")))
rq.groupBy("rain_class").agg(F.count("*").alias("days"), F.min("rainfall_mm").alias("min_mm"),
                             F.max("rainfall_mm").alias("max_mm")).orderBy("rain_class").toPandas()"""),
    md("### 4e. Detection accuracy vs the ground-truth answer key\n(full scoring of all methods: `src/05_spark_analytics.py`, output `outputs/task5/qc_detection_evaluation.csv`)"),
    code("""pd.read_csv(ROOT / "outputs" / "task5" / "qc_detection_evaluation.csv")"""),
    md("## Figures"),
    code("""from IPython.display import Image, display
for f in ["task5_drought_anomaly.png", "task5_river_anomalies.png"]:
    display(Image(filename=str(ROOT / "diagrams" / f), width=900))
spark.stop()"""),
])


NOTEBOOKS["task6"] = ("Task6_Realtime_Streaming.ipynb", [
    md("""
# Task 6: Real-time Analytics: Streaming Flood Warnings
**CAI 7200, Question 2: Environmental Monitoring & Disaster Prediction**

A working, laptop-scale **speed layer**: river-gauge messages are replayed as a live stream
(19–23 March 2024, the Kasese flood, 1 simulated hour per second) and processed with
**Spark Structured Streaming**:
event-time sliding windows → watermark → window median → alert level → alert **only on change**.

In production the file source is replaced by **Kafka** and the status table by **Cassandra** (see report §6.4).
"""),
    code(SETUP + """
import subprocess, re
SRC = (ROOT / "src" / "06_streaming_flood_alerts.py").read_text(encoding="utf-8")
def show(start, end):
    \"\"\"print the part of the script between two marker strings\"\"\"
    print(SRC[SRC.index(start): SRC.index(end)].rstrip())"""),
    md("## 1. The message format\nEach reading arrives as a JSON message shaped like the MQTT payload from the gauge (device id, event time, payload, and the time it was sent)."),
    code("""show("def producer", "spark = get_spark")"""),
    md("## 2. The streaming query\n* `readStream` with an explicit schema (streams cannot infer one)\n* **stateless QC**: drop impossible levels\n* `withWatermark(\"event_time\", \"3 hours\")`: wait up to 3 h for late data, then drop the state\n* `window(\"event_time\", \"3 hours\", \"1 hour\")`: a **sliding** 3-hour window, updated hourly\n* **median** of the window, so a single-reading spike cannot cause an alert"),
    code("""show("raw = spark.readStream", "thr = gauges")"""),
    md("## 3. The alert logic (`foreachBatch` sink)\nState persists across micro-batches: current status per station, the newest event seen, and the last window assessed. An alert is written only when a station **changes** level."),
    code("""show("def classify", "print(f\\"Streaming query started")"""),
    md("## 4. Run it live\nThe script is run with `TASK6_OUT` set, so this fresh run writes to `outputs/task6/notebook_run/` and does not overwrite the results quoted in the report. It takes about 3 minutes (120 simulated hours plus the batch comparison)."),
    code("""run_dir = ROOT / "outputs" / "task6" / "notebook_run"
r = subprocess.run([sys.executable, str(ROOT / "src" / "06_streaming_flood_alerts.py")],
                   capture_output=True, text=True, env={**os.environ, "TASK6_OUT": str(run_dir)})
print("exit code:", r.returncode)
print("\\n".join(l for l in r.stdout.splitlines() if "ALERT" in l or "Streaming query" in l))"""),
    md("## 5. Alerts issued, and are they reproducible?\nTiming varies between runs (it is a live system), but the **alerts must not**: they depend only on event time, not on how readings fall into micro-batches."),
    code("""cols = ["station_id", "window_end", "from", "to", "action", "median_level_m", "threshold_m"]
fresh = pd.read_csv(run_dir / "alerts_log.csv")
report = pd.read_csv(ROOT / "outputs" / "task6" / "alerts_log.csv")
print("same alerts as the run in the report:", fresh[cols].equals(report[cols]))
fresh[cols + ["latency_s"]]"""),
    md("## 6. Performance: micro-batches and end-to-end latency\nLatency = time from the gauge *sending* the message to the alert decision being written."),
    code("""prog = pd.read_csv(run_dir / "stream_progress.csv")
lat = pd.read_csv(run_dir / "latency.csv")
pd.DataFrame({"micro-batches": [len(prog)],
              "median batch duration (s)": [round(prog.trigger_ms.median() / 1000, 2)],
              "latency median (s)": [round(lat.latency_s.median(), 1)],
              "latency p95 (s)": [round(lat.latency_s.quantile(0.95), 1)],
              "latency max (s)": [round(lat.latency_s.max(), 1)]})"""),
    md("## 7. Robustness tests: spike and late data\n* **Spike**: +6 m at ST16 for one hour. The window *median* ignores it, so there is no false alarm.\n* **Late data**: ST12 readings for 06:00–09:00 arrive 2 h late. They are still inside the 3 h watermark, so every affected window ends with all 3 readings."),
    code("""pd.read_csv(run_dir / "injected_tests.csv")"""),
    md("## 8. Batch vs streaming on all historical floods\nFor each real flood event (after QC), how long after the river crossed its threshold would the warning be issued, and would it come before the peak?"),
    code("""pd.read_csv(run_dir / "batch_vs_stream_summary.csv")"""),
    md("## 9. Figure"),
    code("""from IPython.display import Image, display
display(Image(filename=str(run_dir / "task6_streaming_alerts.png"), width=950))"""),
])


NOTEBOOKS["task7"] = ("Task7_Predictive_Analytics.ipynb", [
    md("""
# Task 7: Predictive Analytics: Flood-Onset Prediction with Spark MLlib
**CAI 7200, Question 2: Environmental Monitoring & Disaster Prediction**

*Given everything known at hour t, will this river gauge start a sustained flood within the next 6 hours?*

Training the 3 models, 2 rule baselines, the ablation and the horizon study takes about 10 minutes, so it runs
in `src/07_flood_prediction.py`. That script saves (1) the modelling table to the lake's CURATED zone
(`curated/flood_features`) and (2) the chosen Spark ML Pipeline to `models/flood_onset_6h`.
This notebook **reloads both, re-scores the held-back 2025 test year live**, and checks the
result against the report.
"""),
    code(SETUP + """
from pyspark.sql import functions as F
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.ml.evaluation import BinaryClassificationEvaluator
spark = get_spark("Task7")
OUT7 = ROOT / "outputs" / "task7"
SRC = (ROOT / "src" / "07_flood_prediction.py").read_text(encoding="utf-8")
def show(start, end):
    print(SRC[SRC.index(start): SRC.index(end)].rstrip())"""),
    md("## 1. Labels: flood events from the quality-controlled river table (Task 5)"),
    code("""show("# flood events = runs", "events = ev.toPandas()")"""),
    md("## 2. Features: only what is known at hour t\nGauge features use readings up to hour *t*; rainfall and soil use **completed previous days** (rain is a daily total)."),
    code("""show("# 2a. gauge features", "# 2b. rainfall features")"""),
    code("""show("# 2b. rainfall features", "# 2c. soil moisture")"""),
    md("## 3. The modelling table (from the CURATED zone) and the time-based split"),
    code("""feat = spark.read.parquet(str(LAKE / "curated" / "flood_features"))
print(f"{feat.count():,} gauge-hours, {len(feat.columns)} columns")
(feat.groupBy("split").agg(F.count("*").alias("rows"), F.sum("label_6h").cast("int").alias("positive_rows"),
                           F.min("timestamp").alias("from"), F.max("timestamp").alias("to"))
     .withColumn("positive_pct", F.round(100 * F.col("positive_rows") / F.col("rows"), 2))
     .orderBy("from").toPandas())"""),
    md("## 4. Model selection results (fit on train, chosen on validation, scored once on test)"),
    code("""pd.read_csv(OUT7 / "model_comparison.csv")[["model", "params", "threshold", "val_pr_auc", "test_pr_auc",
                                                "test_roc_auc", "precision", "recall", "f1", "f2"]].round(3)"""),
    md("## 5. Reload the saved pipeline and re-score 2025 live\nThis is exactly what the streaming job does in production: `PipelineModel.load` → `transform`."),
    code("""model = PipelineModel.load(str(ROOT / "models" / "flood_onset_6h"))
threshold = float((ROOT / "models" / "flood_onset_6h" / "alert_threshold.txt").read_text())
print("pipeline stages:", [type(s).__name__ for s in model.stages], "| alert threshold:", round(threshold, 3))
test = feat.where("split = 'test'")
scored = (model.transform(test).withColumn("p_flood_6h", vector_to_array("probability")[1])
               .withColumn("alert", (F.col("p_flood_6h") >= threshold).cast("int")))
ev = BinaryClassificationEvaluator(labelCol="label_6h", rawPredictionCol="rawPrediction", metricName="areaUnderPR")
print("test PR-AUC (live):", round(ev.evaluate(scored), 3))
cm = scored.groupBy("label_6h").pivot("alert", [1, 0]).count().orderBy(F.desc("label_6h")).toPandas()
cm.columns = ["actual (1 = flood within 6 h)", "predicted: alert", "predicted: no alert"]
cm"""),
    code("""live = cm.iloc[:, 1:].values.ravel().tolist()
saved = pd.read_csv(OUT7 / "confusion_matrix_test.csv", index_col=0).values.ravel().tolist()
print("live confusion matrix == report:", live == saved)"""),
    md("## 6. Event level: was each 2025 flood warned, and how early?"),
    code("""pd.read_csv(OUT7 / "event_level_evaluation.csv")"""),
    md("## 7. Does the rainfall forecast help? How far ahead can we predict?"),
    code("""display(pd.read_csv(OUT7 / "ablation_forecast.csv"))
pd.read_csv(OUT7 / "horizon_sensitivity.csv")"""),
    md("## 8. Figures"),
    code("""from IPython.display import Image
for f in ["task7_pr_curves.png", "task7_forecast_example.png", "task7_feature_importance.png"]:
    display(Image(filename=str(ROOT / "diagrams" / f), width=850))
spark.stop()"""),
])


NOTEBOOKS["task8"] = ("Task8_Hadoop_vs_Spark.ipynb", [
    md("""
# Task 8: Technology Justification: Hadoop MapReduce vs Spark
**CAI 7200, Question 2: Environmental Monitoring & Disaster Prediction**

The key technical difference between the two engines is **where intermediate data lives**:
MapReduce writes it to disk between every job, while Spark can **cache** it in memory.
This matters most for **iterative** work (machine learning) and least for one-pass batch jobs.

The benchmark runs k-means (10 iterations) on 657,400 IoT readings with both I/O patterns,
plus a one-pass job. It takes about 1 minute.
"""),
    code(SETUP + """
import subprocess
SRC = (ROOT / "src" / "08_hadoop_vs_spark_benchmark.py").read_text(encoding="utf-8")
def show(start, end):
    print(SRC[SRC.index(start): SRC.index(end)].rstrip())"""),
    md("## 1. One k-means iteration = one map (assign to nearest centre) + one reduce (average per cluster)"),
    code("""show("def kmeans_step", "# ------------------------------------------------------------------ A. MapReduce pattern")"""),
    md("## 2. Run the benchmark\nWritten to `outputs/task8/notebook_run/`, so the run quoted in the report is not overwritten. Timings vary a little from run to run; the answers do not."),
    code("""run_dir = ROOT / "outputs" / "task8" / "notebook_run"
r = subprocess.run([sys.executable, str(ROOT / "src" / "08_hadoop_vs_spark_benchmark.py")], capture_output=True, text=True,
                   env={**os.environ, "TASK8_OUT": str(run_dir)})
print("exit code:", r.returncode)
print("\\n".join(l for l in r.stdout.splitlines() if l.strip()))"""),
    md("## 3. Results"),
    code("""OUT8 = run_dir
display(pd.read_csv(OUT8 / "iterative_summary.csv"))
display(pd.read_csv(OUT8 / "one_pass_benchmark.csv"))
pd.read_csv(OUT8 / "kmeans_clusters.csv")"""),
    md("""**Reading the results**
* **Iterative job:** Spark is faster because the data is parsed once and every later pass reads memory.
* **One-pass job:** caching only adds cost. Disk-based processing (the MapReduce model) is adequate here.
* On a real cluster the gap is larger: each MapReduce job also has 10–30 s of start-up, and reads HDFS over the network.
  The original Spark paper reports up to 20× for iterative machine learning (Zaharia et al., 2012)."""),
    code("""from IPython.display import Image
display(Image(filename=str(run_dir / "task8_iterative_benchmark.png"), width=850))"""),
])


def build(key: str) -> None:
    fname, cells = NOTEBOOKS[key]
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3 (CAI7200 .venv)", "language": "python"}
    path = NB_DIR / fname
    print(f"Executing {fname} ...", flush=True)
    ExecutePreprocessor(timeout=900, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(NB_DIR)}})
    nbf.write(nb, path)
    print(f"  saved {path}")


if __name__ == "__main__":
    for k in (sys.argv[1:] or NOTEBOOKS):
        build(k)
