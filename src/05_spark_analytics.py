"""
05_spark_analytics.py
---------------------
Task 5: Spark DataFrames and Spark SQL on the environmental data lake.

  Part 1  Load lake tables as DataFrames and register them as SQL views
  Part 2  FILTERING        (DataFrame API and SQL side by side; nested JSON)
  Part 3  GROUPING & AGGREGATION (seasonal drought anomaly, fire-weather days,
                           top storms with window ranking, rainfall -> river lag correlation)
  Part 4  UNUSUAL OBSERVATIONS (rule-based, statistical z-score / robust z / IQR,
                           rate-of-change spikes, flat-line sensors), classified as
                           SENSOR FAULT vs REAL EXTREME EVENT, then scored against the
                           ground-truth answer key
  Part 5  Write a quality-controlled table (qc_flag) back to the lake

Outputs: outputs/task5/*.csv, diagrams/task5_*.png, data/lake/curated/river_levels_qc/

Run:  .venv\\Scripts\\python.exe src\\05_spark_analytics.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from spark_session import LAKE, RAW, ROOT, get_spark  # noqa: E402

from pyspark.sql import Window  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

OUT = ROOT / "outputs" / "task5"
OUT.mkdir(parents=True, exist_ok=True)
FIG = ROOT / "diagrams"
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)


def banner(t):
    print("\n" + "=" * 90 + f"\n{t}\n" + "=" * 90)


def show(df_spark_or_pd, name=None, n=20):
    pdf = df_spark_or_pd if isinstance(df_spark_or_pd, pd.DataFrame) else df_spark_or_pd.toPandas()
    print(pdf.head(n).to_string(index=False))
    if name:
        pdf.to_csv(OUT / f"{name}.csv", index=False)
    return pdf


def normalised_plan(df) -> str:
    """Optimised logical plan with expression IDs (#123) and brackets removed, for comparing
    two queries (A AND (B AND C)) vs ((A AND B) AND C) is the same condition."""
    return re.sub(r"#\d+L?|[()]", "", df._jdf.queryExecution().optimizedPlan().toString())


spark = get_spark("Task5-SparkAnalytics")

# =============================================================================
# PART 1. Load the lake and register SQL views
# =============================================================================
banner("PART 1. Load CLEANED-zone tables as DataFrames and register SQL views")
rain = spark.read.parquet(str(LAKE / "cleaned" / "rainfall_daily"))
river = spark.read.parquet(str(LAKE / "cleaned" / "river_levels_hourly"))
iot = spark.read.parquet(str(LAKE / "cleaned" / "iot_sensors_hourly"))
stations = spark.read.parquet(str(LAKE / "cleaned" / "stations"))
satellite = spark.read.json(str(RAW / "satellite_ndvi.jsonl"))        # nested JSON, read as-is

for name, df in [("rainfall", rain), ("river", river), ("iot", iot),
                 ("stations", stations), ("satellite", satellite)]:
    df.createOrReplaceTempView(name)
    print(f"  view {name:10s} {df.count():>9,} rows  {len(df.columns):>2} columns")
print("\n  Schema of the nested satellite JSON (schema inferred on read):")
satellite.printSchema()

# =============================================================================
# PART 2. FILTERING
# =============================================================================
banner("PART 2a. Filter: heavy-rain days (>= 50 mm) in the Lake Kyoga basin, Mar-May 2024")
f_df = (rain.where((F.col("basin") == "Lake_Kyoga") & (F.col("year") == 2024)
                   & F.col("month").between(3, 5) & (F.col("rainfall_mm") >= 50)
                   & (F.col("rainfall_mm") <= 400))
            .join(stations.select("station_id", "station_name", "district"), "station_id")
            .select("date", "station_id", "station_name", "district", "rainfall_mm")
            .orderBy(F.desc("rainfall_mm")))
f_sql = spark.sql("""
    SELECT r.date, r.station_id, s.station_name, s.district, r.rainfall_mm
    FROM   rainfall r JOIN stations s ON r.station_id = s.station_id
    WHERE  r.basin = 'Lake_Kyoga' AND r.year = 2024 AND r.month BETWEEN 3 AND 5
      AND  r.rainfall_mm BETWEEN 50 AND 400
    ORDER  BY r.rainfall_mm DESC
""")
heavy = show(f_df, "filter_heavy_rain_kyoga_mam2024")
print(f"\n  DataFrame rows = {f_df.count()}, SQL rows = {f_sql.count()}")
print("  Same optimised plan for DataFrame and SQL versions:",
      normalised_plan(f_df) == normalised_plan(f_sql))

banner("PART 2b. Filter nested JSON: satellite scenes signalling vegetation stress / fire risk")
stress = spark.sql("""
    SELECT acquired, region.district AS district, region.basin AS basin,
           indices.ndvi AS ndvi, indices.land_surface_temp_c AS lst_c, cloud_cover_pct
    FROM   satellite
    WHERE  indices.ndvi < 0.30                -- sparse / stressed vegetation
      AND  indices.land_surface_temp_c > 35   -- very hot surface
      AND  cloud_cover_pct < 30               -- reliable (cloud-free) observation
    ORDER  BY acquired
""")
stress_pd = show(stress, "filter_satellite_stress")
print("\n  scenes by district/year:")
print(stress_pd.assign(year=stress_pd.acquired.str[:4]).groupby(["district", "year"]).size().to_string())

# =============================================================================
# PART 3. GROUPING AND AGGREGATION
# =============================================================================
banner("PART 3a. SQL: Jun-Oct rainfall anomaly 2025 vs 2023-24 baseline, by basin (drought)")
drought = spark.sql("""
    WITH season AS (                       -- Jun-Oct rainfall per station per year
        SELECT station_id, basin, year, SUM(rainfall_mm) AS season_mm
        FROM   rainfall
        WHERE  month BETWEEN 6 AND 10 AND rainfall_mm BETWEEN 0 AND 400
        GROUP  BY station_id, basin, year
    ),
    baseline AS (
        SELECT station_id, AVG(season_mm) AS base_mm
        FROM   season WHERE year IN (2023, 2024)
        GROUP  BY station_id
    )
    SELECT s.basin,
           COUNT(*)                                          AS stations,
           ROUND(AVG(b.base_mm), 0)                          AS baseline_mm,
           ROUND(AVG(s.season_mm), 0)                        AS jun_oct_2025_mm,
           ROUND(100 * (SUM(s.season_mm) / SUM(b.base_mm) - 1), 1) AS anomaly_pct,
           CASE WHEN SUM(s.season_mm) / SUM(b.base_mm) < 0.5 THEN 'SEVERE DROUGHT'
                WHEN SUM(s.season_mm) / SUM(b.base_mm) < 0.8 THEN 'DRY'
                WHEN SUM(s.season_mm) / SUM(b.base_mm) > 1.2 THEN 'WET'
                ELSE 'NORMAL' END                            AS status
    FROM   season s JOIN baseline b ON s.station_id = b.station_id
    WHERE  s.year = 2025
    GROUP  BY s.basin
    ORDER  BY anomaly_pct
""")
drought_pd = show(drought, "agg_drought_anomaly_2025")

banner("PART 3b. DataFrame: fire-danger days (Tmax >= 30 C and min humidity <= 35 %) per basin per year")
daily_iot = (iot.where(F.col("temperature_c").between(-20, 50))          # exclude impossible values
                .groupBy("station_id", "basin", "year", F.to_date("timestamp").alias("date"))
                .agg(F.max("temperature_c").alias("tmax"), F.min("humidity_pct").alias("hmin"),
                     F.avg("soil_moisture_pct").alias("soil")))
fire = (daily_iot.withColumn("fire_danger", ((F.col("tmax") >= 30) & (F.col("hmin") <= 35)).cast("int"))
                 .groupBy("basin")
                 .pivot("year", [2023, 2024, 2025])
                 .agg(F.sum("fire_danger"))
                 .withColumnRenamed("2023", "days_2023").withColumnRenamed("2024", "days_2024")
                 .withColumnRenamed("2025", "days_2025")
                 .orderBy(F.desc("days_2025")))
fire_pd = show(fire, "agg_fire_danger_days")

banner("PART 3c. SQL window functions: worst 3-day storm per station, top 3 stations per basin")
storms = spark.sql("""
    WITH clean AS (
        SELECT station_id, basin, date, rainfall_mm
        FROM rainfall WHERE rainfall_mm BETWEEN 0 AND 400
    ),
    rolling AS (                             -- 3-day running total per station
        SELECT station_id, basin, date,
               SUM(rainfall_mm) OVER (PARTITION BY station_id ORDER BY date
                                      ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS rain_3day_mm
        FROM clean
    ),
    station_max AS (                         -- each station's single worst 3-day storm
        SELECT * FROM (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY station_id ORDER BY rain_3day_mm DESC) AS r1
            FROM rolling) WHERE r1 = 1
    ),
    ranked AS (                              -- then rank stations within each basin
        SELECT *, ROW_NUMBER() OVER (PARTITION BY basin ORDER BY rain_3day_mm DESC) AS rnk
        FROM station_max
    )
    SELECT basin, rnk, station_id, CAST(date AS DATE) AS end_date, ROUND(rain_3day_mm, 1) AS rain_3day_mm
    FROM ranked WHERE rnk <= 3
    ORDER BY basin, rnk
""")
storms_pd = show(storms, "agg_top_storms", n=24)

banner("PART 3d. Join + correlation: how many days does each river take to respond to rain?")
gauges = stations.where("has_river_gauge").select("station_id", "station_name")
river_daily = (river.where(F.col("water_level_m").between(0, 20))
                    .groupBy("station_id", F.to_date("timestamp").alias("date"))
                    .agg(F.expr("percentile_approx(water_level_m, 0.5)").alias("level_median_m")))
rd = (rain.select("station_id", F.to_date("date").alias("date"), "rainfall_mm")
          .where(F.col("rainfall_mm").between(0, 400))
          .join(river_daily, ["station_id", "date"]))
wd = Window.partitionBy("station_id").orderBy("date")
for k in range(0, 5):
    rd = rd.withColumn(f"rain_lag{k}", F.lag("rainfall_mm", k).over(wd))
lagcorr = (rd.groupBy("station_id")
             .agg(*[F.round(F.corr(f"rain_lag{k}", "level_median_m"), 3).alias(f"lag_{k}d") for k in range(5)])
             .join(gauges, "station_id").orderBy("station_id"))
lag_pd = show(lagcorr, "agg_rain_river_lag_correlation")
mean_lag = lag_pd[[f"lag_{k}d" for k in range(5)]].mean().round(3)
print("\n  mean correlation across gauges by lag:", mean_lag.to_dict())

# =============================================================================
# PART 4. IDENTIFYING UNUSUAL OBSERVATIONS
# =============================================================================
banner("PART 4a. River levels: rule-based + rate-of-change + flat-line detection")
w = Window.partitionBy("station_id").orderBy("timestamp")
lvl = F.col("water_level_m")
prev = F.coalesce(F.lag(lvl, 1).over(w), F.lag(lvl, 2).over(w))   # skip one missing reading
nxt = F.coalesce(F.lead(lvl, 1).over(w), F.lead(lvl, 2).over(w))
SPIKE_M, FLAT_HOURS = 1.5, 6

r = (river.join(F.broadcast(stations.select("station_id", "flood_threshold_m")), "station_id")
          .withColumn("rise_m", lvl - prev)
          .withColumn("fall_m", lvl - nxt)
          # flat-line: runs of identical consecutive values (real sensors always show some noise)
          .withColumn("chg", F.when(lvl == F.lag(lvl).over(w), 0).otherwise(1))
          .withColumn("run_id", F.sum("chg").over(w))
          .withColumn("run_len", F.count("*").over(Window.partitionBy("station_id", "run_id")))
          .withColumn("qc_flag",
              F.when(lvl.isNull() | F.isnan(lvl), "MISSING")
               .when((lvl < 0) | (lvl > 20), "OUT_OF_RANGE")
               .when((F.col("rise_m") > SPIKE_M) & (F.col("fall_m") > SPIKE_M), "SPIKE")
               .when(F.col("run_len") >= FLAT_HOURS, "FLATLINE")
               .otherwise("OK")))
r.cache()
river_flags = show(r.groupBy("qc_flag").count().orderBy(F.desc("count")), "qc_river_flag_counts")

print("\n  Examples of each fault type:")
show(r.where("qc_flag = 'SPIKE'").select("station_id", "timestamp", "water_level_m", "rise_m", "fall_m")
      .orderBy("timestamp").limit(3))
show(r.where("qc_flag = 'FLATLINE'").groupBy("station_id", "run_id")
      .agg(F.min("timestamp").alias("from"), F.max("timestamp").alias("to"),
           F.count("*").alias("hours"), F.first("water_level_m").alias("stuck_value_m")))

banner("PART 4b. Unusual but REAL: sustained flood events (level above threshold for >= 3 h on valid data)")
valid = r.where("qc_flag = 'OK'")
ev = (valid.withColumn("above", (lvl > F.col("flood_threshold_m")).cast("int"))
           .withColumn("c2", F.when(F.col("above") == F.lag("above").over(w), 0).otherwise(1))
           .withColumn("ev_id", F.sum("c2").over(w))
           .where("above = 1")
           .groupBy("station_id", "ev_id")
           .agg(F.min("timestamp").alias("start"), F.max("timestamp").alias("end"),
                F.count("*").alias("hours"),
                F.round(F.max(lvl - F.col("flood_threshold_m")), 2).alias("peak_above_m"))
           .where("hours >= 3"))
n_events = ev.count()
print(f"  flood events detected on quality-controlled data: {n_events}")
show(ev.orderBy(F.desc("peak_above_m")).drop("ev_id").limit(5))

banner("PART 4c. IoT temperature: classic z-score vs robust z-score (median/MAD) vs physical range")
grp = ["station_id", "year", "month"]
stats = iot.groupBy(*grp).agg(F.avg("temperature_c").alias("mu"), F.stddev("temperature_c").alias("sd"),
                              F.expr("percentile_approx(temperature_c, 0.5)").alias("med"))
t = iot.join(stats, grp).withColumn("absdev", F.abs(F.col("temperature_c") - F.col("med")))
mad = t.groupBy(*grp).agg(F.expr("percentile_approx(absdev, 0.5)").alias("mad"))
t = (t.join(mad, grp)
      .withColumn("z", (F.col("temperature_c") - F.col("mu")) / F.col("sd"))
      .withColumn("z_robust", 0.6745 * (F.col("temperature_c") - F.col("med")) / F.col("mad"))
      .withColumn("flag_z", (F.abs("z") > 3).cast("int"))
      .withColumn("flag_robust", (F.abs("z_robust") > 3.5).cast("int"))
      .withColumn("flag_range", (~F.col("temperature_c").between(-20, 50)).cast("int")))
t.cache()
iot_cmp = show(t.agg(F.sum("flag_z").alias("classic_z_gt_3"), F.sum("flag_robust").alias("robust_z_gt_3_5"),
                     F.sum("flag_range").alias("outside_-20_50C")), "qc_iot_method_counts")

banner("PART 4d. Rainfall: IQR outliers on wet days, then classify ERROR vs EXTREME EVENT")
wet = rain.where(F.col("rainfall_mm") >= 1)
q = wet.groupBy("station_id").agg(F.expr("percentile_approx(rainfall_mm, array(0.25, 0.75))").alias("q"))
rq = (rain.join(q, "station_id")
          .withColumn("iqr", F.col("q")[1] - F.col("q")[0])
          .withColumn("upper_fence", F.col("q")[1] + 3 * F.col("iqr"))
          .withColumn("iqr_outlier", (F.col("rainfall_mm") > F.col("upper_fence")).cast("int"))
          .withColumn("rain_class",
              F.when(F.col("rainfall_mm").isNull() | F.isnan("rainfall_mm"), "MISSING")
               .when((F.col("rainfall_mm") < 0) | (F.col("rainfall_mm") > 400), "INVALID (physically implausible)")
               .when(F.col("rainfall_mm") > F.col("upper_fence"), "EXTREME EVENT (real, warn)")
               .otherwise("NORMAL")))
rq.cache()
rain_cls = show(rq.groupBy("rain_class").agg(F.count("*").alias("days"),
                                              F.round(F.min("rainfall_mm"), 1).alias("min_mm"),
                                              F.round(F.max("rainfall_mm"), 1).alias("max_mm"))
                  .orderBy("rain_class"), "qc_rain_classes")

# ---------------------------------------------------------------------------
banner("PART 4e. How good is the detection? Score against the ground-truth answer key")
gt = (spark.read.csv(str(ROOT / "data" / "ground_truth" / "injected_faults.csv"), header=True)
           .withColumnRenamed("timestamp", "ts"))


def score(detected, dataset, fault, label):
    """detected: DataFrame(station_id, ts:string) of rows flagged as this fault type."""
    truth = gt.where((F.col("dataset") == dataset) & (F.col("fault") == fault)).select("station_id", "ts")
    tp = detected.join(truth, ["station_id", "ts"]).count()
    n_det, n_true = detected.count(), truth.count()
    prec = tp / n_det if n_det else float("nan")
    rec = tp / n_true if n_true else float("nan")
    return {"dataset": dataset, "fault": fault, "method": label, "planted": n_true,
            "flagged": n_det, "true_pos": tp, "precision": round(prec, 3), "recall": round(rec, 3)}


ts = F.date_format("timestamp", "yyyy-MM-dd HH:mm:ss").alias("ts")
rts = F.date_format("date", "yyyy-MM-dd HH:mm:ss").alias("ts")
results = [
    score(r.where("qc_flag = 'SPIKE'").select("station_id", ts), "river", "spike", "rate-of-change (up & down > 1.5 m/h)"),
    score(r.where("qc_flag = 'MISSING'").select("station_id", ts), "river", "missing_code", "null / -999 check"),
    score(r.where("qc_flag = 'FLATLINE'").select("station_id", ts), "river", "stuck_sensor", f"identical value >= {FLAT_HOURS} h"),
    score(rq.where(F.col("rain_class").startswith("INVALID")).select("station_id", rts), "rainfall", "spike", "physical limit (> 400 mm/day)"),
    score(rq.where("iqr_outlier = 1").select("station_id", rts), "rainfall", "spike", "IQR fence alone (Q3 + 3 IQR)"),
    score(rq.where("rain_class = 'MISSING'").select("station_id", rts), "rainfall", "missing_code", "null / -999 check"),
    score(t.where("flag_range = 1").select("station_id", ts), "iot", "out_of_range", "physical range (-20 to 50 C)"),
    score(t.where("flag_z = 1").select("station_id", ts), "iot", "out_of_range", "classic z-score |z| > 3"),
    score(t.where("flag_robust = 1").select("station_id", ts), "iot", "out_of_range", "robust z (median/MAD) > 3.5"),
]
evaluation = show(pd.DataFrame(results), "qc_detection_evaluation")

# =============================================================================
# PART 5. Write the quality-controlled river table back to the lake
# =============================================================================
banner("PART 5. Write quality-controlled river levels (with qc_flag) to the CURATED zone")
qc_path = LAKE / "curated" / "river_levels_qc"
(r.withColumn("water_level_clean_m", F.when(F.col("qc_flag") == "OK", lvl))
  .select("station_id", "timestamp", "water_level_m", "water_level_clean_m", "flow_m3s", "qc_flag",
          "basin", "year")
  .repartition("basin", "year")
  .write.mode("overwrite").partitionBy("basin", "year").parquet(str(qc_path)))
print("  written:", qc_path)
print("  read back:", spark.read.parquet(str(qc_path)).groupBy("qc_flag").count().orderBy("qc_flag").toPandas()
      .to_dict("records"))

# data for figures
st19 = (r.where("station_id = 'ST19' AND timestamp BETWEEN '2024-07-22' AND '2024-08-22'")
          .select("timestamp", "water_level_m", "qc_flag", "flood_threshold_m").orderBy("timestamp").toPandas())
spike_near_flood = (r.where("qc_flag = 'SPIKE'").alias("s")
                     .join(ev.alias("e"), (F.col("s.station_id") == F.col("e.station_id"))
                           & (F.col("s.timestamp").between(F.expr("e.start - INTERVAL 4 DAYS"),
                                                           F.expr("e.end + INTERVAL 4 DAYS"))))
                     .select("s.station_id", "s.timestamp", "e.start", "e.end", "e.peak_above_m")
                     .orderBy(F.desc("e.peak_above_m")).limit(1).toPandas())
sid, sts = spike_near_flood.station_id[0], spike_near_flood.timestamp[0]
win = (r.where((F.col("station_id") == sid)
               & F.col("timestamp").between(sts - pd.Timedelta(days=6), sts + pd.Timedelta(days=6)))
        .select("timestamp", "water_level_m", "qc_flag", "flood_threshold_m").orderBy("timestamp").toPandas())
sname = stations.where(F.col("station_id") == sid).first()["station_name"]
spark.stop()

# =============================================================================
# FIGURES
# =============================================================================
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, RED, GREY, ORANGE = "#257de0", "#ec4647", "#9c9c9c", "#f47230"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})

fig, axes = plt.subplots(2, 1, figsize=(12, 7.6), dpi=200)
for ax, d, title in [(axes[0], win, f"(a) {sname} ({sid}): a sensor spike during a genuine flood"),
                     (axes[1], st19, "(b) Masindi Port (ST19): sensor stuck for 7 days, August 2024")]:
    ok = d[d.qc_flag.isin(["OK", "FLATLINE", "SPIKE"])]
    ax.plot(ok.timestamp, ok.water_level_m.where(ok.qc_flag != "SPIKE"), color=BLUE, lw=1.6,
            label="river level (valid)")
    thr = d.flood_threshold_m.iloc[0]
    ax.axhline(thr, color=INK2, lw=1.2, ls="--")
    ax.text(d.timestamp.iloc[0], thr, " flood threshold", va="bottom", fontsize=8.5, color=INK2)
    above = d[(d.qc_flag == "OK") & (d.water_level_m > thr)]
    if len(above):
        ax.fill_between(d.timestamp, thr, d.water_level_m.where((d.qc_flag == "OK") & (d.water_level_m > thr)),
                        color=BLUE, alpha=0.18, lw=0, label="genuine flood (keep, raise warning)")
    sp = d[d.qc_flag == "SPIKE"]
    if len(sp):
        ax.scatter(sp.timestamp, sp.water_level_m, marker="X", s=70, color=RED, zorder=5,
                   edgecolor="white", linewidth=1, label="spike = sensor fault (remove)")
    fl = d[d.qc_flag == "FLATLINE"]
    if len(fl):
        ax.axvspan(fl.timestamp.min(), fl.timestamp.max(), color=ORANGE, alpha=0.15, lw=0,
                   label="flat-line = stuck sensor (remove)")
        ax.plot(fl.timestamp, fl.water_level_m, color=ORANGE, lw=2.2)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_ylabel("water level (m)")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.legend(loc="upper right", fontsize=8.5, frameon=False)
fig.suptitle("Unusual observations in river-level data: faults vs real events (synthetic data)",
             x=0.01, ha="left", fontsize=12.5, color=INK)
fig.tight_layout()
fig.savefig(FIG / "task5_river_anomalies.png", facecolor="white")
plt.close(fig)

# Drought anomaly by basin: diverging bars (red = drier, blue = wetter)
d = drought_pd.sort_values("anomaly_pct")
fig, ax = plt.subplots(figsize=(9, 4.4), dpi=200)
cols = [RED if v < 0 else BLUE for v in d.anomaly_pct]
ax.barh(d.basin.str.replace("_", " "), d.anomaly_pct, color=cols, height=0.6, edgecolor="white", lw=2)
ax.axvline(0, color=INK2, lw=1)
for y, (v, st) in enumerate(zip(d.anomaly_pct, d.status)):
    ax.text(v + (1.5 if v >= 0 else -1.5), y, f"{v:+.0f}%  {st.title()}", va="center",
            ha="left" if v >= 0 else "right", fontsize=8.5, color=INK)
ax.set_xlabel("Jun–Oct 2025 rainfall vs 2023–24 average (%)")
lo = min(d.anomaly_pct.min() - 45, -100)
ax.set_xlim(lo, max(d.anomaly_pct.max() + 45, 40))
ax.xaxis.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0, labelcolor=INK)
ax.set_title("2025 second-season rainfall anomaly by basin (Spark SQL, synthetic data)",
             loc="left", fontsize=11.5, color=INK)
fig.tight_layout()
fig.savefig(FIG / "task5_drought_anomaly.png", facecolor="white")
plt.close(fig)
print("\nSaved figures to", FIG)
