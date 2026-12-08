"""
08_hadoop_vs_spark_benchmark.py
-------------------------------
Task 8 evidence: the processing pattern that separates Hadoop MapReduce from Spark.

Workload: k-means clustering of the 657,600 hourly IoT readings (temperature, humidity,
soil moisture, wind) into 4 weather regimes, 10 iterations of Lloyd's algorithm.
This is ITERATIVE: every iteration makes a full pass over the same data, like the
training of most machine-learning models (Task 7).

Two execution patterns, same engine, same algorithm, same answer:

  A. MapReduce pattern  every iteration is a separate job: read the raw CSV from disk,
                        parse it, compute, WRITE the new centroids to disk, and the next
                        job READS them back. (Hadoop MapReduce has no way to keep data in
                        memory between jobs.)
  B. Spark pattern      read and parse once, cache() the data in executor memory,
                        iterate in memory; centroids stay in the driver.

Plus a ONE-PASS job (monthly averages) run both ways: when data is read only once,
caching cannot help, which is where disk-based MapReduce remains adequate.

Honest scope: pattern A runs on Spark, not on a Hadoop cluster, so it isolates the effect
of the I/O pattern (re-reading + re-parsing + materialising to disk each iteration), not
Hadoop's extra job start-up cost (typically 10-30 s per MapReduce job on a real cluster).
The real gap is therefore usually larger than measured here.

Outputs: outputs/task8/*.csv, diagrams/task8_iterative_benchmark.png
Run:     .venv\\Scripts\\python.exe src\\08_hadoop_vs_spark_benchmark.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from spark_session import RAW, ROOT, get_spark  # noqa: E402

from pyspark import StorageLevel  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

# TASK8_OUT lets the notebook do a fresh run without overwriting the results quoted in the report
OUT = Path(os.environ.get("TASK8_OUT", ROOT / "outputs" / "task8"))
FIG = OUT if "TASK8_OUT" in os.environ else ROOT / "diagrams"
TMP = ROOT / "data" / "_bench"
OUT.mkdir(parents=True, exist_ok=True)
shutil.rmtree(TMP, ignore_errors=True)
TMP.mkdir(parents=True)

K, ITER, SEED = 4, 10, 7200
COLS = ["temperature_c", "humidity_pct", "soil_moisture_pct", "wind_speed_kmh"]
CSV = str(RAW / "iot_sensors_hourly.csv")

spark = get_spark("Task8-Benchmark", shuffle_partitions=8)


def load():
    """read + parse + clean + standardise (the per-pass cost MapReduce pays every iteration)"""
    df = (spark.read.csv(CSV, header=True, inferSchema=False)
          .select(*[F.col(c).cast("double").alias(c) for c in COLS])
          .where(F.col("temperature_c").between(-20, 50)).dropna())
    return df.select(*[((F.col(c) - MU[c]) / SD[c]).alias(c) for c in COLS])


# standardisation constants (computed once, shared by both patterns)
raw = spark.read.csv(CSV, header=True, inferSchema=True).where(F.col("temperature_c").between(-20, 50))
st = raw.agg(*[F.avg(c).alias(f"mu_{c}") for c in COLS], *[F.stddev(c).alias(f"sd_{c}") for c in COLS]).first()
MU = {c: st[f"mu_{c}"] for c in COLS}
SD = {c: st[f"sd_{c}"] for c in COLS}
n_rows = raw.count()
init = np.array(raw.sample(fraction=0.001, seed=SEED).limit(K).select(*COLS).toPandas()
                .sub(pd.Series(MU)).div(pd.Series(SD)).values)


def kmeans_step(df, cent):
    """one Lloyd iteration: map = assign each reading to its nearest centroid; reduce = average per cluster"""
    d2 = [sum((F.col(c) - float(cent[k][j])) ** 2 for j, c in enumerate(COLS)) for k in range(K)]
    best = F.least(*d2)
    cluster = F.coalesce(*[F.when(d2[k] == best, F.lit(k)) for k in range(K)])
    rows = (df.withColumn("cluster", cluster).groupBy("cluster")
              .agg(*[F.avg(c).alias(c) for c in COLS], F.count("*").alias("n")).collect())
    new = cent.copy()
    for r in rows:
        new[r["cluster"]] = [r[c] for c in COLS]
    return new


# ------------------------------------------------------------------ A. MapReduce pattern
print(f"k-means, k={K}, {ITER} iterations over {n_rows:,} IoT readings\n")
print("A. MapReduce pattern (re-read + re-parse input, centroids written to and read from disk each job)")
res = []
cent_file = TMP / "centroids_0.json"
cent_file.write_text(json.dumps(init.tolist()))
t_all = time.time()
for it in range(1, ITER + 1):
    t0 = time.time()
    cent = np.array(json.loads(cent_file.read_text()))          # job reads previous output from disk
    df = load()                                                   # input split read + parsed from disk
    new = kmeans_step(df, cent)
    # job output written to disk (as a reducer writes its part file). A Spark DataFrame write of
    # 4 rows was tried first, but on Windows it added ~8 s of commit overhead per job, an
    # artefact unrelated to the pattern being measured, so a plain file is written instead.
    cent_file = TMP / f"centroids_{it}.json"
    cent_file.write_text(json.dumps(np.asarray(new).tolist()))
    res.append({"pattern": "MapReduce (disk between iterations)", "iteration": it, "seconds": time.time() - t0})
    print(f"   iteration {it:2d}: {res[-1]['seconds']:.2f} s")
cent_mr = np.array(json.loads(cent_file.read_text()))
t_mr = time.time() - t_all

# ------------------------------------------------------------------ B. Spark pattern
print("\nB. Spark pattern (read + parse once, cache() in memory, iterate)")
t_all = time.time()
t0 = time.time()
cached = load().persist(StorageLevel.MEMORY_ONLY)
cached.count()                                                    # materialise the cache
load_s = time.time() - t0
cent = init.copy()
for it in range(1, ITER + 1):
    t0 = time.time()
    cent = np.array(kmeans_step(cached, cent))
    sec = time.time() - t0 + (load_s if it == 1 else 0)          # the one-off load is charged to iteration 1
    res.append({"pattern": "Spark (cached in memory)", "iteration": it, "seconds": sec})
    print(f"   iteration {it:2d}: {sec:.2f} s" + ("   (includes the one-off read + cache)" if it == 1 else ""))
t_sp = time.time() - t_all
cached.unpersist()

same = np.allclose(cent_mr, cent, atol=1e-9)
print(f"\nSame centroids from both patterns: {same}")
res = pd.DataFrame(res)
res.to_csv(OUT / "iterative_benchmark.csv", index=False)

# ------------------------------------------------------------------ one-pass job
print("\nOne-pass job (monthly mean per station), read once either way:")
one = []
for label, use_cache in [("MapReduce pattern (read from disk)", False), ("Spark pattern (read + cache first)", True)]:
    t0 = time.time()
    df = spark.read.csv(CSV, header=True, inferSchema=False)
    if use_cache:
        df = df.persist(StorageLevel.MEMORY_ONLY)
    (df.groupBy("station_id", F.substring("timestamp", 1, 7).alias("month"))
       .agg(F.avg(F.col("temperature_c").cast("double")).alias("t")).count())
    one.append({"job": label, "seconds": round(time.time() - t0, 2)})
    if use_cache:
        df.unpersist()
    print(f"   {label:38s} {one[-1]['seconds']:.2f} s")
pd.DataFrame(one).to_csv(OUT / "one_pass_benchmark.csv", index=False)

summary = pd.DataFrame([
    {"pattern": "MapReduce (disk between iterations)", "total_s": round(t_mr, 1),
     "first_iteration_s": round(res[res.pattern.str.startswith("MapReduce")].seconds.iloc[0], 2),
     "later_iterations_median_s": round(res[res.pattern.str.startswith("MapReduce")].seconds.iloc[1:].median(), 2)},
    {"pattern": "Spark (cached in memory)", "total_s": round(t_sp, 1),
     "first_iteration_s": round(res[res.pattern.str.startswith("Spark")].seconds.iloc[0], 2),
     "later_iterations_median_s": round(res[res.pattern.str.startswith("Spark")].seconds.iloc[1:].median(), 2)},
])
summary["speed_up_vs_mapreduce"] = (t_mr / summary.total_s).round(1)
summary.to_csv(OUT / "iterative_summary.csv", index=False)
print("\n" + summary.to_string(index=False))

# final clusters, de-standardised (sanity check: interpretable weather regimes)
clusters = pd.DataFrame(cent, columns=COLS) * pd.Series(SD) + pd.Series(MU)
clusters.round(1).to_csv(OUT / "kmeans_clusters.csv", index_label="cluster")
print("\nWeather regimes found (cluster centres):\n" + clusters.round(1).to_string())
shutil.rmtree(TMP, ignore_errors=True)
spark.stop()

# ------------------------------------------------------------------ figure
INK, INK2, GRIDC = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRIDC, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})
fig, ax = plt.subplots(figsize=(9, 5.2), dpi=200)
for pat, col in [("MapReduce (disk between iterations)", ORANGE), ("Spark (cached in memory)", BLUE)]:
    d = res[res.pattern == pat]
    cum = np.concatenate([[0], d.seconds.cumsum().values])
    ax.plot(range(0, ITER + 1), cum, marker="o", ms=4, lw=2, color=col, label=pat)
    ax.text(ITER + 0.15, cum[-1], f"{cum[-1]:.1f} s", va="center", fontsize=9, color=INK)
ax.set_xlim(0, ITER + 1.2)
ax.set_xticks(range(0, ITER + 1))
ax.set_xlabel("k-means iteration")
ax.set_ylabel("cumulative time (s)")
ax.set_title(f"Iterative job: {ITER} k-means passes over {n_rows:,} IoT readings (laptop, local[*])",
             color=INK, fontsize=11, loc="left")
ax.grid(color=GRIDC, lw=0.6)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper left", frameon=False, fontsize=9)
fig.text(0.99, 0.005, "Synthetic data, CAI 7200 Q2", ha="right", fontsize=7, color=INK2)
fig.tight_layout()
fig.savefig(FIG / "task8_iterative_benchmark.png", facecolor="white")
print("\nSaved", FIG / "task8_iterative_benchmark.png")
