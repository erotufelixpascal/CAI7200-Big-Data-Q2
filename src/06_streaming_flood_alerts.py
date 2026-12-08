"""
06_streaming_flood_alerts.py
----------------------------
Task 6: Real-time flood monitoring with Spark Structured Streaming.

A working, laptop-scale version of the speed layer in the architecture (Task 2):

  PRODUCER (thread)          replays 5 days of hourly river-gauge readings (19-23 Mar 2024,
                             the Kasese flood) as JSON messages shaped like the MQTT payloads,
                             1 simulated hour per second. Files land atomically in
                             data/stream/incoming/  (stand-in for a Kafka topic).
                             Two live problems are injected:
                               - a +6 m sensor spike at Kampala Nakivubo (ST16)
                               - a network outage at Pakwach (ST12): 4 readings buffered on
                                 the device and delivered at 11:00, 2-5 hours after measurement
  STREAMING JOB              readStream -> stateless QC -> event-time SLIDING WINDOWS
                             (3 h, every 1 h) with a 3 h WATERMARK -> window median level
  foreachBatch SINK          joins thresholds, classifies NORMAL/WATCH/WARNING/SEVERE,
                             upserts current status (stand-in for Cassandra) and appends an
                             ALERT only when a station's level changes (no repeated alerts)
  MEASUREMENT                end-to-end latency (message sent -> alert written), throughput

Then compares streaming with hourly and daily BATCH processing on all historical flood
events: how long after the river crosses its threshold is the warning issued, and is it
issued before the flood peaks?

Outputs: outputs/task6/*.csv, diagrams/task6_*.png
Run:     .venv\\Scripts\\python.exe src\\06_streaming_flood_alerts.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).parent))
from spark_session import LAKE, ROOT, get_spark  # noqa: E402

from pyspark.sql import functions as F  # noqa: E402
from pyspark.sql.types import (DoubleType, StringType, StructField,  # noqa: E402
                               StructType, TimestampType)

# TASK6_OUT lets the notebook do a fresh run without overwriting the results quoted in the report
OUT = Path(os.environ.get("TASK6_OUT", ROOT / "outputs" / "task6"))
FIG = OUT if "TASK6_OUT" in os.environ else ROOT / "diagrams"
STREAM = ROOT / "data" / "stream"
INCOMING, STAGING, CKPT = STREAM / "incoming", STREAM / "_staging", STREAM / "checkpoints"
for d in (STREAM,):
    shutil.rmtree(d, ignore_errors=True)
for d in (OUT, INCOMING, STAGING, CKPT):
    d.mkdir(parents=True, exist_ok=True)

REPLAY_START, REPLAY_END = "2024-03-19 00:00", "2024-03-23 23:00"
SECONDS_PER_SIM_HOUR = 1.0
WATCH_MARGIN_M, SEVERE_MARGIN_M = 0.5, 1.0
LEVELS = ["NORMAL", "WATCH", "WARNING", "SEVERE"]

stations = pd.read_csv(ROOT / "data" / "raw" / "stations.csv")
gauges = stations[stations.has_river_gauge][["station_id", "station_name", "district", "flood_threshold_m"]]

# --------------------------------------------------------------------------- replay data
river = ds.dataset(LAKE / "cleaned" / "river_levels_hourly", partitioning="hive").to_table(
    filter=(ds.field("year") == 2024) & (ds.field("month") == 3)).to_pandas()
river = river[(river.timestamp >= REPLAY_START) & (river.timestamp <= REPLAY_END)].sort_values("timestamp")
SPIKE_AT = ("ST16", pd.Timestamp("2024-03-21 10:00"), 6.0)                 # injected live glitch
OUTAGE = ("ST12", pd.Timestamp("2024-03-21 06:00"), pd.Timestamp("2024-03-21 09:00"),
          pd.Timestamp("2024-03-21 11:00"))                                  # held 06-09h, sent at 11h
river.loc[(river.station_id == SPIKE_AT[0]) & (river.timestamp == SPIKE_AT[1]), "water_level_m"] += SPIKE_AT[2]


def producer():
    """Emit one JSON-lines file per simulated hour (like one poll of every gauge)."""
    buffered = []
    for i, (hour, grp) in enumerate(river.groupby("timestamp")):
        msgs = []
        for r in grp.itertuples():
            m = {"device": {"id": f"RG-{r.station_id}", "type": "river_gauge"},
                 "ts": r.timestamp.strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "payload": {"level_m": None if pd.isna(r.water_level_m) else float(r.water_level_m),
                             "flow_m3s": float(r.flow_m3s)}}
            if r.station_id == OUTAGE[0] and OUTAGE[1] <= hour <= OUTAGE[2]:
                buffered.append(m)                     # device offline: store locally
                continue
            msgs.append(m)
        if hour == OUTAGE[3]:
            msgs.extend(buffered)                      # link restored: flush the buffer
            buffered = []
        sent = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        tmp = STAGING / f"hour_{i:04d}.json"
        tmp.write_text("\n".join(json.dumps({**m, "sent_at": sent}) for m in msgs))
        os.replace(tmp, INCOMING / tmp.name)           # atomic move: Spark never sees half a file
        time.sleep(SECONDS_PER_SIM_HOUR)


# --------------------------------------------------------------------------- streaming job
spark = get_spark("Task6-Streaming", shuffle_partitions=4)
spark.conf.set("spark.sql.streaming.numRecentProgressUpdates", "1000")

schema = StructType([
    StructField("device", StructType([StructField("id", StringType()), StructField("type", StringType())])),
    StructField("ts", TimestampType()),
    StructField("payload", StructType([StructField("level_m", DoubleType()),
                                       StructField("flow_m3s", DoubleType())])),
    StructField("sent_at", TimestampType()),
])

raw = spark.readStream.schema(schema).json(str(INCOMING))                     # Kafka in production
readings = (raw.select(F.regexp_replace("device.id", "^RG-", "").alias("station_id"),
                       F.col("ts").alias("event_time"),
                       F.col("payload.level_m").alias("level_m"),
                       "sent_at")
               .where(F.col("level_m").isNotNull() & F.col("level_m").between(0, 20)))   # stateless QC

windows = (readings
           .withWatermark("event_time", "3 hours")                            # tolerate late data
           .groupBy(F.window("event_time", "3 hours", "1 hour"), "station_id")
           .agg(F.sort_array(F.collect_list("level_m")).alias("levels"),
                F.count("*").alias("n_readings"),
                F.max("event_time").alias("latest_obs"),
                F.max("sent_at").alias("last_sent_at"))
           .withColumn("median_level_m", F.element_at("levels", ((F.size("levels") + 1) / 2).cast("int")))
           .select(F.col("window.start").alias("win_start"), F.col("window.end").alias("win_end"),
                   "station_id", "n_readings", "median_level_m", "latest_obs", "last_sent_at"))

thr = gauges.set_index("station_id")["flood_threshold_m"]
status = {sid: "NORMAL" for sid in gauges.station_id}       # stand-in for the Cassandra status table
alerts, all_windows, latencies = [], [], []
latest_seen = {}                                            # newest event time per station
last_assessed = {}                                          # last window end assessed per station


def classify(level, t):
    if level >= t + SEVERE_MARGIN_M:
        return "SEVERE"
    if level >= t:
        return "WARNING"
    if level >= t - WATCH_MARGIN_M:
        return "WATCH"
    return "NORMAL"


def process_batch(batch_df, batch_id):
    pdf = batch_df.toPandas()
    if pdf.empty:
        return
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    pdf["processed_at"] = now
    pdf["latency_s"] = (now - pdf["last_sent_at"]).dt.total_seconds()
    all_windows.append(pdf.assign(batch_id=batch_id))
    # Assess, in time order, every NEW trailing window for each station: windows that end no later
    # than one hour after the newest reading seen so far (state kept across batches), that have not
    # been assessed before, and that hold >= 2 of their 3 readings (one missing reading is tolerated).
    # Old windows re-opened by late data are recomputed by Spark but do not re-trigger alerts.
    for sid, t_obs in pdf.groupby("station_id").latest_obs.max().items():
        latest_seen[sid] = max(latest_seen.get(sid, t_obs), t_obs)
    pdf["newest_seen"] = pdf.station_id.map(latest_seen)
    pdf["last_done"] = pdf.station_id.map(lambda s: last_assessed.get(s, pd.Timestamp.min))
    trailing = pdf[(pdf.win_end <= pdf.newest_seen + pd.Timedelta(hours=1))
                   & (pdf.win_end > pdf.last_done)
                   & (pdf.n_readings >= 2)].sort_values(["station_id", "win_end"])
    for r in trailing.itertuples():
        last_assessed[r.station_id] = r.win_end
        t = thr[r.station_id]
        level = classify(r.median_level_m, t)
        latencies.append({"batch_id": batch_id, "station_id": r.station_id, "latency_s": r.latency_s})
        if level != status[r.station_id]:                                   # alert only on change
            direction = "ESCALATE" if LEVELS.index(level) > LEVELS.index(status[r.station_id]) else "DOWNGRADE"
            alerts.append({"station_id": r.station_id, "window_end": r.win_end, "from": status[r.station_id],
                           "to": level, "action": direction, "median_level_m": round(r.median_level_m, 2),
                           "threshold_m": t, "issued_at_utc": now, "latency_s": round(r.latency_s, 2),
                           "batch_id": batch_id})
            print(f"   ALERT batch {batch_id:3d}: {r.station_id} {status[r.station_id]:>7s} -> {level:<7s} "
                  f"(median {r.median_level_m:.2f} m, threshold {t:.2f} m, data time {r.win_end}, "
                  f"latency {r.latency_s:.1f} s)", flush=True)
            status[r.station_id] = level


query = (windows.writeStream
         .outputMode("update")
         .foreachBatch(process_batch)
         .option("checkpointLocation", str(CKPT / "river_alerts"))
         .trigger(processingTime="1 second")
         .start())

print(f"Streaming query started. Replaying {REPLAY_START} .. {REPLAY_END} "
      f"({river.timestamp.nunique()} hours x {river.station_id.nunique()} gauges = {len(river):,} readings)")
t0 = time.time()
prod = threading.Thread(target=producer, daemon=True)
prod.start()
prod.join()
query.processAllAvailable()                       # drain everything that has arrived
elapsed = time.time() - t0
progress = query.recentProgress
query.stop()
spark.stop()

# --------------------------------------------------------------------------- results
alerts_df = pd.DataFrame(alerts).merge(gauges[["station_id", "station_name"]], on="station_id")
alerts_df.to_csv(OUT / "alerts_log.csv", index=False)
win_df = pd.concat(all_windows, ignore_index=True)
win_df.to_csv(OUT / "windows_log.csv", index=False)
lat = pd.DataFrame(latencies)
prog = pd.DataFrame([{"batch_id": p["batchId"], "input_rows": p["numInputRows"],
                      "trigger_ms": p["durationMs"].get("triggerExecution", np.nan),
                      "watermark": p.get("eventTime", {}).get("watermark")} for p in progress])
prog.to_csv(OUT / "stream_progress.csv", index=False)
lat.to_csv(OUT / "latency.csv", index=False)
pd.DataFrame([{"station_id": k, "status": v} for k, v in status.items()]).to_csv(OUT / "final_status.csv", index=False)

print("\n=== Alerts issued (only on level changes) ===")
print(alerts_df[["station_name", "window_end", "from", "to", "median_level_m", "threshold_m", "latency_s"]]
      .to_string(index=False))
print("\n=== Stream performance ===")
active = prog[prog.input_rows > 0]
print(f"  wall time {elapsed:.0f} s, micro-batches {len(prog)} ({len(active)} with data), "
      f"rows {prog.input_rows.sum():,}")
print(f"  micro-batch duration: median {active.trigger_ms.median():.0f} ms, p95 {active.trigger_ms.quantile(.95):.0f} ms")
print(f"  end-to-end latency (message sent -> status computed): median {lat.latency_s.median():.1f} s, "
      f"p95 {lat.latency_s.quantile(.95):.1f} s, max {lat.latency_s.max():.1f} s")
if len(alerts_df):
    print(f"  alert latency: median {alerts_df.latency_s.median():.1f} s, max {alerts_df.latency_s.max():.1f} s")

# injected problems: what happened?
sp = win_df[(win_df.station_id == SPIKE_AT[0]) & (win_df.win_end > SPIKE_AT[1]) &
            (win_df.win_start <= SPIKE_AT[1])].sort_values("batch_id").groupby("win_start").tail(1)
print(f"\n  Spike test, {SPIKE_AT[0]} +{SPIKE_AT[2]} m at {SPIKE_AT[1]}: windows containing it had medians "
      f"{sp.median_level_m.round(2).tolist()} m (threshold {thr[SPIKE_AT[0]]} m) -> "
      f"{'no false alarm' if not ((alerts_df.station_id == SPIKE_AT[0]).any()) else 'ALERT RAISED'}")
late = win_df[(win_df.station_id == OUTAGE[0]) & (win_df.win_start >= OUTAGE[1] - pd.Timedelta(hours=2)) &
              (win_df.win_start <= OUTAGE[2])].groupby("win_start").n_readings.max()
print(f"  Late-data test, {OUTAGE[0]} readings {OUTAGE[1]:%H:%M}-{OUTAGE[2]:%H:%M} delivered at {OUTAGE[3]:%H:%M}: "
      f"final readings per 3-h window = {late.to_dict()}")
pd.DataFrame({"test": ["spike", "late_data"],
              "result": [f"medians {sp.median_level_m.round(2).tolist()}, alerts at ST16: "
                         f"{int((alerts_df.station_id == SPIKE_AT[0]).sum())}",
                         str({str(k): int(v) for k, v in late.items()})]}).to_csv(OUT / "injected_tests.csv", index=False)

# =============================================================================
# Batch vs streaming on ALL historical flood events (2023-2025)
# =============================================================================
print("\n=== Batch vs streaming: when would each have warned, for every historical flood? ===")
qc = ds.dataset(LAKE / "curated" / "river_levels_qc", partitioning="hive").to_table(
    columns=["station_id", "timestamp", "water_level_clean_m"]).to_pandas()
qc = qc.merge(gauges[["station_id", "flood_threshold_m"]]).sort_values(["station_id", "timestamp"])
qc["med3"] = (qc.groupby("station_id").water_level_clean_m
                .transform(lambda s: s.rolling(3, min_periods=2).median()))
qc["above"] = qc.water_level_clean_m > qc.flood_threshold_m
qc["run"] = (qc.above != qc.groupby("station_id").above.shift()).cumsum()
runs = (qc[qc.above].groupby(["station_id", "run"])
          .agg(start=("timestamp", "min"), end=("timestamp", "max"), hours=("timestamp", "size"))
          .reset_index())
runs = runs[runs.hours >= 3]
median_latency_h = lat.latency_s.median() / 3600
rows = []
for e in runs.itertuples():
    seg = qc[(qc.station_id == e.station_id) & qc.timestamp.between(e.start, e.end)]
    peak_t = seg.loc[seg.water_level_clean_m.idxmax(), "timestamp"]
    hit = seg[seg.med3 >= seg.flood_threshold_m]
    det_hour = hit.timestamp.min() if len(hit) else e.start
    stream_t = det_hour + pd.Timedelta(hours=1) + pd.Timedelta(hours=median_latency_h)   # hour ends, then latency
    hourly_t = det_hour.ceil("h") + pd.Timedelta(hours=1) + pd.Timedelta(minutes=15)    # next hourly job + 15 min run
    daily_t = (e.start.normalize() + pd.Timedelta(days=1)) + pd.Timedelta(hours=1)       # nightly job at 00:00 + 1 h run
    rows.append({"station_id": e.station_id, "flood_start": e.start, "peak_time": peak_t,
                 "hours_to_peak": (peak_t - e.start) / pd.Timedelta(hours=1),
                 **{f"{k}_delay_h": (t - e.start) / pd.Timedelta(hours=1) for k, t in
                    (("stream", stream_t), ("hourly", hourly_t), ("daily", daily_t))},
                 **{f"{k}_before_peak": t < peak_t for k, t in
                    (("stream", stream_t), ("hourly", hourly_t), ("daily", daily_t))}})
cmp = pd.DataFrame(rows)
cmp.to_csv(OUT / "batch_vs_stream_events.csv", index=False)
summary = pd.DataFrame({
    "approach": ["Streaming (Spark Structured Streaming)", "Hourly batch job", "Daily (nightly) batch job"],
    "median_delay_h": [cmp.stream_delay_h.median(), cmp.hourly_delay_h.median(), cmp.daily_delay_h.median()],
    "max_delay_h": [cmp.stream_delay_h.max(), cmp.hourly_delay_h.max(), cmp.daily_delay_h.max()],
    "warned_before_peak_pct": [100 * cmp.stream_before_peak.mean(), 100 * cmp.hourly_before_peak.mean(),
                               100 * cmp.daily_before_peak.mean()],
}).round(1)
summary.to_csv(OUT / "batch_vs_stream_summary.csv", index=False)
print(f"  flood events: {len(cmp)}, median time from threshold crossing to peak: {cmp.hours_to_peak.median():.0f} h")
print(summary.to_string(index=False))

# =============================================================================
# Figures
# =============================================================================
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, RED, YELLOW = "#257de0", "#f47230", "#ec4647", "#f2a600"
LVLCOL = {"WATCH": YELLOW, "WARNING": ORANGE, "SEVERE": RED, "NORMAL": "#008a17"}
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})

fig, axes = plt.subplots(2, 1, figsize=(12, 8.4), dpi=200, gridspec_kw={"height_ratios": [1.5, 1]})
ax = axes[0]
sid = "ST01"
obs = river[river.station_id == sid]
trail = (win_df[(win_df.station_id == sid) & (win_df.win_end == win_df.latest_obs + pd.Timedelta(hours=1))]
         .sort_values("batch_id").groupby("win_end").tail(1).sort_values("win_end"))
t = thr[sid]
ax.scatter(obs.timestamp, obs.water_level_m, s=9, color=INK2, alpha=0.6, label="hourly readings (stream input)", zorder=2)
ax.plot(trail.win_end, trail.median_level_m, color=BLUE, lw=2, label="3-hour window median (stream output)", zorder=3)
for name, y, c in (("WATCH", t - WATCH_MARGIN_M, YELLOW), ("WARNING (flood threshold)", t, ORANGE),
                   ("SEVERE", t + SEVERE_MARGIN_M, RED)):
    ax.axhline(y, color=c, lw=1.3, ls="--")
    ax.text(obs.timestamp.min(), y + 0.08, f" {name}", fontsize=8.5, color=INK2)
a1 = alerts_df[alerts_df.station_id == sid]
for k, r in enumerate(a1.itertuples()):
    ax.axvline(r.window_end, color=LVLCOL[r.to], lw=1.2, alpha=0.9)
    ax.annotate(f"{r.to}\n{r.latency_s:.1f} s", (r.window_end, obs.water_level_m.max()),
                xytext=(3, -2 - 28 * (k % 2)), textcoords="offset points", fontsize=8, color=INK, va="top")
first_warn = a1[a1.to == "WARNING"].window_end.min()
nightly = first_warn.normalize() + pd.Timedelta(days=1, hours=1)
ax.axvline(nightly, color=INK, lw=1.5, ls=":")
ax.text(nightly, obs.water_level_m.min() + 0.05,
        f"  nightly batch warns {nightly:%d %b %H:%M}\n  (best case: this flood began at 21:00;\n"
        "  median across all floods = 18 h)", fontsize=8, color=INK)
ax.set_title("(a) Kasese Town (ST01), 19–23 March 2024: alerts issued by the streaming job "
             "(label = level and end-to-end latency)", loc="left", fontsize=10.5, color=INK)
ax.set_ylabel("water level (m)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
ax.legend(loc="upper left", fontsize=8.5, frameon=False)
ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

ax = axes[1]
labels = ["Streaming", "Hourly batch", "Daily batch"]
cols = ["stream_delay_h", "hourly_delay_h", "daily_delay_h"]
med = [cmp[c].median() for c in cols]
q1 = [cmp[c].quantile(.25) for c in cols]
q3 = [cmp[c].quantile(.75) for c in cols]
y = np.arange(3)[::-1]
ax.barh(y, med, color=BLUE, height=0.55, edgecolor="white", lw=2)
ax.errorbar(med, y, xerr=[np.subtract(med, q1), np.subtract(q3, med)], fmt="none", ecolor=INK2, capsize=4, lw=1.2)
pct = summary.warned_before_peak_pct.tolist()
for yi, m, p, qq in zip(y, med, pct, q3):
    ax.text(qq + 0.4, yi, f"median {m:.1f} h  ·  warned before peak in {p:.0f}% of floods",
            va="center", fontsize=8.8, color=INK)
ax.set_yticks(y, labels, color=INK)
ax.set_xlabel(f"hours from threshold crossing to warning ({len(cmp)} historical flood events, bars = median, "
              "whiskers = IQR)")
ax.set_xlim(0, max(q3) + 14)
ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.set_title("(b) Warning delay: streaming vs batch processing", loc="left", fontsize=10.5, color=INK)
fig.tight_layout()
fig.savefig(FIG / "task6_streaming_alerts.png", facecolor="white")
plt.close(fig)
print("\nSaved", FIG / "task6_streaming_alerts.png")
