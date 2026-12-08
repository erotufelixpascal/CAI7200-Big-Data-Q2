"""
07_flood_prediction.py
----------------------
Task 7: Predictive analytics. Spark MLlib model that predicts FLOOD ONSET:

    "Given everything known at hour t, will this river gauge start a sustained flood
     (>= 3 h above its official threshold) within the next H hours?"   (H = 6 by default)

Why onset, not "is it flooding now"? Task 6 showed that a threshold alarm can only warn
AFTER the river crosses the threshold, and 12 % of floods peak within 2 h of crossing.
A model that warns before the crossing gives communities the missing hours.

Steps
  1. Labels      flood events from the quality-controlled river table (Task 5): runs of
                 >= 3 h above threshold. Label = a flood begins in (t, t+H].
  2. Features    built in Spark with window functions and joins; only information known
                 at hour t (gauge readings up to t, rainfall/soil up to the END OF YESTERDAY,
                 because rainfall is a daily total).
  3. Split       by TIME (never random for time series):
                 train 2023-01 .. 2024-06 | validation 2024-07 .. 2024-12 | test 2025
  4. Models      two rule baselines (no ML), Logistic Regression, Random Forest,
                 Gradient-Boosted Trees, each a Spark ML Pipeline, class-weighted.
                 Hyper-parameters and the alert threshold chosen on VALIDATION only.
  5. Evaluation  on the untouched 2025 test year: precision, recall, F1, F2, PR-AUC,
                 ROC-AUC, confusion matrix, plus EVENT-level hit rate, warning lead time
                 and false alarms per gauge per month. Horizon sensitivity (3/6/12 h).
  6. Deployment  the chosen pipeline is saved (models/) for the streaming job to load.

Outputs: outputs/task7/*.csv, models/flood_onset_6h/, diagrams/task7_*.png
Run:     .venv\\Scripts\\python.exe src\\07_flood_prediction.py
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, str(Path(__file__).parent))
from spark_session import LAKE, ROOT, get_spark  # noqa: E402

from pyspark.ml import Pipeline  # noqa: E402
from pyspark.ml.classification import (GBTClassifier, LogisticRegression,  # noqa: E402
                                       RandomForestClassifier)
from pyspark.ml.evaluation import BinaryClassificationEvaluator  # noqa: E402
from pyspark.ml.feature import StandardScaler, VectorAssembler  # noqa: E402
from pyspark.ml.functions import vector_to_array  # noqa: E402
from pyspark.sql import Window  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

OUT = ROOT / "outputs" / "task7"
FIG = ROOT / "diagrams"
MODELS = ROOT / "models"
OUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(exist_ok=True)

HORIZON_H = 6                    # main forecast horizon
BETA = 2                         # F2: a missed flood costs more than a false alarm
TRAIN_END, VAL_END = "2024-07-01", "2025-01-01"
SEED = 7200

spark = get_spark("Task7-FloodPrediction", shuffle_partitions=8)
t_start = time.time()

# =============================================================================
# 1. Data and labels
# =============================================================================
stations = (spark.read.parquet(str(LAKE / "cleaned" / "stations"))
            .select("station_id", "station_name", "basin", "elevation_m", "has_river_gauge",
                    "flood_threshold_m"))
gauges = stations.where("has_river_gauge").drop("has_river_gauge")

qc = (spark.read.parquet(str(LAKE / "curated" / "river_levels_qc"))
      .select("station_id", "timestamp", F.col("water_level_clean_m").alias("level"), "qc_flag")
      .join(F.broadcast(gauges.select("station_id", "flood_threshold_m")), "station_id"))

w = Window.partitionBy("station_id").orderBy("timestamp")

# flood events = runs of >= 3 h above threshold on quality-controlled data (same rule as Task 5)
ev = (qc.where("qc_flag = 'OK'")
        .withColumn("above", (F.col("level") > F.col("flood_threshold_m")).cast("int"))
        .withColumn("chg", F.when(F.col("above") == F.lag("above").over(w), 0).otherwise(1))
        .withColumn("run", F.sum("chg").over(w))
        .where("above = 1")
        .groupBy("station_id", "run")
        .agg(F.min("timestamp").alias("onset"), F.max("timestamp").alias("end"),
             F.count("*").alias("hours"),
             F.max(F.col("level") - F.col("flood_threshold_m")).alias("peak_above_m"))
        .where("hours >= 3").drop("run"))
events = ev.toPandas().sort_values(["station_id", "onset"]).reset_index(drop=True)
events.to_csv(OUT / "flood_events.csv", index=False)
print(f"Flood events (>= 3 h above threshold, QC'd data): {len(events)}")
onsets = ev.select("station_id", F.col("onset").alias("timestamp"), F.lit(1).alias("is_onset"))

# =============================================================================
# 2. Features: only what is known at hour t
# =============================================================================
# 2a. gauge features (hourly). Faulty readings were removed in Task 5 (level = null);
#     a forward-filled copy is used only to compute changes over time.
ff = F.last("level", ignorenulls=True).over(w.rowsBetween(Window.unboundedPreceding, 0))
g = (qc.join(onsets, ["station_id", "timestamp"], "left")
       .withColumn("level_ff", ff)
       .withColumn("rise_1h", F.col("level") - F.lag("level_ff", 1).over(w))
       .withColumn("rise_3h", F.col("level") - F.lag("level_ff", 3).over(w))
       .withColumn("rise_6h", F.col("level") - F.lag("level_ff", 6).over(w))
       .withColumn("level_max_24h", F.max("level").over(w.rowsBetween(-24, 0)))
       .withColumn("dist_to_threshold_m", F.col("flood_threshold_m") - F.col("level"))
       # hydrological feature: gap left after projecting the last 3 h trend 6 h ahead
       .withColumn("projected_gap_6h_m", F.col("dist_to_threshold_m") - 2 * F.col("rise_3h"))
       # hours until the next flood onset (label source); looks FORWARD, so never a feature
       .withColumn("next_onset", F.first(F.when(F.col("is_onset") == 1, F.col("timestamp")), ignorenulls=True)
                   .over(w.rowsBetween(1, Window.unboundedFollowing)))
       .withColumn("hours_to_onset",
                   (F.unix_timestamp("next_onset") - F.unix_timestamp("timestamp")) / 3600)
       .withColumn("date", F.to_date("timestamp")))

# 2b. rainfall features (daily totals): previous complete days only
rain = (spark.read.parquet(str(LAKE / "cleaned" / "rainfall_daily"))
        .select("station_id", F.to_date("date").alias("date"),
                F.when(F.col("rainfall_mm").between(0, 400), F.col("rainfall_mm")).otherwise(0.0).alias("mm"))
        .join(F.broadcast(stations.select("station_id", F.col("basin").alias("st_basin"))), "station_id"))
wd = Window.partitionBy("station_id").orderBy("date")
rain_f = (rain.withColumn("rain_1d_mm", F.lag("mm", 1).over(wd))
              .withColumn("rain_3d_mm", F.sum("mm").over(wd.rowsBetween(-3, -1)))
              .withColumn("rain_7d_mm", F.sum("mm").over(wd.rowsBetween(-7, -1)))
              .withColumn("rain_30d_mm", F.sum("mm").over(wd.rowsBetween(-30, -1))))
# rain yesterday across the whole basin (all 25 stations, incl. those without a river gauge)
basin_rain = (rain_f.groupBy("st_basin", "date").agg(F.avg("rain_1d_mm").alias("basin_rain_1d_mm")))
rain_f = (rain_f.join(basin_rain, ["st_basin", "date"])
                .select("station_id", "date", "rain_1d_mm", "rain_3d_mm", "rain_7d_mm", "rain_30d_mm",
                        "basin_rain_1d_mm"))

# 2c. soil moisture: daily mean of YESTERDAY (the hourly value already contains today's rain)
soil = (spark.read.parquet(str(LAKE / "cleaned" / "iot_sensors_hourly"))
        .groupBy("station_id", F.to_date("timestamp").alias("date"))
        .agg(F.avg("soil_moisture_pct").alias("soil"))
        .withColumn("soil_moisture_yday_pct", F.lag("soil", 1).over(wd)).drop("soil"))

# 2d. rainfall FORECAST (external data, e.g. the national meteorological authority's daily forecast).
#     Issued each evening for TODAY (+24 h) and TOMORROW (+48 h), so it is known at every hour of the day.
#     SIMULATED from the observed rain with realistic error: multiplicative log-normal error,
#     under-forecast "missed" storms (convective rain is hard to forecast) and false rain on dry days.
#     Skill falls with lead time. Seeded, so every run uses the same forecasts.
def simulate_forecast(obs: np.ndarray, sigma: float, p_miss: float, p_false: float, rng) -> np.ndarray:
    wet = obs >= 1
    fc = np.where(wet, obs * np.exp(rng.normal(0, sigma, obs.size)), 0.0)
    fc = np.where(wet & (rng.random(obs.size) < p_miss), 0.2 * obs, fc)                     # missed storm
    fc = np.where(~wet & (rng.random(obs.size) < p_false), np.exp(rng.normal(1.5, 0.8, obs.size)), fc)
    return np.round(fc, 1)


rng_fc = np.random.default_rng(SEED + 1)
obs = (rain.select("station_id", "date", "mm").toPandas().sort_values(["station_id", "date"]))
obs["rain_fc_today_mm"] = simulate_forecast(obs.mm.values, 0.5, 0.15, 0.10, rng_fc)
fc_d2 = simulate_forecast(obs.mm.values, 0.8, 0.25, 0.15, rng_fc)          # forecast for that date, made 2 days ahead
obs["rain_fc_tomorrow_mm"] = pd.Series(fc_d2, index=obs.index).groupby(obs.station_id).shift(-1)  # value for D+1, seen on D
obs["date"] = pd.to_datetime(obs.date)
fc_skill = obs.dropna().assign(wet=obs.mm >= 10)
print(f"Simulated forecast skill: correlation with observed rain, today {np.corrcoef(fc_skill.mm, fc_skill.rain_fc_today_mm)[0, 1]:.2f}; "
      f"heavy-rain days (>= 10 mm) forecast >= 10 mm: {100 * (fc_skill[fc_skill.wet].rain_fc_today_mm >= 10).mean():.0f} %")
# dates go to Spark as 'YYYY-MM-DD' strings: a naive pandas Timestamp would be read as LOCAL time
# (EAT, UTC+3) and shifted back 3 h into the previous day, mis-aligning the forecast by one day
forecast = spark.createDataFrame(obs.assign(date=obs.date.dt.strftime("%Y-%m-%d"))
                                 [["station_id", "date", "rain_fc_today_mm", "rain_fc_tomorrow_mm"]]) \
                .withColumn("date", F.to_date("date"))

FEATURES_SENSORS = ["level", "dist_to_threshold_m", "projected_gap_6h_m", "rise_1h", "rise_3h", "rise_6h",
                    "level_max_24h", "rain_1d_mm", "rain_3d_mm", "rain_7d_mm", "rain_30d_mm", "basin_rain_1d_mm",
                    "soil_moisture_yday_pct", "doy_sin", "doy_cos", "elevation_m"]
FEATURES = FEATURES_SENSORS + ["rain_fc_today_mm", "rain_fc_tomorrow_mm"]

data = (g.join(rain_f, ["station_id", "date"], "left")
         .join(soil, ["station_id", "date"], "left")
         .join(forecast, ["station_id", "date"], "left")
         .join(F.broadcast(gauges.select("station_id", "station_name", "elevation_m")), "station_id")
         .withColumn("doy_sin", F.sin(2 * np.pi * F.dayofyear("date") / 365.25))
         .withColumn("doy_cos", F.cos(2 * np.pi * F.dayofyear("date") / 365.25))
         # eligible rows: a valid reading, river currently BELOW its threshold
         .where(F.col("level").isNotNull() & (F.col("level") <= F.col("flood_threshold_m")))
         .withColumn("split", F.when(F.col("timestamp") < TRAIN_END, "train")
                               .when(F.col("timestamp") < VAL_END, "validation").otherwise("test")))
for h in (3, 6, 12):
    data = data.withColumn(f"label_{h}h", F.coalesce((F.col("hours_to_onset") <= h).cast("double"), F.lit(0.0)))
data = data.dropna(subset=FEATURES).select("station_id", "station_name", "timestamp", "split", "flood_threshold_m",
                                          "hours_to_onset", "label_3h", "label_6h", "label_12h", *FEATURES)
data = data.repartition(8).cache()
# save the modelling table to the CURATED zone (a simple feature store, reused by the notebook)
data.write.mode("overwrite").partitionBy("split").parquet(str(LAKE / "curated" / "flood_features"))

summary = (data.groupBy("split")
               .agg(F.count("*").alias("rows"), F.sum("label_6h").cast("int").alias("positive_rows_6h"),
                    F.min("timestamp").alias("from"), F.max("timestamp").alias("to"))
               .withColumn("prevalence_pct", F.round(100 * F.col("positive_rows_6h") / F.col("rows"), 3))
               .toPandas().set_index("split").loc[["train", "validation", "test"]])
events["split"] = np.where(events.onset < TRAIN_END, "train", np.where(events.onset < VAL_END, "validation", "test"))
summary["flood_events"] = events.split.value_counts()
summary.to_csv(OUT / "dataset_summary.csv")
print(f"\nModelling table built in {time.time() - t_start:.0f} s ({len(FEATURES)} features)")
print(summary.to_string())

# =============================================================================
# 3. Models
# =============================================================================
def add_weights(df, label):
    """class weights: positives up-weighted by sqrt(negatives/positives). Full balancing (x268)
    made the tree models over-fit the few positive hours; the alert threshold is tuned anyway."""
    n_pos, n = df.agg(F.sum(label), F.count("*")).first()
    w_pos = float(np.sqrt((n - n_pos) / n_pos))
    return df.withColumn("w", F.when(F.col(label) == 1, w_pos).otherwise(1.0)), w_pos


def make_pipeline(kind, params, label, feats):
    assembler = VectorAssembler(inputCols=feats, outputCol="features_raw")
    if kind == "Logistic Regression":
        scaler = StandardScaler(inputCol="features_raw", outputCol="features", withMean=True, withStd=True)
        clf = LogisticRegression(featuresCol="features", labelCol=label, weightCol="w", maxIter=200, **params)
        return Pipeline(stages=[assembler, scaler, clf])
    if kind == "Random Forest":
        clf = RandomForestClassifier(featuresCol="features_raw", labelCol=label, weightCol="w",
                                     numTrees=120, seed=SEED, **params)
    else:
        clf = GBTClassifier(featuresCol="features_raw", labelCol=label, weightCol="w", seed=SEED,
                            stepSize=0.1, **params)
    return Pipeline(stages=[assembler, clf])


GRID = {
    "Logistic Regression": [{"regParam": 0.0}, {"regParam": 0.01}],
    "Random Forest": [{"maxDepth": 8}, {"maxDepth": 12}],
    "Gradient-Boosted Trees": [{"maxDepth": 4, "maxIter": 60}, {"maxDepth": 5, "maxIter": 100}],
}


def scored(model, df, label):
    return (model.transform(df)
            .withColumn("prob", vector_to_array("probability")[1])
            .select("station_id", "timestamp", "split", F.col(label).alias("label"), "prob", "rawPrediction"))


def pr_auc(pred):
    return BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction",
                                         metricName="areaUnderPR").evaluate(pred)


def roc_auc(pred):
    return BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction",
                                         metricName="areaUnderROC").evaluate(pred)


def point_metrics(y, yhat):
    tp = int(((y == 1) & yhat).sum()); fp = int(((y == 0) & yhat).sum())
    fn = int(((y == 1) & ~yhat).sum()); tn = int(((y == 0) & ~yhat).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    f2 = (1 + BETA ** 2) * p * r / (BETA ** 2 * p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, f"f{BETA}": f2, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def best_threshold(y, prob):
    """threshold maximising F-beta on VALIDATION predictions"""
    p, r, t = precision_recall_curve(y, prob)
    fb = (1 + BETA ** 2) * p * r / np.clip(BETA ** 2 * p + r, 1e-12, None)
    k = int(np.nanargmax(fb[:-1]))
    return float(t[k])


def fit_select(label, kinds=GRID, feats=FEATURES, log=True):
    """fit every grid point on TRAIN; choose by validation PR-AUC; tune alert threshold on validation"""
    train, w_pos = add_weights(data.where("split = 'train'"), label)
    val = data.where("split = 'validation'")
    test = data.where("split = 'test'")
    results = {}
    for kind, grid in kinds.items():
        best = None
        for params in grid:
            t0 = time.time()
            model = make_pipeline(kind, params, label, feats).fit(train)
            fit_s = time.time() - t0
            pv = scored(model, val, label).cache()
            auc = pr_auc(pv)
            if log:
                print(f"  {kind:24s} {str(params):38s} val PR-AUC {auc:.3f}  (fit {fit_s:.0f} s)")
            if best is None or auc > best["val_pr_auc"]:
                best = {"model": model, "params": params, "val_pr_auc": auc, "fit_s": fit_s, "pv": pv}
        pv = best["pv"].select("label", "prob").toPandas()
        best["threshold"] = best_threshold(pv.label.values, pv.prob.values)
        pt = scored(best["model"], test, label).cache()
        best["test_pr_auc"], best["test_roc_auc"] = pr_auc(pt), roc_auc(pt)
        best["test_pred"] = pt.drop("rawPrediction").toPandas()
        best["val_pred"] = pv
        results[kind] = best
    return results, w_pos


print(f"\n=== Model selection, horizon {HORIZON_H} h, sensors + forecast (fit on train, choose on validation) ===")
LABEL = f"label_{HORIZON_H}h"
res, w_pos = fit_select(LABEL)
print(f"  class weight for positives: {w_pos:.0f}")

# ---------------------------------------------------------------- rule baselines (no ML)
test_pd = data.where("split = 'test'").select("station_id", "timestamp", LABEL, "level", "flood_threshold_m",
                                                "rise_3h").toPandas().rename(columns={LABEL: "label"})
val_pd = data.where("split = 'validation'").select(LABEL, "level", "flood_threshold_m", "rise_3h").toPandas() \
             .rename(columns={LABEL: "label"})
RULES = {
    "Rule: within 0.5 m of threshold (WATCH)": lambda d: d.level >= d.flood_threshold_m - 0.5,
    "Rule: 6 h trend extrapolation": lambda d: d.level + 2 * d.rise_3h >= d.flood_threshold_m,
}

rows = []
for name, rule in RULES.items():
    m = point_metrics(test_pd.label.values, rule(test_pd).values)
    rows.append({"model": name, "type": "baseline", "params": "", "threshold": np.nan,
                 "val_pr_auc": np.nan, "test_pr_auc": np.nan, "test_roc_auc": np.nan, "fit_s": 0, **m})
for kind, b in res.items():
    tp = b["test_pred"]
    m = point_metrics(tp.label.values, (tp.prob >= b["threshold"]).values)
    rows.append({"model": kind, "type": "ML", "params": str(b["params"]), "threshold": b["threshold"],
                 "val_pr_auc": b["val_pr_auc"], "test_pr_auc": b["test_pr_auc"],
                 "test_roc_auc": b["test_roc_auc"], "fit_s": b["fit_s"], **m})
comp = pd.DataFrame(rows)
comp.round(4).to_csv(OUT / "model_comparison.csv", index=False)
print(f"\n=== Test year 2025 (row level, alert threshold tuned on validation for F{BETA}) ===")
print(comp[["model", "threshold", "test_pr_auc", "test_roc_auc", "precision", "recall", "f1", f"f{BETA}",
            "tp", "fp", "fn"]].round(3).to_string(index=False))

BEST = max(res, key=lambda k: res[k]["val_pr_auc"])            # chosen on VALIDATION, not test
best = res[BEST]
print(f"\nChosen model (highest validation PR-AUC): {BEST} {best['params']}, "
      f"alert threshold p >= {best['threshold']:.3f}")

# ---------------------------------------------------------------- confusion matrix
tp_ = best["test_pred"]; yhat = tp_.prob >= best["threshold"]
cm = pd.DataFrame([[int(((tp_.label == 1) & yhat).sum()), int(((tp_.label == 1) & ~yhat).sum())],
                   [int(((tp_.label == 0) & yhat).sum()), int(((tp_.label == 0) & ~yhat).sum())]],
                  index=["actual: flood starts within 6 h", "actual: no flood within 6 h"],
                  columns=["predicted: alert", "predicted: no alert"])
cm.to_csv(OUT / "confusion_matrix_test.csv")
print("\n", cm.to_string())

# ---------------------------------------------------------------- feature importance
gbt_key = "Gradient-Boosted Trees"
imp = pd.DataFrame({"feature": FEATURES,
                    "gbt_importance": res[gbt_key]["model"].stages[-1].featureImportances.toArray(),
                    "rf_importance": res["Random Forest"]["model"].stages[-1].featureImportances.toArray(),
                    "lr_coefficient_std": res["Logistic Regression"]["model"].stages[-1].coefficients.toArray()})
imp = imp.sort_values("gbt_importance", ascending=False)
imp.round(4).to_csv(OUT / "feature_importance.csv", index=False)
print("\n=== Feature importance ===")
print(imp.round(3).to_string(index=False))

# =============================================================================
# 4. Event-level evaluation on the test year: does each flood get a warning, how early?
# =============================================================================
LOOKBACK = 12


def event_eval(alert_frame, name):
    """alert_frame: station_id, timestamp, alert(bool) for all eligible test hours"""
    a = alert_frame[alert_frame.alert].copy()
    test_ev = events[events.split == "test"]
    out = []
    for e in test_ev.itertuples():
        s = a[(a.station_id == e.station_id) & (a.timestamp >= e.onset - pd.Timedelta(hours=LOOKBACK))
              & (a.timestamp < e.onset)]
        lead = (e.onset - s.timestamp.min()).total_seconds() / 3600 if len(s) else np.nan
        out.append({"model": name, "station_id": e.station_id, "onset": e.onset, "warned": len(s) > 0,
                    "lead_h": lead})
    out = pd.DataFrame(out)
    # false alarms: alert episodes not followed by a flood onset within the horizon
    fa = 0; episodes = 0
    for sid, grp in a.sort_values("timestamp").groupby("station_id"):
        gap = grp.timestamp.diff() > pd.Timedelta(hours=2)
        for _, ep in grp.groupby(gap.cumsum()):
            episodes += 1
            st_on = test_ev[(test_ev.station_id == sid) & (test_ev.onset >= ep.timestamp.min())
                            & (test_ev.onset <= ep.timestamp.max() + pd.Timedelta(hours=HORIZON_H + 1))]
            fa += int(st_on.empty)
    gauge_months = alert_frame.station_id.nunique() * 12
    return out, {"model": name, "test_flood_events": len(out),
                 "events_warned_pct": round(100 * out.warned.mean(), 1),
                 "warned_3h_ahead_pct": round(100 * (out.lead_h >= 3).mean(), 1),
                 "median_lead_h": out.lead_h.median(),
                 "alert_episodes": episodes, "false_alarm_episodes": fa,
                 "false_alarms_per_gauge_month": round(fa / gauge_months, 2)}


ev_rows, ev_detail = [], []
for name, rule in RULES.items():
    d, s = event_eval(test_pd.assign(alert=rule(test_pd).values)[["station_id", "timestamp", "alert"]], name)
    ev_rows.append(s); ev_detail.append(d)
for kind, b in res.items():
    tpp = b["test_pred"]
    d, s = event_eval(tpp.assign(alert=tpp.prob >= b["threshold"])[["station_id", "timestamp", "alert"]], kind)
    ev_rows.append(s); ev_detail.append(d)
ev_sum = pd.DataFrame(ev_rows)
ev_sum.to_csv(OUT / "event_level_evaluation.csv", index=False)
pd.concat(ev_detail).to_csv(OUT / "event_level_detail.csv", index=False)
print(f"\n=== Event level, test year 2025 (warning = alert in the {LOOKBACK} h before the river crosses) ===")
print(ev_sum.to_string(index=False))

# =============================================================================
# 5. Ablation: what does the rainfall forecast add? (same model family, sensors only)
# =============================================================================
print("\n=== Ablation: sensors only vs sensors + rainfall forecast ===")
res_s, _ = fit_select(LABEL, {BEST: GRID[BEST]}, FEATURES_SENSORS, log=False)
b_s = res_s[BEST]
ab = []
for name, b in [(f"{BEST}, sensors only", b_s), (f"{BEST}, sensors + rainfall forecast", best)]:
    m = point_metrics(b["test_pred"].label.values, (b["test_pred"].prob >= b["threshold"]).values)
    _, e_s = event_eval(b["test_pred"].assign(alert=b["test_pred"].prob >= b["threshold"])
                        [["station_id", "timestamp", "alert"]], name)
    ab.append({"variant": name, "test_pr_auc": round(b["test_pr_auc"], 3), **{k: round(m[k], 3) for k in
               ("precision", "recall", "f1")}, **{k: e_s[k] for k in ("events_warned_pct", "warned_3h_ahead_pct",
               "median_lead_h", "false_alarms_per_gauge_month")}})
rule = ev_sum[ev_sum.model == "Rule: 6 h trend extrapolation"].iloc[0]
rr = comp[comp.model == "Rule: 6 h trend extrapolation"].iloc[0]
ab.insert(0, {"variant": "Rule: 6 h trend extrapolation", "test_pr_auc": np.nan, "precision": round(rr.precision, 3),
              "recall": round(rr.recall, 3), "f1": round(rr.f1, 3),
              **{k: rule[k] for k in ("events_warned_pct", "warned_3h_ahead_pct", "median_lead_h",
                                      "false_alarms_per_gauge_month")}})
ab = pd.DataFrame(ab)
ab.to_csv(OUT / "ablation_forecast.csv", index=False)
print(ab.to_string(index=False))

# =============================================================================
# 6. Horizon sensitivity: how far ahead can we predict? ML vs trend rule at each horizon
# =============================================================================
print("\n=== Horizon sensitivity (test year) ===")
hz = []
test_h = data.where("split = 'test'").select("label_3h", "label_6h", "label_12h", "level", "flood_threshold_m",
                                            "rise_3h").toPandas()
for h in (3, 6, 12):
    b = best if h == HORIZON_H else fit_select(f"label_{h}h", {BEST: GRID[BEST]}, FEATURES, log=False)[0][BEST]
    m = point_metrics(b["test_pred"].label.values, (b["test_pred"].prob >= b["threshold"]).values)
    rl = point_metrics(test_h[f"label_{h}h"].values,
                       (test_h.level + (h / 3) * test_h.rise_3h >= test_h.flood_threshold_m).values)
    hz.append({"horizon_h": h, "test_positive_rows": int(b["test_pred"].label.sum()),
               "ml_pr_auc": round(b["test_pr_auc"], 3), "ml_precision": round(m["precision"], 3),
               "ml_recall": round(m["recall"], 3), "ml_f1": round(m["f1"], 3),
               "rule_precision": round(rl["precision"], 3), "rule_recall": round(rl["recall"], 3),
               "rule_f1": round(rl["f1"], 3)})
hz = pd.DataFrame(hz)
hz.to_csv(OUT / "horizon_sensitivity.csv", index=False)
print(hz.to_string(index=False))

# =============================================================================
# 7. Save the chosen pipeline for the streaming job (Task 6)
# =============================================================================
model_dir = MODELS / f"flood_onset_{HORIZON_H}h"
shutil.rmtree(model_dir, ignore_errors=True)
best["model"].save(str(model_dir))
(model_dir / "alert_threshold.txt").write_text(f"{best['threshold']:.6f}\n")
print(f"\nSaved {BEST} pipeline to {model_dir.relative_to(ROOT)} (alert threshold {best['threshold']:.3f})")
print(f"Total run time {time.time() - t_start:.0f} s")

# =============================================================================
# Figures
# =============================================================================
INK, INK2, GRIDC = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, RED, YELLOW, GREEN = "#257de0", "#f47230", "#ec4647", "#f2a600", "#008a17"
MODEL_COL = {"Logistic Regression": ORANGE, "Random Forest": GREEN, "Gradient-Boosted Trees": BLUE}
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRIDC, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})

# --- Figure 7.1: precision-recall curves on the test year
fig, ax = plt.subplots(figsize=(8.5, 6), dpi=200)
prev = best["test_pred"].label.mean()
for kind, b in res.items():
    p, r, _ = precision_recall_curve(b["test_pred"].label, b["test_pred"].prob)
    ax.plot(r, p, color=MODEL_COL[kind], lw=2, label=f"{kind} (PR-AUC {b['test_pr_auc']:.2f})")
    row = comp[comp.model == kind].iloc[0]
    ax.plot(row.recall, row.precision, "o", ms=8, color=MODEL_COL[kind], mec="white", mew=1.5, zorder=5)
for (name, _), mk in zip(RULES.items(), ["s", "D"]):
    row = comp[comp.model == name].iloc[0]
    ax.plot(row.recall, row.precision, mk, ms=9, color=INK2, mec="white", mew=1.5, zorder=5, label=name)
ax.axhline(prev, color=INK2, lw=1, ls=":")
ax.text(0.01, prev + 0.015, f"no-skill line = share of positive hours ({100 * prev:.1f} %)", color=INK2, fontsize=8)
ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
ax.set_xlabel("Recall: share of pre-flood hours that were alerted")
ax.set_ylabel("Precision: share of alerts that were followed by a flood")
ax.set_title(f"Flood-onset prediction ({HORIZON_H} h ahead), test year 2025\n"
             "curves = all thresholds; dots = alert threshold chosen on validation", color=INK, fontsize=11, loc="left")
ax.grid(color=GRIDC, lw=0.6); ax.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white", edgecolor=GRIDC)
fig.text(0.99, 0.005, "Synthetic data, CAI 7200 Q2", ha="right", fontsize=7, color=INK2)
fig.tight_layout(); fig.savefig(FIG / "task7_pr_curves.png", facecolor="white"); plt.close(fig)

# --- Figure 7.2: feature importance (chosen tree model)
LABELS = {"level": "current level", "dist_to_threshold_m": "distance below threshold",
          "projected_gap_6h_m": "gap after 6 h trend projection", "rise_1h": "rise, last 1 h",
          "rise_3h": "rise, last 3 h", "rise_6h": "rise, last 6 h", "level_max_24h": "max level, last 24 h",
          "rain_1d_mm": "rain yesterday", "rain_3d_mm": "rain, last 3 days", "rain_7d_mm": "rain, last 7 days",
          "rain_30d_mm": "rain, last 30 days", "basin_rain_1d_mm": "basin-wide rain yesterday",
          "soil_moisture_yday_pct": "soil moisture yesterday", "doy_sin": "season (sin)", "doy_cos": "season (cos)",
          "elevation_m": "station elevation", "rain_fc_today_mm": "rain forecast, today",
          "rain_fc_tomorrow_mm": "rain forecast, tomorrow"}
IMP_COL = "rf_importance" if BEST == "Random Forest" else "gbt_importance"   # the chosen tree model
fi = imp.sort_values(IMP_COL)
fig, ax = plt.subplots(figsize=(8.5, 5.6), dpi=200)
ax.barh([LABELS[f] for f in fi.feature], fi[IMP_COL], color=BLUE, height=0.62)
for y, v in enumerate(fi[IMP_COL]):
    ax.text(v + 0.004, y, f"{v:.2f}", va="center", fontsize=8, color=INK)
ax.set_xlabel("Importance (share of total impurity reduction)")
ax.set_title(f"What drives the flood-onset prediction? ({'Random Forest' if IMP_COL == 'rf_importance' else 'Gradient-Boosted Trees'})",
             color=INK, fontsize=11, loc="left")
ax.grid(axis="x", color=GRIDC, lw=0.6); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "task7_feature_importance.png", facecolor="white"); plt.close(fig)

# --- Figure 7.3: one test-year flood, level and predicted probability
# a TYPICAL test flood: lead time equal to the chosen model's median, then the largest such flood
det = pd.concat(ev_detail)
det_b = det[(det.model == BEST) & det.warned]
typical = det_b[det_b.lead_h == det_b.lead_h.median()] if (det_b.lead_h == det_b.lead_h.median()).any() else det_b
test_ev = events[events.split == "test"].merge(typical[["station_id", "onset"]], on=["station_id", "onset"])
e = test_ev.sort_values("peak_above_m", ascending=False).iloc[0]
lo, hi = e.onset - pd.Timedelta(hours=36), e.onset + pd.Timedelta(hours=18)
lvl_all = (qc.where((F.col("station_id") == e.station_id) & F.col("timestamp").between(lo, hi))
             .select("timestamp", "level", "flood_threshold_m").toPandas().sort_values("timestamp"))
pr_e = best["test_pred"]; pr_e = pr_e[(pr_e.station_id == e.station_id) & pr_e.timestamp.between(lo, hi)]
pr_e = (pr_e.set_index("timestamp").sort_index()[["prob"]]
            .reindex(pd.date_range(lo.ceil("h"), hi.floor("h"), freq="h")).rename_axis("timestamp").reset_index())
name_e = gauges.where(F.col("station_id") == e.station_id).first()["station_name"]
det_e = det[(det.model == BEST) & (det.station_id == e.station_id) & (det.onset == e.onset)]
lead_e = det_e.lead_h.iloc[0] if len(det_e) else np.nan
first_alert = e.onset - pd.Timedelta(hours=lead_e) if not np.isnan(lead_e) else None

fig, axes = plt.subplots(2, 1, figsize=(11, 7), dpi=200, sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
ax = axes[0]
ax.plot(lvl_all.timestamp, lvl_all.level, color=BLUE, lw=2, label="river level (quality-controlled)")
ax.axhline(lvl_all.flood_threshold_m.iloc[0], color=RED, lw=1.2, ls="--")
ax.text(lo + pd.Timedelta(hours=1), lvl_all.flood_threshold_m.iloc[0] + 0.05, "official flood threshold",
        color=INK2, fontsize=8)
ax.set_ylabel("water level (m)")
ax.set_title(f"(a) {name_e} ({e.station_id}), test-year flood of {e.onset:%d %b %Y}", color=INK, fontsize=10.5, loc="left")
ax2 = axes[1]
ax2.plot(pr_e.timestamp, pr_e.prob, color=INK, lw=1.8, label="predicted probability of flood within 6 h")
ax2.axhline(best["threshold"], color=ORANGE, lw=1.2, ls="--")
ax2.text(lo + pd.Timedelta(hours=1), best["threshold"] + 0.03, f"alert threshold p = {best['threshold']:.2f}",
         color=INK2, fontsize=8)
ax2.set_ylim(0, 1.05); ax2.set_ylabel("probability")
ax2.set_title(f"(b) {BEST}: forecast issued each hour (no forecast while the river is above the threshold)",
              color=INK, fontsize=10.5, loc="left")
for a_ in axes:
    a_.axvline(e.onset, color=RED, lw=1, alpha=0.7)
    if first_alert is not None:
        a_.axvline(first_alert, color=ORANGE, lw=1, alpha=0.9)
    a_.grid(color=GRIDC, lw=0.6)
    for s in ("top", "right"):
        a_.spines[s].set_visible(False)
axes[0].text(e.onset + pd.Timedelta(minutes=40), 0.06, "river crosses threshold", color=RED, fontsize=8.5,
             va="bottom", transform=axes[0].get_xaxis_transform())
if first_alert is not None:
    axes[0].text(first_alert - pd.Timedelta(minutes=40), 0.95, f"first ML alert\n{lead_e:.0f} h earlier",
                 color=ORANGE, fontsize=8.5, va="top", ha="right", transform=axes[0].get_xaxis_transform())
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
fig.text(0.99, 0.005, "Synthetic data, CAI 7200 Q2", ha="right", fontsize=7, color=INK2)
fig.tight_layout(); fig.savefig(FIG / "task7_forecast_example.png", facecolor="white"); plt.close(fig)
print("Saved figures: task7_pr_curves.png, task7_feature_importance.png, task7_forecast_example.png")
spark.stop()
