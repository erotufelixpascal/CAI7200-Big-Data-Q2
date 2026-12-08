"""
02_architecture_diagram.py
--------------------------
Draws the big data architecture for the Environmental Monitoring and Disaster
Prediction system (Task 2) and saves it to diagrams/architecture.png.

Run:  .venv\\Scripts\\python.exe src\\02_architecture_diagram.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "diagrams"
OUT.mkdir(exist_ok=True)

STREAM = "#C0392B"   # speed / real-time path
BATCH = "#1F5F9E"    # batch path
INK = "#1B1F24"

# (title, panel colour, [(box title, subtitle, path)])  path: "s" stream, "b" batch, "x" both
LAYERS = [
    ("1  DATA SOURCES", "#EEF1F4", [
        ("Satellite imagery", "Sentinel-1/2, MODIS fire", "b"),
        ("Weather stations", "temp, humidity, wind", "x"),
        ("IoT field sensors", "soil moisture, smoke", "s"),
        ("Rain gauges & radar", "rainfall intensity", "x"),
        ("River-level stations", "stage, discharge", "s"),
        ("Geographical DBs", "DEM, rivers, land use", "b"),
        ("Disaster archives", "past events (labels)", "b"),
        ("Citizen reports", "SMS, social media", "s"),
    ]),
    ("2  INGESTION", "#FDF1E7", [
        ("MQTT broker", "Mosquitto: lightweight\nsensor protocol", "s"),
        ("Apache Kafka", "topics: river.level,\nweather.obs, alerts", "s"),
        ("Schema Registry", "validate JSON/Avro,\nreject malformed", "s"),
        ("Apache NiFi", "pull satellite APIs,\nFTP, GIS files", "b"),
        ("Apache Airflow", "schedules & monitors\nbatch pipelines", "b"),
    ]),
    ("3  STORAGE", "#EAF4EC", [
        ("HDFS data lake: RAW", "original files as\nreceived (immutable)", "b"),
        ("CLEANED zone", "Parquet, partitioned\nby date / basin", "b"),
        ("CURATED zone", "features, aggregates,\nmodel training sets", "b"),
        ("NoSQL: Cassandra", "latest readings,\nfast time-series reads", "s"),
        ("PostGIS + Hive Metastore", "spatial reference,\ntable catalogue", "x"),
    ]),
    ("4  PROCESSING", "#F1ECF7", [
        ("YARN", "allocates cluster\nCPU & memory", "x"),
        ("Spark Structured\nStreaming", "windowed aggregates,\nseconds latency", "s"),
        ("Spark batch (ETL)", "clean, join, enrich,\nfeature engineering", "b"),
        ("Hadoop MapReduce", "bulk archive\nreprocessing", "b"),
        ("Apache Sedona", "spatial joins on\nraster / vector", "b"),
    ]),
    ("5  ANALYTICS", "#FBEFF2", [
        ("Spark SQL", "ad-hoc queries,\nreporting views", "b"),
        ("Anomaly detection", "z-score, IQR,\nsensor faults", "x"),
        ("Rules engine", "threshold-based\nwarning levels", "s"),
        ("Spark MLlib", "flood, drought,\nfire risk models", "b"),
        ("MLflow", "model registry\n& versioning", "b"),
    ]),
    ("6  PRESENTATION", "#E9F3F7", [
        ("Early-warning alerts", "SMS, email, sirens\n(Africa's Talking)", "s"),
        ("Live dashboard", "Grafana: gauges,\nrainfall, alerts", "s"),
        ("GIS risk maps", "web portal for\ndistrict officers", "x"),
        ("BI reports", "Superset / Power BI\nseasonal trends", "b"),
        ("Open data API", "UNMA, Red Cross,\nOPM, researchers", "b"),
    ]),
]

fig, ax = plt.subplots(figsize=(22, 12.5), dpi=150)
ax.set_xlim(0, 22)
ax.set_ylim(0, 12.5)
ax.axis("off")

col_w, gap, x0 = 3.25, 0.42, 0.35
panel_top, panel_bot = 11.25, 1.75
box_x = []

for i, (title, colour, boxes) in enumerate(LAYERS):
    x = x0 + i * (col_w + gap)
    box_x.append(x)
    ax.add_patch(FancyBboxPatch((x, panel_bot), col_w, panel_top - panel_bot,
                                boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=colour, ec="#9AA5B1", lw=1.2))
    ax.text(x + col_w / 2, panel_top - 0.32, title, ha="center", va="center",
            fontsize=12.5, fontweight="bold", color=INK)
    n = len(boxes)
    avail = (panel_top - 0.7) - (panel_bot + 0.15)
    bh = min(1.45, avail / n - 0.14)
    step = avail / n
    for j, (bt, sub, path) in enumerate(boxes):
        by = panel_top - 0.7 - (j + 1) * step + (step - bh) / 2
        edge = {"s": STREAM, "b": BATCH, "x": "#555F6B"}[path]
        ax.add_patch(FancyBboxPatch((x + 0.15, by), col_w - 0.3, bh,
                                    boxstyle="round,pad=0.01,rounding_size=0.08",
                                    fc="white", ec=edge, lw=2.0 if path != "x" else 1.4,
                                    ls="-" if path != "x" else "--"))
        ax.text(x + col_w / 2, by + bh * 0.68, bt, ha="center", va="center",
                fontsize=9.8, fontweight="bold", color=INK)
        ax.text(x + col_w / 2, by + bh * 0.28, sub, ha="center", va="center",
                fontsize=8.3, color="#3D4650", linespacing=1.15)

# Flow arrows between layers: speed path (upper) and batch path (lower)
for i in range(len(LAYERS) - 1):
    xa = box_x[i] + col_w + 0.02
    xb = box_x[i + 1] - 0.02
    for y, c in ((8.6, STREAM), (4.6, BATCH)):
        ax.add_patch(FancyArrowPatch((xa, y), (xb, y), arrowstyle="-|>",
                                     mutation_scale=22, lw=3, color=c))

# Feedback loop: trained models are deployed back to the streaming job
ax.add_patch(FancyArrowPatch((box_x[4] + col_w / 2, panel_bot - 0.08),
                             (box_x[3] + col_w / 2, panel_bot - 0.08),
                             connectionstyle="arc3,rad=-0.18", arrowstyle="-|>",
                             mutation_scale=18, lw=1.8, color="#6C3483"))
ax.text((box_x[3] + box_x[4] + col_w) / 2, 0.98,
        "trained models deployed into the streaming job", ha="center",
        fontsize=9, style="italic", color="#6C3483")

# Cross-cutting concerns band
ax.add_patch(FancyBboxPatch((x0, 0.15), 22 - 2 * x0, 0.6,
                            boxstyle="round,pad=0.02,rounding_size=0.1",
                            fc="#2C3E50", ec="none"))
ax.text(11, 0.45,
        "CROSS-CUTTING:  Security (Kerberos, Apache Ranger)   |   Governance & lineage (Apache Atlas)"
        "   |   Data-quality checks   |   Monitoring (Prometheus)   |   Backup & disaster recovery",
        ha="center", va="center", fontsize=10.5, color="white", fontweight="bold")

# Title and legend
ax.text(11, 12.15, "Big Data Architecture: Environmental Monitoring & Disaster Early-Warning System",
        ha="center", fontsize=17, fontweight="bold", color=INK)
ax.text(11, 11.7, "Lambda architecture: a real-time speed layer for warnings, and a batch layer for history, "
        "models and reports", ha="center", fontsize=11, color="#3D4650")
for k, (lbl, c, ls) in enumerate([("Speed / real-time path", STREAM, "-"),
                                  ("Batch path", BATCH, "-"),
                                  ("Used by both", "#555F6B", "--")]):
    ly = 12.25 - k * 0.3
    ax.plot([18.6, 19.2], [ly, ly], color=c, lw=3, ls=ls)
    ax.text(19.3, ly, lbl, va="center", fontsize=9.5, color=INK)

fig.savefig(OUT / "architecture.png", bbox_inches="tight", facecolor="white")
print("Saved", OUT / "architecture.png")
