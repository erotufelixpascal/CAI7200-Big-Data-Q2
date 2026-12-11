"""Appendix A, Figure A.1: one-page technology map.

Every technology in the proposed system, placed in its architecture layer with a
short description of its job. Border colour shows which path uses it (speed,
batch or both), matching the colours of the architecture diagram (Figure 2.1).

Output: diagrams/appendix_technology_map.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "diagrams" / "appendix_technology_map.png"

STREAM, BATCH, BOTH = "#C0392B", "#1F5F9E", "#555F6B"   # same as Figure 2.1
INK, SUB = "#1B1F24", "#3D4650"
EDGE = {"s": STREAM, "b": BATCH, "x": BOTH}

# (layer title, band colour, [(name, job, path, dashed)])
LAYERS = [
    ("INGESTION", "#FDF1E7", [
        ("MQTT + Mosquitto", "light messaging\nfrom field sensors", "s", False),
        ("Apache Kafka", "durable buffer;\nreplays streams", "x", False),
        ("Schema Registry", "rejects malformed\nmessages", "s", False),
        ("Apache NiFi", "fetches imagery,\nGIS and files", "b", False),
        ("Apache Airflow", "schedules and\nretries batch jobs", "b", False),
    ]),
    ("STORAGE", "#EAF4EC", [
        ("HDFS", "replicated store\nfor all history", "b", False),
        ("Data lake zones", "RAW → CLEANED\n→ CURATED", "b", False),
        ("Apache Parquet", "compressed\ncolumnar files", "b", False),
        ("Hive Metastore", "table catalogue\nfor SQL", "b", False),
        ("Apache Cassandra", "live readings and\nalerts in ms", "s", False),
        ("PostGIS", "maps, boundaries,\nwho to alert", "x", False),
        ("Iceberg / Delta", "versioned tables\n(phase 2)", "b", True),
    ]),
    ("PROCESSING", "#F1ECF7", [
        ("YARN", "shares the cluster\nbetween jobs", "x", False),
        ("Apache Spark", "in-memory engine\nfor all workloads", "x", False),
        ("Spark SQL", "filter, join,\naggregate", "b", False),
        ("Structured\nStreaming", "real-time windows\nand alerts", "s", False),
        ("Spark MLlib", "trains risk\nmodels", "b", False),
        ("Apache Sedona", "spatial joins\nat scale", "b", False),
        ("MapReduce", "legacy batch\n(optional)", "b", True),
        ("Apache Flink", "considered,\nnot selected", "s", True),
    ]),
    ("ANALYTICS", "#FBEFF2", [
        ("Rules engine", "WATCH / WARNING /\nSEVERE levels", "s", False),
        ("ML models", "predict floods\n6 h ahead", "x", False),
        ("MLflow", "model versions\nand audit trail", "b", False),
    ]),
    ("PRESENTATION", "#E9F3F7", [
        ("Grafana", "live operations\ndashboard", "s", False),
        ("Superset / Power BI", "reports for\nmanagers", "b", False),
        ("Africa's Talking", "SMS / USSD\nwarnings", "s", False),
        ("Open data API", "data for\npartners", "x", False),
    ]),
    ("SECURITY AND\nOPERATIONS", "#F2F2F2", [
        ("Kerberos", "proves who\nusers are", "x", False),
        ("Apache Ranger", "access rules\nand audit", "x", False),
        ("Apache Atlas", "data lineage", "x", False),
        ("Prometheus", "monitors the\nplatform", "x", False),
    ]),
]

COLS = 4
CHIP_W, CHIP_H, GAP_X, GAP_Y = 2.55, 1.05, 0.18, 0.16
LABEL_W, PAD = 1.75, 0.18
WIDTH = LABEL_W + COLS * CHIP_W + (COLS - 1) * GAP_X + 2 * PAD

rows_per_layer = [-(-len(items) // COLS) for _, _, items in LAYERS]
band_h = [r * CHIP_H + (r - 1) * GAP_Y + 2 * PAD for r in rows_per_layer]
TOTAL_H = sum(band_h) + 0.12 * (len(LAYERS) - 1) + 1.0   # + legend strip

fig, ax = plt.subplots(figsize=(WIDTH * 0.95, TOTAL_H * 0.95), dpi=200)
ax.set_xlim(0, WIDTH); ax.set_ylim(0, TOTAL_H); ax.axis("off")

y_top = TOTAL_H
for (title, colour, items), h in zip(LAYERS, band_h):
    y0 = y_top - h
    ax.add_patch(FancyBboxPatch((0, y0), WIDTH, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=colour, ec="#9AA5B1", lw=1))
    ax.text(LABEL_W / 2, y0 + h / 2, title, ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=INK, linespacing=1.1)
    for i, (name, job, path, dashed) in enumerate(items):
        r, c = divmod(i, COLS)
        x = LABEL_W + PAD + c * (CHIP_W + GAP_X)
        y = y_top - PAD - (r + 1) * CHIP_H - r * GAP_Y
        ax.add_patch(FancyBboxPatch((x, y), CHIP_W, CHIP_H,
                                    boxstyle="round,pad=0,rounding_size=0.08",
                                    fc="white", ec=EDGE[path], lw=2,
                                    ls=(0, (4, 2)) if dashed else "-"))
        ax.text(x + CHIP_W / 2, y + CHIP_H - 0.12, name, ha="center", va="top",
                fontsize=9.6, fontweight="bold", color=INK, linespacing=1.0)
        ax.text(x + CHIP_W / 2, y + 0.1, job, ha="center", va="bottom",
                fontsize=8.2, color=SUB, linespacing=1.1)
    y_top = y0 - 0.12

handles = [Line2D([], [], color=STREAM, lw=2.5, label="Speed (real-time) path"),
           Line2D([], [], color=BATCH, lw=2.5, label="Batch path"),
           Line2D([], [], color=BOTH, lw=2.5, label="Used by both"),
           Line2D([], [], color=BOTH, lw=2, ls=(0, (4, 2)), label="Optional / later / not selected")]
ax.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.6,
          bbox_to_anchor=(0.5, -0.005), handlelength=2.2, columnspacing=1.4)

fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print("saved", OUT)
