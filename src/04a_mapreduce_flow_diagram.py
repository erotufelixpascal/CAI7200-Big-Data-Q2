"""
04a_mapreduce_flow_diagram.py
-----------------------------
Draws Figure 4.1: the MapReduce data flow for the rainfall job, using REAL
records and REAL results from the project data (key = Lake_Kyoga|2024-04).

Run after 04_distributed_processing.py:
    .venv\\Scripts\\python.exe src\\04a_mapreduce_flow_diagram.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
raw = pd.read_csv(ROOT / "data" / "raw" / "rainfall_daily.csv")
stations = pd.read_csv(ROOT / "data" / "raw" / "stations.csv")
res = pd.read_csv(ROOT / "outputs" / "task4" / "rain_monthly_mapreduce.csv")
basin = stations.set_index("station_id")["basin"].str.replace(" ", "_")

# real sample records: two Kyoga stations + one Edward station, 1-2 April 2024
ky = raw[raw.station_id.isin(["ST05", "ST08"]) & raw.date.isin(["2024-04-01", "2024-04-02"])]
ed = raw[(raw.station_id == "ST01") & raw.date.isin(["2024-04-01", "2024-04-02"])]
splits = [ky[ky.station_id == "ST05"], ky[ky.station_id == "ST08"], ed]
r_ky = res[(res.basin == "Lake_Kyoga") & (res.month == "2024-04")].iloc[0]
r_ed = res[(res.basin == "Lake_Edward") & (res.month == "2024-04")].iloc[0]

INK, INK2 = "#191919", "#555555"
C = {"in": "#EEF1F4", "map": "#E3F0FC", "shuf": "#FDF1E7", "red": "#E6F5EC", "out": "#F1ECF7"}
fig, ax = plt.subplots(figsize=(17, 7.6), dpi=170)
ax.set_xlim(0, 17); ax.set_ylim(0, 7.6); ax.axis("off")


def box(x, y, w, h, fc, lines, title=None, mono=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec="#8A96A3", lw=1.2))
    if title:
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="center", fontsize=9.5,
                fontweight="bold", color=INK)
    top = y + h - (0.52 if title else 0.25)
    for i, t in enumerate(lines):
        ax.text(x + 0.12, top - i * 0.27, t, ha="left", va="center", fontsize=8.2,
                family="monospace" if mono else None, color=INK)


def arrow(x1, y1, x2, y2, c="#6B7785"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, lw=1.4, color=c))


stages = [(0.2, "1. INPUT SPLITS\n(HDFS blocks)"), (3.75, "2. MAP\n(one task per split)"),
          (7.3, "3. SHUFFLE & SORT\n(group by key)"), (10.85, "4. REDUCE\n(one task per key group)"),
          (14.2, "5. OUTPUT\n(written to HDFS)")]
for x, t in stages:
    ax.text(x + 1.4, 7.25, t, ha="center", va="center", fontsize=11, fontweight="bold", color="#1F4E79")

ys = [5.0, 3.0, 1.0]
for i, (sp, y) in enumerate(zip(splits, ys)):
    rows = [f"{r.station_id},{r.date},{r.rainfall_mm}" for r in sp.itertuples()]
    box(0.2, y, 2.95, 1.45, C["in"], rows + ["..."], title=f"Block {i + 1} (DataNode {i + 1})")
    kv = [f"({basin[r.station_id]}|{r.date[:7]},{r.rainfall_mm})" for r in sp.itertuples()]
    box(3.75, y, 3.0, 1.45, C["map"], kv + ["..."], title=f"Mapper {i + 1}")
    arrow(3.18, y + 0.72, 3.72, y + 0.72)

ky_vals = [str(v) for v in ky.rainfall_mm]
ed_vals = [str(v) for v in ed.rainfall_mm]
box(7.3, 4.0, 3.0, 2.3, C["shuf"], ["Lake_Kyoga|2024-04 ->", f"  [{', '.join(ky_vals)},", "   ... all April values", f"   from all Kyoga stations]",
                                   f"  ({int(r_ky.station_days)} values)"], title="Partition -> Reducer 1")
box(7.3, 1.0, 3.0, 2.0, C["shuf"], ["Lake_Edward|2024-04 ->", f"  [{', '.join(ed_vals)},", "   ... ]",
                                   f"  ({int(r_ed.station_days)} values)"], title="Partition -> Reducer 2")
for y in ys[:2]:
    arrow(6.78, y + 0.72, 7.27, 5.15, c="#D9822B")
arrow(6.78, ys[2] + 0.72, 7.27, 2.0, c="#D9822B")
ax.text(8.8, 3.5, "shuffle = network transfer\nbetween nodes", ha="center", fontsize=8.5, color="#D9822B", style="italic")

box(10.85, 4.0, 3.0, 2.3, C["red"], ["key   = Lake_Kyoga|2024-04", "sum   = " + f"{r_ky.total_mm:.1f}", f"count = {int(r_ky.station_days)}",
                                    f"mean  = {r_ky.mean_mm:.2f} mm/day", f"heavy days = {int(r_ky.heavy_days)}", f"max   = {r_ky.max_mm} mm"],
    title="Reducer 1")
box(10.85, 1.0, 3.0, 2.0, C["red"], ["key   = Lake_Edward|2024-04", "sum   = " + f"{r_ed.total_mm:.1f}", f"count = {int(r_ed.station_days)}",
                                    f"mean  = {r_ed.mean_mm:.2f} mm/day", f"heavy days = {int(r_ed.heavy_days)}",
                                    f"max   = {r_ed.max_mm} mm"],
    title="Reducer 2")
arrow(10.33, 5.15, 10.82, 5.15); arrow(10.33, 2.0, 10.82, 2.0)

box(14.2, 2.6, 2.6, 2.5, C["out"], ["part-00000", " Lake_Kyoga 2024-04", f"  {r_ky.mean_mm:.2f} ... {r_ky.max_mm}", "",
                                   "part-00001", " Lake_Edward 2024-04", f"  {r_ed.mean_mm:.2f} ... {r_ed.max_mm}"],
    title="HDFS output files")
arrow(13.88, 5.15, 14.17, 4.4); arrow(13.88, 2.0, 14.17, 3.1)

ax.text(8.5, 0.35, "Map: filter bad readings (-999, >400 mm) and emit (basin|month, rainfall).   "
        "Shuffle: all values with the same key go to the same reducer.   Reduce: aggregate per key.",
        ha="center", fontsize=9.2, color=INK2)
fig.savefig(ROOT / "diagrams" / "task4_mapreduce_flow.png", bbox_inches="tight", facecolor="white")
print("Saved diagrams/task4_mapreduce_flow.png")
