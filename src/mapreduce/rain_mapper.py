#!/usr/bin/env python
"""
rain_mapper.py: Hadoop Streaming MAPPER (Task 4)

Input  (stdin): lines of rainfall_daily.csv   ->  station_id,date,rainfall_mm
Output (stdout): key \t value                 ->  <basin>|<YYYY-MM> \t <rainfall_mm>

The station -> basin lookup comes from stations.csv, shipped to every node with
Hadoop's distributed cache (-files stations.csv).

Data-quality rules applied in the map step (Veracity):
  - skip the header and malformed lines
  - skip the logger missing-value code (-999) and physically impossible values (> 400 mm/day)

Run on a cluster:
  hadoop jar $HADOOP_HOME/share/hadoop/tools/lib/hadoop-streaming-*.jar \
      -files rain_mapper.py,rain_reducer.py,stations.csv \
      -mapper "python rain_mapper.py" -reducer "python rain_reducer.py" \
      -input /env-lake/raw/rain_gauges/ -output /env-lake/curated/rain_monthly_mr
"""
import csv
import os
import sys

MAX_VALID_MM = 400.0

# distributed-cache file is in the task's working directory on a cluster;
# locally we fall back to the data/raw folder
lookup_path = "stations.csv" if os.path.exists("stations.csv") else os.environ.get("STATIONS_CSV")
with open(lookup_path, newline="") as f:
    BASIN = {row["station_id"]: row["basin"].replace(" ", "_") for row in csv.DictReader(f)}

for line in sys.stdin:
    parts = line.strip().split(",")
    if len(parts) != 3 or parts[0] == "station_id":
        continue                                   # header / malformed
    station, date, value = parts
    try:
        mm = float(value)
    except ValueError:
        continue
    if mm < 0 or mm > MAX_VALID_MM or station not in BASIN:
        continue                                   # -999 code, spikes, unknown station
    print(f"{BASIN[station]}|{date[:7]}\t{mm}")    # emit (key, value)
