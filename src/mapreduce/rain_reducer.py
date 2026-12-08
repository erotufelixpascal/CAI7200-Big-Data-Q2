#!/usr/bin/env python
"""
rain_reducer.py: Hadoop Streaming REDUCER (Task 4)

Input  (stdin): key \t rainfall_mm, SORTED BY KEY (Hadoop's shuffle & sort guarantees
                that all values for one key arrive together, one key after another)
Output (stdout): basin \t month \t station_days \t total_mm \t mean_mm \t rain_days \t heavy_days \t max_mm

  rain_days  = readings with >= 1 mm  (WMO wet-day definition)
  heavy_days = readings with >= 50 mm (heavy-rain / flash-flood trigger)
"""
import sys

HEAVY_MM = 50.0


def emit(key, total, n, wet, heavy, mx):
    basin, month = key.split("|")
    print(f"{basin}\t{month}\t{n}\t{total:.1f}\t{total / n:.2f}\t{wet}\t{heavy}\t{mx:.1f}")


current, total, n, wet, heavy, mx = None, 0.0, 0, 0, 0, 0.0
for line in sys.stdin:
    key, value = line.rstrip("\n").split("\t")
    mm = float(value)
    if key != current:
        if current is not None:
            emit(current, total, n, wet, heavy, mx)       # key changed -> output previous group
        current, total, n, wet, heavy, mx = key, 0.0, 0, 0, 0, 0.0
    total += mm
    n += 1
    wet += mm >= 1.0
    heavy += mm >= HEAVY_MM
    mx = max(mx, mm)

if current is not None:
    emit(current, total, n, wet, heavy, mx)
