"""
spark_session.py
----------------
One place to create the SparkSession used by every script and notebook.

On Windows, Spark's Hadoop client needs winutils.exe and hadoop.dll. They live in
Solutions/hadoop/bin (community build for Hadoop 3.3.6, github.com/cdarlint/winutils).
This module points HADOOP_HOME at that folder before Spark starts. On Linux/macOS or
a real cluster nothing extra is needed.

Usage:
    from spark_session import get_spark, LAKE, RAW
    spark = get_spark("Task 5")
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
LAKE = ROOT / "data" / "lake"

if os.name == "nt":
    hadoop_home = ROOT / "hadoop"
    os.environ["HADOOP_HOME"] = str(hadoop_home)
    os.environ["PATH"] = str(hadoop_home / "bin") + os.pathsep + os.environ["PATH"]
    # make sure Spark's Python workers use this same interpreter (the .venv)
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

# Point SPARK_HOME at the pip-installed pyspark (avoids a noisy start-up warning)
try:
    import pyspark
    os.environ.setdefault("SPARK_HOME", str(Path(pyspark.__file__).parent))
except ImportError:
    pass


def get_spark(app_name: str = "EnvMonitoring", shuffle_partitions: int = 8):
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")                                   # all local cores = a mini cluster
        .config("spark.sql.shuffle.partitions", shuffle_partitions)  # small data -> few partitions
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.driver.memory", "3g")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark
