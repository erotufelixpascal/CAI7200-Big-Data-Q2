# CAI 7200 Big Data Analytics: Question 2

**Design of a Big Data Analytics System for Environmental Monitoring and Disaster Prediction (Uganda)**

This folder holds the full solution: the Word report, a study summary, runnable Python/Spark code for every task, and executed Jupyter notebooks. All data is **synthetic**: the place names are real, but the measurements are simulated with a fixed seed.

## What's where

| Folder / file | Contents |
|---------------|----------|
| `report/CAI7200_Q2_Report.docx` | **The submission report.** Executive summary, Tasks 1–8, references, Appendix A (technology reference) and Appendix B (code and reproducibility) |
| `report/Study_Summary.docx` | Revision notes: key points per task, technology cheat-sheet, likely viva questions with answers |
| `report/sections/*.md`, `report/Study_Summary.md` | Markdown sources of both documents (edit these, then rebuild) |
| `src/` | One script per task (`01_…` to `08_…`), plus `mapreduce/` (Hadoop Streaming mapper and reducer), `spark_session.py` (shared Spark setup), `make_notebooks.py`, `build_docs.py` |
| `notebooks/` | Executed notebooks for Tasks 3–8 |
| `diagrams/` | All figures used in the report |
| `outputs/task4` … `outputs/task8` | Result tables (CSV) and run logs behind every number in the report |
| `models/flood_onset_6h/` | The saved Spark MLlib flood-prediction pipeline (Task 7) |
| `data/raw/` | Generated source data; `data/ground_truth/` holds the answer key of planted sensor faults |
| `data/lake/` | The data lake: `raw/`, `cleaned/` (partitioned Parquet), `curated/` |
| `hadoop/bin/` | `winutils.exe` and `hadoop.dll`, needed only to run Spark on Windows |
| `requirements.txt` | Pinned Python packages |

## Setup

Requires **Python 3.12** and **Java 17**.

```text
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On Windows, `src/spark_session.py` points Spark at `hadoop/bin` automatically.

## Reproduce everything

Run from this folder, in order:

```text
.venv\Scripts\python.exe src\01_generate_data.py            # synthetic data (seed 7200)
.venv\Scripts\python.exe src\02_architecture_diagram.py     # Figure 2.1
.venv\Scripts\python.exe src\03_build_data_lake.py          # Task 3 (~1 min)
.venv\Scripts\python.exe src\04_distributed_processing.py   # Task 4 (~1 min)
.venv\Scripts\python.exe src\04a_mapreduce_flow_diagram.py
.venv\Scripts\python.exe src\05_spark_analytics.py          # Task 5 (~2 min)
.venv\Scripts\python.exe src\06_streaming_flood_alerts.py   # Task 6 (~2.5 min)
.venv\Scripts\python.exe src\07_flood_prediction.py         # Task 7 (~10 min)
.venv\Scripts\python.exe src\08_hadoop_vs_spark_benchmark.py  # Task 8 (~1 min)
.venv\Scripts\python.exe src\make_notebooks.py              # executes all notebooks (~10 min)
.venv\Scripts\python.exe src\build_docs.py                  # rebuilds both Word documents
```

Results are deterministic, except for measured timings (latency, fit times, benchmark), which vary slightly between runs.

## Before submitting

1. Open `report/CAI7200_Q2_Report.docx` and fill in your **name** and **registration number** on the title page.
2. Right-click the table of contents and choose **Update Field → Update entire table**.
3. If you edit any `report/sections/*.md` file, rebuild with `src\build_docs.py`. Rebuilding overwrites the `.docx`, so make Markdown edits *before* any final edits in Word.
