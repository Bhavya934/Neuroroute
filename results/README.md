# Benchmark results

Written by the two benchmark commands. Nothing here is typed in by hand.

| File | Written by | Contents |
|---|---|---|
| `benchmark.json` | `python run.py benchmark` | NeuroRoute vs the fixed pipeline on 11 queries (the dashboard reads this) |
| `competitive_report.md` | `python run.py compete` | Three-way benchmark, human-readable report |
| `competitive_benchmark.json` | `python run.py compete` | Questions, rubrics, every answer, mark and metric |
| `competitive_runs.csv` | `python run.py compete` | One row per question and approach |
| `competitive_summary.json`, `competitive_summary.csv` | `python run.py compete` | Aggregates and comparisons |
| `history/` | `python run.py compete` | A dated raw copy of every run, and each run's log as it went |
| `competitive_notes.md` | by hand (optional) | Notes appended to the report under "Analyst notes" |
