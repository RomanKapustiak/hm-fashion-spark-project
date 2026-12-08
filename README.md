# H&M Personalized Fashion Recommendations - Big Data Project

This project is developed as part of the Big Data Mining course. It utilizes Apache Spark (PySpark) to process and analyze the H&M dataset within a distributed environment.

## Project Goal
To analyze customer behavior and product trends using PySpark, implementing a full data pipeline from extraction to transformation and analysis.

## Dataset
**Source:** H&M Personalized Fashion Recommendations (Kaggle)
* **articles.csv**: Product metadata (category, color, department).
* **customers.csv**: Customer demographics (age, club status).
* **transactions_train.csv**: Purchase history (date, price, channel).

## Prerequisites
* **Docker Desktop** installed and running:
  * Windows: [Download for Windows](https://docs.docker.com/desktop/setup/install/windows-install/)
  * macOS: [Download for Mac](https://docs.docker.com/desktop/setup/install/mac-install/)

> **Note:** All `docker compose` commands in this guide work identically on Windows (PowerShell / CMD) and macOS (Terminal / zsh).

## Quick Start

### 1. Place Your Data
Put the Kaggle CSV files into the `data/raw/` directory:
```
data/raw/articles.csv
data/raw/customers.csv
data/raw/transactions_train.csv
```

### 2. Build the Docker Image
```bash
docker compose build
```
This builds once. Rebuild only when you change `Dockerfile` or `requirements.txt`.

### 3. Verify Everything Works
```bash
docker compose run spark-app python src/scripts/verify_data.py
```

### 4. Run the Project
`main.py` is the single entry point. Without arguments it runs all stages in order, in one Spark session:

| Stage | What it does | Output |
|---|---|---|
| `preprocess` | extraction and preprocessing of the raw CSV files | `data/processed/{articles,customers,transactions}` |
| `transform` | business questions of every team member | `output/<member>/csv`, `output/<member>/logs` |
| `features` | feature tables for the models | `data/ml/{customers,articles}_features` |
| `models` | classification and regression models of every team member | `output/ml/<member>/` |
| `compare` | comparison of all models with trivial baselines | `output/ml/comparison/` |

```bash
# everything (the models stage alone takes about 75 minutes)
docker compose run --rm spark-app

# selected stages only, e.g. after changing the preprocessing
docker compose run --rm spark-app python main.py preprocess transform
docker compose run --rm spark-app python main.py features models compare
```

Each stage needs the outputs of the previous ones. The scripts below can still be run on their own, e.g. to work on one member's part.

### 5. Run a Team-Member Transformation Pipeline
Example:
Roman's standalone financial performance pipeline is available at:
```text
src/transformations/roman_pipeline.py
```

Run it with:
```bash
docker compose run --rm spark-app python src/transformations/roman_pipeline.py
```

It reads the processed parquet data and writes outputs to:
```text
output/roman/csv/
output/roman/logs/
```

Yura's standalone visual trends pipeline is available at:
```text
src/transformations/yura_pipeline.py
```

Run it with:
```bash
docker compose run --rm spark-app python src/transformations/yura_pipeline.py
```

It reads the processed parquet data and writes outputs to:
```text
output/yura/csv/
output/yura/logs/
```

The `output/` directory is mounted into the container, so generated CSV files and explain logs are persisted on your local machine.

### 6. Data Analysis Stage (Regression & Classification Models)
Two shared tasks, all models use the same feature tables and the same train/test split:
* **Classification** — will a customer buy anything during the next 4 weeks (`data/ml/customers_features`).
* **Regression** — average price of an article from its characteristics (`data/ml/articles_features`).

```bash
# 1. build shared feature tables (needs data/processed from step 4)
docker compose run --rm spark-app python src/analysis/build_features.py

# 2. train a member's models (both tasks, or one of: classification / regression)
#    roman_models.py (linear), taras_models.py (decision tree), artem_models.py (random forest),
#    dmytro_models.py (gradient boosting), yura_models.py (factorization machines)
docker compose run --rm spark-app python src/analysis/roman_models.py

# 3. compare all trained models against trivial baselines
docker compose run --rm spark-app python src/analysis/compare.py
```

Results are written to `output/ml/<member>/` (metrics, tuning tables, coefficients/importances, plots)
and `output/ml/comparison/` (summary tables and charts).
Shared helpers (split, preprocessing, tuning, metrics, saving) live in `src/analysis/common.py`.

Step-by-step walkthroughs of the linear models with saved intermediate results, the meaning of every
feature table column and charts: `src/notebooks/roman_classification.ipynb` and
`src/notebooks/roman_regression.ipynb` (need `data/ml` from step 1; open with `docker compose up notebook`).

---

## Two Modes of Work

### Mode 1: Run PySpark Scripts
Use `spark-app` service to execute any Python script inside the container.

```bash
# Run the default entry point (main.py) - all stages, see section 4
docker compose run spark-app

# Run a specific script
docker compose run spark-app python src/scripts/verify_data.py

# Run Roman's transformation pipeline
docker compose run --rm spark-app python src/transformations/roman_pipeline.py

# Run Artem's transformation pipeline
docker compose run --rm spark-app python src/transformations/artem_pipeline.py

# Run Yura's transformation pipeline
docker compose run --rm spark-app python src/transformations/yura_pipeline.py

# Run Taras's transformation pipeline
docker compose run --rm spark-app python src/transformations/taras_pipeline.py

# Run Dmytro's transformation pipeline
docker compose run --rm spark-app python src/transformations/dmytro_pipeline.py
```

Data is mounted at `/app/data` inside the container, so in your scripts use:
```python
df = spark.read.csv("data/raw/articles.csv", header=True, inferSchema=True)
```

### Mode 2: Jupyter Notebook (Interactive)
Use `notebook` service to start Jupyter Lab in your browser.

```bash
docker compose up notebook
```

Then open **http://localhost:8888** in your browser. Jupyter starts in `src/` (project notebooks are in `src/notebooks/`); `src/` is mounted, so any notebooks you create or edit are saved to your local disk.

In notebooks, use absolute container paths for data:
```python
df = spark.read.csv("/app/data/raw/articles.csv", header=True, inferSchema=True)
```

Generated transformation outputs are also available inside the container at:
```text
/app/output
```

To stop the notebook server, press `Ctrl+C` in the terminal or run:
```bash
docker compose down
```

---

## Useful Docker Commands

| Command | Description |
|---------|-------------|
| `docker compose build` | Build (or rebuild) the image |
| `docker compose run spark-app` | Run `main.py` (all stages) |
| `docker compose run spark-app python main.py <stage> ...` | Run selected stages: `preprocess`, `transform`, `features`, `models`, `compare` |
| `docker compose run spark-app python <script>` | Run a specific script |
| `docker compose run --rm spark-app python src/transformations/roman_pipeline.py` | Run Roman's finance transformation pipeline |
| `docker compose run --rm spark-app python src/transformations/artem_pipeline.py` | Run Artem's customer transformation pipeline |
| `docker compose run --rm spark-app python src/transformations/yura_pipeline.py` | Run Yura's visual trends transformation pipeline |
| `docker compose run --rm spark-app python src/transformations/taras_pipeline.py` | Run Taras's product transformation pipeline |
| `docker compose run --rm spark-app python src/transformations/dmytro_pipeline.py` | Run Dmytro's transformation pipeline |
| `docker compose up notebook` | Start Jupyter Lab on port 8888 |
| `docker compose down` | Stop all services and remove containers |
| `docker compose down --remove-orphans` | Stop all and clean up orphan containers |
| `docker compose build --no-cache` | Full rebuild (after Dockerfile changes) |
| `docker compose logs notebook` | View notebook service logs |
