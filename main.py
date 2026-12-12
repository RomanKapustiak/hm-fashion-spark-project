"""
H&M Fashion Recommendations - PySpark pipeline entry point

Runs the project stages in order, all in one Spark session:
    preprocess  extraction (schemas, DataFrames, checks), dataset description, numeric
                statistics and cleaning of the raw CSV files -> data/processed
    transform   business questions of every member, answers saved as CSV -> output/<member>/
    features    feature tables for the models -> data/ml
    models      classification and regression models of every member: model preprocessing,
                tuning, training analysis, test metrics -> output/ml/<member>/
    compare     comparison of all models with baselines -> output/ml/comparison/

The preparatory and setup stages (repository, Docker, data download) are not run here.

Run everything (the models stage alone takes about 75 minutes):
    docker compose run --rm spark-app python main.py
Run selected stages only:
    docker compose run --rm spark-app python main.py features models compare
"""

import sys
import time

from src.spark_utils import create_spark_session


def run_preprocess(spark):
    from src.articles.pipeline import run as articles_run
    from src.customers.pipeline import run as customers_run
    from src.transactions.pipeline import run as transactions_run

    transactions_run(spark)
    articles_run(spark)
    customers_run(spark)


def run_transform(spark):
    from src.transformations import (
        artem_pipeline,
        dmytro_pipeline,
        roman_pipeline,
        taras_pipeline,
        yura_pipeline,
    )

    for pipeline in (roman_pipeline, artem_pipeline, taras_pipeline, dmytro_pipeline, yura_pipeline):
        print(f"\n--- business questions: {pipeline.__name__.rsplit('.', 1)[-1]} ---")
        pipeline.run(spark)


def run_features(spark):
    from src.analysis import build_features

    build_features.run(spark)


def run_models(spark):
    from src.analysis import (
        artem_models,
        dmytro_models,
        roman_models,
        taras_models,
        yura_models,
    )

    for module in (roman_models, taras_models, artem_models, dmytro_models, yura_models):
        for task, train in module.TASKS.items():
            print(f"\n--- models: {module.MEMBER} / {task} ---")
            train(spark)


def run_compare(spark):
    from src.analysis import compare

    compare.run(spark)


STAGES = {
    "preprocess": run_preprocess,
    "transform": run_transform,
    "features": run_features,
    "models": run_models,
    "compare": run_compare,
}


def parse_stages(args):
    unknown = [a for a in args if a not in STAGES]
    if unknown:
        sys.exit(f"Unknown stage(s): {', '.join(unknown)}. Available: {', '.join(STAGES)}")
    # keep the pipeline order regardless of the order on the command line
    return [name for name in STAGES if name in args] if args else list(STAGES)


if __name__ == "__main__":
    selected = parse_stages(sys.argv[1:])
    spark = create_spark_session("HM-Fashion-Pipeline")

    try:
        for name in selected:
            print(f"\n===== stage: {name} =====")
            started = time.time()
            STAGES[name](spark)
            print(f"===== stage {name} done in {time.time() - started:.0f} s =====")
    finally:
        spark.stop()
